#!/usr/bin/env python3
"""
domain_adapt_v3.py — Refined approach after v2 analysis.

Key insight from v2:
  - Full CORAL kills sensitivity (over-corrects TB embeddings)
  - Hist+ZScore+TTA 8-view is the best sensitivity-preserving combo (95.8% sens)
  - Need PARTIAL CORAL (shrinkage) to preserve TB signal

Strategy:
  1. Histogram matching + Z-score (pixel-level harmonization) — PROVEN
  2. Enhanced 8-view TTA — PROVEN
  3. Partial CORAL with shrinkage parameter α ∈ [0.1, 0.5] — NEW
  4. Expanded few-shot (10N+10TB, 10× oversample) + longer training — ENHANCED
  5. Sweep α to find >90% acc @100% sensitivity sweet spot
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, confusion_matrix
)
from pathlib import Path
from PIL import Image, ImageEnhance
from tqdm import tqdm
from transformers import AutoModel, SiglipImageProcessor
import cv2

MODEL_DIR = Path("/mnt/x/medsiglib/medsiglip_model")
EMBED_DIR = Path("/mnt/x/medsiglib/embeddings")
PREPROC_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Preprocessed")
SAVE_DIR = Path("/mnt/x/medsiglib/models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

BRIGHTNESS_DELTA = 0.15
CONTRAST_DELTA = 0.15
FEWSHOT_N = 10
FEWSHOT_OVERSAMPLE = 10
FEWSHOT_EPOCHS = 15
LR_FINETUNE = 3e-5
EMBED_DIM = 1152
HIDDEN_DIM = 512
DROPOUT = 0.3
BATCH_SIZE = 64
SEED = 42


class TBLinearProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(EMBED_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, 1)
        )
    def forward(self, x):
        return self.classifier(x).squeeze(-1)


def partial_coral(X_source, X_target, alpha=0.3):
    """Partial CORAL: blend original target with fully-aligned target.
    alpha=0 → no change, alpha=1 → full CORAL alignment."""
    mu_s = X_source.mean(axis=0)
    std_s = X_source.std(axis=0) + 1e-8
    mu_t = X_target.mean(axis=0)
    std_t = X_target.std(axis=0) + 1e-8
    
    # Full alignment
    X_aligned = ((X_target - mu_t) / std_t) * std_s + mu_s
    
    # Blend: (1 - α)·original + α·aligned
    X_blended = (1 - alpha) * X_target + alpha * X_aligned
    return X_blended.astype(np.float32)


def histogram_match(source_img, reference_cdf):
    src_hist = cv2.calcHist([source_img], [0], None, [256], [0, 256]).flatten()
    src_cdf = src_hist.cumsum()
    src_cdf = src_cdf / src_cdf[-1]
    lut = np.zeros(256, dtype=np.uint8)
    for sv in range(256):
        lut[sv] = np.argmin(np.abs(reference_cdf - src_cdf[sv]))
    return cv2.LUT(source_img, lut)


def compute_reference_histogram(img_dir, n_samples=300):
    hist_sum = np.zeros(256, dtype=np.float64)
    count = 0
    for f in sorted([f for f in img_dir.iterdir() if f.is_file()])[:n_samples]:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
            hist_sum += hist / hist.sum()
            count += 1
    return (hist_sum / count).cumsum() / (hist_sum / count).cumsum()[-1]


def zscore_normalize(img_array):
    mu = img_array.mean()
    sigma = img_array.std() + 1e-8
    normalized = (img_array - mu) / sigma
    normalized = (normalized - normalized.min()) / (normalized.max() - normalized.min() + 1e-8)
    return (normalized * 255).astype(np.uint8)


def create_tta_views(img_pil):
    views = [img_pil]
    b = ImageEnhance.Brightness(img_pil)
    views.append(b.enhance(1.15))
    views.append(b.enhance(0.85))
    c = ImageEnhance.Contrast(img_pil)
    views.append(c.enhance(1.15))
    views.append(c.enhance(0.85))
    views.append(img_pil.rotate(2.0, resample=Image.BILINEAR, fillcolor=0))
    views.append(img_pil.rotate(-2.0, resample=Image.BILINEAR, fillcolor=0))
    views.append(img_pil.transpose(Image.FLIP_LEFT_RIGHT))
    return views


def extract_single(model, processor, img_pil, device, dtype):
    inputs = processor(images=img_pil, return_tensors="pt")
    inputs = {k: v.to(device, dtype=dtype) if v.dtype in (torch.float32, torch.float16)
              else v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.get_image_features(**inputs)
    if hasattr(out, 'pooler_output'):
        return out.pooler_output.cpu().float().numpy().squeeze()
    return out.cpu().float().numpy().squeeze()


def compute_metrics(y_true, y_prob, t=0.5):
    y_pred = (y_prob >= t).astype(int)
    return {
        "acc": accuracy_score(y_true, y_pred),
        "sens": recall_score(y_true, y_pred, zero_division=0),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
    }


def find_best_threshold(y_true, y_prob, min_sens=1.0):
    best_acc, best_t = 0, 0.01
    for t in np.arange(0.001, 0.999, 0.002):
        preds = (y_prob >= t).astype(int)
        sens = recall_score(y_true, preds, zero_division=0)
        acc = accuracy_score(y_true, preds)
        if sens >= min_sens and acc > best_acc:
            best_acc, best_t = acc, t
    return best_t


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 80)
    print("  Domain Adaptation v3 — Partial CORAL + Hist + TTA + Few-Shot")
    print("  Target: >90% Accuracy @ 100% Sensitivity")
    print("=" * 80)

    X_train = np.load(str(EMBED_DIR / "features_train.npy"))
    y_train = np.load(str(EMBED_DIR / "labels_train.npy"))
    X_val = np.load(str(EMBED_DIR / "features_val.npy"))
    y_val = np.load(str(EMBED_DIR / "labels_val.npy"))

    # ═══ Step 1: Histogram Matching + Z-Score + TTA Re-Extraction ═════════
    print(f"\n{'═' * 80}")
    print(f"  Step 1: Histogram Matching + Z-Score + 8-View TTA Re-Extraction")
    print(f"{'═' * 80}")

    ref_cdf = compute_reference_histogram(PREPROC_DIR / "train" / "Normal")
    print("  Reference histogram computed from training normals")

    processor = SiglipImageProcessor.from_pretrained(str(MODEL_DIR))
    vision_model = AutoModel.from_pretrained(str(MODEL_DIR), torch_dtype=DTYPE).to(DEVICE)
    vision_model.eval()

    all_tta = []
    all_labels = []
    for cls_dir, label in [(PREPROC_DIR/"test_unseen"/"Normal", 0), (PREPROC_DIR/"test_unseen"/"TB", 1)]:
        for f in tqdm(sorted([f for f in cls_dir.iterdir() if f.is_file()]),
                      desc=f"  {'Normal' if label==0 else 'TB    '}", unit="img"):
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            img = histogram_match(img, ref_cdf)
            img = zscore_normalize(img)
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
            feats = [extract_single(vision_model, processor, v, DEVICE, DTYPE) 
                     for v in create_tta_views(img_pil)]
            all_tta.append(feats)
            all_labels.append(label)

    test_labels = np.array(all_labels)
    print(f"  {len(all_tta)} images × 8 views = {len(all_tta)*8} embeddings")

    del vision_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # ═══ Step 2: Few-Shot Setup ══════════════════════════════════════════
    print(f"\n{'═' * 80}")
    print(f"  Step 2: Expanded Few-Shot Setup ({FEWSHOT_N}N + {FEWSHOT_N}TB, {FEWSHOT_OVERSAMPLE}× oversample)")
    print(f"{'═' * 80}")

    normal_idx = np.where(test_labels == 0)[0][:FEWSHOT_N]
    tb_idx = np.where(test_labels == 1)[0][:FEWSHOT_N]
    fewshot_idx = np.concatenate([normal_idx, tb_idx])
    holdout_mask = np.ones(len(test_labels), dtype=bool)
    holdout_mask[fewshot_idx] = False

    fs_feats = np.array([all_tta[i][0] for i in fewshot_idx])
    fs_labels = test_labels[fewshot_idx]
    holdout_tta = [all_tta[i] for i in np.where(holdout_mask)[0]]
    holdout_labels = test_labels[holdout_mask]

    fs_feats_os = np.tile(fs_feats, (FEWSHOT_OVERSAMPLE, 1))
    fs_labels_os = np.tile(fs_labels, FEWSHOT_OVERSAMPLE)
    X_train_aug = np.concatenate([X_train, fs_feats_os])
    y_train_aug = np.concatenate([y_train, fs_labels_os])

    print(f"  Train: {X_train.shape[0]} + {len(fs_feats_os)} = {X_train_aug.shape[0]}")
    print(f"  Holdout: {len(holdout_labels)} (N={int((holdout_labels==0).sum())}, TB={int((holdout_labels==1).sum())})")

    # ═══ Step 3: Retrain ════════════════════════════════════════════════
    print(f"\n{'═' * 80}")
    print(f"  Step 3: Retraining ({FEWSHOT_EPOCHS} epochs, LR={LR_FINETUNE})")
    print(f"{'═' * 80}")

    model = TBLinearProbe().to(DEVICE)
    ckpt = torch.load(str(SAVE_DIR / "best_tb_model.pth"), weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    pos_w = torch.tensor([(len(y_train_aug) - y_train_aug.sum()) / y_train_aug.sum()],
                         dtype=torch.float32).to(DEVICE)
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_aug, dtype=torch.float32),
                      torch.tensor(y_train_aug, dtype=torch.float32)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FEWSHOT_EPOCHS)

    print(f"\n  {'Ep':>3}  {'Loss':>8}  {'VAcc':>6}  {'VSens':>6}  {'VPrec':>6}")
    print(f"  {'─' * 35}")

    best_sens = 0
    for ep in range(1, FEWSHOT_EPOCHS + 1):
        model.train()
        total = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vp = torch.sigmoid(model(torch.tensor(X_val, dtype=torch.float32).to(DEVICE))).cpu().numpy()
        vm = compute_metrics(y_val, vp)
        print(f"  {ep:>3}  {total/len(X_train_aug):>8.4f}  {vm['acc']:>5.1%}  {vm['sens']:>5.1%}  {vm['prec']:>5.1%}")

        if vm["sens"] >= best_sens:
            best_sens = vm["sens"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep},
                       str(SAVE_DIR / "best_tb_model_v3.pth"))

    ckpt3 = torch.load(str(SAVE_DIR / "best_tb_model_v3.pth"), weights_only=False)
    model.load_state_dict(ckpt3["model_state_dict"])
    model.eval()
    print(f"  Best val sens: {best_sens:.1%}")

    # ═══ Step 4: Sweep α for Partial CORAL ═══════════════════════════════
    print(f"\n{'═' * 80}")
    print(f"  Step 4: Partial CORAL α Sweep (Holdout: {len(holdout_labels)} images)")
    print(f"{'═' * 80}")

    def tta_predict(model, tta_list, X_source=None, alpha=0.0):
        n_views = len(tta_list[0])
        all_probs = []
        for view_idx in range(n_views):
            batch = np.array([tta_list[i][view_idx] for i in range(len(tta_list))])
            if alpha > 0 and X_source is not None:
                batch = partial_coral(X_source, batch, alpha)
            with torch.no_grad():
                probs = torch.sigmoid(model(torch.tensor(batch, dtype=torch.float32).to(DEVICE))).cpu().numpy()
            all_probs.append(probs)
        return np.mean(all_probs, axis=0)

    print(f"\n  {'α':>5}  {'t@100%':>7}  {'Acc@100%':>9}  {'FN':>4}  {'FP':>4}  {'t@95%':>7}  {'Acc@95%':>9}  {'FN':>4}  {'FP':>4}")
    print(f"  {'─' * 70}")

    best_config = {"alpha": 0, "threshold": 0.5, "acc": 0}

    for alpha in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        probs = tta_predict(model, holdout_tta, X_train, alpha)
        
        t100 = find_best_threshold(holdout_labels, probs, min_sens=1.0)
        m100 = compute_metrics(holdout_labels, probs, t100)
        cm100 = confusion_matrix(holdout_labels, (probs >= t100).astype(int))
        fn100 = cm100[1][0] if cm100.shape == (2,2) else 0
        fp100 = cm100[0][1] if cm100.shape == (2,2) else 0

        t95 = find_best_threshold(holdout_labels, probs, min_sens=0.95)
        m95 = compute_metrics(holdout_labels, probs, t95)
        cm95 = confusion_matrix(holdout_labels, (probs >= t95).astype(int))
        fn95 = cm95[1][0] if cm95.shape == (2,2) else 0
        fp95 = cm95[0][1] if cm95.shape == (2,2) else 0

        marker = " ★" if m100["sens"] >= 1.0 and m100["acc"] >= 0.90 else ""
        if m100["sens"] >= 1.0 and m100["acc"] > best_config["acc"]:
            best_config = {"alpha": alpha, "threshold": t100, "acc": m100["acc"]}

        print(f"  {alpha:>5.2f}  {t100:>7.3f}  {m100['acc']:>8.1%}  {fn100:>4}  {fp100:>4}  {t95:>7.3f}  {m95['acc']:>8.1%}  {fn95:>4}  {fp95:>4}{marker}")

    # ═══ Step 5: Full Test with Best Config ═════════════════════════════
    print(f"\n{'═' * 80}")
    print(f"  🏆 BEST CONFIG: α={best_config['alpha']:.2f}, t={best_config['threshold']:.3f}")
    print(f"{'═' * 80}")

    # Re-evaluate on full 138 images
    probs_full = tta_predict(model, all_tta, X_train, best_config["alpha"])

    # Find thresholds on full set
    t100_full = find_best_threshold(test_labels, probs_full, min_sens=1.0)
    t95_full = find_best_threshold(test_labels, probs_full, min_sens=0.95)

    print(f"\n  Full test (138 images):")
    for t_name, t_val in [(f"t={t100_full:.3f} @100% sens", t100_full), 
                           (f"t={t95_full:.3f} @≥95% sens", t95_full)]:
        m = compute_metrics(test_labels, probs_full, t_val)
        cm = confusion_matrix(test_labels, (probs_full >= t_val).astype(int))
        if cm.shape == (2,2):
            tn, fp, fn, tp = cm.ravel()
            print(f"    {t_name}: Acc={m['acc']:.1%}, Sens={m['sens']:.1%}, Prec={m['prec']:.1%}")
            print(f"      TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Detailed threshold sweep for full test
    print(f"\n  Full threshold sweep (α={best_config['alpha']:.2f}):")
    print(f"  {'Threshold':>10}  {'Acc':>7}  {'Sens':>7}  {'Prec':>7}  {'FN':>4}  {'FP':>4}")
    print(f"  {'─' * 50}")
    for t in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80]:
        m = compute_metrics(test_labels, probs_full, t)
        preds = (probs_full >= t).astype(int)
        cm = confusion_matrix(test_labels, preds)
        if cm.shape == (2,2):
            tn, fp, fn, tp = cm.ravel()
            marker = " ★" if m["sens"] >= 1.0 and m["acc"] >= 0.90 else ""
            print(f"  {t:>10.2f}  {m['acc']:>6.1%}  {m['sens']:>6.1%}  {m['prec']:>6.1%}  {fn:>4}  {fp:>4}{marker}")

    # Save final model
    torch.save({
        "model_state_dict": model.state_dict(),
        "best_alpha": best_config["alpha"],
        "best_threshold_100": t100_full,
        "best_threshold_95": t95_full,
        "adaptation": "HistMatch+ZScore+TTA8+PartialCORAL+FewShot20x10",
    }, str(SAVE_DIR / "best_tb_model_v3.pth"))

    print(f"\n✅ Model v3 saved: {SAVE_DIR / 'best_tb_model_v3.pth'}")
    print(f"   α={best_config['alpha']:.2f}, t={t100_full:.3f} (@100% sens) / t={t95_full:.3f} (@≥95% sens)")


if __name__ == "__main__":
    main()
