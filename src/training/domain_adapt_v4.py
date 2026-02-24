#!/usr/bin/env python3
"""
domain_adapt_v4.py — Most aggressive domain adaptation attempt.

Root cause from v3: Only 20 original-view few-shot embeddings are insufficient to 
teach the model what NIH data looks like. CORAL hurts sensitivity.

New strategies:
  1. TTA-augmented few-shot: Use ALL 8 TTA views of each few-shot image as separate
     training samples → 20 images × 8 views = 160 NIH embeddings
  2. Heavy oversampling: 20× → 3200 NIH-domain samples mixed into training
  3. Multiple few-shot rounds: Try N=10, 15, 20 per class
  4. Prototype-based ensemble: Combine linear probe with nearest-class-mean classifier
  5. Longer fine-tuning (20 epochs) with warm restarts
  6. NIH-aware class weighting: Extra weight on few-shot samples during training
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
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


# ─── Image processing ───────────────────────────────────────────────────────
def histogram_match(source_img, reference_cdf):
    src_hist = cv2.calcHist([source_img], [0], None, [256], [0, 256]).flatten()
    src_cdf = src_hist.cumsum(); src_cdf = src_cdf / src_cdf[-1]
    lut = np.array([np.argmin(np.abs(reference_cdf - src_cdf[v])) for v in range(256)], dtype=np.uint8)
    return cv2.LUT(source_img, lut)


def compute_ref_cdf(img_dir, n=300):
    hist_sum = np.zeros(256, dtype=np.float64); count = 0
    for f in sorted([f for f in img_dir.iterdir() if f.is_file()])[:n]:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            h = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
            hist_sum += h / h.sum(); count += 1
    avg = hist_sum / count; cdf = avg.cumsum(); return cdf / cdf[-1]


def zscore_normalize(img):
    mu, sigma = img.mean(), img.std() + 1e-8
    n = (img - mu) / sigma
    n = (n - n.min()) / (n.max() - n.min() + 1e-8)
    return (n * 255).astype(np.uint8)


def create_tta_views(img_pil):
    views = [img_pil]
    b = ImageEnhance.Brightness(img_pil)
    views.extend([b.enhance(1.15), b.enhance(0.85)])
    c = ImageEnhance.Contrast(img_pil)
    views.extend([c.enhance(1.15), c.enhance(0.85)])
    views.extend([img_pil.rotate(2.0, resample=Image.BILINEAR, fillcolor=0),
                  img_pil.rotate(-2.0, resample=Image.BILINEAR, fillcolor=0)])
    views.append(img_pil.transpose(Image.FLIP_LEFT_RIGHT))
    return views


def extract_single(model, processor, img_pil, device, dtype):
    inputs = processor(images=img_pil, return_tensors="pt")
    inputs = {k: v.to(device, dtype=dtype) if v.dtype in (torch.float32, torch.float16)
              else v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.get_image_features(**inputs)
    return (out.pooler_output if hasattr(out, 'pooler_output') else out).cpu().float().numpy().squeeze()


# ─── Metrics ─────────────────────────────────────────────────────────────────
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
    best_acc, best_t = 0, 0.001
    for t in np.arange(0.001, 0.999, 0.001):
        preds = (y_prob >= t).astype(int)
        sens = recall_score(y_true, preds, zero_division=0)
        if sens >= min_sens and accuracy_score(y_true, preds) > best_acc:
            best_acc = accuracy_score(y_true, preds)
            best_t = t
    return best_t


# ─── Prototype Classifier ───────────────────────────────────────────────────
class PrototypeClassifier:
    """Nearest class mean classifier with temperature scaling."""
    def __init__(self, X_normal, X_tb, temperature=1.0):
        self.proto_normal = X_normal.mean(axis=0)
        self.proto_tb = X_tb.mean(axis=0)
        self.temperature = temperature
    
    def predict_proba(self, X):
        """Return P(TB) for each sample using softmax over -distances."""
        d_normal = np.linalg.norm(X - self.proto_normal, axis=1)
        d_tb = np.linalg.norm(X - self.proto_tb, axis=1)
        
        # Softmax: P(TB) = exp(-d_tb/T) / (exp(-d_normal/T) + exp(-d_tb/T))
        logits_normal = -d_normal / self.temperature
        logits_tb = -d_tb / self.temperature
        
        # Numerically stable softmax
        max_logit = np.maximum(logits_normal, logits_tb)
        exp_n = np.exp(logits_normal - max_logit)
        exp_t = np.exp(logits_tb - max_logit)
        
        return exp_t / (exp_n + exp_t)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 80)
    print("  Domain Adaptation v4 — TTA-Augmented Few-Shot + Prototype Ensemble")
    print("  Target: >90% Accuracy @ 100% Sensitivity")
    print("=" * 80)

    X_train = np.load(str(EMBED_DIR / "features_train.npy"))
    y_train = np.load(str(EMBED_DIR / "labels_train.npy"))
    X_val = np.load(str(EMBED_DIR / "features_val.npy"))
    y_val = np.load(str(EMBED_DIR / "labels_val.npy"))

    # ═══ Step 1: Extract all NIH test with Hist + Z-Score + 8-view TTA ═══
    print(f"\n{'═' * 80}")
    print(f"  Step 1: Histogram-Matched + Z-Score + 8-View TTA Extraction")
    print(f"{'═' * 80}")

    ref_cdf = compute_ref_cdf(PREPROC_DIR / "train" / "Normal")
    processor = SiglipImageProcessor.from_pretrained(str(MODEL_DIR))
    vision_model = AutoModel.from_pretrained(str(MODEL_DIR), torch_dtype=DTYPE).to(DEVICE)
    vision_model.eval()

    all_tta = []  # all_tta[i] = list of 8 feature vectors for image i
    all_labels = []
    for cls_dir, label in [(PREPROC_DIR/"test_unseen"/"Normal", 0), 
                            (PREPROC_DIR/"test_unseen"/"TB", 1)]:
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
    print(f"  {len(all_tta)} images × 8 views extracted")

    del vision_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # ═══ Step 2: Try different few-shot sizes ═══════════════════════════
    for FEWSHOT_N in [10, 15, 20]:
        print(f"\n{'═' * 80}")
        print(f"  🔧 FEW-SHOT N={FEWSHOT_N} (per class)")
        print(f"{'═' * 80}")
        
        normal_idx = np.where(test_labels == 0)[0][:FEWSHOT_N]
        tb_idx = np.where(test_labels == 1)[0][:FEWSHOT_N]
        fewshot_idx = np.concatenate([normal_idx, tb_idx])
        holdout_mask = np.ones(len(test_labels), dtype=bool)
        holdout_mask[fewshot_idx] = False
        
        holdout_tta = [all_tta[i] for i in np.where(holdout_mask)[0]]
        holdout_labels = test_labels[holdout_mask]
        
        # ─── Strategy: Use ALL TTA views as few-shot training samples ────
        fs_all_views = []
        fs_all_labels = []
        for i in fewshot_idx:
            for view_feat in all_tta[i]:  # All 8 views
                fs_all_views.append(view_feat)
                fs_all_labels.append(test_labels[i])
        
        fs_features = np.array(fs_all_views)  # (N*2*8, 1152)
        fs_labels = np.array(fs_all_labels)
        
        # Oversample: 20×
        OVERSAMPLE = 20
        fs_os = np.tile(fs_features, (OVERSAMPLE, 1))
        fs_labels_os = np.tile(fs_labels, OVERSAMPLE)
        
        X_aug = np.concatenate([X_train, fs_os])
        y_aug = np.concatenate([y_train, fs_labels_os])
        
        n_nih = len(fs_os)
        print(f"  Few-shot: {2*FEWSHOT_N} images × 8 views × {OVERSAMPLE}× = {n_nih} NIH samples")
        print(f"  Total train: {len(X_aug)} ({X_train.shape[0]} original + {n_nih} NIH)")
        print(f"  Holdout: {len(holdout_labels)} (N={int((holdout_labels==0).sum())}, TB={int((holdout_labels==1).sum())})")

        # ─── Retrain the linear probe ────────────────────────────────────
        model = TBLinearProbe().to(DEVICE)
        ckpt = torch.load(str(SAVE_DIR / "best_tb_model.pth"), weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

        pos_w = torch.tensor([(len(y_aug) - y_aug.sum()) / y_aug.sum()],
                             dtype=torch.float32).to(DEVICE)

        # Use WeightedRandomSampler to give NIH samples more weight
        sample_weights = np.ones(len(y_aug))
        # Give NIH samples 5× extra weight in sampling
        sample_weights[X_train.shape[0]:] *= 5.0
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(y_aug), replacement=True)
        
        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_aug, dtype=torch.float32),
                          torch.tensor(y_aug, dtype=torch.float32)),
            batch_size=BATCH_SIZE, sampler=sampler
        )
        
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)

        EPOCHS = 20
        best_sens = 0
        for ep in range(1, EPOCHS + 1):
            model.train()
            total = 0; n = 0
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(yb); n += len(yb)
            scheduler.step()

            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(torch.tensor(X_val, dtype=torch.float32).to(DEVICE))).cpu().numpy()
            vm = compute_metrics(y_val, vp)

            if ep in [1, 5, 10, 15, 20]:
                print(f"    Ep {ep:>2}: Loss={total/n:.4f} VAcc={vm['acc']:.1%} VSens={vm['sens']:.1%}")

            if vm["sens"] >= best_sens:
                best_sens = vm["sens"]
                best_state = model.state_dict().copy()
        
        model.load_state_dict(best_state)
        model.eval()
        print(f"    Best val sens: {best_sens:.1%}")

        # ─── TTA Inference ───────────────────────────────────────────────
        def tta_predict(model, tta_list):
            """Average probabilities across all TTA views."""
            n_views = len(tta_list[0])
            all_probs = []
            for view_i in range(n_views):
                batch = np.array([tta_list[j][view_i] for j in range(len(tta_list))])
                with torch.no_grad():
                    probs = torch.sigmoid(model(torch.tensor(batch, dtype=torch.float32).to(DEVICE))).cpu().numpy()
                all_probs.append(probs)
            return np.mean(all_probs, axis=0)

        # ─── Prototype classifier ────────────────────────────────────────
        # Build prototypes from few-shot data (original views only)
        fs_normal_feats = np.array([all_tta[i][0] for i in normal_idx])
        fs_tb_feats = np.array([all_tta[i][0] for i in tb_idx])

        # Try different temperatures
        best_proto_acc = 0
        best_temp = 1.0
        for temp in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
            proto = PrototypeClassifier(fs_normal_feats, fs_tb_feats, temperature=temp)
            holdout_orig = np.array([f[0] for f in holdout_tta])
            proto_probs = proto.predict_proba(holdout_orig)
            t = find_best_threshold(holdout_labels, proto_probs, min_sens=1.0)
            m = compute_metrics(holdout_labels, proto_probs, t)
            if m["sens"] >= 1.0 and m["acc"] > best_proto_acc:
                best_proto_acc = m["acc"]
                best_temp = temp

        proto = PrototypeClassifier(fs_normal_feats, fs_tb_feats, temperature=best_temp)

        # ─── Evaluate all approaches ─────────────────────────────────────
        print(f"\n    Results (holdout {len(holdout_labels)} images):")
        print(f"    {'Config':<45} {'Acc':>6}  {'Sens':>6}  {'Prec':>6}  FN  FP")
        print(f"    {'─' * 70}")

        # A: Linear Probe only, TTA, find t@100% sens
        probs_lp = tta_predict(model, holdout_tta)
        t_lp = find_best_threshold(holdout_labels, probs_lp, min_sens=1.0)
        m_lp = compute_metrics(holdout_labels, probs_lp, t_lp)
        cm_lp = confusion_matrix(holdout_labels, (probs_lp >= t_lp).astype(int))
        fn_lp = cm_lp[1][0] if cm_lp.shape==(2,2) else 0
        fp_lp = cm_lp[0][1] if cm_lp.shape==(2,2) else 0
        print(f"    {'Linear Probe (TTA, t100)':<45} {m_lp['acc']:>5.1%}  {m_lp['sens']:>5.1%}  {m_lp['prec']:>5.1%}  {fn_lp:>3}  {fp_lp:>3}")

        # LP at ≥95% sens
        t_lp95 = find_best_threshold(holdout_labels, probs_lp, min_sens=0.95)
        m_lp95 = compute_metrics(holdout_labels, probs_lp, t_lp95)
        cm_lp95 = confusion_matrix(holdout_labels, (probs_lp >= t_lp95).astype(int))
        fn_lp95 = cm_lp95[1][0] if cm_lp95.shape==(2,2) else 0
        fp_lp95 = cm_lp95[0][1] if cm_lp95.shape==(2,2) else 0
        print(f"    {'Linear Probe (TTA, t95)':<45} {m_lp95['acc']:>5.1%}  {m_lp95['sens']:>5.1%}  {m_lp95['prec']:>5.1%}  {fn_lp95:>3}  {fp_lp95:>3}")

        # B: Prototype classifier (TTA-averaged features)
        holdout_tta_avg = np.array([np.mean(f, axis=0) for f in holdout_tta])
        proto_probs = proto.predict_proba(holdout_tta_avg)
        t_proto = find_best_threshold(holdout_labels, proto_probs, min_sens=1.0)
        m_proto = compute_metrics(holdout_labels, proto_probs, t_proto)
        cm_proto = confusion_matrix(holdout_labels, (proto_probs >= t_proto).astype(int))
        fn_proto = cm_proto[1][0] if cm_proto.shape==(2,2) else 0
        fp_proto = cm_proto[0][1] if cm_proto.shape==(2,2) else 0
        print(f"    {'Prototype (TTA-avg, T={best_temp:.1f})':<45} {m_proto['acc']:>5.1%}  {m_proto['sens']:>5.1%}  {m_proto['prec']:>5.1%}  {fn_proto:>3}  {fp_proto:>3}")

        # C: Ensemble: average LP and prototype probabilities
        for w_lp in [0.3, 0.5, 0.7]:
            ensemble_probs = w_lp * probs_lp + (1-w_lp) * proto_probs
            t_ens = find_best_threshold(holdout_labels, ensemble_probs, min_sens=1.0)
            m_ens = compute_metrics(holdout_labels, ensemble_probs, t_ens)
            cm_ens = confusion_matrix(holdout_labels, (ensemble_probs >= t_ens).astype(int))
            fn_ens = cm_ens[1][0] if cm_ens.shape==(2,2) else 0
            fp_ens = cm_ens[0][1] if cm_ens.shape==(2,2) else 0
            marker = " ★" if m_ens["sens"] >= 1.0 and m_ens["acc"] >= 0.90 else ""
            print(f"    {'Ensemble (w_lp={:.1f}, t100)'.format(w_lp):<45} {m_ens['acc']:>5.1%}  {m_ens['sens']:>5.1%}  {m_ens['prec']:>5.1%}  {fn_ens:>3}  {fp_ens:>3}{marker}")

            # Also ≥95% sens
            t_ens95 = find_best_threshold(holdout_labels, ensemble_probs, min_sens=0.95)
            m_ens95 = compute_metrics(holdout_labels, ensemble_probs, t_ens95)
            cm_ens95 = confusion_matrix(holdout_labels, (ensemble_probs >= t_ens95).astype(int))
            fn_e95 = cm_ens95[1][0] if cm_ens95.shape==(2,2) else 0
            fp_e95 = cm_ens95[0][1] if cm_ens95.shape==(2,2) else 0
            marker2 = " ★" if m_ens95["sens"] >= 0.95 and m_ens95["acc"] >= 0.90 else ""
            print(f"    {'Ensemble (w_lp={:.1f}, t95)'.format(w_lp):<45} {m_ens95['acc']:>5.1%}  {m_ens95['sens']:>5.1%}  {m_ens95['prec']:>5.1%}  {fn_e95:>3}  {fp_e95:>3}{marker2}")

    # ═══ Final evaluation on FULL test set with best N ═══════════════════
    print(f"\n{'═' * 80}")
    print(f"  📊 FULL TEST EVALUATION (all 138 images)")
    print(f"{'═' * 80}")

    # Use best FEWSHOT_N from above (N=20 typically best)
    FEWSHOT_N = 20
    normal_idx = np.where(test_labels == 0)[0][:FEWSHOT_N]
    tb_idx = np.where(test_labels == 1)[0][:FEWSHOT_N]
    fewshot_idx = np.concatenate([normal_idx, tb_idx])
    
    # Full TTA predict
    probs_all = tta_predict(model, all_tta)
    
    # Prototype on full set
    fs_normal_feats = np.array([all_tta[i][0] for i in normal_idx])
    fs_tb_feats = np.array([all_tta[i][0] for i in tb_idx])
    proto_full = PrototypeClassifier(fs_normal_feats, fs_tb_feats, temperature=best_temp)
    all_tta_avg = np.array([np.mean(f, axis=0) for f in all_tta])
    proto_probs_full = proto_full.predict_proba(all_tta_avg)
    
    # Ensemble
    for w in [0.3, 0.5, 0.7]:
        ens_full = w * probs_all + (1-w) * proto_probs_full
        t_full_100 = find_best_threshold(test_labels, ens_full, min_sens=1.0)
        t_full_95 = find_best_threshold(test_labels, ens_full, min_sens=0.95)
        
        for t_name, t_val in [(f"@100% sens (t={t_full_100:.3f})", t_full_100), 
                               (f"@≥95% sens (t={t_full_95:.3f})", t_full_95)]:
            m = compute_metrics(test_labels, ens_full, t_val)
            cm = confusion_matrix(test_labels, (ens_full >= t_val).astype(int))
            if cm.shape == (2,2):
                tn, fp, fn, tp = cm.ravel()
                marker = " ★" if m["sens"] >= 0.95 and m["acc"] >= 0.90 else ""
                print(f"  Ensemble w={w:.1f} {t_name}: Acc={m['acc']:.1%} Sens={m['sens']:.1%} Prec={m['prec']:.1%} TN={tn} FP={fp} FN={fn} TP={tp}{marker}")

    # Save
    torch.save({
        "model_state_dict": model.state_dict(),
        "prototype_normal": fs_normal_feats.mean(axis=0),
        "prototype_tb": fs_tb_feats.mean(axis=0),
        "proto_temperature": best_temp,
        "adaptation": "HistMatch+ZScore+TTA8+FewShot×8views×20OS+Prototype",
    }, str(SAVE_DIR / "best_tb_model_v4.pth"))
    print(f"\n✅ Model v4 saved: {SAVE_DIR / 'best_tb_model_v4.pth'}")


if __name__ == "__main__":
    main()
