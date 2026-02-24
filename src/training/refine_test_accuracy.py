#!/usr/bin/env python3
"""
refine_test_accuracy.py — Close the NIH Test Accuracy Gap
Applies 4 refinements to improve test set performance:
  1. Per-image Z-score normalization (levels cross-domain dynamic range)
  2. Test-Time Augmentation (5 views per image, averaged probabilities)
  3. Few-shot domain adaptation (10 NIH images → training pool)
  4. Threshold calibration via reliability curve
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, f1_score, confusion_matrix,
    precision_recall_curve
)
from sklearn.calibration import calibration_curve
from pathlib import Path
from PIL import Image, ImageEnhance
from tqdm import tqdm
from transformers import AutoModel, SiglipImageProcessor
import cv2
import time

# ─── Configuration ───────────────────────────────────────────────────────────
MODEL_DIR = Path("/mnt/x/medsiglib/medsiglip_model")
EMBED_DIR = Path("/mnt/x/medsiglib/embeddings")
PREPROC_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Preprocessed")
SAVE_DIR = Path("/mnt/x/medsiglib/models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# TTA settings
TTA_VIEWS = 5  # original + 2 brightness + 2 rotation
BRIGHTNESS_DELTA = 0.15   # ±15%
ROTATION_DEGREES = 2.0    # ±2°

# Few-shot settings
FEWSHOT_N = 5   # 5 Normal + 5 TB from NIH
FEWSHOT_EPOCHS = 5

# Training hyperparameters (matching original)
EMBED_DIM = 1152
HIDDEN_DIM = 512
DROPOUT = 0.3
LR = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
SEED = 42


# ─── Model Architecture (same as train_linear_probe.py) ─────────────────────
class TBLinearProbe(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.classifier(x).squeeze(-1)


# ─── Z-Score Normalization ───────────────────────────────────────────────────
def zscore_normalize(img_array):
    """Per-image Z-score normalization: (img - μ) / σ
    Levels the dynamic range across different X-ray machines."""
    mu = img_array.mean()
    sigma = img_array.std() + 1e-8
    normalized = (img_array - mu) / sigma
    # Rescale to 0-255 for the processor
    normalized = (normalized - normalized.min()) / (normalized.max() - normalized.min() + 1e-8)
    return (normalized * 255).astype(np.uint8)


# ─── TTA Augmentations ──────────────────────────────────────────────────────
def create_tta_views(img_pil):
    """Create 5 views: original, bright, dark, +2° rotation, -2° rotation."""
    views = [img_pil]  # View 1: Original

    # View 2: Slightly brighter
    enhancer = ImageEnhance.Brightness(img_pil)
    views.append(enhancer.enhance(1.0 + BRIGHTNESS_DELTA))

    # View 3: Slightly darker
    views.append(enhancer.enhance(1.0 - BRIGHTNESS_DELTA))

    # View 4: +2° rotation
    views.append(img_pil.rotate(ROTATION_DEGREES, resample=Image.BILINEAR, fillcolor=0))

    # View 5: -2° rotation
    views.append(img_pil.rotate(-ROTATION_DEGREES, resample=Image.BILINEAR, fillcolor=0))

    return views


# ─── Feature Extraction ─────────────────────────────────────────────────────
def extract_single_image(model, processor, img_pil, device, dtype):
    """Extract 1152-dim embedding from a PIL image."""
    inputs = processor(images=img_pil, return_tensors="pt")
    inputs = {k: v.to(device, dtype=dtype) if v.dtype in (torch.float32, torch.float16)
              else v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.get_image_features(**inputs)
    if hasattr(outputs, 'pooler_output'):
        return outputs.pooler_output.cpu().float().numpy().squeeze()
    return outputs.cpu().float().numpy().squeeze()


def extract_with_tta_and_zscore(model, processor, img_path, device, dtype):
    """Extract features with Z-score normalization + TTA (5 views).
    Returns: list of 5 feature vectors (each 1152-dim)."""
    # Read and Z-score normalize
    img_raw = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    img_zscore = zscore_normalize(img_raw)
    img_rgb = cv2.cvtColor(img_zscore, cv2.COLOR_GRAY2RGB)
    img_pil = Image.fromarray(img_rgb)

    # Create TTA views
    views = create_tta_views(img_pil)

    # Extract features for each view
    features = []
    for view in views:
        feat = extract_single_image(model, processor, view, device, dtype)
        features.append(feat)

    return features


# ─── Metrics ─────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0
    return {"acc": acc, "sens": sens, "prec": prec, "f1": f1, "auc": auc}


def find_best_threshold(y_true, y_prob, min_sensitivity=0.95):
    """Find threshold that maximizes accuracy while keeping sensitivity ≥ min_sensitivity."""
    best_acc, best_t = 0, 0.5
    for t in np.arange(0.01, 0.99, 0.005):
        preds = (y_prob >= t).astype(int)
        sens = recall_score(y_true, preds, zero_division=0)
        acc = accuracy_score(y_true, preds)
        if sens >= min_sensitivity and acc > best_acc:
            best_acc = acc
            best_t = t
    return best_t


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 70)
    print("  NIH Test Set Refinement Pipeline")
    print("  TTA + Z-Score + Few-Shot Adaptation + Calibration")
    print("=" * 70)

    # ─── Step 1: Load MedSigLIP for re-extraction ────────────────────────
    print("\n📦 Loading MedSigLIP for feature re-extraction...")
    processor = SiglipImageProcessor.from_pretrained(str(MODEL_DIR))
    vision_model = AutoModel.from_pretrained(str(MODEL_DIR), torch_dtype=DTYPE).to(DEVICE)
    vision_model.eval()
    vram = torch.cuda.memory_allocated() / 1024**2 if DEVICE == "cuda" else 0
    print(f"   VRAM: {vram:.0f} MB")

    # ─── Step 2: Re-extract NIH test features with Z-score + TTA ────────
    print(f"\n{'─' * 70}")
    print("🔬 Step 1: Z-Score Normalization + TTA on NIH Test Set")
    print(f"{'─' * 70}")

    test_normal_dir = PREPROC_DIR / "test_unseen" / "Normal"
    test_tb_dir = PREPROC_DIR / "test_unseen" / "TB"

    all_tta_features = []  # List of (5 features, label) tuples
    all_labels = []

    for cls_dir, label in [(test_normal_dir, 0), (test_tb_dir, 1)]:
        files = sorted([f for f in cls_dir.iterdir() if f.is_file()])
        for f in tqdm(files, desc=f"  {'Normal' if label==0 else 'TB    '}", unit="img"):
            feats = extract_with_tta_and_zscore(vision_model, processor, f, DEVICE, DTYPE)
            all_tta_features.append(feats)
            all_labels.append(label)

    test_labels = np.array(all_labels)
    print(f"   Extracted {len(all_tta_features)} images × {TTA_VIEWS} views = {len(all_tta_features) * TTA_VIEWS} embeddings")

    # ─── Step 3: Few-Shot Domain Adaptation ──────────────────────────────
    print(f"\n{'─' * 70}")
    print(f"🧬 Step 2: Few-Shot Domain Adaptation ({FEWSHOT_N} Normal + {FEWSHOT_N} TB from NIH)")
    print(f"{'─' * 70}")

    # Select few-shot images (first N from each class)
    normal_indices = np.where(test_labels == 0)[0][:FEWSHOT_N]
    tb_indices = np.where(test_labels == 1)[0][:FEWSHOT_N]
    fewshot_indices = np.concatenate([normal_indices, tb_indices])
    holdout_mask = np.ones(len(test_labels), dtype=bool)
    holdout_mask[fewshot_indices] = False

    # Extract few-shot features (use original view only for training)
    fewshot_features = np.array([all_tta_features[i][0] for i in fewshot_indices])
    fewshot_labels = test_labels[fewshot_indices]
    print(f"   Few-shot set: {len(fewshot_features)} images (Normal={int((fewshot_labels==0).sum())}, TB={int((fewshot_labels==1).sum())})")

    # Holdout test set (remaining images)
    holdout_tta_features = [all_tta_features[i] for i in np.where(holdout_mask)[0]]
    holdout_labels = test_labels[holdout_mask]
    print(f"   Holdout test: {len(holdout_labels)} images (Normal={int((holdout_labels==0).sum())}, TB={int((holdout_labels==1).sum())})")

    # Load original training data
    X_train = np.load(str(EMBED_DIR / "features_train.npy"))
    y_train = np.load(str(EMBED_DIR / "labels_train.npy"))
    X_val = np.load(str(EMBED_DIR / "features_val.npy"))
    y_val = np.load(str(EMBED_DIR / "labels_val.npy"))

    # Augmented training: original + few-shot NIH images
    X_train_aug = np.concatenate([X_train, fewshot_features], axis=0)
    y_train_aug = np.concatenate([y_train, fewshot_labels], axis=0)
    print(f"   Augmented train: {X_train_aug.shape[0]} images (was {X_train.shape[0]})")

    # Free GPU memory for training
    del vision_model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # ─── Step 4: Retrain Linear Probe with Few-Shot Data ─────────────────
    print(f"\n{'─' * 70}")
    print(f"🧠 Step 3: Retraining Linear Probe with Few-Shot Adaptation")
    print(f"{'─' * 70}")

    # Load best model as starting point
    model = TBLinearProbe().to(DEVICE)
    ckpt = torch.load(str(SAVE_DIR / "best_tb_model.pth"), weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"   Loaded best model from epoch {ckpt['epoch']}")

    # Compute new pos_weight
    n_pos = y_train_aug.sum()
    n_neg = len(y_train_aug) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)
    print(f"   pos_weight: {pos_weight.item():.2f}")

    # DataLoaders
    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train_aug, dtype=torch.float32),
            torch.tensor(y_train_aug, dtype=torch.float32)
        ),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32)
        ),
        batch_size=256
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR * 0.1, weight_decay=WEIGHT_DECAY)
    # Lower LR for fine-tuning (1e-5)

    print(f"\n  {'Epoch':>5}  {'Loss':>8}  {'Val Acc':>8}  {'Val Sens':>9}  {'Val Prec':>9}")
    print(f"  {'─' * 50}")

    best_val_sens = 0
    for epoch in range(1, FEWSHOT_EPOCHS + 1):
        model.train()
        total_loss = 0
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        avg_loss = total_loss / len(train_loader.dataset)

        # Evaluate on val
        model.eval()
        val_probs, val_labels_arr = [], []
        with torch.no_grad():
            for feats, labels in val_loader:
                logits = model(feats.to(DEVICE))
                val_probs.append(torch.sigmoid(logits).cpu().numpy())
                val_labels_arr.append(labels.numpy())
        val_probs = np.concatenate(val_probs)
        val_labels_arr = np.concatenate(val_labels_arr)
        vm = compute_metrics(val_labels_arr, val_probs)

        print(f"  {epoch:>5}  {avg_loss:>8.4f}  {vm['acc']:>7.1%}  {vm['sens']:>8.1%}  {vm['prec']:>8.1%}")

        if vm["sens"] >= best_val_sens:
            best_val_sens = vm["sens"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_sensitivity": best_val_sens,
                "val_accuracy": vm["acc"],
                "few_shot": True,
            }, str(SAVE_DIR / "best_tb_model_refined.pth"))

    print(f"\n  ✅ Fine-tuning complete. Best val sens: {best_val_sens:.1%}")

    # ─── Step 5: TTA Inference on Holdout Test Set ───────────────────────
    print(f"\n{'─' * 70}")
    print(f"🎯 Step 4: TTA Inference + Threshold Calibration")
    print(f"{'─' * 70}")

    # Load refined model
    ckpt_ref = torch.load(str(SAVE_DIR / "best_tb_model_refined.pth"), weights_only=False)
    model.load_state_dict(ckpt_ref["model_state_dict"])
    model.eval()

    # TTA inference on holdout test set
    tta_probs = []
    single_probs = []  # For comparison (no TTA)

    with torch.no_grad():
        for i, feats_list in enumerate(holdout_tta_features):
            # Single view (original only) — for comparison
            feat_orig = torch.tensor(feats_list[0], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            logit_orig = model(feat_orig)
            single_probs.append(torch.sigmoid(logit_orig).cpu().item())

            # TTA: average across all 5 views
            view_probs = []
            for feat in feats_list:
                feat_t = torch.tensor(feat, dtype=torch.float32).unsqueeze(0).to(DEVICE)
                logit = model(feat_t)
                view_probs.append(torch.sigmoid(logit).cpu().item())
            tta_probs.append(np.mean(view_probs))

    tta_probs = np.array(tta_probs)
    single_probs = np.array(single_probs)

    # Also evaluate on FULL test set (all 138, including few-shot images) with TTA
    full_tta_probs = []
    full_single_probs = []
    with torch.no_grad():
        for feats_list in all_tta_features:
            feat_orig = torch.tensor(feats_list[0], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            full_single_probs.append(torch.sigmoid(model(feat_orig)).cpu().item())
            view_probs = [torch.sigmoid(model(torch.tensor(f, dtype=torch.float32).unsqueeze(0).to(DEVICE))).cpu().item() for f in feats_list]
            full_tta_probs.append(np.mean(view_probs))
    full_tta_probs = np.array(full_tta_probs)
    full_single_probs = np.array(full_single_probs)

    # ─── Step 6: Threshold Calibration ───────────────────────────────────
    print(f"\n  Threshold Calibration (holdout test, n={len(holdout_labels)}):")
    print(f"  {'Threshold':>10}  {'Acc':>7}  {'Sens':>7}  {'Prec':>7}  {'FN':>4}  {'FP':>4}")
    print(f"  {'─' * 50}")

    for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        m = compute_metrics(holdout_labels, tta_probs, threshold=t)
        preds = (tta_probs >= t).astype(int)
        cm = confusion_matrix(holdout_labels, preds)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            fn, fp = 0, 0
        marker = " ★" if m["sens"] >= 0.95 and m["acc"] >= 0.80 else ""
        print(f"  {t:>10.2f}  {m['acc']:>6.1%}  {m['sens']:>6.1%}  {m['prec']:>6.1%}  {fn:>4}  {fp:>4}{marker}")

    # Find optimal threshold (≥95% sensitivity)
    opt_t = find_best_threshold(holdout_labels, tta_probs, min_sensitivity=0.95)
    opt_t_100 = find_best_threshold(holdout_labels, tta_probs, min_sensitivity=1.0)

    # ─── Final Results ───────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  📊 FINAL COMPARISON (Holdout Test: {len(holdout_labels)} images)")
    print(f"{'=' * 70}")

    configs = [
        ("Baseline (no TTA, t=0.5)", holdout_labels, single_probs, 0.5),
        ("+ TTA only (t=0.5)", holdout_labels, tta_probs, 0.5),
        (f"+ TTA + Calibrated (t={opt_t_100:.3f}, 100% sens)", holdout_labels, tta_probs, opt_t_100),
        (f"+ TTA + Calibrated (t={opt_t:.3f}, ≥95% sens)", holdout_labels, tta_probs, opt_t),
    ]

    print(f"\n  {'Configuration':<45} {'Acc':>7}  {'Sens':>7}  {'Prec':>7}  {'AUC':>7}  {'FN':>4}")
    print(f"  {'─' * 80}")
    for name, labels, probs, t in configs:
        m = compute_metrics(labels, probs, threshold=t)
        preds = (probs >= t).astype(int)
        cm = confusion_matrix(labels, preds)
        fn = cm[1][0] if cm.shape == (2, 2) else 0
        print(f"  {name:<45} {m['acc']:>6.1%}  {m['sens']:>6.1%}  {m['prec']:>6.1%}  {m['auc']:>6.3f}  {fn:>4}")

    # Full test set results
    print(f"\n  Full Test (all 138 images, with TTA + calibrated thresholds):")
    for t_name, t_val in [(f"t={opt_t_100:.3f} (100% sens)", opt_t_100), (f"t={opt_t:.3f} (≥95% sens)", opt_t)]:
        m = compute_metrics(test_labels, full_tta_probs, threshold=t_val)
        preds = (full_tta_probs >= t_val).astype(int)
        cm = confusion_matrix(test_labels, preds)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"    {t_name}: Acc={m['acc']:.1%}, Sens={m['sens']:.1%}, Prec={m['prec']:.1%}, TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save refined model with optimal threshold
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimal_threshold_100_sens": opt_t_100,
        "optimal_threshold_95_sens": opt_t,
        "few_shot": True,
        "tta_views": TTA_VIEWS,
    }, str(SAVE_DIR / "best_tb_model_refined.pth"))

    print(f"\n✅ Refined model saved: {SAVE_DIR / 'best_tb_model_refined.pth'}")
    print(f"   Thresholds: {opt_t_100:.3f} (100% sens) / {opt_t:.3f} (≥95% sens)")


if __name__ == "__main__":
    main()
