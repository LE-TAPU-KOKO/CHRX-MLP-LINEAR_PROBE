#!/usr/bin/env python3
"""
build_calibrator.py — Generate Platt Scaling calibrator from validation embeddings.

This script runs the linear probe on all validation set embeddings,
collects the raw logits, and fits a Platt scaler (logistic regression)
to produce calibrated probabilities.

Usage:
  python build_calibrator.py
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.linear_model import LogisticRegression
import pickle

EMBED_DIM = 1152
HIDDEN_DIM = 512
DROPOUT = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PROBE_PATH = Path("/mnt/x/medsiglib/models/best_tb_model_v4.pth")
FEATURES_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Preprocessed")
CALIBRATOR_PATH = Path("/mnt/x/medsiglib/models/platt_calibrator.pkl")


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


def main():
    print("═" * 60)
    print("  Building Platt Scaling Calibrator")
    print("═" * 60)

    # Load probe
    probe = TBLinearProbe().to(DEVICE)
    ckpt = torch.load(str(PROBE_PATH), weights_only=False, map_location=DEVICE)
    probe.load_state_dict(ckpt["model_state_dict"])
    probe.eval()

    # Load validation features
    # Try multiple possible paths for validation data
    possible_val = [
        Path("/mnt/x/medsiglib/embeddings/features_val.npy"),
        FEATURES_DIR / "features" / "val_features.npy",
        FEATURES_DIR / "val_features.npy",
        Path("/mnt/x/medsiglib/features/val_features.npy"),
    ]
    possible_lab = [
        Path("/mnt/x/medsiglib/embeddings/labels_val.npy"),
        FEATURES_DIR / "features" / "val_labels.npy",
        FEATURES_DIR / "val_labels.npy",
        Path("/mnt/x/medsiglib/features/val_labels.npy"),
    ]

    feat_path = None
    for p in possible_val:
        if p.exists():
            feat_path = p
            break

    lab_path = None
    for p in possible_lab:
        if p.exists():
            lab_path = p
            break

    if feat_path is None or lab_path is None:
        # Build from training features if val not available
        print("  ⚠️  No separate val features found. Checking train...")
        possible_train_feat = [
            FEATURES_DIR / "features" / "train_features.npy",
            Path("/mnt/x/medsiglib/features/train_features.npy"),
        ]
        possible_train_lab = [
            FEATURES_DIR / "features" / "train_labels.npy",
            Path("/mnt/x/medsiglib/features/train_labels.npy"),
        ]

        for p in possible_train_feat:
            if p.exists():
                feat_path = p
                break
        for p in possible_train_lab:
            if p.exists():
                lab_path = p
                break

    if feat_path is None or lab_path is None:
        print("  ❌ Could not find any feature/label files. Available .npy files:")
        for p in FEATURES_DIR.rglob("*.npy"):
            print(f"      {p}")
        for p in Path("/mnt/x/medsiglib").rglob("*.npy"):
            if "features" in str(p).lower() or "labels" in str(p).lower():
                print(f"      {p}")
        return

    print(f"  Features: {feat_path}")
    print(f"  Labels:   {lab_path}")

    features = np.load(str(feat_path))
    labels = np.load(str(lab_path))

    print(f"  Samples:  {len(features)} ({int(labels.sum())} TB, {int(len(labels) - labels.sum())} Normal)")

    # Get raw logits from probe
    with torch.no_grad():
        feat_tensor = torch.tensor(features, dtype=torch.float32).to(DEVICE)
        # Process in batches to avoid OOM
        batch_size = 256
        all_logits = []
        for i in range(0, len(feat_tensor), batch_size):
            batch = feat_tensor[i:i+batch_size]
            logits = probe(batch).cpu().numpy()
            all_logits.append(logits)
        all_logits = np.concatenate(all_logits)

    raw_probs = 1 / (1 + np.exp(-all_logits))

    print(f"\n  Raw sigmoid stats:")
    print(f"    TB mean:     {raw_probs[labels==1].mean():.4f} ± {raw_probs[labels==1].std():.4f}")
    print(f"    Normal mean: {raw_probs[labels==0].mean():.4f} ± {raw_probs[labels==0].std():.4f}")

    # Fit Platt scaler
    calibrator = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    calibrator.fit(all_logits.reshape(-1, 1), labels)

    cal_probs = calibrator.predict_proba(all_logits.reshape(-1, 1))[:, 1]

    print(f"\n  Calibrated stats:")
    print(f"    TB mean:     {cal_probs[labels==1].mean():.4f} ± {cal_probs[labels==1].std():.4f}")
    print(f"    Normal mean: {cal_probs[labels==0].mean():.4f} ± {cal_probs[labels==0].std():.4f}")

    # Check threshold performance
    for thresh in [0.15, 0.19, 0.30, 0.45, 0.50]:
        preds = (cal_probs >= thresh).astype(int)
        tp = ((preds == 1) & (labels == 1)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()
        sens = tp / (tp + fn + 1e-8)
        spec = tn / (tn + fp + 1e-8)
        acc = (tp + tn) / len(labels)
        print(f"    Thresh {thresh:.2f}: Acc={acc:.1%} Sens={sens:.1%} Spec={spec:.1%} (TP={tp} TN={tn} FP={fp} FN={fn})")

    # Save
    CALIBRATOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CALIBRATOR_PATH, 'wb') as f:
        pickle.dump(calibrator, f)

    print(f"\n  💾 Calibrator saved: {CALIBRATOR_PATH}")
    print("  ✅ Done!")


if __name__ == "__main__":
    main()
