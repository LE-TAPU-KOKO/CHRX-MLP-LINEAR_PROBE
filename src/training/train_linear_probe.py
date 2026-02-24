#!/usr/bin/env python3
"""
train_linear_probe.py — TB Linear Probe Training
Trains a 2-layer MLP on MedSigLIP embeddings for TB detection.

Architecture: 1152 → 512 (ReLU + Dropout 0.3) → 1 (Sigmoid)
Loss: Weighted BCEWithLogitsLoss (pos_weight ≈ 3.09)
Optimizer: AdamW (lr=1e-4, weight_decay=1e-4)
Scheduler: CosineAnnealingWarmRestarts (T_0=10)
Saved: best_tb_model.pth (by best val sensitivity)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, precision_recall_curve, f1_score,
    confusion_matrix
)
import time
from pathlib import Path

# ─── Configuration ───────────────────────────────────────────────────────────
EMBED_DIR = Path("/mnt/x/medsiglib/embeddings")
SAVE_DIR = Path("/mnt/x/medsiglib/models")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Hyperparameters
EMBED_DIM = 1152
HIDDEN_DIM = 512
DROPOUT = 0.3
LR = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 100
BATCH_SIZE = 64
T_0 = 10           # CosineAnnealingWarmRestarts period
SEED = 42


# ─── Model ───────────────────────────────────────────────────────────────────
class TBLinearProbe(nn.Module):
    """2-layer MLP: 1152 → 512 (ReLU + Dropout) → 1"""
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


# ─── Data Loading ────────────────────────────────────────────────────────────
def load_split(name: str):
    """Load features and labels .npy files for a split."""
    features = np.load(str(EMBED_DIR / f"features_{name}.npy"))
    labels = np.load(str(EMBED_DIR / f"labels_{name}.npy"))
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32)
    )


def compute_pos_weight(labels: torch.Tensor) -> torch.Tensor:
    """Compute pos_weight = num_negatives / num_positives for BCE."""
    n_pos = labels.sum().item()
    n_neg = len(labels) - n_pos
    weight = n_neg / n_pos
    return torch.tensor([weight], dtype=torch.float32)


# ─── Metrics ─────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, threshold=0.5):
    """Compute accuracy, sensitivity, precision, F1, AUC-ROC."""
    y_pred = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred, zero_division=0)     # Sensitivity
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.0
    return {"acc": acc, "sens": sens, "prec": prec, "f1": f1, "auc": auc}


def find_optimal_threshold(y_true, y_prob):
    """Find threshold that maximizes F1 on the Precision-Recall curve.
    For TB screening, we bias toward recall (sensitivity)."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # F1 = 2 * (prec * recall) / (prec + recall)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    # Also find the threshold that gives ≥95% sensitivity
    high_sens_thresholds = []
    for t in np.arange(0.01, 0.99, 0.01):
        preds = (y_prob >= t).astype(int)
        sens = recall_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        if sens >= 0.95:
            high_sens_thresholds.append((t, sens, prec))

    return best_threshold, high_sens_thresholds


# ─── Training Loop ───────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for features, labels in loader:
        features = features.to(device)
        logits = model(features)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  TB Linear Probe Training — Sensitivity-First Strategy")
    print("=" * 70)

    # Load data
    print("\n📂 Loading embeddings...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test_unseen")

    print(f"   Train: {X_train.shape} | Normal={int((y_train==0).sum())}, TB={int((y_train==1).sum())}")
    print(f"   Val:   {X_val.shape}  | Normal={int((y_val==0).sum())}, TB={int((y_val==1).sum())}")
    print(f"   Test:  {X_test.shape}   | Normal={int((y_test==0).sum())}, TB={int((y_test==1).sum())}")

    # Compute class weight
    pos_weight = compute_pos_weight(y_train)
    print(f"\n⚖️  pos_weight (Normal/TB ratio): {pos_weight.item():.2f}")

    # DataLoaders
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=256)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=256)

    # Model
    model = TBLinearProbe().to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 Model: {total_params:,} trainable parameters")
    print(f"   Architecture: {EMBED_DIM} → {HIDDEN_DIM} (ReLU+Dropout {DROPOUT}) → 1")
    print(f"   Device: {DEVICE}")

    # Loss, optimizer, scheduler
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=T_0)

    # Training
    print(f"\n{'─' * 70}")
    print(f"  {'Epoch':>5}  {'Loss':>8}  {'Acc':>7}  {'Sens':>7}  {'Prec':>7}  {'AUC':>7}  {'LR':>10}  {'Best':>5}")
    print(f"{'─' * 70}")

    best_val_sens = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        # Train
        loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        scheduler.step()

        # Evaluate on val
        val_probs, val_labels = evaluate(model, val_loader, DEVICE)
        val_metrics = compute_metrics(val_labels, val_probs, threshold=0.5)

        # Track best by sensitivity
        is_best = val_metrics["sens"] > best_val_sens
        if is_best:
            best_val_sens = val_metrics["sens"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_sensitivity": best_val_sens,
                "val_accuracy": val_metrics["acc"],
                "val_auc": val_metrics["auc"],
            }, str(SAVE_DIR / "best_tb_model.pth"))

        # Print every 5 epochs or on improvement
        if epoch % 5 == 0 or epoch == 1 or is_best:
            lr = optimizer.param_groups[0]["lr"]
            marker = "  ★" if is_best else ""
            print(f"  {epoch:>5}  {loss:>8.4f}  {val_metrics['acc']:>6.1%}  "
                  f"{val_metrics['sens']:>6.1%}  {val_metrics['prec']:>6.1%}  "
                  f"{val_metrics['auc']:>6.3f}  {lr:>10.2e}{marker}")

    elapsed = time.time() - start_time
    print(f"{'─' * 70}")
    print(f"  Training complete in {elapsed:.1f}s ({elapsed/EPOCHS:.2f}s/epoch)")
    print(f"  Best val sensitivity: {best_val_sens:.1%} (epoch {best_epoch})")

    # ─── Final Evaluation ────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  📊 FINAL EVALUATION (Loading best model from epoch {best_epoch})")
    print(f"{'=' * 70}")

    # Load best model
    ckpt = torch.load(str(SAVE_DIR / "best_tb_model.pth"), weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    # Evaluate on all splits
    for split_name, loader in [("Train", train_loader), ("Val", val_loader), ("Test (NIH)", test_loader)]:
        probs, labels = evaluate(model, loader, DEVICE)
        m = compute_metrics(labels, probs, threshold=0.5)
        print(f"\n  {split_name}:")
        print(f"    Accuracy:    {m['acc']:.1%}")
        print(f"    Sensitivity: {m['sens']:.1%}  (Recall — catching TB)")
        print(f"    Precision:   {m['prec']:.1%}")
        print(f"    F1 Score:    {m['f1']:.3f}")
        print(f"    AUC-ROC:     {m['auc']:.4f}")

        # Confusion matrix
        y_pred = (probs >= 0.5).astype(int)
        cm = confusion_matrix(labels, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"    Confusion:   TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # ─── Optimal Threshold Tuning ────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  🎯 OPTIMAL THRESHOLD TUNING (Val set)")
    print(f"{'=' * 70}")

    val_probs, val_labels = evaluate(model, val_loader, DEVICE)
    best_thresh, high_sens = find_optimal_threshold(val_labels, val_probs)

    m_opt = compute_metrics(val_labels, val_probs, threshold=best_thresh)
    print(f"\n  Best F1 threshold: {best_thresh:.3f}")
    print(f"    Accuracy:    {m_opt['acc']:.1%}")
    print(f"    Sensitivity: {m_opt['sens']:.1%}")
    print(f"    Precision:   {m_opt['prec']:.1%}")
    print(f"    F1:          {m_opt['f1']:.3f}")

    if high_sens:
        print(f"\n  Thresholds with ≥95% Sensitivity:")
        print(f"    {'Threshold':>10}  {'Sensitivity':>12}  {'Precision':>10}")
        for t, s, p in high_sens[:5]:
            print(f"    {t:>10.3f}  {s:>11.1%}  {p:>9.1%}")

    # Test with optimal threshold
    test_probs, test_labels = evaluate(model, test_loader, DEVICE)
    m_test_opt = compute_metrics(test_labels, test_probs, threshold=best_thresh)
    print(f"\n  Test (NIH Montgomery) @ threshold={best_thresh:.3f}:")
    print(f"    Accuracy:    {m_test_opt['acc']:.1%}")
    print(f"    Sensitivity: {m_test_opt['sens']:.1%}")
    print(f"    Precision:   {m_test_opt['prec']:.1%}")
    y_pred_test = (test_probs >= best_thresh).astype(int)
    cm_test = confusion_matrix(test_labels, y_pred_test)
    if cm_test.shape == (2, 2):
        tn, fp, fn, tp = cm_test.ravel()
        print(f"    Confusion:   TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save optimal threshold
    torch.save({
        "epoch": best_epoch,
        "model_state_dict": model.state_dict(),
        "val_sensitivity": best_val_sens,
        "val_accuracy": ckpt["val_accuracy"],
        "val_auc": ckpt["val_auc"],
        "optimal_threshold": best_thresh,
    }, str(SAVE_DIR / "best_tb_model.pth"))

    print(f"\n✅ Model saved: {SAVE_DIR / 'best_tb_model.pth'}")
    print(f"   Optimal threshold: {best_thresh:.3f}")
    print(f"   Ready for deployment!")


if __name__ == "__main__":
    main()
