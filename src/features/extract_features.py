#!/usr/bin/env python3
"""
extract_features.py — MedSigLIP Feature Extraction Pipeline
Loads google/medsiglip-448 in FP16, extracts vision embeddings from all
preprocessed images, and saves as .npy files for linear probe training.

Uses torch.no_grad() for forward-only pass (no gradient storage = saves VRAM).
"""

import os
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, SiglipImageProcessor

# ─── Configuration ───────────────────────────────────────────────────────────
MODEL_NAME = "/mnt/x/medsiglib/medsiglip_model"
INPUT_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Preprocessed")
OUTPUT_DIR = Path("/mnt/x/medsiglib/embeddings")
BATCH_SIZE = 4  # Small batches for 6GB VRAM with FP16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

SPLITS = ["train", "val", "test_unseen"]
CLASSES = ["Normal", "TB"]
LABEL_MAP = {"Normal": 0, "TB": 1}


def load_model():
    """Load MedSigLIP model and processor in FP16."""
    print(f"📦 Loading {MODEL_NAME}...")
    print(f"   Device: {DEVICE}, dtype: {DTYPE}")

    processor = SiglipImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
    ).to(DEVICE)
    model.eval()

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    vram = torch.cuda.memory_allocated() / 1024**2 if DEVICE == "cuda" else 0
    print(f"   Parameters: {total_params / 1e6:.0f}M")
    print(f"   VRAM used: {vram:.0f} MB")

    return model, processor


def collect_images(split: str) -> list[tuple[Path, int]]:
    """Collect all image paths and labels for a split."""
    items = []
    for cls in CLASSES:
        cls_dir = INPUT_DIR / split / cls
        if not cls_dir.exists():
            continue
        label = LABEL_MAP[cls]
        for f in sorted(cls_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in ('.png', '.jpg', '.jpeg'):
                items.append((f, label))
    return items


def extract_split(model, processor, split: str, items: list[tuple[Path, int]]):
    """Extract features for all images in a split."""
    all_features = []
    all_labels = []

    with torch.no_grad():
        for i in tqdm(range(0, len(items), BATCH_SIZE),
                      desc=f"  {split}", unit="batch"):
            batch_items = items[i:i + BATCH_SIZE]
            images = []
            labels = []

            for img_path, label in batch_items:
                try:
                    img = Image.open(img_path).convert("RGB")
                    images.append(img)
                    labels.append(label)
                except Exception as e:
                    tqdm.write(f"  ⚠ Failed to load {img_path.name}: {e}")
                    continue

            if not images:
                continue

            # Process images through the model's processor
            inputs = processor(images=images, return_tensors="pt", padding=True)
            inputs = {k: v.to(DEVICE, dtype=DTYPE) if v.dtype in (torch.float32, torch.float16) else v.to(DEVICE)
                      for k, v in inputs.items()}

            # Forward pass — vision tower only
            outputs = model.get_image_features(**inputs)

            # outputs is the image embedding tensor (or object with pooler_output)
            if hasattr(outputs, 'pooler_output'):
                features = outputs.pooler_output.cpu().float().numpy()
            else:
                features = outputs.cpu().float().numpy()
            all_features.append(features)
            all_labels.extend(labels)

            # Periodic VRAM check
            if DEVICE == "cuda" and (i // BATCH_SIZE) % 100 == 0:
                torch.cuda.empty_cache()

    features_array = np.concatenate(all_features, axis=0)
    labels_array = np.array(all_labels, dtype=np.int64)

    return features_array, labels_array


def main():
    print("=" * 60)
    print("  MedSigLIP Feature Extraction Pipeline")
    print("=" * 60)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load model
    model, processor = load_model()

    # Detect embedding dimension from a test forward pass
    print("\n🔍 Detecting embedding dimension...")
    test_img = Image.new("RGB", (448, 448))
    test_inputs = processor(images=[test_img], return_tensors="pt")
    test_inputs = {k: v.to(DEVICE, dtype=DTYPE) if v.dtype in (torch.float32, torch.float16) else v.to(DEVICE)
                   for k, v in test_inputs.items()}
    with torch.no_grad():
        test_out = model.get_image_features(**test_inputs)
    
    if hasattr(test_out, 'pooler_output'):
        embed_dim = test_out.pooler_output.shape[-1]
    else:
        embed_dim = test_out.shape[-1]
    print(f"   Embedding dimension: {embed_dim}")
    del test_inputs, test_out
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Process each split
    print(f"\n{'─' * 60}")
    for split in SPLITS:
        items = collect_images(split)
        if not items:
            print(f"\n  ⏭ {split}: no images found, skipping")
            continue

        print(f"\n📥 Extracting {split} ({len(items)} images)...")
        features, labels = extract_split(model, processor, split, items)

        # Save .npy files
        feat_path = OUTPUT_DIR / f"features_{split}.npy"
        label_path = OUTPUT_DIR / f"labels_{split}.npy"
        np.save(str(feat_path), features)
        np.save(str(label_path), labels)

        # Stats
        size_mb = feat_path.stat().st_size / 1024**2
        normal_count = int((labels == 0).sum())
        tb_count = int((labels == 1).sum())
        print(f"   ✅ features_{split}.npy: shape={features.shape}, size={size_mb:.1f} MB")
        print(f"      labels_{split}.npy: Normal={normal_count}, TB={tb_count}")

        if DEVICE == "cuda":
            vram = torch.cuda.memory_allocated() / 1024**2
            print(f"      VRAM: {vram:.0f} MB")

    # Final summary
    print(f"\n{'=' * 60}")
    print(f"  📊 EXTRACTION SUMMARY")
    print(f"{'=' * 60}")
    for split in SPLITS:
        feat_path = OUTPUT_DIR / f"features_{split}.npy"
        if feat_path.exists():
            f = np.load(str(feat_path))
            l = np.load(str(OUTPUT_DIR / f"labels_{split}.npy"))
            size = feat_path.stat().st_size / 1024**2
            print(f"  {split:<15} shape={f.shape!s:<20} Normal={int((l==0).sum()):>5}, TB={int((l==1).sum()):>5}  ({size:.1f} MB)")

    print(f"\n✅ Embeddings saved to: {OUTPUT_DIR}")
    print(f"   Ready for linear probe training!")


if __name__ == "__main__":
    main()
