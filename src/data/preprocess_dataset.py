#!/usr/bin/env python3
"""
preprocess_dataset.py — Batch CLAHE + Resize + Grayscale→RGB for MedSigLIP-448
Transforms TB_Dataset_Final/ into TB_Dataset_Preprocessed/ with:
  - CLAHE (clipLimit=2.0, tileGridSize=8×8) for TB contrast enhancement
  - Resize to 448×448 using INTER_AREA (best for downsampling X-rays)
  - Grayscale → 3-channel RGB (MedSigLIP expects 3 channels)
  - CPU-only to keep GPU fresh for embedding extraction
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ─── Configuration ───────────────────────────────────────────────────────────
INPUT_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Final")
OUTPUT_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Preprocessed")

TARGET_SIZE = (448, 448)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

SPLITS = ["train", "val", "test_unseen"]
CLASSES = ["Normal", "TB"]


def preprocess_image(img_path: Path) -> np.ndarray:
    """Apply CLAHE + resize + grayscale→RGB to a single image."""
    # Read as grayscale
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read: {img_path}")

    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    img = clahe.apply(img)

    # Resize to 448×448 with INTER_AREA (best for downsampling)
    img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # Convert grayscale → 3-channel RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    return img_rgb


def count_images(root: Path) -> int:
    """Count total images across all splits/classes."""
    total = 0
    for split in SPLITS:
        for cls in CLASSES:
            d = root / split / cls
            if d.exists():
                total += len([f for f in d.iterdir() if f.is_file()])
    return total


def main():
    print("=" * 60)
    print("  CLAHE Preprocessing Pipeline for MedSigLIP-448")
    print("=" * 60)
    print(f"  Input:  {INPUT_DIR}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  CLAHE:  clipLimit={CLAHE_CLIP_LIMIT}, grid={CLAHE_TILE_GRID}")
    print(f"  Resize: {TARGET_SIZE[0]}×{TARGET_SIZE[1]} (INTER_AREA)")
    print(f"  Channels: Grayscale → 3-ch RGB")

    # Count total images
    total = count_images(INPUT_DIR)
    print(f"\n  Total images to process: {total}")
    print("=" * 60)

    # Create output directory structure
    for split in SPLITS:
        for cls in CLASSES:
            (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    # Process all images with progress bar
    processed = 0
    failed = 0
    stats = {}

    with tqdm(total=total, desc="Preprocessing", unit="img",
              bar_format="{l_bar}{bar:30}{r_bar}") as pbar:
        for split in SPLITS:
            for cls in CLASSES:
                src_dir = INPUT_DIR / split / cls
                dst_dir = OUTPUT_DIR / split / cls
                key = f"{split}/{cls}"
                count = 0

                if not src_dir.exists():
                    continue

                for img_file in sorted(src_dir.iterdir()):
                    if not img_file.is_file():
                        continue

                    dst_path = dst_dir / img_file.name

                    # Skip if already processed
                    if dst_path.exists():
                        processed += 1
                        count += 1
                        pbar.update(1)
                        continue

                    try:
                        img_rgb = preprocess_image(img_file)
                        cv2.imwrite(str(dst_path), img_rgb)
                        processed += 1
                        count += 1
                    except Exception as e:
                        failed += 1
                        tqdm.write(f"  ⚠ {img_file.name}: {e}")

                    pbar.update(1)

                stats[key] = count

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  📊 PREPROCESSING SUMMARY")
    print(f"{'=' * 60}")
    print(f"\n  {'Split/Class':<25} {'Count':>8}")
    print(f"  {'─' * 25} {'─' * 8}")
    for key, count in stats.items():
        print(f"  {key:<25} {count:>8}")
    print(f"  {'─' * 25} {'─' * 8}")
    print(f"  {'TOTAL':<25} {processed:>8}")
    if failed:
        print(f"  {'FAILED':<25} {failed:>8}")

    # Verify output counts match input
    out_total = count_images(OUTPUT_DIR)
    print(f"\n  Input images:  {total}")
    print(f"  Output images: {out_total}")
    if total == out_total:
        print(f"  ✅ Counts match — all images preprocessed!")
    else:
        print(f"  ⚠ Mismatch! {total - out_total} images missing.")

    print(f"\n✅ Preprocessed dataset at: {OUTPUT_DIR}")
    print(f"   Ready for MedSigLIP feature extraction!")


if __name__ == "__main__":
    main()
