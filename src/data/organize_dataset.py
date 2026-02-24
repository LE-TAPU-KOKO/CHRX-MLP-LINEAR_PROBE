#!/usr/bin/env python3
"""
organize_dataset.py — TB Dataset Organization Pipeline
Converts DICOM → PNG, sorts multi-source medical imaging data into
PyTorch-compatible train/val/test_unseen splits for MedSigLIP linear probe.

Decision log:
  - TBX11K "sick" (non-TB respiratory) EXCLUDED — would confuse binary TB/Normal classifier
  - TBX11K "extra" and "test" folders EXCLUDED — unlabeled/mixed
  - NIH Montgomery handled separately (test_unseen only) — deferred until URL is provided
"""

import os
import sys
import shutil
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image

# ─── Configuration ───────────────────────────────────────────────────────────
BASE_DIR = Path("/mnt/x/medsiglib")
RAW_DIR = BASE_DIR / "unzipped data"
OUTPUT_DIR = BASE_DIR / "TB_Dataset_Final"
DICOM_STAGING = BASE_DIR / "dicom_converted"  # temp staging for DICOM→PNG

SEED = 42
VAL_RATIO = 0.20  # 20% of train goes to val

# ─── Source Definitions ──────────────────────────────────────────────────────
NORMAL_SOURCES = {
    "ICMR intbtr99":  RAW_DIR / "intbtr99"  / "intbtr99",
    "ICMR intbtr78":  RAW_DIR / "intbtr78"  / "intbtr78",
    "ICMR intbtr103": RAW_DIR / "intbtr103" / "intbtr103",
    "TBX11K health":  RAW_DIR / "archive" / "TBX11K" / "imgs" / "health",
    "Kaggle Normal":  RAW_DIR / "archive(1)" / "TB_Chest_Radiography_Database" / "Normal",
}

TB_SOURCES = {
    "ICMR intbtr260": RAW_DIR / "intbtr260" / "intbtr260",
    "TBX11K tb":      RAW_DIR / "archive" / "TBX11K" / "imgs" / "tb",
    "Kaggle TB":      RAW_DIR / "archive(1)" / "TB_Chest_Radiography_Database" / "Tuberculosis",
}

# DICOM source names (need conversion before copy)
DICOM_SOURCES = {"ICMR intbtr99", "ICMR intbtr78", "ICMR intbtr103", "ICMR intbtr260"}


# ─── DICOM Conversion ────────────────────────────────────────────────────────
def convert_dicom_to_png(dicom_path: Path, output_path: Path) -> bool:
    """Convert a single DICOM file to PNG. Returns True on success."""
    try:
        import pydicom
        ds = pydicom.dcmread(str(dicom_path), force=True)
        pixel_array = ds.pixel_array.astype(np.float64)

        # Apply DICOM windowing if metadata available
        if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
            wc = float(ds.WindowCenter) if not isinstance(ds.WindowCenter, pydicom.multival.MultiValue) else float(ds.WindowCenter[0])
            ww = float(ds.WindowWidth) if not isinstance(ds.WindowWidth, pydicom.multival.MultiValue) else float(ds.WindowWidth[0])
            lower = wc - ww / 2
            upper = wc + ww / 2
            pixel_array = np.clip(pixel_array, lower, upper)

        # Normalize to 0-255
        pmin, pmax = pixel_array.min(), pixel_array.max()
        if pmax > pmin:
            pixel_array = ((pixel_array - pmin) / (pmax - pmin) * 255).astype(np.uint8)
        else:
            pixel_array = np.zeros_like(pixel_array, dtype=np.uint8)

        # Handle PhotometricInterpretation (invert if MONOCHROME1)
        if hasattr(ds, 'PhotometricInterpretation') and ds.PhotometricInterpretation == "MONOCHROME1":
            pixel_array = 255 - pixel_array

        img = Image.fromarray(pixel_array)
        if img.mode != 'L':
            img = img.convert('L')
        img.save(str(output_path), 'PNG')
        return True

    except Exception as e:
        print(f"  ⚠ Failed to convert {dicom_path.name}: {e}")
        return False


def batch_convert_dicoms(source_name: str, source_dir: Path) -> Path:
    """Convert all DICOM files in a directory to PNGs. Returns output directory."""
    staging = DICOM_STAGING / source_name.replace(" ", "_")
    staging.mkdir(parents=True, exist_ok=True)

    files = sorted(source_dir.iterdir())
    total = len(files)
    converted = 0
    skipped = 0

    print(f"\n🔄 Converting DICOMs: {source_name} ({total} files)")
    for i, f in enumerate(files):
        if f.is_file():
            out_path = staging / (f.stem + ".png")
            if out_path.exists():
                converted += 1
                continue
            if convert_dicom_to_png(f, out_path):
                converted += 1
            else:
                skipped += 1

        if (i + 1) % 100 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] converted={converted}, skipped={skipped}")

    print(f"  ✅ Done: {converted} converted, {skipped} failed")
    return staging


# ─── File Collection ──────────────────────────────────────────────────────────
def collect_png_files(source_name: str, source_dir: Path) -> list[Path]:
    """Collect all PNG files from a source, converting DICOMs if needed."""
    if source_name in DICOM_SOURCES:
        converted_dir = batch_convert_dicoms(source_name, source_dir)
        return sorted(converted_dir.glob("*.png"))
    else:
        # Collect existing PNGs (and JPEGs just in case)
        pngs = sorted(source_dir.glob("*.png")) + sorted(source_dir.glob("*.PNG"))
        return pngs


# ─── Dataset Organization ────────────────────────────────────────────────────
def create_directory_structure():
    """Create the TB_Dataset_Final directory tree."""
    for split in ["train", "val", "test_unseen"]:
        for cls in ["Normal", "TB"]:
            path = OUTPUT_DIR / split / cls
            path.mkdir(parents=True, exist_ok=True)
            print(f"  📁 {path}")


def copy_files_to_split(files: list[Path], dest_dir: Path, prefix: str = ""):
    """Copy files to destination with optional prefix to avoid name collisions."""
    for f in files:
        dest_name = f"{prefix}_{f.name}" if prefix else f.name
        dest = dest_dir / dest_name
        if not dest.exists():
            shutil.copy2(str(f), str(dest))


def sort_nih_montgomery(nih_dir: Path):
    """Sort NIH Montgomery PNGs by filename convention: _0.png=Normal, _1.png=TB."""
    normal_dest = OUTPUT_DIR / "test_unseen" / "Normal"
    tb_dest = OUTPUT_DIR / "test_unseen" / "TB"
    normal_count = 0
    tb_count = 0
    unknown_count = 0

    for f in sorted(nih_dir.glob("*.png")):
        stem = f.stem
        if stem.endswith("_0"):
            shutil.copy2(str(f), str(normal_dest / f.name))
            normal_count += 1
        elif stem.endswith("_1"):
            shutil.copy2(str(f), str(tb_dest / f.name))
            tb_count += 1
        else:
            unknown_count += 1
            print(f"  ⚠ Unknown label for: {f.name}")

    print(f"\n🔬 NIH Montgomery sorted: Normal={normal_count}, TB={tb_count}, Unknown={unknown_count}")


def main():
    print("=" * 60)
    print("  TB Dataset Organization Pipeline")
    print("=" * 60)

    random.seed(SEED)

    # Step 1: Create directory structure
    print("\n📂 Creating directory structure...")
    create_directory_structure()

    # Step 2: Collect all Normal images
    print("\n" + "─" * 60)
    print("📥 Collecting NORMAL images...")
    all_normal = []
    for name, path in NORMAL_SOURCES.items():
        files = collect_png_files(name, path)
        print(f"  {name}: {len(files)} files")
        all_normal.extend([(f, name) for f in files])

    # Step 3: Collect all TB images
    print("\n" + "─" * 60)
    print("📥 Collecting TB images...")
    all_tb = []
    for name, path in TB_SOURCES.items():
        files = collect_png_files(name, path)
        print(f"  {name}: {len(files)} files")
        all_tb.extend([(f, name) for f in files])

    # Step 4: Shuffle and split
    print("\n" + "─" * 60)
    print(f"🔀 Shuffling and splitting (seed={SEED}, val_ratio={VAL_RATIO})...")

    random.shuffle(all_normal)
    random.shuffle(all_tb)

    val_normal_count = int(len(all_normal) * VAL_RATIO)
    val_tb_count = int(len(all_tb) * VAL_RATIO)

    val_normal = all_normal[:val_normal_count]
    train_normal = all_normal[val_normal_count:]
    val_tb = all_tb[:val_tb_count]
    train_tb = all_tb[val_tb_count:]

    print(f"  Train — Normal: {len(train_normal)}, TB: {len(train_tb)}")
    print(f"  Val   — Normal: {len(val_normal)}, TB: {len(val_tb)}")

    # Step 5: Copy files to splits
    print("\n" + "─" * 60)
    print("📋 Copying files to train/ ...")
    for f, source in train_normal:
        prefix = source.replace(" ", "_")
        dest = OUTPUT_DIR / "train" / "Normal" / f"{prefix}_{f.name}"
        if not dest.exists():
            shutil.copy2(str(f), str(dest))

    for f, source in train_tb:
        prefix = source.replace(" ", "_")
        dest = OUTPUT_DIR / "train" / "TB" / f"{prefix}_{f.name}"
        if not dest.exists():
            shutil.copy2(str(f), str(dest))

    print("📋 Copying files to val/ ...")
    for f, source in val_normal:
        prefix = source.replace(" ", "_")
        dest = OUTPUT_DIR / "val" / "Normal" / f"{prefix}_{f.name}"
        if not dest.exists():
            shutil.copy2(str(f), str(dest))

    for f, source in val_tb:
        prefix = source.replace(" ", "_")
        dest = OUTPUT_DIR / "val" / "TB" / f"{prefix}_{f.name}"
        if not dest.exists():
            shutil.copy2(str(f), str(dest))

    # Step 6: NIH Montgomery (if available)
    nih_dir = RAW_DIR / "nih_montgomery"
    if nih_dir.exists():
        print("\n" + "─" * 60)
        print("🔬 Sorting NIH Montgomery test set...")
        sort_nih_montgomery(nih_dir)
    else:
        print(f"\n⏳ NIH Montgomery not found at {nih_dir}")
        print("   Provide images later; test_unseen/ directories are ready.")

    # Step 7: Summary
    print("\n" + "=" * 60)
    print("  📊 FINAL DATASET SUMMARY")
    print("=" * 60)

    summary = {}
    for split in ["train", "val", "test_unseen"]:
        summary[split] = {}
        for cls in ["Normal", "TB"]:
            count = len(list((OUTPUT_DIR / split / cls).glob("*")))
            summary[split][cls] = count

    print(f"\n  {'Split':<15} {'Normal':>8} {'TB':>8} {'Total':>8}")
    print(f"  {'─'*15} {'─'*8} {'─'*8} {'─'*8}")
    grand_total = 0
    for split in ["train", "val", "test_unseen"]:
        n = summary[split]["Normal"]
        t = summary[split]["TB"]
        total = n + t
        grand_total += total
        print(f"  {split:<15} {n:>8} {t:>8} {total:>8}")
    print(f"  {'─'*15} {'─'*8} {'─'*8} {'─'*8}")
    print(f"  {'TOTAL':<15} {sum(s['Normal'] for s in summary.values()):>8} {sum(s['TB'] for s in summary.values()):>8} {grand_total:>8}")

    print(f"\n✅ Dataset organized at: {OUTPUT_DIR}")
    print("   Ready for MedSigLIP feature extraction!")


if __name__ == "__main__":
    main()
