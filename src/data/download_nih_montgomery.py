#!/usr/bin/env python3
"""
download_nih_montgomery.py — Download NIH Montgomery CXR PNGs and sort into test_unseen
Downloads from the NIH LHNCBC public data server, then sorts by filename convention:
  _0.png → test_unseen/Normal
  _1.png → test_unseen/TB
"""

import os
import re
import urllib.request
import shutil
from pathlib import Path

BASE_URL = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/CXR_png/"
INDEX_URL = BASE_URL + "index.html"

DOWNLOAD_DIR = Path("/mnt/x/medsiglib/unzipped data/nih_montgomery")
DATASET_DIR = Path("/mnt/x/medsiglib/TB_Dataset_Final")

NORMAL_DIR = DATASET_DIR / "test_unseen" / "Normal"
TB_DIR = DATASET_DIR / "test_unseen" / "TB"


def fetch_png_links():
    """Parse index.html and extract all .png filenames."""
    print("📡 Fetching file listing from NIH server...")
    req = urllib.request.Request(INDEX_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8")

    # Extract all .png filenames from href attributes
    filenames = re.findall(r'href="(MCUCXR_\d+_\d+\.png)"', html)
    if not filenames:
        # Try alternate pattern
        filenames = re.findall(r'(MCUCXR_\d+_\d+\.png)', html)

    print(f"  Found {len(filenames)} PNG files")
    return sorted(set(filenames))


def download_file(filename):
    """Download a single file from NIH server."""
    url = BASE_URL + filename
    dest = DOWNLOAD_DIR / filename

    if dest.exists():
        return True  # already downloaded

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            with open(str(dest), 'wb') as f:
                f.write(resp.read())
        return True
    except Exception as e:
        print(f"  ⚠ Failed: {filename} — {e}")
        return False


def sort_into_test_unseen():
    """Sort downloaded PNGs into test_unseen/Normal and test_unseen/TB."""
    normal_count = 0
    tb_count = 0
    unknown_count = 0

    for f in sorted(DOWNLOAD_DIR.glob("*.png")):
        stem = f.stem  # e.g., MCUCXR_0001_0
        if stem.endswith("_0"):
            shutil.copy2(str(f), str(NORMAL_DIR / f.name))
            normal_count += 1
        elif stem.endswith("_1"):
            shutil.copy2(str(f), str(TB_DIR / f.name))
            tb_count += 1
        else:
            unknown_count += 1
            print(f"  ⚠ Unknown label: {f.name}")

    return normal_count, tb_count, unknown_count


def main():
    print("=" * 60)
    print("  NIH Montgomery Download & Sort")
    print("=" * 60)

    # Create directories
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)
    TB_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Get file listing
    filenames = fetch_png_links()
    if not filenames:
        print("❌ No PNG files found! Check the URL.")
        return

    # Step 2: Download all PNGs
    print(f"\n⬇️  Downloading {len(filenames)} files...")
    success = 0
    failed = 0
    for i, fname in enumerate(filenames):
        if download_file(fname):
            success += 1
        else:
            failed += 1

        if (i + 1) % 20 == 0 or (i + 1) == len(filenames):
            print(f"  [{i+1}/{len(filenames)}] downloaded={success}, failed={failed}")

    # Step 3: Sort into test_unseen
    print(f"\n🔬 Sorting into test_unseen/...")
    normal, tb, unknown = sort_into_test_unseen()

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  📊 NIH MONTGOMERY SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Downloaded: {success} (failed: {failed})")
    print(f"  test_unseen/Normal: {normal}")
    print(f"  test_unseen/TB:     {tb}")
    if unknown:
        print(f"  Unknown:            {unknown}")
    print(f"  Total:              {normal + tb}")
    print(f"\n✅ NIH Montgomery data ready for evaluation!")


if __name__ == "__main__":
    main()
