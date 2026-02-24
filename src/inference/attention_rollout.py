#!/usr/bin/env python3
"""
attention_rollout.py — Saliency-Thresholded Heatmaps + Anatomical Quadrant Mapping

Fixes from v1:
  1. Saliency Thresholding: Only patches >2σ above mean rendered (normals get blank heatmap)
  2. Anatomical Masking: Heart/mediastinum center penalty, upper lobe TB prior (+10%)
  3. Smaller Gaussian kernel (k=31) for pinpoint precision
  4. Entropy-based confidence from quadrant score distribution

Architecture: MedSigLIP patch_size=14, image_size=448 → 32×32 = 1024 patches
"""

import numpy as np
import cv2
import torch
from PIL import Image


def extract_attention_map(model, processor, img_pil, device, dtype):
    """Extract spatial importance from patch embedding L2 norms.
    
    Returns:
        raw_grid: np.ndarray (32, 32), raw L2 norms (NOT normalized)
    """
    inputs = processor(images=img_pil, return_tensors="pt")
    inputs = {k: v.to(device, dtype=dtype) if v.dtype in (torch.float32, torch.float16)
              else v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.vision_model(pixel_values=inputs["pixel_values"])
    
    # last_hidden_state: (1, 1024, 1152)
    hidden = outputs.last_hidden_state[0].cpu().float().numpy()
    patch_norms = np.linalg.norm(hidden, axis=1)  # (1024,)
    
    n_patches = patch_norms.shape[0]
    grid_side = int(np.sqrt(n_patches))
    if grid_side * grid_side != n_patches:
        patch_norms = patch_norms[1:]
        n_patches = patch_norms.shape[0]
        grid_side = int(np.sqrt(n_patches))
    
    raw_grid = patch_norms[:grid_side * grid_side].reshape(grid_side, grid_side)
    return raw_grid


def apply_saliency_threshold(raw_grid, sigma_threshold=2.0):
    """Zero out patches below mean + sigma_threshold * std.
    
    If no patch exceeds the threshold → flat/blank heatmap (normal image).
    
    Returns:
        saliency_grid: np.ndarray (grid, grid), values in [0, 1], sparse
        is_salient: bool — True if any patch exceeded threshold
    """
    mu = raw_grid.mean()
    sigma = raw_grid.std()
    threshold = mu + sigma_threshold * sigma
    
    # Zero out anything below threshold
    saliency_grid = np.where(raw_grid > threshold, raw_grid, 0.0)
    
    is_salient = saliency_grid.max() > 0
    
    if is_salient:
        # Normalize the salient patches to [0, 1]
        saliency_grid = (saliency_grid - saliency_grid[saliency_grid > 0].min()) / \
                        (saliency_grid.max() - saliency_grid[saliency_grid > 0].min() + 1e-8)
        saliency_grid = np.clip(saliency_grid, 0, 1)
    
    return saliency_grid, is_salient


def smooth_and_upscale(saliency_grid, target_size=448):
    """Bilinear upscale + Gaussian blur (k=31, sigma=5) for pinpoint precision."""
    upscaled = cv2.resize(
        saliency_grid.astype(np.float32),
        (target_size, target_size),
        interpolation=cv2.INTER_LINEAR
    )
    # Smaller kernel (31) and sigma (5) for sharper, more precise localization
    smoothed = cv2.GaussianBlur(upscaled, (31, 31), sigmaX=5)
    smx = smoothed.max()
    if smx > 0:
        smoothed = smoothed / smx  # Re-normalize to [0, 1]
    return smoothed


def generate_overlay(original_img, heatmap, alpha=0.4):
    """Overlay JET-colored heatmap on original image.
    If heatmap is all zeros (no salient patches), return original with a subtle blue tint.
    """
    if original_img.shape[:2] != (448, 448):
        original_img = cv2.resize(original_img, (448, 448))
    
    if heatmap.max() < 1e-6:
        # No salient regions — return original with subtle blue tint for "clean" indicator
        tint = np.zeros_like(original_img)
        tint[:, :, 0] = 180  # Blue channel
        overlay = cv2.addWeighted(original_img, 0.92, tint, 0.08, 0)
        return overlay
    
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    color_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Only overlay where heatmap is non-zero (preserve clear areas)
    mask = (heatmap > 0.05).astype(np.float32)
    mask_3ch = np.stack([mask, mask, mask], axis=-1)
    
    # Blend only in salient regions
    blended = cv2.addWeighted(original_img, 1.0 - alpha, color_heatmap, alpha, 0)
    overlay = (original_img * (1 - mask_3ch) + blended * mask_3ch).astype(np.uint8)
    
    return overlay


def build_anatomical_weights(grid_side=32):
    """Build anatomical prior weights for quadrant scoring.
    
    - Upper lobes get +10% prior (TB is statistically more common there)
    - Center-bottom (heart/mediastinum zone) gets penalized by -25%
    """
    weights = np.ones((grid_side, grid_side), dtype=np.float32)
    half = grid_side // 2
    
    # Upper lobe bias: +10%
    weights[:half, :] *= 1.10
    
    # Heart/Mediastinum penalty: center-bottom region
    # Heart occupies roughly center 40% of width, bottom 60% of height
    center_w = int(grid_side * 0.3)  # ~10 patches from center each side
    center_start = (grid_side - 2 * center_w) // 2
    center_end = center_start + 2 * center_w
    heart_top = int(grid_side * 0.35)  # Start from ~35% down
    
    weights[heart_top:, center_start:center_end] *= 0.75  # -25% penalty
    
    # Diaphragm: bottom 15% gets further penalty
    diaphragm_start = int(grid_side * 0.85)
    weights[diaphragm_start:, :] *= 0.70
    
    return weights


def map_to_quadrant(saliency_grid, is_salient):
    """Map saliency to anatomical quadrant with anatomical weighting.
    
    Returns:
        primary_region: str (or "No significant findings" if not salient)
        quadrant_scores: dict
        entropy_confidence: float in [0, 1] — 1=very confident, 0=ambiguous
    """
    grid_side = saliency_grid.shape[0]
    half = grid_side // 2
    
    # Apply anatomical weights
    anat_weights = build_anatomical_weights(grid_side)
    weighted_grid = saliency_grid * anat_weights
    
    quadrant_defs = {
        "Right Upper Lobe (RUL)": (slice(0, half), slice(0, half)),
        "Left Upper Lobe (LUL)":  (slice(0, half), slice(half, grid_side)),
        "Right Lower Lobe (RLL)": (slice(half, grid_side), slice(0, half)),
        "Left Lower Lobe (LLL)":  (slice(half, grid_side), slice(half, grid_side)),
    }
    
    quadrant_scores = {}
    for name, (rs, cs) in quadrant_defs.items():
        quadrant_scores[name] = float(weighted_grid[rs, cs].mean())
    
    # ─── Entropy-based Confidence ───
    # Normalize scores to probability distribution
    total = sum(quadrant_scores.values())
    if total > 1e-8:
        probs = np.array([v / total for v in quadrant_scores.values()])
    else:
        probs = np.array([0.25, 0.25, 0.25, 0.25])
    
    # Shannon entropy (max = log2(4) = 2.0 for uniform)
    entropy = -np.sum(probs * np.log2(probs + 1e-10))
    max_entropy = np.log2(len(quadrant_scores))  # 2.0
    
    # Confidence = 1 - normalized_entropy (1=focused, 0=uniform/ambiguous)
    entropy_confidence = 1.0 - (entropy / max_entropy)
    
    if not is_salient:
        primary_region = "No significant findings"
    else:
        primary_region = max(quadrant_scores, key=quadrant_scores.get)
    
    return primary_region, quadrant_scores, entropy_confidence


def run_attention_rollout(model, processor, img_path, device, dtype, output_path=None):
    """Full pipeline: extract → saliency threshold → smooth → overlay → quadrant.
    
    Returns dict with:
        heatmap_overlay, attention_grid, saliency_grid, primary_region,
        quadrant_scores, entropy_confidence, is_salient, overlay_path
    """
    original_bgr = cv2.imread(str(img_path))
    if original_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(original_rgb)
    
    # Step 1: Extract raw L2 norm grid
    raw_grid = extract_attention_map(model, processor, img_pil, device, dtype)
    
    # Step 2: Saliency thresholding (>2σ only)
    saliency_grid, is_salient = apply_saliency_threshold(raw_grid, sigma_threshold=2.0)
    
    # Step 3: Smooth and upscale
    heatmap_smooth = smooth_and_upscale(saliency_grid, target_size=448)
    
    # Step 4: Generate overlay
    overlay = generate_overlay(original_bgr, heatmap_smooth, alpha=0.4)
    
    # Step 5: Quadrant mapping with anatomical weights
    primary_region, quadrant_scores, entropy_confidence = map_to_quadrant(
        saliency_grid, is_salient
    )
    
    overlay_path = None
    if output_path:
        cv2.imwrite(str(output_path), overlay)
        overlay_path = str(output_path)
    
    return {
        "heatmap_overlay": overlay,
        "attention_grid": raw_grid,
        "saliency_grid": saliency_grid,
        "heatmap_smooth": heatmap_smooth,
        "primary_region": primary_region,
        "quadrant_scores": quadrant_scores,
        "entropy_confidence": entropy_confidence,
        "is_salient": is_salient,
        "overlay_path": overlay_path,
    }
