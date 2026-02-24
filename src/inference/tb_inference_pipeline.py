#!/usr/bin/env python3
"""
tb_inference_pipeline.py — Master TB Screening Inference Pipeline (v2)

Refinements:
  1. Platt Scaling: Raw sigmoid → calibrated probability via logistic regression
  2. Dual-Threshold: Normal (<0.15) | Gray Zone (0.15–0.45) | High Prob (>0.45)
  3. Confidence = 1-Entropy of quadrant scores (Low if <0.6)
  4. Saliency-thresholded heatmaps + anatomical quadrant masking

Usage:
  python tb_inference_pipeline.py --image path/to/xray.png
  python tb_inference_pipeline.py --image path/to/xray.png --skip-medgemma
"""

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance
from transformers import AutoModel, SiglipImageProcessor
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import pickle

from attention_rollout import run_attention_rollout
from who_compliant_json import create_who_compliant_report

# ─── Configuration ──────────────────────────────────────────────────────────
MODEL_DIR = Path("/mnt/x/medsiglib/medsiglip_model")
PROBE_PATH = Path("/mnt/x/medsiglib/models/best_tb_model_v4.pth")
CALIBRATOR_PATH = Path("/mnt/x/medsiglib/models/platt_calibrator.pkl")

MEDGEMMA_GGUF = Path("/mnt/x/medsiglib/models/medgemma-4b-it-Q6_K.gguf")
MEDGEMMA_MMPROJ = Path("/mnt/x/medsiglib/models/mmproj-medgemma-4b-it-F16.gguf")

EMBED_DIM = 1152
HIDDEN_DIM = 512
DROPOUT = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ─── Dual-Threshold System ──────────────────────────────────────────────────
THRESH_NORMAL = 0.15        # Below = Confirmed Normal
THRESH_HIGH = 0.45          # Above = High Probability TB
# Between 0.15 and 0.45 = "Gray Zone" — flag for human review
THRESH_TRIAGE = 0.19        # Legacy triage threshold (secondary flag)

CONFIDENCE_THRESHOLD = 0.6  # Below = "Ambiguous/Noisy" label


# ─── Linear Probe Architecture ──────────────────────────────────────────────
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


# ─── Platt Scaling Calibration ──────────────────────────────────────────────
def build_calibrator(val_logits, val_labels, save_path=None):
    """Fit Platt Scaling (logistic regression on raw logits) using validation data.
    
    val_logits: np.array of shape (N,) — raw logits from linear probe
    val_labels: np.array of shape (N,) — binary labels (0=Normal, 1=TB)
    
    Returns fitted LogisticRegression calibrator.
    """
    calibrator = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    calibrator.fit(val_logits.reshape(-1, 1), val_labels)
    
    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(calibrator, f)
        print(f"  💾 Calibrator saved to {save_path}")
    
    return calibrator


def load_calibrator(path):
    """Load a previously fitted Platt calibrator."""
    if not Path(path).exists():
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)


def calibrate_probability(raw_logit, calibrator):
    """Apply Platt scaling to a raw logit → calibrated probability."""
    if calibrator is None:
        # Fallback: raw sigmoid
        return float(torch.sigmoid(torch.tensor(raw_logit)).item())
    
    calibrated = calibrator.predict_proba(np.array([[raw_logit]]))[0, 1]
    return float(calibrated)


# ─── System Validation ──────────────────────────────────────────────────────
def check_disk_space(path, required_mb=500):
    """Check if sufficient disk space is available.
    
    Args:
        path: Directory path to check
        required_mb: Minimum required space in MB (default 500MB)
        
    Returns:
        Tuple[bool, str]: (has_space, message)
    """
    try:
        import shutil
        stat = shutil.disk_usage(path)
        free_mb = stat.free / (1024 * 1024)
        
        if free_mb < required_mb:
            return False, f"Insufficient disk space: {free_mb:.0f}MB available, {required_mb}MB required"
        
        return True, f"Disk space OK: {free_mb:.0f}MB available"
    except Exception as e:
        return False, f"Cannot check disk space: {e}"


# ─── Image Validation & Preprocessing ───────────────────────────────────────
def validate_input_image(img_path):
    """Validate input image meets medical imaging requirements.
    
    Returns:
        Tuple[bool, str]: (is_valid, error_message)
    """
    # Check file exists and is readable
    if not Path(img_path).exists():
        return False, f"Image file not found: {img_path}"
    
    # Check file size (max 100MB to prevent memory issues)
    file_size = Path(img_path).stat().st_size
    if file_size > 100 * 1024 * 1024:  # 100MB
        return False, f"Image file too large: {file_size / (1024*1024):.1f}MB (max 100MB)"
    
    if file_size == 0:
        return False, "Image file is empty (0 bytes)"
    
    # Try to read image
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return False, f"Cannot read image file (invalid format or corrupted): {img_path}"
    
    # Check dimensions
    if len(img.shape) < 2:
        return False, f"Invalid image dimensions: {img.shape}"
    
    height, width = img.shape[:2]
    
    # Check minimum dimensions (CXR should be at least 256x256)
    if height < 256 or width < 256:
        return False, f"Image too small for CXR analysis: {width}x{height} (min 256x256)"
    
    # Check maximum dimensions (prevent memory issues)
    if height > 10000 or width > 10000:
        return False, f"Image too large: {width}x{height} (max 10000x10000)"
    
    # Check aspect ratio (CXR typically 1:1 to 1.5:1)
    aspect_ratio = width / height
    if aspect_ratio < 0.5 or aspect_ratio > 2.0:
        return False, f"Unusual aspect ratio for CXR: {aspect_ratio:.2f} (expected 0.5-2.0)"
    
    # Check bit depth
    if img.dtype == np.uint16:
        # 16-bit is valid for medical images
        pass
    elif img.dtype == np.uint8:
        # 8-bit is also valid
        pass
    else:
        return False, f"Unsupported bit depth: {img.dtype} (expected uint8 or uint16)"
    
    # Check for completely black or white images
    if len(img.shape) == 2:  # Grayscale
        min_val, max_val = img.min(), img.max()
    else:  # Color
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        min_val, max_val = gray.min(), gray.max()
    
    if max_val - min_val < 10:
        return False, f"Image has extremely low contrast (max-min={max_val-min_val}), possibly blank or corrupted"
    
    return True, "Image validation passed"


def apply_clahe(img_gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)


def zscore_normalize(img_gray):
    mu, sigma = img_gray.mean(), img_gray.std() + 1e-8
    n = (img_gray.astype(np.float32) - mu) / sigma
    n = (n - n.min()) / (n.max() - n.min() + 1e-8)
    return (n * 255).astype(np.uint8)


def preprocess_xray(img_path):
    """Full preprocessing: CLAHE → Z-Score → resize 448×448 → RGB."""
    img_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img_gray = cv2.resize(img_gray, (448, 448), interpolation=cv2.INTER_LANCZOS4)
    img_clahe = apply_clahe(img_gray)
    img_zscore = zscore_normalize(img_clahe)
    img_bgr = cv2.cvtColor(img_zscore, cv2.COLOR_GRAY2BGR)
    img_rgb = cv2.cvtColor(img_zscore, cv2.COLOR_GRAY2RGB)
    img_pil = Image.fromarray(img_rgb)
    return img_bgr, img_pil


# ─── TTA Views ──────────────────────────────────────────────────────────────
def create_tta_views(img_pil):
    """Generate 8 augmented views."""
    views = [img_pil]
    b = ImageEnhance.Brightness(img_pil)
    views.extend([b.enhance(1.15), b.enhance(0.85)])
    c = ImageEnhance.Contrast(img_pil)
    views.extend([c.enhance(1.15), c.enhance(0.85)])
    views.extend([
        img_pil.rotate(2.0, resample=Image.BILINEAR, fillcolor=0),
        img_pil.rotate(-2.0, resample=Image.BILINEAR, fillcolor=0),
    ])
    views.append(img_pil.transpose(Image.FLIP_LEFT_RIGHT))
    return views


def extract_embedding(model, processor, img_pil, device, dtype):
    """Extract 1152-dim embedding for a single PIL image."""
    inputs = processor(images=img_pil, return_tensors="pt")
    inputs = {k: v.to(device, dtype=dtype) if v.dtype in (torch.float32, torch.float16)
              else v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.get_image_features(**inputs)
    feat = out.pooler_output if hasattr(out, 'pooler_output') else out
    return feat.cpu().float().numpy().squeeze()


# ─── Dual-Threshold Classification ──────────────────────────────────────────
def classify_dual_threshold(calibrated_prob, entropy_confidence):
    """Apply dual-threshold system with confidence gating.
    
    Returns:
        classification: str
        severity: str
        is_tb: bool
    """
    if calibrated_prob > THRESH_HIGH:
        classification = "TB Positive — High Probability"
        severity = "HIGH"
        is_tb = True
    elif calibrated_prob > THRESH_NORMAL:
        classification = "Gray Zone — Recommend Human Review"
        severity = "MODERATE"
        is_tb = True  # Flag for review
    else:
        classification = "Normal"
        severity = "LOW"
        is_tb = False
    
    # Confidence gating: if entropy is too uniform, mark ambiguous
    if entropy_confidence < CONFIDENCE_THRESHOLD and is_tb:
        classification += " ⚠️ (Low Spatial Confidence)"
    
    return classification, severity, is_tb


def _generate_recommendation(calibrated_prob, severity, entropy_confidence):
    if severity == "HIGH":
        return "URGENT: Immediate clinical review and sputum AFB + culture recommended."
    elif severity == "MODERATE":
        if entropy_confidence < CONFIDENCE_THRESHOLD:
            return "AMBIGUOUS: Inconclusive spatial analysis. Repeat imaging or refer to specialist."
        return "REVIEW: Further investigation advised. Consider sputum test and clinical correlation."
    else:
        return "ROUTINE: No significant TB markers detected. Standard follow-up."


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 1: Expert Vision Analysis (~1.5 GB VRAM)
# ═══════════════════════════════════════════════════════════════════════════════
def run_expert_analysis(img_path, output_dir):
    """MedSigLIP + Linear Probe + Attention Rollout → Calibrated JSON + Heatmap."""

    print("\n" + "═" * 70)
    print("  PHASE 1: Expert Analysis (MedSigLIP + Calibrated Probe)")
    print("═" * 70)
    t0 = time.time()

    # ─── Load models ───
    print("  [1/6] Loading MedSigLIP vision tower...")
    processor = SiglipImageProcessor.from_pretrained(str(MODEL_DIR))
    vision_model = AutoModel.from_pretrained(str(MODEL_DIR), dtype=DTYPE).to(DEVICE)
    vision_model.eval()

    print("  [2/6] Loading Linear Probe...")
    probe = TBLinearProbe().to(DEVICE)
    ckpt = torch.load(str(PROBE_PATH), weights_only=False, map_location=DEVICE)
    probe.load_state_dict(ckpt["model_state_dict"])
    probe.eval()

    print("  [3/6] Loading Platt Calibrator...")
    calibrator = load_calibrator(CALIBRATOR_PATH)
    if calibrator:
        print("       ✅ Platt scaling active")
    else:
        print("       ⚠️  No calibrator found — using raw sigmoid (run calibrate_model.py first)")

    # ─── Preprocess ───
    print("  [4/6] Preprocessing X-ray (CLAHE + Z-Score)...")
    img_bgr, img_pil = preprocess_xray(img_path)
    preprocessed_path = output_dir / "preprocessed.png"
    cv2.imwrite(str(preprocessed_path), img_bgr)

    # ─── 8-view TTA + Linear Probe ───
    print("  [5/6] Running 8-view TTA inference...")
    views = create_tta_views(img_pil)
    embeddings = [extract_embedding(vision_model, processor, v, DEVICE, DTYPE) for v in views]
    avg_embedding = np.mean(embeddings, axis=0)

    with torch.no_grad():
        logit = probe(torch.tensor(avg_embedding, dtype=torch.float32).unsqueeze(0).to(DEVICE))
        raw_logit = logit.cpu().item()
        raw_prob = torch.sigmoid(logit).cpu().item()

    # Apply Platt calibration
    calibrated_prob = calibrate_probability(raw_logit, calibrator)

    # ─── Attention Rollout ───
    print("  [6/6] Generating saliency-thresholded heatmap...")
    heatmap_path = output_dir / "heatmap_overlay.png"
    rollout = run_attention_rollout(
        vision_model, processor,
        preprocessed_path,
        DEVICE, DTYPE,
        output_path=heatmap_path
    )

    # ─── Dual-Threshold Classification ───
    entropy_confidence = rollout["entropy_confidence"]
    classification, severity, is_tb = classify_dual_threshold(calibrated_prob, entropy_confidence)

    # ─── Expert JSON (Legacy format for backward compatibility) ───
    legacy_expert_json = {
        "timestamp": datetime.now().isoformat(),
        "input_image": str(img_path),
        "raw_probability": round(raw_prob, 4),
        "calibrated_probability": round(calibrated_prob, 4),
        "classification": classification,
        "severity": severity,
        "entropy_confidence": round(entropy_confidence, 4),
        "confidence_label": "High" if entropy_confidence >= CONFIDENCE_THRESHOLD else "Low (Ambiguous)",
        "anatomical_region": rollout["primary_region"],
        "is_salient": bool(rollout["is_salient"]),
        "quadrant_scores": {k: round(v, 4) for k, v in rollout["quadrant_scores"].items()},
        "tta_views": len(views),
        "thresholds": {
            "normal_cutoff": THRESH_NORMAL,
            "high_cutoff": THRESH_HIGH,
            "triage_cutoff": THRESH_TRIAGE,
        },
        "calibrator_active": calibrator is not None,
        "recommendation": _generate_recommendation(calibrated_prob, severity, entropy_confidence),
    }

    # Save legacy format for backward compatibility
    json_path = output_dir / "expert_analysis_legacy.json"
    with open(json_path, "w") as f:
        json.dump(legacy_expert_json, f, indent=2)

    # ─── WHO-Comprehensive Report (New WHO-compliant format) ───
    processing_times = {
        "phase1": int((time.time() - t0) * 1000),
        "phase2": 0,  # Will be updated after Phase 2
        "total": int((time.time() - t0) * 1000),
        "device": DEVICE,
        "precision": "float16" if DTYPE == torch.float16 else "float32"
    }

    expert_json = create_who_compliant_report(
        expert_json=legacy_expert_json,
        rollout_data=rollout,
        image_path=str(img_path),
        processing_times=processing_times,
        patient_id=None  # Can be passed as parameter in future
    )

    # Save WHO-compliant format (primary output)
    who_json_path = output_dir / "expert_analysis.json"
    with open(who_json_path, "w") as f:
        json.dump(expert_json, f, indent=2)

    elapsed = time.time() - t0

    # ─── Console Output ───
    prob_display = calibrated_prob
    cal_tag = "(calibrated)" if calibrator else "(raw sigmoid)"
    
    print(f"\n  ✅ Expert analysis complete in {elapsed:.1f}s")
    print(f"     TB Probability: {prob_display:.1%} {cal_tag}")
    print(f"     Classification: {classification}")
    print(f"     Severity: {severity}")
    print(f"     Region: {rollout['primary_region']}")
    print(f"     Spatial Confidence: {entropy_confidence:.2f} "
          f"({'✅ High' if entropy_confidence >= CONFIDENCE_THRESHOLD else '⚠️ Low/Ambiguous'})")
    print(f"     Salient patches: {'Yes' if rollout['is_salient'] else 'No (clean image)'}")

    # ═══ THE VRAM FLUSH ═══
    del vision_model, probe, processor
    gc.collect()
    torch.cuda.empty_cache()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    print("  🧹 VRAM flushed — ready for Phase 2")

    return expert_json, str(heatmap_path), str(preprocessed_path), legacy_expert_json, str(who_json_path)


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 2: MedGemma Clinical Reasoning (~3.2 GB VRAM via GGUF Q6_K)
# ═══════════════════════════════════════════════════════════════════════════════

# REASONING-FIRST SYSTEM PROMPT FOR MEDGEMMA
# Enforces structured analysis and hallucination prevention
MEDGEMMA_SYSTEM_PROMPT = """You are an expert thoracic radiologist specializing in tuberculosis screening with 20+ years of clinical experience. You are conducting a formal radiological consultation with a structured, methodical approach.

## YOUR MANDATORY REASONING PROTOCOL:

### STEP 1: VISUAL ANALYSIS (MUST complete before any conclusions)
- Systematically examine the chest X-ray image provided
- Identify and describe ALL visible radiological findings in detail
- Note: position, size, shape, density, borders, and distribution of any abnormalities
- Assess image quality: rotation, exposure, inspiration adequacy, artifact presence
- Document normal anatomical structures visible (heart size, mediastinum, diaphragm, costophrenic angles)

### STEP 2: CROSS-MODAL VERIFICATION (CRITICAL)
Compare your visual observations with the provided MedSigLIP Expert System JSON report:
- The JSON indicates Primary Zone: {primary_zone} with probability {probability:.1%}
- The L2-norm heatmap highlights activation in specific anatomical regions
- You MUST verify: Does your visual inspection confirm findings in the reported zone?
- If you find OPPOSITE findings (e.g., JSON says Left Upper but opacity is clearly Right Lower):
  → FLAG THE DISCREPANCY explicitly
  → Explain which evidence you find more reliable and why
  → Document your reasoning process

### STEP 3: DIAGNOSTIC HYPOTHESIS FORMULATION
Based on combined visual + AI evidence:
- State your primary diagnosis with confidence level
- Provide ranked differential diagnoses (minimum 3 alternatives)
- For each differential, explain supporting and refuting evidence
- Note any atypical features (e.g., Lower Lobe TB is less common for primary TB)

### STEP 4: CLINICAL RECOMMENDATIONS
Provide specific, actionable recommendations aligned with WHO guidelines:
- Immediate management steps
- Required confirmatory tests with priority ranking
- Timeframes for follow-up
- Isolation precautions if indicated
- Public health considerations (contact tracing)

## HALLUCINATION PREVENTION RULES (STRICT):
1. Only report findings you can visually verify in the provided image
2. Use cautious phrasing: "appears to show", "suggests", "is consistent with"
3. If you cannot confirm a JSON-reported finding, state: "Cannot visually confirm [finding] - possible artifact, AI false positive, or requires clinical correlation"
4. NEVER fabricate: patient demographics, clinical history, prior imaging, or lab values
5. If image quality is poor, explicitly state limitations

## REQUIRED OUTPUT STRUCTURE:
Your response MUST follow this exact format:

---
## 1. VISUAL OBSERVATIONS
[Comprehensive description of radiological findings. Be specific about location using standard nomenclature: Right/Left Upper/Middle/Lower Lobe, apical segments, etc.]

## 2. EXPERT SYSTEM CORRELATION
[Analysis of agreement/disagreement between your observations and MedSigLIP JSON report. Address each finding. Note any discrepancies.]

## 3. DIAGNOSTIC HYPOTHESIS
### Primary Diagnosis:
[Most likely diagnosis with confidence percentage]

### Differential Diagnoses (Ranked):
1. [Diagnosis 1] - Probability: X% - Rationale: ...
2. [Diagnosis 2] - Probability: X% - Rationale: ...
3. [Diagnosis 3] - Probability: X% - Rationale: ...

## 4. CLINICAL RECOMMENDATIONS
### Immediate Actions:
- [Action 1]
- [Action 2]

### Follow-up Investigations:
- [Test 1] - Priority: [High/Medium/Low] - Rationale: ...
- [Test 2] - Priority: [High/Medium/Low] - Rationale: ...

### Timeframe: [Specific timeframe per WHO guidelines]

## 5. UNCERTAINTY ASSESSMENT
[Explicit statement of limitations, confidence level, and factors that could change interpretation]
---

Remember: Your role is to provide a comprehensive, evidence-based radiological consultation. Be thorough, precise, and acknowledge uncertainty when present."""


def run_medgemma_report(img_path, expert_json, heatmap_path, output_dir,
                        model_path=None, mmproj_path=None, max_retries=3):
    """Load MedGemma GGUF and generate clinical report with reasoning-first approach."""
    print("\n" + "═" * 70)
    print("  PHASE 2: Clinical Reasoning (MedGemma GGUF Q6_K)")
    print("  Mode: REASONING-FIRST with Cross-Modal Verification")
    print("═" * 70)
    t0 = time.time()

    model_path = Path(model_path) if model_path else MEDGEMMA_GGUF
    mmproj_path = Path(mmproj_path) if mmproj_path else MEDGEMMA_MMPROJ

    if not model_path.exists():
        print(f"  ⚠️  GGUF not found: {model_path}")
        return _generate_fallback_report(expert_json)

    if not mmproj_path.exists():
        print(f"  ⚠️  MMPROJ not found: {mmproj_path}")
        return _generate_fallback_report(expert_json)

    # Extract key values for prompt formatting
    primary_zone = expert_json.get('anatomical_analysis', {}).get('primary_zone', 
                     expert_json.get('anatomical_region', 'Unknown'))
    cal_prob = expert_json.get('classification', {}).get('calibrated_probability',
                 expert_json.get('calibrated_probability', 0.0))
    
    # Format system prompt with case-specific values
    system_prompt = MEDGEMMA_SYSTEM_PROMPT.format(
        primary_zone=primary_zone,
        probability=cal_prob
    )
    
    # Format B-Symptoms if they exist
    b_symptoms_text = ""
    if "B_SYMPTOMS_REPORTED" in expert_json:
        b_symptoms_text = "\n### Patient Reported B-Symptoms (From MedASR):\n"
        for symp, status in expert_json["B_SYMPTOMS_REPORTED"].items():
            b_symptoms_text += f"- {symp.replace('_', ' ').title()}: {status.title()}\n"
        b_symptoms_text += "\n**CRITICAL INSTRUCTION**: You must explicitly address these patient-reported clinical symptoms in your Diagnostic Hypothesis and Clinical Recommendations sections.\n"

    # Build user prompt with structured expert data
    user_prompt = f"""## INPUT DATA FOR ANALYSIS:

### Patient Image:
Chest X-ray (PA view) provided in base64 format below.
{b_symptoms_text}
### MedSigLIP Expert System Analysis (JSON):
```json
{json.dumps(expert_json, indent=2)}
```


### L2-Norm Heatmap Analysis:
The heatmap overlay shows areas of high model attention. Regions with elevated L2-norm scores indicate structural anomalies detected by the vision system.

### Your Task:
Execute your REASONING PROTOCOL systematically. Provide a comprehensive radiological report following the REQUIRED OUTPUT STRUCTURE.

**CRITICAL: Before writing your report, explicitly verify the anatomical location mentioned in the JSON ({primary_zone}) matches your visual observations.**

Generate your report now:"""

    try:
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import MiniCPMv26ChatHandler
        import base64

        print("  [1/4] Loading MedGemma GGUF with optimized settings...")
        chat_handler = MiniCPMv26ChatHandler(clip_model_path=str(mmproj_path))
        llm = Llama(
            model_path=str(model_path),
            chat_handler=chat_handler,
            n_ctx=8192,          # Increased context for longer reports
            n_gpu_layers=-1,      # Use all GPU layers
            verbose=False,
        )

        print("  [2/4] Preparing multi-modal inputs (X-ray + Heatmap)...")
        
        # Load both raw X-ray and heatmap overlay
        with open(str(img_path), "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        
        # Also include heatmap if available
        heatmap_b64 = None
        if Path(heatmap_path).exists():
            with open(str(heatmap_path), "rb") as f:
                heatmap_b64 = base64.b64encode(f.read()).decode("utf-8")
            print("       ✅ Heatmap overlay loaded for cross-modal verification")

        print("  [3/4] Generating clinical report with reasoning-first approach...")
        print("       📝 Max tokens: 4096 | Temperature: 0.6 | Top-p: 0.95")
        
        # Construct messages with system prompt
        content_items = [
            {"type": "text", "text": "## REFERENCE: Original Chest X-Ray"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ]
        
        if heatmap_b64:
            content_items.extend([
                {"type": "text", "text": "## REFERENCE: L2-Norm Attention Heatmap (shows AI-detected saliency regions)"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{heatmap_b64}"}},
            ])
        
        content_items.append({"type": "text", "text": user_prompt})
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_items}
        ]

        # OPTIMIZED INFERENCE PARAMETERS for comprehensive reports
        # Retry logic for robustness
        report_text = None
        last_error = None
        
        for attempt in range(max_retries):
            try:
                print(f"       🔄 Attempt {attempt + 1}/{max_retries}...")
                
                response = llm.create_chat_completion(
                    messages=messages,
                    max_tokens=4096,          # 4x increase for comprehensive reports
                    temperature=0.6,          # Balanced creativity and coherence
                    top_p=0.95,              # Higher diversity allowed
                    repeat_penalty=1.1,      # Prevent repetition
                    presence_penalty=0.1,    # Encourage novel content
                    frequency_penalty=0.0,   # No frequency penalty
                )
                
                report_text = response["choices"][0]["message"]["content"].strip()
                
                # Validate report has required sections
                required_sections = ["VISUAL OBSERVATIONS", "EXPERT SYSTEM CORRELATION", 
                                   "DIAGNOSTIC HYPOTHESIS", "CLINICAL RECOMMENDATIONS"]
                missing = [s for s in required_sections if s not in report_text.upper()]
                
                if missing:
                    print(f"       ⚠️  Missing sections: {missing}. Retrying with emphasis...")
                    # Add emphasis on missing sections for retry
                    messages.append({
                        "role": "assistant",
                        "content": report_text
                    })
                    messages.append({
                        "role": "user",
                        "content": f"Your report is missing these required sections: {missing}. Please regenerate the complete report including ALL required sections."
                    })
                    continue  # Retry
                
                print("       ✅ Report generated with all required sections")
                break  # Success!
                
            except Exception as e:
                last_error = e
                print(f"       ⚠️  Attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)  # Wait before retry
                continue
        
        # If all retries failed
        if report_text is None:
            raise Exception(f"All {max_retries} attempts failed. Last error: {last_error}")

        elapsed = time.time() - t0
        print(f"  [4/4] ✅ Clinical report generated in {elapsed:.1f}s")
        print(f"       📊 Report length: {len(report_text)} characters | ~{len(report_text.split())} words")

        # Cleanup with CUDA check
        del llm, chat_handler
        gc.collect()
        if DEVICE == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        print("  🧹 VRAM flushed - Phase 2 complete")

    except ImportError as e:
        print(f"  ⚠️  llama-cpp-python not installed: {e}")
        report_text = _generate_fallback_report(expert_json)
    except Exception as e:
        print(f"  ⚠️  MedGemma error after {max_retries} attempts: {e}")
        import traceback
        traceback.print_exc()
        report_text = _generate_fallback_report(expert_json)

    report_path = output_dir / "clinical_report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)

    return report_text, parse_cross_modal_verification(report_text)


def parse_cross_modal_verification(report_text):
    """Parse MedGemma report to extract cross-modal verification status.
    
    Analyzes the EXPERT SYSTEM CORRELATION section to determine:
    - Whether visual findings match JSON-reported zones
    - Any discrepancies noted by MedGemma
    - Overall verification confidence
    
    Returns:
        Dict with verification fields
    """
    verification = {
        "visual_findings_match_zones": None,
        "verification_passed": None,
        "discrepancies": [],
        "verification_confidence": None,
        "llm_notes": "",
        "parsed_at": datetime.now().isoformat()
    }
    
    if not report_text:
        verification["llm_notes"] = "No report generated"
        return verification
    
    # Look for Expert System Correlation section
    correlation_section = ""
    sections = report_text.split("##")
    for section in sections:
        if "EXPERT SYSTEM CORRELATION" in section.upper():
            correlation_section = section
            break
    
    if not correlation_section:
        verification["llm_notes"] = "Expert System Correlation section not found"
        return verification
    
    correlation_lower = correlation_section.lower()
    
    # Check for agreement indicators
    agreement_indicators = [
        "agree", "consistent", "confirms", "matches", "correlates",
        "in agreement", "concordant", "aligned"
    ]
    
    disagreement_indicators = [
        "discrepancy", "disagree", "inconsistent", "does not match",
        "contradicts", "discordant", "opposite findings", "cannot confirm",
        "no correlation", "mismatch"
    ]
    
    # Count indicators
    agreement_count = sum(1 for ind in agreement_indicators if ind in correlation_lower)
    disagreement_count = sum(1 for ind in disagreement_indicators if ind in correlation_lower)
    
    # Determine verification status
    if disagreement_count > 0:
        verification["visual_findings_match_zones"] = False
        verification["verification_passed"] = False
        
        # Extract specific discrepancies
        lines = correlation_section.split('\n')
        for line in lines:
            line_lower = line.lower()
            if any(ind in line_lower for ind in disagreement_indicators):
                # Clean up the line and add to discrepancies
                clean_line = line.strip().lstrip('-').lstrip('*').strip()
                if clean_line and len(clean_line) > 10:  # Avoid short fragments
                    verification["discrepancies"].append(clean_line)
        
        verification["verification_confidence"] = "low" if disagreement_count > 2 else "medium"
        
    elif agreement_count > 0:
        verification["visual_findings_match_zones"] = True
        verification["verification_passed"] = True
        verification["verification_confidence"] = "high" if agreement_count > 2 else "medium"
        
    else:
        # Ambiguous - no clear indicators
        verification["visual_findings_match_zones"] = None
        verification["verification_passed"] = None
        verification["verification_confidence"] = "unclear"
    
    # Store correlation section summary
    summary_lines = [line.strip() for line in correlation_section.split('\n') if line.strip() and not line.startswith('#')]
    verification["llm_notes"] = ' '.join(summary_lines[:3])  # First 3 non-empty lines
    
    return verification


def update_who_json_with_verification(expert_json, verification_data, who_json_path):
    """Update WHO-compliant JSON with cross-modal verification results.
    
    Args:
        expert_json: The WHO-compliant JSON dict
        verification_data: Output from parse_cross_modal_verification
        who_json_path: Path to save updated JSON
    """
    if 'cross_modal_verification' not in expert_json:
        expert_json['cross_modal_verification'] = {}
    
    # Update verification fields
    expert_json['cross_modal_verification'].update({
        "visual_findings_match_zones": verification_data["visual_findings_match_zones"],
        "verification_passed": verification_data["verification_passed"],
        "discrepancies": verification_data["discrepancies"],
        "verification_confidence": verification_data["verification_confidence"],
        "llm_correlation_summary": verification_data["llm_notes"],
        "verification_timestamp": verification_data["parsed_at"]
    })
    
    # Update findings with cross-modal status
    if 'findings' in expert_json and 'detailed' in expert_json['findings']:
        for finding in expert_json['findings']['detailed']:
            finding['cross_modal_verified'] = verification_data["verification_passed"]
    
    # Save updated JSON
    with open(who_json_path, "w") as f:
        json.dump(expert_json, f, indent=2)
    
    print(f"  ✅ Cross-modal verification updated in JSON")
    if verification_data["discrepancies"]:
        print(f"     ⚠️  {len(verification_data['discrepancies'])} discrepancies noted")


def _generate_fallback_report(expert_json):
    """Structured report when MedGemma is unavailable."""
    # Handle both WHO-compliant and legacy formats
    is_who_format = 'who_triage' in expert_json
    
    if is_who_format:
        # WHO-compliant format
        cal_tag = "Calibrated" if expert_json.get('model_info', {}).get('calibration_active') else "Uncalibrated"
        timestamp = expert_json.get('timestamp', 'Unknown')
        input_image = expert_json.get('input_image', 'Unknown')
        classification_result = expert_json.get('classification', {}).get('result', 'Unknown')
        severity = expert_json.get('classification', {}).get('severity', 'Unknown')
        cal_prob = expert_json.get('classification', {}).get('calibrated_probability', 0)
        raw_prob = expert_json.get('classification', {}).get('raw_probability', 0)
        uncertainty = expert_json.get('uncertainty', {})
        entropy_conf = uncertainty.get('spatial_entropy', 0)
        anatomical = expert_json.get('anatomical_analysis', {})
        primary_region = anatomical.get('primary_zone', 'Unknown')
        is_salient = anatomical.get('is_salient', False)
        zones = anatomical.get('zones', [])
        who_triage = expert_json.get('who_triage', {})
        priority_code = who_triage.get('priority_code', 'Unknown')
        recommendations = expert_json.get('clinical_recommendations', {})
        immediate_actions = recommendations.get('immediate_actions', ['No specific actions'])
        follow_up_tests = recommendations.get('follow_up_tests', [])
        timeframe = recommendations.get('timeframe', 'Unknown')
        
        quadrant_scores_str = chr(10).join(f"  {z.get('zone_name', 'Unknown')}: {z.get('normalized_score', 0):.4f}" for z in zones)
        
        rec_str = chr(10).join(f"  • {action}" for action in immediate_actions)
        tests_str = chr(10).join(f"  • {test}" for test in follow_up_tests) if follow_up_tests else "  • None specified"
    else:
        # Legacy format (backward compatibility)
        cal_tag = "Calibrated" if expert_json.get('calibrator_active') else "Uncalibrated"
        timestamp = expert_json.get('timestamp', 'Unknown')
        input_image = expert_json.get('input_image', 'Unknown')
        classification_result = expert_json.get('classification', 'Unknown')
        severity = expert_json.get('severity', 'Unknown')
        cal_prob = expert_json.get('calibrated_probability', 0)
        raw_prob = expert_json.get('raw_probability', 0)
        entropy_conf = expert_json.get('entropy_confidence', 0)
        primary_region = expert_json.get('anatomical_region', 'Unknown')
        is_salient = expert_json.get('is_salient', False)
        priority_code = expert_json.get('severity', 'Unknown')
        quadrant_scores = expert_json.get('quadrant_scores', {})
        thresholds = expert_json.get('thresholds', {})
        rec_str = expert_json.get('recommendation', 'No recommendation')
        quadrant_scores_str = chr(10).join(f"  {k}: {v:.4f}" for k, v in quadrant_scores.items())
        tests_str = "  • See recommendations above"
        timeframe = "Unknown"
    
    return f"""
═══════════════════════════════════════════════════════════════════════════
  TB SCREENING REPORT — Expert System Analysis ({cal_tag})
  Generated: {timestamp}
  WHO Priority: {priority_code}
═══════════════════════════════════════════════════════════════════════════

PATIENT IMAGE: {input_image}

CLASSIFICATION:
  Result:              {classification_result}
  Severity:            {severity}
  TB Probability:      {cal_prob:.1%} ({cal_tag})
  Raw Score:           {raw_prob:.1%}
  Spatial Confidence:  {entropy_conf:.4f}

ANATOMICAL ANALYSIS:
  Primary Region:      {primary_region}
  Salient Patches:     {'Present' if is_salient else 'None (clean image)'}

QUADRANT SCORES (anatomically weighted):
{quadrant_scores_str}

IMMEDIATE ACTIONS:
{rec_str}

FOLLOW-UP INVESTIGATIONS:
{tests_str}

TIMEFRAME: {timeframe}

NOTE: This analysis was generated by MedSigLIP-V4 Expert System.
      MedGemma clinical reasoning was unavailable.
      Results should be reviewed by a qualified medical professional.
═══════════════════════════════════════════════════════════════════════════
""".strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  CALIBRATION BUILDER (run once on validation set)
# ═══════════════════════════════════════════════════════════════════════════════
def run_calibration(val_features_dir, val_labels_path):
    """Build Platt calibrator from validation set features.
    
    Expects:
      val_features_dir: directory with .npy embedding files
      val_labels_path: CSV or .npy with labels
    """
    print("═" * 70)
    print("  CALIBRATION: Building Platt Scaler from Validation Data")
    print("═" * 70)
    
    # Load probe
    probe = TBLinearProbe().to(DEVICE)
    ckpt = torch.load(str(PROBE_PATH), weights_only=False, map_location=DEVICE)
    probe.load_state_dict(ckpt["model_state_dict"])
    probe.eval()
    
    # Load validation features + labels
    features = np.load(str(val_features_dir))    # (N, 1152)
    labels = np.load(str(val_labels_path))         # (N,)
    
    # Get raw logits
    with torch.no_grad():
        feat_tensor = torch.tensor(features, dtype=torch.float32).to(DEVICE)
        logits = probe(feat_tensor).cpu().numpy()
    
    # Fit calibrator
    calibrator = build_calibrator(logits, labels, save_path=CALIBRATOR_PATH)
    
    # Verify
    cal_probs = calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
    raw_probs = 1 / (1 + np.exp(-logits))
    
    print(f"  Raw sigmoid — mean(TB): {raw_probs[labels==1].mean():.3f}, mean(Normal): {raw_probs[labels==0].mean():.3f}")
    print(f"  Calibrated   — mean(TB): {cal_probs[labels==1].mean():.3f}, mean(Normal): {cal_probs[labels==0].mean():.3f}")
    print(f"  ✅ Calibrator saved to {CALIBRATOR_PATH}")
    
    return calibrator


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Hades Hellix TB Screening Pipeline v3 — WHO-Compliant + Reasoning-First AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with MedGemma reasoning
  python tb_inference_pipeline.py --image /path/to/xray.png
  
  # Skip LLM reasoning (expert system only)
  python tb_inference_pipeline.py --image /path/to/xray.png --skip-medgemma
  
  # Run calibration on validation set
  python tb_inference_pipeline.py --calibrate --val-features /path/features.npy --val-labels /path/labels.npy
  
  # Specify custom model paths
  python tb_inference_pipeline.py --image /path/to/xray.png --medgemma-path /custom/path.gguf
        """
    )
    parser.add_argument("--image", help="Path to chest X-ray image")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--skip-medgemma", action="store_true")
    parser.add_argument("--medgemma-path", default=None)
    parser.add_argument("--mmproj-path", default=None)
    parser.add_argument("--calibrate", action="store_true", help="Run calibration mode")
    parser.add_argument("--val-features", default=None, help="Validation features .npy")
    parser.add_argument("--val-labels", default=None, help="Validation labels .npy")
    args = parser.parse_args()

    # ─── Calibration Mode ───
    if args.calibrate:
        if not args.val_features or not args.val_labels:
            print("❌ --val-features and --val-labels required for calibration")
            sys.exit(1)
        run_calibration(args.val_features, args.val_labels)
        return

    # ─── Inference Mode ───
    if not args.image:
        print("❌ --image required for inference")
        sys.exit(1)

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"❌ Image not found: {img_path}")
        sys.exit(1)
    
    # Validate input image
    print("  🔍 Validating input image...")
    is_valid, error_msg = validate_input_image(img_path)
    if not is_valid:
        print(f"❌ Image validation failed: {error_msg}")
        sys.exit(1)
    print("  ✅ Image validation passed")

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(f"/mnt/x/medsiglib/results/{timestamp}")
    
    # Check disk space before creating output directory
    parent_dir = output_dir.parent
    has_space, space_msg = check_disk_space(parent_dir, required_mb=1000)  # 1GB required
    if not has_space:
        print(f"❌ {space_msg}")
        sys.exit(1)
    print(f"  💾 {space_msg}")
    
    output_dir.mkdir(parents=True, exist_ok=True)

    print("╔" + "═" * 68 + "╗")
    print("║" + "  HADES HELLIX TB SCREENING PIPELINE v3".center(68) + "║")
    print("║" + "  WHO-Compliant | Reasoning-First | Cross-Modal".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print(f"\n  Input:     {img_path}")
    print(f"  Output:    {output_dir}")
    print(f"  Thresholds: Normal<{THRESH_NORMAL} | Gray {THRESH_NORMAL}–{THRESH_HIGH} | High>{THRESH_HIGH}")
    print(f"  MedGemma:  {'Enabled' if not args.skip_medgemma else 'Skipped'}")

    # ═══ Phase 1 ═══
    who_report, heatmap_path, preprocessed_path, legacy_expert_json, who_json_path = run_expert_analysis(
        img_path, output_dir
    )

    # ═══ Phase 2 ═══
    phase2_start = time.time()
    verification_data = None
    if not args.skip_medgemma:
        report, verification_data = run_medgemma_report(
            img_path, who_report, heatmap_path, output_dir,
            model_path=args.medgemma_path, mmproj_path=args.mmproj_path,
        )
    else:
        report = _generate_fallback_report(who_report)
        with open(output_dir / "clinical_report.txt", "w") as f:
            f.write(report)
    
    # Update processing times in WHO-compliant JSON
    phase2_elapsed = int((time.time() - phase2_start) * 1000)
    who_report['processing_metadata']['phase2_time_ms'] = phase2_elapsed
    who_report['processing_metadata']['total'] = who_report['processing_metadata']['phase1_time_ms'] + phase2_elapsed
    
    # Update cross-modal verification if available
    if verification_data:
        update_who_json_with_verification(who_report, verification_data, who_json_path)
    
    # Re-save updated JSON with correct timing
    with open(who_json_path, "w") as f:
        json.dump(who_report, f, indent=2)
    print(f"  ⏱️  Updated processing times: Phase1={who_report['processing_metadata']['phase1_time_ms']}ms, Phase2={phase2_elapsed}ms, Total={who_report['processing_metadata']['total']}ms")

    # ═══ Final Output ═══
    print("\n" + "═" * 70)
    print("  📋 FINAL OUTPUT")
    print("═" * 70)
    
    # Extract WHO triage info for display
    who_triage = who_report.get('who_triage', {})
    priority_code = who_triage.get('priority_code', 'Unknown')
    priority_score = who_triage.get('priority_score', 0)
    
    # Color code priority
    priority_emoji = {
        'P1-RED': '🔴',
        'P2-YELLOW': '🟡',
        'P3-AMBER': '🟠',
        'P4-GREEN': '🟢'
    }.get(priority_code, '⚪')
    
    print(f"\n  🏥 WHO TRIAGE CLASSIFICATION:")
    print(f"     Priority: {priority_emoji} {priority_code} (Score: {priority_score}/100)")
    print(f"     Category: {who_triage.get('category', 'Unknown')}")
    
    classification = who_report.get('classification', {})
    print(f"\n  📊 CLASSIFICATION:")
    print(f"     Result: {classification.get('result', 'Unknown')}")
    print(f"     Severity: {classification.get('severity', 'Unknown')}")
    print(f"     Probability: {classification.get('calibrated_probability', 0):.1%}")
    
    print(f"\n  📁 OUTPUT FILES:")
    print(f"     📄 WHO-Compliant JSON:  {output_dir / 'expert_analysis.json'}")
    print(f"     📄 Legacy JSON:         {output_dir / 'expert_analysis_legacy.json'}")
    print(f"     🔥 Heatmap Overlay:     {heatmap_path}")
    print(f"     📝 Clinical Report:     {output_dir / 'clinical_report.txt'}")
    print(f"     🖼️  Preprocessed:       {preprocessed_path}")
    
    # Show uncertainty info
    uncertainty = who_report.get('uncertainty', {})
    if uncertainty:
        print(f"\n  ⚖️  UNCERTAINTY METRICS:")
        print(f"     Total Uncertainty: {uncertainty.get('total_uncertainty', 0):.4f}")
        print(f"     Confidence Interval (95%): [{uncertainty.get('confidence_interval_95', [0, 0])[0]:.2%}, {uncertainty.get('confidence_interval_95', [0, 0])[1]:.2%}]")
    
    print("\n" + "─" * 70)
    print("  CLINICAL REPORT:")
    print("─" * 70)
    print(report)
    print("─" * 70)
    print(f"\n✅ Pipeline complete. Outputs saved to: {output_dir}")
    print(f"\n📋 WHO Compliance: Aligned with WHO/2022/TB/1.1 guidelines")


if __name__ == "__main__":
    main()
