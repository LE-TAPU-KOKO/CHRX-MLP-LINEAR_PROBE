# Hades Hellix TB Screening Pipeline

> WHO-Compliant AI-Powered Tuberculosis Detection from Chest X-Rays

A state-of-the-art medical AI system for automated tuberculosis (TB) screening combining deep learning-based feature extraction with clinical-grade reasoning to provide WHO-compliant screening reports.

## Features

- **WHO-Compliant Classification**: 4-tier triage system (P1-RED to P4-GREEN)
- **Dual-Phase Architecture**: MedSigLIP feature extraction + MedGemma clinical reasoning
- **Test-Time Augmentation (TTA)**: 8-view augmentation for robust predictions
- **Platt Scaling Calibration**: Calibrated probability outputs
- **Attention Visualization**: L2-norm heatmap generation
- **Cross-Modal Verification**: LLM validates AI findings against visual evidence
- **Uncertainty Quantification**: Epistemic + aleatoric uncertainty metrics

## Architecture

### Phase 1: Expert Vision Analysis
- **MedSigLIP**: Medical vision-language pre-trained model (`google/medsiglip-448`)
- **Linear Probe V4**: Calibrated 2-layer MLP classification head (1152 → 512 → 1)
- **8-View TTA**: Test-time augmentation for robustness
- **Attention Rollout**: L2-norm heatmap generation

### Phase 2: Clinical Reasoning (Optional)
- **MedGemma 4B-IT**: Google's medical multimodal model
- **Reasoning-First Prompt**: Structured clinical analysis
- **WHO-Aligned Recommendations**: Clinical guidelines integration

## Project Structure

```
src/
├── training/                    # Model training scripts
│   ├── train_linear_probe.py    # Main linear probe trainer
│   ├── domain_adapt_v3.py       # Domain adaptation v3
│   ├── domain_adapt_v4.py       # Domain adaptation v4 (TTA-augmented few-shot)
│   ├── refine_test_accuracy.py  # TTA + few-shot refinement
│   └── advanced_domain_adapt.py # Advanced adaptation techniques
│
├── inference/                   # Inference pipeline
│   ├── tb_inference_pipeline.py # Main inference script
│   ├── attention_rollout.py     # Heatmap generation
│   └── who_compliant_json.py    # WHO-compliant JSON output
│
├── features/                    # Feature extraction
│   ├── extract_features.py      # MedSigLIP embedding extraction
│   └── build_calibrator.py      # Platt scaling calibrator
│
├── data/                        # Data processing
│   ├── organize_dataset.py      # Dataset organization pipeline
│   ├── preprocess_dataset.py    # CLAHE preprocessing
│   └── download_nih_montgomery.py # NIH Montgomery downloader
│
└── evaluation/                  # Model evaluation
    └── evaluate_zeroshot.py     # Zero-shot evaluation
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.inference.tb_inference_pipeline import TBInferencePipeline

pipeline = TBInferencePipeline()
result = pipeline.run("path/to/chest_xray.png")
print(result["who_triage"])  # P1-RED, P2-YELLOW, P3-AMBER, P4-GREEN
```

## WHO Triage Classification

| Priority | Code | Score | Action |
|----------|------|-------|--------|
| Critical | P1-RED | 95 | Immediate action (< 24h) |
| High | P2-YELLOW | 75 | Urgent review (24-48h) |
| Moderate | P3-AMBER | 50 | Standard workflow |
| Low | P4-GREEN | 25 | Routine screening |

## Model Card

- **Base Model**: `google/medsiglip-448`
- **Classification Head**: 2-layer MLP (1152 → 512 → 1)
- **Input Size**: 448 × 448 (CLAHE + Z-score normalized)
- **Output**: Calibrated TB probability + WHO triage

## Training Datasets

This model was trained on publicly available TB chest X-ray datasets. **Datasets are NOT included in this repository** - please download from original sources and cite accordingly.

### Chest X-Ray Datasets

| Dataset | Source | Citation |
|---------|--------|----------|
| **ICMR TB Portal** | Indian Council of Medical Research | [ICMR TB Portal](https://tbportal.icmr.gov.in/) |
| **TBX11K** | Society AI | [GitHub](https://github.com/societyai/tbx11k) - Jaeger et al. |
| **Kaggle TB Chest X-ray** | Kaggle | [Dataset](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) |
| **NIH Montgomery** | NIH LHNCBC | [NIH LHNCBC](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/) |

### Test Images

Test images used for evaluation can be obtained from:
- NIH Montgomery County CXR Set (138 images)
- ICMR TB Portal validation sets

### Base Models

| Model | Source | License |
|-------|--------|---------|
| **MedSigLIP** | `google/medsiglip-448` | Apache 2.0 |
| **MedGemma** | Google Medical AI | Google Terms |

## Preprocessing Pipeline

1. **DICOM → PNG Conversion**: Handle windowing, photometric interpretation
2. **CLAHE Enhancement**: `clipLimit=2.0`, `tileGridSize=(8,8)`
3. **Resize**: 448 × 448 with INTER_AREA interpolation
4. **Z-Score Normalization**: Per-image normalization for cross-domain stability

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{hades_hellix_tb_2026,
  title={Hades Hellix TB Screening Pipeline},
  author={Hades Hellix Team},
  year={2026},
  version={4.0.0},
  note={WHO-Compliant AI-Powered Tuberculosis Screening}
}
```

## License

MIT License - See [LICENSE](LICENSE)

## Disclaimer

This software is for research purposes only. It is NOT approved for clinical use. Always consult qualified medical professionals for diagnosis and treatment decisions.

## Acknowledgments

- **MedSigLIP**: Google's Medical Vision-Language Pre-training
- **MedGemma**: Google's Medical Multimodal Model
- **WHO Guidelines**: Consolidated guidelines on tuberculosis (2022)
- Dataset contributors: ICMR, TBX11K, Kaggle community, NIH LHNCBC
