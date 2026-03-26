# Confidence-Aware Ensemble Classification of AVF Stenosis from Phonoangiography

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> **A Multi-View Deep Learning Approach with Hybrid Confidence Estimation for Selective Prediction**

This repository contains the complete analysis pipeline for the paper:

> Lin, C.-W. (2026). Confidence-Aware Ensemble Classification of Arteriovenous Fistula Stenosis from Phonoangiography: A Multi-View Deep Learning Approach with Hybrid Confidence Estimation. *Biomedical Signal Processing and Control* (submitted).

## Key Contributions

1. **First selective prediction framework** for AVF phonoangiography — the system knows when to abstain
2. **Hybrid confidence** combining model probability with patient-level spectral delta (AUARC = 0.764, p < 0.001 vs model-only)
3. **Multi-view ensemble** spanning hand-crafted features, raw waveform (1D CNN), and mel-spectrogram (ResNet18)
4. **Three-zone clinical triage**: auto-classify (80.8%) / review (64.5%) / refer (59.7%)
5. **Discontinuous bruit subgroup**: 95.9% accuracy at 20% coverage

## Pipeline Overview

```
WAV Audio Files (4 kHz)
    │
    ├── Signal Quality Index (SQI)
    │   ├── SNR (≥ 5 dB)
    │   ├── Periodicity (≥ 0.08)
    │   └── RMS Energy (≥ 0.001)
    │
    ├── Beat Segmentation
    │   ├── Bandpass 25-200 Hz (peak detection only)
    │   ├── Hilbert envelope → systolic peak detection
    │   └── 500 ms fixed windows (unfiltered signal)
    │
    ├── Multi-View Feature Extraction
    │   ├── 14 hand-crafted spectral features
    │   ├── Raw waveform (2,001 samples)
    │   └── Log-mel spectrogram (128 mels, 224×224)
    │
    ├── 4-Model Ensemble
    │   ├── Logistic Regression (features)
    │   ├── Gradient Boosting (features)
    │   ├── CNN1D × 3 seeds (waveform)
    │   └── ResNet18 (mel-spectrogram)
    │
    ├── Hybrid Confidence
    │   ├── c_model = |p_ensemble - 0.5| × 2
    │   ├── δ_spectral = Σ|PSD_pre - PSD_post|
    │   └── c_hybrid = c_model × δ_spectral (normalized)
    │
    └── Selective Prediction
        ├── Coverage-accuracy curve
        ├── AUARC metric
        └── Three-zone clinical triage (A/B/C)
```

## Results Summary

| Metric | Value |
|--------|-------|
| Overall accuracy (100% coverage) | 68.8% (95% CI: 67.0–70.7%) |
| **Top 20% coverage (hybrid)** | **89.8%** (Sen 92.8%, Spe 87.8%) |
| **AUARC (hybrid)** | **0.764** (p < 0.001 vs model-only) |
| Discontinuous top 20% | **95.9%** |
| Calibration (ECE) | 0.063 |
| Patients | 37 (LOPO-CV) |
| Beats | 2,449 |

## Repository Structure

```
avf-selective-prediction/
├── README.md
├── LICENSE
├── requirements.txt
├── shared/                          # Core modules
│   ├── sqi/
│   │   └── metrics.py               # Signal Quality Index (SNR, periodicity, etc.)
│   ├── segmentation/
│   │   └── beat_segmenter.py         # Beat detection and extraction
│   └── data/
│       └── patient_mapping.py        # Patient ID mappings
├── scripts/                         # Analysis pipeline
│   ├── run_sqi_analysis.py           # Phase 1: SQI on all WAV files
│   ├── run_beat_segmentation.py      # Phase 2: Beat extraction
│   ├── run_ensemble_hybrid.py        # Phase 3: 4-model ensemble + hybrid confidence
│   ├── run_final_stats.py            # Statistical tests (bootstrap, McNemar, calibration)
│   ├── run_selective_prediction.py   # Selective prediction analysis
│   ├── analyze_errors.py             # Patient-level error analysis
│   ├── analyze_refined.py            # Spectral delta zone analysis
│   └── generate_figures.py           # Publication figures
└── results/
    ├── final_stats/
    │   └── final_stats.json          # All statistical results
    └── figures/                      # Publication-ready figures (PDF + PNG)
        ├── fig1_coverage_accuracy.*
        ├── fig2_confusion_matrix.*
        ├── fig3_calibration.*
        ├── fig4_ablation.*
        ├── fig5_patient_accuracy.*
        └── fig6_model_comparison.*
```

## Installation

```bash
git clone https://github.com/[username]/avf-selective-prediction.git
cd avf-selective-prediction
pip install -r requirements.txt
```

## Usage

### 1. Signal Quality Assessment
```bash
python scripts/run_sqi_analysis.py
```
Computes SNR, periodicity, RMS, and spectral entropy for all WAV files. Outputs `results/sqi/sqi_per_file.csv`.

### 2. Beat Segmentation
```bash
python scripts/run_beat_segmentation.py
```
Extracts 500 ms cardiac-cycle beats from SQI-passed recordings. Outputs `results/beats/*.npz`.

### 3. Ensemble + Hybrid Confidence (Full Experiment)
```bash
# Full 37-fold LOO (requires GPU, ~45 min on NVIDIA L40S)
python scripts/run_ensemble_hybrid.py

# Or: final statistical analysis (if ensemble results already exist)
python scripts/run_final_stats.py
```

### 4. Generate Figures
```bash
python scripts/generate_figures.py
```

## Data Availability

Raw acoustic data cannot be shared due to patient privacy regulations but are available from the corresponding author upon reasonable request and IRB approval from National Cheng Kung University Hospital.

## Citation

If you use this code, please cite:

```bibtex
@article{lin2026confidence,
  title={Confidence-Aware Ensemble Classification of Arteriovenous Fistula Stenosis from Phonoangiography: A Multi-View Deep Learning Approach with Hybrid Confidence Estimation},
  author={Lin, Che-Wei},
  journal={Biomedical Signal Processing and Control},
  year={2026},
  note={Submitted}
}
```

## Contact

**Che-Wei Lin, Ph.D.**
Department of Biomedical Engineering, National Cheng Kung University
Email: lincw@mail.ncku.edu.tw
