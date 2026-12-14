# NVST-Apex & Zenith: Normotensive Baselines and Vascular Allostatic Load Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Track: Domain Application](https://img.shields.io/badge/Track-Computational%20Pathology%20Domain-1D6FA5.svg)](docs/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **Project Architecture vs. Domain Mapping**: This repository represents the **Computational Pathology Domain Application** track of the NVST framework, applying unsupervised statistical allostasis modeling (`NVST-Apex` and `NVST-Zenith`) to the multi-center CUBS carotid ultrasound cohort while strictly excluding blood pressure from distance inputs to break analytical circularity. For the core deep neural transformer architectures, see [carotid-ultrasound-deep-fusion](https://github.com/Runtime-Slayers/carotid-ultrasound-deep-fusion).

---

## Domain Pipeline Overview

1. **`NVST_Apex_Normality_Baseline.ipynb`**: Lightweight multimodal baseline with 5 handcrafted vascular biomarkers (`HandcraftedEngine`) and PCA-regularized normotensive Mahalanobis deviation scoring.
2. **`NVST_Zenith_Bilateral_Anomaly_Detector.ipynb`**: Full 20-feature (`10` geometric + `10` GLCM/intensity texture) bilateral carotid extractor (`AdvancedVascularExtractor`) paired with 9 non-circular clinical biomarkers (`BMI`, `Glucose`, `Tchol`, `HDL`, `LDL`, `Trigl`, `Creat`, `Apoa1`, `ApoB`) and normotensive-calibrated FastMCD/LedoitWolf covariance estimation.

---

## Key Code Rectifications Applied
- **Fixed `NVST-Apex` $N \le 96 < p=256$ Covariance Singularity**: Added normotensive-only (`Hypertension == 0`) filtering, `StandardScaler` + `PCA` (`n_components <= 16`), and lightweight warm-up training so `MinCovDet` no longer falls back silently to `np.eye(256)`.
- **Fixed BGR vs. RGB & Frangi Scaling Mismatches**: Unified `BGR2RGB` conversion across both baseline construction and patient inference, and normalized grayscale to `[0.0, 1.0]` float before `skimage.filters.frangi()`.
- **Separated 20-D Imaging vs. 29-D Joint Covariances**: Eliminated zero-filled clinical distortion in image-only mode by maintaining a dedicated standardized 20-D marginal image covariance alongside the 29-D joint covariance.
- **Fixed Tortuosity, Fractal Log-Zero, & Center Bias**: Replaced sorted row-index `np.diff` tortuosity with gradient-angle dispersion, removed the `i > 400` cutoff that skipped Pisa subjects, clamped `sqrt(max(0.0, d^2))`, and replaced arbitrary thresholds with theoretical $\chi^2_{p, 0.99}$ cutoffs.

---

## Stage-by-Stage Technical Documentation (`docs/`)

| Stage | PDF Document | Scope |
|---|---|---|
| **Stage 01** | [Stage_01_CUBS_Physical_Calibration_and_Healthy_Cohort_Grounding.pdf](docs/Stage_01_CUBS_Physical_Calibration_and_Healthy_Cohort_Grounding.pdf) | Zero-BP circularity, normotensive baseline cohort, CUBS CSV/CF grounding |
| **Stage 02** | [Stage_02_20_Channel_Vascular_Morphological_and_Texture_Extraction.pdf](docs/Stage_02_20_Channel_Vascular_Morphological_and_Texture_Extraction.pdf) | 10 geometric + 10 GLCM texture features, RGB & Frangi scaling fixes |
| **Stage 03** | [Stage_03_Robust_FastMCD_Normality_Baseline_and_Mahalanobis_Allostasis.pdf](docs/Stage_03_Robust_FastMCD_Normality_Baseline_and_Mahalanobis_Allostasis.pdf) | PCA+MCD regularization, 20-D vs 29-D covariance separation, $\chi^2$ cutoffs |
| **Stage 04** | [Stage_04_Bilateral_Symmetry_Diagnostics_and_Clinical_Report_Interpretation.pdf](docs/Stage_04_Bilateral_Symmetry_Diagnostics_and_Clinical_Report_Interpretation.pdf) | Standardized bilateral asymmetry (`L` vs `R`), feature deviation flags |

---

## Installation & Execution

```bash
pip install -r requirements.txt
```

Configure `NVST_CSV_PATH` and `NVST_IMG_DIR` (or place CUBS data under `./DATASET_CUBS/`). Without local data, scripts execute a verified synthetic `DEMO_MODE` smoke check.

## License
Licensed under the **MIT License** — see [LICENSE](LICENSE) and [SECURITY.md](SECURITY.md).
