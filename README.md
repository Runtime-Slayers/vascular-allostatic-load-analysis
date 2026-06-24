# NVST-Apex & Zenith: Robust Normality Baselines and Allostatic Load Analysis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)

This repository implements the statistical and feature extraction modules of the **Neuro-Vascular Symbiotic Transformer (NVST)** framework, specifically:
1. **NVST-Apex**: Establishes a robust healthy control baseline in feature space, enabling automated anomaly detection via Mahalanobis distance.
2. **NVST-Zenith**: Extracts a comprehensive 20-feature profile (10 geometric, 10 texture) from bilateral carotid ultrasound scans and fits a Minimum Covariance Determinant (MCD) estimator to identify unilateral remodeling and structural-metabolic mismatch.

Unlike direct classification approaches, these models establish **what is normal** using healthy control cohorts and evaluate how far a patient deviates (their Allostatic Load).

---

## 🔬 Core Algorithms & Mathematical Foundations

### 1. Handcrafted Vascular Feature Extraction (20 Channels)
Each ultrasound image is processed using Frangi vesselness filters, gray-level co-occurrence matrices (GLCM), and contours to extract:
* **Geometric Descriptors**: Vessel Density, Fractal Dimension, Tortuosity Index, Perimeter-to-Area Ratio, Convex Hull Solidity, Euler Characteristic, Mean Vessel Width, Intensity Flux, Canny Edge Density, and Connected Component Count.
* **Texture Descriptors**: GLCM Contrast, GLCM Homogeneity, GLCM Energy, GLCM Correlation, GLCM Angular Second Moment (ASM), Histogram Entropy, intensity Skewness, intensity Kurtosis, mean, and standard deviation.

### 2. Robust Baseline Estimation (MinCovDet)
To prevent outlier skew from undiagnosed individuals in a "healthy" cohort, the system uses the **Minimum Covariance Determinant (MCD)** estimator. It fits a robust location vector $\hat{\mu}$ and covariance matrix $\hat{\Sigma}$ on the $N$-sample training set:
$$\hat{\mu}_{MCD}, \hat{\Sigma}_{MCD} = \text{MCD}(X_{healthy})$$

### 3. Allostatic Gap / Anomaly Deviation
A patient's combined visual-tabular feature vector $x$ is compared to the MCD normality baseline using the **Mahalanobis Distance ($D_M$)**:
$$D_M(x) = \sqrt{(x - \hat{\mu})^T \hat{\Sigma}^{-1} (x - \hat{\mu})}$$
* **$D_M < \text{Threshold}$**: Normal adaptive state.
* **$D_M \ge \text{Threshold}$**: Elevated Allostatic Load (vascular damage or metabolic mismatch).

---

## 📁 Repository Structure

```
.
├── LICENSE
├── README.md
├── requirements.txt
├── NVST_Apex_Normality_Baseline.ipynb
└── NVST_Zenith_Bilateral_Anomaly_Detector.ipynb
```

---

## 🛠️ Setup & Configuration

Install the required scientific packages:
```bash
pip install -r requirements.txt
```

### Dataset Structure
The scripts expect access to the **ClinicalDatabase-CUBS.csv** and raw TIFF images under:
```
.
├── ClinicalDatabase-CUBS.csv
└── IMAGES/
    ├── clin_0001_L.tiff
    ├── clin_0001_R.tiff
    └── ...
```

---

## 🚀 Execution

- **`NVST_Apex_Normality_Baseline.ipynb`**: Fuses image embeddings, extracts a healthy cluster, fits the covariance matrix, and evaluates patients dynamically.
- **`NVST_Zenith_Bilateral_Anomaly_Detector.ipynb`**: Performs bilateral symmetry comparisons (calculating $L \approx R$ scaling laws) and outputs diagnostic reports comparing left and right carotid arteries.

---

## 📄 References & Citation
For clinical context and dataset usage, please cite:
```text
Meiburger, Kristen M. et al, "Carotid Ultrasound Boundary Study (CUBS): an open multi-center analysis of computerized intima-media thickness measurement systems and their clinical impact", Ultrasound in Medicine and Biology, 2021.
```

## ⚖️ License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
