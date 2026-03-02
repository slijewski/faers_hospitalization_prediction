# 🏥 Adverse Event Hospitalization Prediction (FDA FAERS)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Data: openFDA](https://img.shields.io/badge/Data-openFDA-0071BC.svg)](https://open.fda.gov/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)

## Overview

This project uses **machine learning** to predict whether an FDA adverse event report will result in **hospitalization**, based on patient demographics, drug characteristics, and report metadata extracted from the FDA Adverse Event Reporting System (FAERS).

**Research Question:**
> *Can we predict which adverse event reports will result in hospitalization using patient, drug, and report-level features?*

## 🧬 Scientific Background

The FDA FAERS database receives over **2 million adverse event reports annually**. Identifying cases likely to result in hospitalization early could help prioritize safety reviews. However, the spontaneous reporting nature of FAERS introduces significant challenges:

- **Class imbalance** — only a fraction of reports involve hospitalization
- **Missing data** — voluntary reporting leads to incomplete records
- **Confounding** — sicker patients take more drugs and are more likely to be hospitalized

This project addresses these challenges using modern ML techniques including SMOTE resampling, class-weighted models, and SHAP explainability.

## 🛠️ Methods and Technologies

### Data Collection

Individual adverse event reports are collected from the **openFDA Drug Event API** across four major therapeutic categories:

| Drug Class | Example Drugs | Purpose |
|---|---|---|
| **Antidepressants** | fluoxetine, sertraline, venlafaxine, bupropion | CNS agents |
| **Antihypertensives** | lisinopril, losartan, amlodipine, metoprolol | Cardiovascular |
| **Analgesics** | ibuprofen, oxycodone, acetaminophen, celecoxib | Pain management |
| **Antibiotics** | amoxicillin, azithromycin, ciprofloxacin | Anti-infectives |

### Feature Engineering

| Category | Features | Rationale |
|---|---|---|
| **Demographics** | Age (grouped), Sex, Weight | Older/heavier patients may have different risk profiles |
| **Polypharmacy** | N drugs, suspect ratio, polypharmacy flag | ≥5 concurrent drugs is a known hospitalization risk factor |
| **Reaction Severity** | N reactions, fatal outcome flag | More reactions suggest more severe clinical presentation |
| **Drug Info** | Route, therapeutic class | IV drugs may indicate more acute conditions |
| **Report Quality** | Reporter type, HCP flag | Physician reports may capture more severe cases |

> [!IMPORTANT]
> **Data Leakage Prevention:** Seriousness sub-flags (death, life-threatening, disability) are excluded from features, as they are co-determined with the hospitalization target and would cause information leakage.

### Model Comparison

| Model | Strengths | Imbalance Handling |
|---|---|---|
| **Logistic Regression** | Interpretable coefficients, baseline | `class_weight='balanced'` |
| **Random Forest** | Robust to outliers, feature importance | `class_weight='balanced'` |
| **XGBoost** | Best overall performance, handles sparse data | `scale_pos_weight` + SMOTE |

### Explainability (SHAP)

**SHAP (SHapley Additive exPlanations)** values provide theoretically-grounded feature attributions for each prediction:

- **Global** — which features matter most across all predictions (summary plot)
- **Local** — why a specific prediction was made (waterfall plot in the app)

## 🖥️ Interactive Dashboard

The Streamlit application offers three views:

1. **Overview** — Research context and methodology
2. **Predict Risk** — Enter patient/drug parameters → get real-time risk prediction with SHAP explanation
3. **Model Performance** — ROC curves, PR curves, confusion matrices, feature importance

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- Internet connection (for data collection only)

### Installation

1. Navigate to the project directory:

   ```bash
   cd faers_hospitalization_prediction
   ```

2. Install dependencies:

   ```bash
   # Using uv (recommended)
   uv sync

   # Or using pip
   pip install -r requirements.txt
   ```

### Usage

### Usage

Run the pipeline in order:

1. **Collect data** from openFDA API (~10-15 minutes):
   ```bash
   # Using uv (recommended)
   uv run 01_data_collection.py

   # Or using python directly
   python 01_data_collection.py
   ```

2. **Engineer ML features**:
   ```bash
   # Using uv (recommended)
   uv run 02_feature_engineering.py

   # Or using python directly
   python 02_feature_engineering.py
   ```

3. **Train and evaluate models**:
   ```bash
   # Using uv (recommended)
   uv run 03_model_training.py

   # Or using python directly
   python 03_model_training.py
   ```

4. **Launch prediction dashboard**:
   ```bash
   # Using uv (recommended)
   uv run streamlit run app.py

   # Or using streamlit directly
   streamlit run app.py
   ```

## 📁 Repository Structure

```text
├── .python-version           # Python version pin (uv)
├── 01_data_collection.py      # openFDA API data extraction (26 drugs)
├── 02_feature_engineering.py   # Feature pipeline with domain knowledge
├── 03_model_training.py        # Model training, evaluation, SHAP
├── app.py                      # Streamlit prediction dashboard
├── requirements.txt            # Python dependencies
├── uv.lock                   # Lockfile for reproducible environment
├── data/                       # Raw and processed data (generated)
│   ├── faers_reports_raw.csv
│   ├── faers_features.csv
│   └── feature_summary.csv
├── models/                     # Trained model artifacts (generated)
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── feature_names.json
├── outputs/                    # Figures and metrics (generated)
│   ├── model_metrics.csv
│   ├── 00_data_distribution.png
│   ├── 01_roc_curves.png
│   ├── 02_precision_recall.png
│   ├── 03_confusion_matrix.png
│   ├── 04_feature_importance.png
│   └── 05_shap_summary.png
└── README.md
```

## ⚠️ Limitations

- **Spontaneous reporting bias** — FAERS data is subject to underreporting and cannot estimate true incidence rates
- **No temporal information** — we cannot model time-to-event or treatment duration
- **Feature simplification** — reaction terms are counted but not semantically encoded (future work: NLP embeddings)
- **External validity** — model trained on FDA data may not generalize to other reporting systems (e.g., EudraVigilance)

## 📚 References

1. FDA. (2018). FDA Adverse Event Reporting System (FAERS). [fda.gov](https://www.fda.gov/drugs/surveillance/fda-adverse-event-reporting-system-faers)
2. Lundberg, S.M., & Lee, S.I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*, 30.
3. Chawla, N.V., et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *JAIR*, 16, 321–357.
4. Sakaeda, T., et al. (2013). Data Mining of the Public Version of the FDA Adverse Event Reporting System. *Int. J. Med. Sci.*, 10(7), 796–803.

## 📜 Disclaimer

> **CLINICAL DISCLAIMER:** This project is designed for **educational and research purposes only**. The predictive models are built on spontaneous reporting data with inherent biases and limitations. Results **must not** be used for clinical decision-making, patient triage, or pharmacotherapy guidance. Always consult qualified healthcare professionals for medical decisions.

---

## 👨‍🔬Author

Sebastian Lijewski
PhD in Pharmaceutical Sciences
