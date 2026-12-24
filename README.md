# 🛡️ ThreatLens ML

**Explainable Machine Learning for Network Intrusion Detection — UNSW-NB15**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://github.com/madaniabdelkarim/ThreatLens-ML/actions/workflows/tests.yml/badge.svg)](https://github.com/madaniabdelkarim/ThreatLens-ML/actions/workflows/tests.yml)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b.svg)](https://streamlit.io/)
[![Code style: Carbon](https://img.shields.io/badge/design-IBM%20Carbon-0f62fe.svg)](https://carbondesignsystem.com/)

A reproducible, leakage-free, explainable ML laboratory for network intrusion detection.
Built as an MSc-level portfolio project: clean architecture, honest evaluation, SHAP
explainability, data-drift monitoring, an optional inference API, and a professional
Carbon-inspired dashboard.

> ⚠️ **Disclaimer.** Educational/research project. Model predictions are **statistical
> estimates, not confirmed attacks**. The default experiment runs on **synthetic** data;
> its metrics demonstrate the pipeline and must **not** be presented as real-world
> detection performance. No legal compliance or production certification is claimed.

![Overview](assets/upgrade-01-overview.png)

---

## 📋 Table of contents

- [Why this project is different](#-why-this-project-is-different)
- [Features](#-features)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results (measured, synthetic)](#-results-measured-synthetic)
- [Explainability](#-explainability)
- [Monitoring](#-monitoring)
- [Inference API](#-inference-api)
- [Testing](#-testing)
- [Project structure](#-project-structure)
- [Governance & limitations](#-governance--limitations)
- [French beginner guide](#-french-beginner-guide)
- [Future work](#-future-work)
- [License & citation](#-license--citation)

---

## 🎯 Why this project is different

Many tutorial IDS projects leak data, tune on the test set, or quote invented metrics.
This one is engineered to be **defensible in a technical interview**:

1. **No preprocessing leakage.** The dataset is split **first**; imputation, scaling and
   encoding live inside a `ColumnTransformer` fit **only on the training split**. Dedicated
   statistical tests assert that fitted statistics equal train-only statistics and that
   perturbing the test set never changes the training transform.
2. **Honest split discipline.** Stratified **train / validation / test** (60/20/20).
   Thresholds are chosen on **validation**; the **test set is evaluated exactly once**.
3. **Real, reproducible numbers.** Every metric in this README comes from an executed
   `python train.py` run (seed 42), with bootstrap confidence intervals and dummy baselines.
4. **Synthetic vs real is always labeled.** Provenance (SHA-256, source type, schema) travels
   with every dataset and result. Synthetic results are never dressed up as real performance.
5. **Explainability with limits.** SHAP (Tree/Linear explainers) with additivity checks and an
   explicit "association ≠ causation" stance.
6. **Monitoring honesty.** Detects **data drift** (PSI/KS/missing-rate); does **not** claim to
   detect concept drift without ground truth.

See [`docs/INITIAL_AUDIT.md`](docs/INITIAL_AUDIT.md) for the full audit of the original code
and the corrections applied.

---

## ✨ Features

| Area | What you get |
|---|---|
| **Dataset Explorer** | Load synthetic sample / upload CSV; schema detection (raw-49 & processed-45), validation, provenance |
| **EDA** | Class balance, attack categories, per-class distributions, correlation structure |
| **Model Training** | Logistic Regression, Random Forest, Isolation Forest; configurable hyperparameters; stratified CV |
| **Model Comparison** | Test metrics, ROC & PR curves, confusion matrices, threshold analysis, baselines, bootstrap CIs, error analysis |
| **Prediction Playground** | Manual input, CSV upload, random test samples — all through the fitted pipeline |
| **Explainability** | Global importance, mean-\|SHAP\|, beeswarm summary, local waterfall, additivity check |
| **Monitoring** | PSI / KS / missing-rate drift vs a reference window; configurable alerts; simulated-drift demo |
| **Inference API** | Optional FastAPI service decoupled from the UI |
| **Engineering** | 103 tests (incl. leakage tests), GitHub Actions CI, model bundles + version metadata |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[UNSW-NB15 CSV / synthetic generator] --> B[Load + validate + provenance SHA-256]
    B --> C[Deduplicate]
    C --> D[Stratified split: train / val / test]
    D --> E[ColumnTransformer fit on TRAIN only<br/>median impute + RobustScaler / one-hot]
    E --> F[Train: Logistic Regression · Random Forest · Isolation Forest normals-only]
    F --> G[Stratified CV on train]
    G --> H[Select threshold on VALIDATION]
    H --> I[Evaluate TEST once + baselines + bootstrap CIs]
    I --> J[Error analysis + SHAP]
    J --> K[Model bundle + metadata]
    K --> L[Streamlit dashboard]
    K --> M[FastAPI inference]
    D --> N[Monitoring reference window]
    N --> O[PSI / KS / missing-rate drift]
```

**Module layout** (`src/`): `data` (ingestion/validation/provenance) · `preprocessing`
(leakage-free pipeline) · `features` (row-wise derived features + analysis) · `models`
(training/thresholds/persistence) · `evaluation` (metrics/CIs/baselines/errors) ·
`explainability` (SHAP) · `monitoring` (drift) · `api` (FastAPI) · `ui` (Carbon theme + pages) ·
`config` (single experiment configuration).

---

## 📦 Dataset

### UNSW-NB15 (real)

Created by the **Australian Centre for Cyber Security (ACCS), UNSW Canberra**.
- 49 features (raw partitions) / 45 columns (processed training/testing sets).
- 9 attack families: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms.
- Binary target: Normal (0) vs Attack (1).
- Official page: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>

The loader supports **both** official layouts (raw `UNSW-NB15_*.csv` and processed
`UNSW_NB15_training-set.csv` / `UNSW_NB15_testing-set.csv`), normalises column names and
hex-encoded ports, and **excludes identifiers** (IPs, ports, timestamps) from features.

> The official distribution may require interactive access / a request form. During the
> upgrade audit it could not be downloaded non-interactively from the build machine, so the
> bundled experiment uses synthetic data. Once you obtain the real CSVs, run
> `python train.py --data-path /path/to/UNSW_NB15_training-set.csv` — results are then
> labeled `real` and kept separate from synthetic ones.

### Synthetic sample (bundled)

`data/sample_unsw_nb15.csv` is **synthetic** (generator v2): class-conditional feature
distributions with overlapping tails, per-attack signatures, measurement noise and ~2% label
noise — learnable but not trivially separable. **Not real traffic.**

### Usage conditions

Research/education under UNSW's terms; cite the dataset (see [License & citation](#-license--citation)).
This project does not re-license the dataset. Details: [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md).

---

## 🚀 Installation

**Prerequisites:** Python 3.11+ (tested 3.11/3.12), ~8 GB RAM, CPU-only (no GPU).

```bash
# 1. Clone
git clone https://github.com/madaniabdelkarim/ThreatLens-ML.git
cd ThreatLens-ML

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate
#    Windows PowerShell:
.\.venv\Scripts\Activate.ps1
#    (if scripts are blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)
#    Windows CMD:
.venv\Scripts\activate.bat
#    Linux / macOS:
source .venv/bin/activate

# 4. Install dependencies
python -m pip install -r requirements.txt
```

**Alternative (uv):** `uv venv .venv && uv pip install -r requirements.txt`.

---

## 📖 Usage

### Dashboard (9 pages)

```bash
streamlit run app.py
```

Opens <http://localhost:8501>: Overview · Dataset Explorer · EDA · Model Training ·
Model Comparison · Prediction Playground · Explainability · Model Monitoring · Documentation.

### Reproducible experiment

```bash
python train.py                                   # synthetic demo (10,000 rows, seed 42)
python train.py --data-path real.csv              # real UNSW-NB15
python train.py --n-samples 20000 --rf-estimators 300
```

Writes labeled artifacts to `results/` and a model bundle to `models_saved/`.

### Tests

```bash
python -m pytest tests/ -v
```

### Inference API (optional)

```bash
python train.py                       # create models_saved/ bundle first
uvicorn src.api.app:app --port 8000
# POST http://localhost:8000/predict  {"records":[{...features...}], "model":"random_forest"}
```

---

## 📊 Results (measured, synthetic)

> **Data source: SYNTHETIC** (generator v2, 10,000 rows, seed 42). These numbers demonstrate
> the pipeline; they are **not** real-world detection performance. Reproduce with
> `python train.py`. Full artifacts in [`results/`](results/).

**Protocol:** stratified split train=6,000 / val=2,000 / test=2,000; zero split contamination;
preprocessing fit on train only; thresholds selected on validation (LR 0.50, RF 0.50);
test evaluated once.

### Test-set performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.980 | 0.971 | 0.964 | 0.967 | 0.975 | 0.960 | 0.013 | 0.036 |
| **Random Forest** | 0.979 | 0.977 | 0.955 | 0.966 | 0.976 | 0.971 | 0.010 | 0.045 |
| **Isolation Forest** | 0.910 | 0.813 | 0.917 | 0.862 | 0.963 | 0.943 | 0.094 | 0.083 |

### Uncertainty & context

- **95% bootstrap CI, ROC-AUC** (200 resamples): LR **[0.964, 0.984]**, RF **[0.965, 0.986]**.
- **Stratified 5-fold CV F1 (train):** LR **0.956 ± 0.009**, RF **0.953 ± 0.009**.
- **Dummy baselines (test):** majority-class accuracy 0.692 / F1 0.000; stratified-random
  accuracy 0.571 / F1 0.306. The models clearly beat both.
- **Confusion (test, RF):** TP 588 · FP 14 · TN 1370 · FN 28.

![Model comparison](assets/upgrade-05-comparison.png)

### Why these models?

| Model | Rationale |
|---|---|
| Logistic Regression | Interpretable linear baseline; coefficients show feature effects |
| Random Forest | Non-linear ensemble; impurity importance; robust to outliers |
| Isolation Forest | Unsupervised novelty detection (fit on normals only); no attack labels needed |

---

## 🧠 Explainability

- **Global importance:** RF impurity decrease / LR \|coefficient\|.
- **SHAP:** TreeExplainer (RF) and exact LinearExplainer (LR); mean-\|SHAP\| global view,
  beeswarm summary, and a local waterfall for any test flow.
- **Additivity check:** base value + Σ SHAP ≈ model output (verified numerically).
- **Limits:** association ≠ causation; SHAP explains the model, not the network; computed on a
  capped sample for CPU. See [`docs/MODEL_LIMITATIONS.md`](docs/MODEL_LIMITATIONS.md).

![Explainability](assets/upgrade-07-explainability.png)

---

## 📡 Monitoring

Lightweight, CPU-friendly **data-drift** detection comparing a reference window (training data)
against new observations:

- **PSI** (Population Stability Index) for numeric & categorical features,
- **Kolmogorov–Smirnov** statistic for numeric features,
- **missing-rate** change,
- configurable thresholds (PSI > 0.2, KS > 0.1, missing Δ > 5 pp) and a downloadable JSON report.

> Detects **data drift** only. **Concept drift** (change in P(y\|X)) requires ground-truth labels
> on new data and is **not** claimed. A simulated-drift demo is included for illustration.

![Monitoring](assets/upgrade-08-monitoring.png)

---

## 🔌 Inference API

Optional FastAPI service (`src/api/app.py`) decoupled from the UI:

- `GET /health`, `GET /model/info`, `POST /predict`.
- Loads the saved bundle; every response carries the **data-source label** and a human-review
  disclaimer. Input validation returns clear 422 errors. Tested with `TestClient`.

---

## ✅ Testing

**103 tests**, including a dedicated **leakage suite** (`tests/test_leakage.py`) that verifies
fitted statistics are train-only, test perturbation cannot alter the training transform,
unknown categories map to zeros, identifiers/target never enter features, and CV refits per fold.

```bash
python -m pytest tests/ -v
python -m pytest tests/test_leakage.py -v      # leakage guarantees
```

CI (GitHub Actions) runs the suite on Python 3.11/3.12 plus a smoke experiment.

---

## 📁 Project structure

```
ThreatLens-ML/
├── app.py                     # Streamlit entry point (9 pages)
├── train.py                   # Reproducible experiment orchestrator
├── requirements.txt
├── README.md
├── LEARN_THREATLENS_FR.md     # French beginner guide + interview Q&A
├── LICENSE                    # MIT
├── .streamlit/config.toml     # Carbon light theme
├── .github/workflows/tests.yml
├── src/
│   ├── config.py              # ExperimentConfig (single source of truth)
│   ├── data/loader.py         # ingestion, validation, provenance, synthetic generator
│   ├── preprocessing/preprocessor.py   # split-first, train-only ColumnTransformer
│   ├── features/feature_engineering.py # row-wise derived features + analysis
│   ├── models/trainer.py      # training, thresholds, bundles, metadata
│   ├── evaluation/metrics.py  # metrics, CIs, baselines, threshold & error analysis
│   ├── explainability/explainer.py     # SHAP (Tree/Linear) + importance
│   ├── monitoring/drift.py    # PSI / KS / missing-rate drift
│   ├── api/app.py             # optional FastAPI inference
│   └── ui/                    # theme, state, pages (data + ml)
├── tests/                     # 103 tests incl. leakage, monitoring, SHAP, API, integration
├── docs/                      # audit, governance, legal, limitations
├── data/sample_unsw_nb15.csv  # synthetic sample (committed)
├── assets/                    # dashboard screenshots
├── results/                   # experiment artifacts (metrics, metadata, provenance)
└── models_saved/              # model bundle + monitoring reference (binaries gitignored)
```

---

## ⚖️ Governance & limitations

- [`docs/AI_GOVERNANCE.md`](docs/AI_GOVERNANCE.md) — human oversight, prohibited uses (no employee
  monitoring, no automatic punitive decisions, no unapproved external transfer).
- [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md) — provenance, minimization, licensing.
- [`docs/LEGAL_REFERENCES.md`](docs/LEGAL_REFERENCES.md) — EU AI Act, GDPR, UNSW-NB15 (authoritative links).
- [`docs/MODEL_LIMITATIONS.md`](docs/MODEL_LIMITATIONS.md) — data, method, explainability, monitoring limits.
- [`docs/INITIAL_AUDIT.md`](docs/INITIAL_AUDIT.md) — full audit of the original code + fixes.

**No legal compliance or production certification is claimed.**

---

## 🇫🇷 French beginner guide

[`LEARN_THREATLENS_FR.md`](LEARN_THREATLENS_FR.md) — un guide complet en français simple
(terms techniques en anglais) : détection d'intrusion, UNSW-NB15, preprocessing, leakage,
les trois modèles, métriques, SHAP, drift, et des **questions d'entretien avec réponses**.

---

## 🔮 Future work

- Evaluate on the **real** UNSW-NB15 sets; report real results separately.
- Multi-class attack attribution; calibrated probabilities; cost-sensitive thresholds.
- Cross-dataset / temporal validation for generalization & drift.
- Adversarial robustness; streaming inference; authenticated deployment.
- Experiment tracking (e.g. MLflow) if it stays practical on 8 GB RAM.

---

## 📄 License & citation

Code: **MIT** — see [LICENSE](LICENSE). The **UNSW-NB15 dataset** has its own terms; comply and cite:

> N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection
> systems (UNSW-NB15 network data set)," *2015 Military Communications and Information Systems
> Conference (MilCIS)*, IEEE, 2015, pp. 1–6. doi: 10.1109/MilCIS.2015.7348942.

**Acknowledgments:** UNSW ACCS (dataset) · scikit-learn · SHAP · Streamlit · Plotly · IBM Carbon (design inspiration).

---

**Built for MSc Cybersecurity & Data Science — reproducible, explainable, honest.**
