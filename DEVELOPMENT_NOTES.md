# Development Notes — ThreatLens ML

Concepts and methodology behind each module. Companion to the French guide
[`LEARN_THREATLENS_FR.md`](LEARN_THREATLENS_FR.md) and the audit
[`docs/INITIAL_AUDIT.md`](docs/INITIAL_AUDIT.md).

---

## 1. Data layer (`src/data/loader.py`)

- Loads official UNSW-NB15 layouts (raw 49-col, processed 45-col) and normalises names/hex ports.
- Validates schema, types, missing values, duplicates, label/`attack_cat` consistency, imbalance.
- Records **provenance**: source type (`real`/`synthetic`/`external`), SHA-256, counts, timestamp.
- **Synthetic generator v2**: class-conditional distributions with overlapping tails + per-attack
  signatures + measurement noise + ~2% label noise. Uses a **local** RNG. Learnable, not trivial.
- Identifiers (IPs, ports, timestamps, ids) are excluded from features.

## 2. Preprocessing (`src/preprocessing/preprocessor.py`)

**Split-first, train-only fitting** (fixes the audited pre-split imputation leak):
1. Remove duplicates **before** splitting.
2. Stratified **train/val/test** (60/20/20).
3. `ColumnTransformer` fit on **train only**: median impute + RobustScaler (numeric),
   mode impute + OneHotEncoder `handle_unknown='ignore'` (categorical).
4. Derived features are **row-wise** (no cross-row statistics) → leakage-safe.
5. `check_split_contamination` verifies zero identical rows shared across splits.

`get_fitted_statistics()` exposes imputer/scaler/encoder statistics for the leakage tests.

## 3. Features (`src/features/feature_engineering.py`)

- Row-wise derived features: `byte_ratio`, `pkt_ratio`, `bytes_per_pkt`, `dur_per_pkt`.
- `FeatureAnalyzer`: RF impurity importance + mutual information (fit on train only).

## 4. Models (`src/models/trainer.py`)

- **Logistic Regression**: `alpha` (=1/C, sklearn ≥1.10), `class_weight='balanced'`, interpretable baseline.
- **Random Forest**: non-linear ensemble, impurity importance, `class_weight='balanced'`.
- **Isolation Forest**: fit on **normal rows only**; scored via `decision_function` (anomaly score).
- Stratified **CV on train**; **threshold selected on validation**; test evaluated once.
- **Bundles**: preprocessor + models + thresholds + feature names + config + provenance, with
  per-model metadata sidecars (versions, seed, timestamp, threshold).

## 5. Evaluation (`src/evaluation/metrics.py`)

- Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, FPR/FNR.
- **Bootstrap CIs**, **dummy baselines** (majority, stratified), **threshold analysis**,
  **error analysis** (FP/FN feature profiles + most-confident mistakes).
- Every result records its `split` (train/val/test) so numbers are never confused.

## 6. Explainability (`src/explainability/explainer.py`)

- Global importance (RF impurity / LR |coef|) + SHAP.
- **TreeExplainer** (RF) and exact **LinearExplainer** (LR); handles shap ≥0.45 output shapes.
- Mean-|SHAP| global, beeswarm summary data, local waterfall, **additivity check**.
- Explicit "association ≠ causation; explains the model, not the network".

## 7. Monitoring (`src/monitoring/drift.py`)

- **Data drift** via PSI (numeric+categorical), KS (numeric), missing-rate change.
- Configurable thresholds; JSON report; simulated-drift helper for demos.
- Does **not** claim concept-drift detection (needs ground truth).

## 8. API (`src/api/app.py`) & UI (`src/ui/`)

- Optional **FastAPI** inference (`/health`, `/model/info`, `/predict`) decoupled from the UI;
  every response carries the data-source label + human-review disclaimer.
- **Streamlit** Carbon-inspired light theme, 9 pages; SHAP cached in session state; working
  Prediction Playground (manual/CSV/random).

## 9. Key ML concepts

- **Overfitting**: high train / low val score; detect via the train–val gap and CV.
- **Class imbalance**: use class weights + PR-AUC, not accuracy alone.
- **Data leakage**: split first, fit on train only; verified by dedicated tests.
- **Distribution shift**: data drift (detectable) vs concept drift (needs labels).

---

**Reproducibility:** fixed seeds, central `ExperimentConfig`, recorded library versions, dataset
SHA-256 and git commit in every experiment's metadata.
