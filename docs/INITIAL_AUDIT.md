# ThreatLens ML — Initial Source Audit

**Date:** 2026-12-24
**Audited commit:** `2d6995b` (`main`, clean working tree)
**Remote:** `https://github.com/madaniabdelkarim/ThreatLens-ML.git`
**Audit scope:** every source file, test, config, committed result artifact and README claim.
**Method:** full read of all modules + baseline test execution + comparison of committed results against README claims + live API probes of the installed libraries.

---

## 0. Environment baseline (verified by execution)

| Item | Value |
|---|---|
| Project virtualenv | `.venv` — Python **3.12.13** (uv-managed) |
| Key packages | scikit-learn **1.10.0**, shap **0.54.1**, pandas **3.1.2**, numpy **2.5.5**, streamlit **1.69.0**, plotly **7.2.0**, pytest **9.2.0** |
| Baseline test run | `pytest tests/ -q` → **53 passed, 4 warnings** (46.7 s) |
| Warnings | sklearn: `LogisticRegression(C=...)` deprecated in 1.10 → use `alpha=1/C`. pandas 3: `select_dtypes(include=['object'])` silently includes `str` dtype (deprecated behavior). |
| Git | `main` up to date with `origin/main`; 2 commits; read access to remote verified (`git ls-remote` OK). |
| Not installed | `fastapi`, `httpx`, `mlflow` (uvicorn/starlette present but unused). |

**Reproducibility gap:** committed `results/explainability_report.txt` says *"SHAP: Not available"*, yet shap 0.54.1 **is** installed in `.venv`. `__pycache__` contains both `cpython-312` and `cpython-314` artifacts → the committed results were generated with a **different interpreter/environment** than the project venv. Results are therefore not reproducible from the documented setup.

---

## 1. Scientific weaknesses (critical)

### S1 — Data leakage: imputation BEFORE the split (CONFIRMED)
- `train.py:103` → `df_clean = preprocessor.handle_missing_values(df)` runs on the **full dataset**, then `train.py:109` splits.
- `app.py:491-494` repeats the same order.
- `handle_missing_values` (`preprocessor.py:102-136`) computes **global medians/modes** (train + test rows) and writes them into training rows. Test-set statistics leak into training.
- The `ColumnTransformer` itself is correctly fit on train only (`prepare_features_and_target(fit=True)`), but the upstream global imputation already contaminated the data.
- **Contradiction:** module docstring (`preprocessor.py:12`), app Documentation page (`app.py:988`) and `DEVELOPMENT_NOTES.md:75-94` all claim *"All transformations are fit ONLY on training data"* / *"Split data FIRST (before any preprocessing)"*. The code does the opposite for imputation.
- On the current synthetic sample (0 missing values) the leak is inert, but it activates on any real CSV with missing values — exactly the UNSW-NB15 case (`ct_ftp_cmd`, `ct_flw_http_mthd`, `service` contain blanks/`-`).

### S2 — Synthetic data carries NO label signal; README metrics are fabricated
- `create_sample_dataset` (`loader.py:210-279`) draws every feature **independently of the label**, then assigns labels by shuffling a fixed 30% attack vector. Features and labels are statistically independent by construction.
- Consequence (verified in committed `results/model_comparison.csv`): LR accuracy **0.524**, ROC-AUC **0.518**; RF accuracy **0.636**, ROC-AUC **0.527** — i.e. ≈ random guessing, as expected when there is no signal.
- **README claim (`README.md:210-214`):** LR "~0.85 accuracy / ~0.90 ROC-AUC", RF "~0.92 / ~0.96". These numbers appear **nowhere** in the actual results and are not reproducible. They must be removed/replaced with real measured values, explicitly labeled synthetic.
- The synthetic generator also omits 2 of the 9 attack categories (Shellcode, Worms) and assigns `attack_cat` uniformly at random, unrelated to features.

### S3 — No validation set; test set used during training
- `train.py:153,158` and `app.py:567-573` pass `X_test, y_test` as the `X_val, y_val` arguments of `train_model`. The "val_accuracy" / "overfitting_gap" reported are **test-set** scores observed during training.
- No decision threshold is ever selected; `compute_threshold_metrics` exists (`metrics.py:262`) and is imported in `app.py:33` but **never called**.
- Any future tuning based on these scores would contaminate the test set. A three-way split (train / validation / test) is required, with the test set touched exactly once.

### S4 — Isolation Forest is trained but never evaluated (dead model)
- `train.py:163`: `if_results = trainer.train_model('isolation_forest', ...)` — result never used, no IF metrics anywhere.
- `app.py:576-588`: IF is explicitly excluded from evaluation and never stored in `models_trained`, so it disappears from the UI after training.
- `contamination=0.3` (`trainer.py:123`) is hard-coded to the synthetic attack ratio — an oracle assumption that would not hold on real data.
- IF is fit on the **mixed** train set (normals + attacks). Standard practice for a one-class baseline is to fit on normal traffic only, or to justify the contamination choice. Neither is done nor documented.
- No anomaly-score evaluation (`decision_function`) → no ROC-AUC for IF despite it being a scored detector.

### S5 — Feature selection computed, then discarded
- `train.py:130-132`: `FeatureAnalyzer.compute_feature_importance` + `select_features(top_k=20)` run, the selection is saved to CSV, but **models are trained on all features**. The selection step has zero effect on the pipeline (dead code path).

### S6 — The "leakage prevention" test cannot detect leakage
- `tests/test_preprocessing.py:115-127` (`test_no_data_leakage`) asserts only `X_train.shape[1] == X_test.shape[1]`. Column-count equality holds under any leakage scenario. No statistical assertion (imputer statistics, scaler center/scale, encoder categories) is made.

### S7 — No cross-validation, baselines or uncertainty in the actual pipeline
- `ModelTrainer.cross_validate` exists but is only exercised in unit tests; `train.py` never calls it.
- No majority-class / stratified dummy baseline to contextualize metrics.
- No confidence intervals on any metric.

### S8 — Duplicate handling is correct in order but unverified
- `remove_duplicates` before splitting (`train.py:106`) is the right order (prevents identical rows landing in both train and test). However there is **no post-split contamination check** and no duplicate analysis report. `app.py` never removes duplicates at all.

### S9 — Global RNG mutation
- `loader.py:226`: `np.random.seed(42)` mutates global NumPy state; the per-row `attack_cat` loop (`loader.py:265-270`) is slow and shares that global state. A local `default_rng(seed)` is required for isolated reproducibility.

### S10 — SHAP implementation is wrong for the installed shap version
- Probed live: shap 0.54.1 `TreeExplainer(RandomForestClassifier).shap_values(X)` returns an **ndarray of shape (n_samples, n_features, 2)**. `explainer.py:218-231` only handles the legacy `list` case; for the ndarray case `shap_values[i]` is `(n_features, 2)` and `dict(zip(feature_names, shap_vals))` silently maps each feature to a **2-element array** instead of a scalar contribution. Local explanations are therefore incorrect.
- LR uses `KernelExplainer` (`explainer.py:137-140`) — slow and approximate — while `LinearExplainer` is exact and near-instant for logistic regression.
- No SHAP summary (beeswarm) data, no global mean-|SHAP| importance, no additivity check, no base-value reporting.
- UI bug: SHAP values are computed inside a button callback and never cached in `st.session_state`; moving the sample slider re-runs the script, the explainer is recreated empty, and contributions silently disappear (`app.py:918-960`).

### S11 — No model persistence, versioning or provenance in experiments
- `save_model`/`load_model` exist (`trainer.py:272-302`) but `train.py` never saves anything. No metadata (sklearn version, seed, feature list, data hash, timestamp, threshold). No way to reload an experiment for inference.

### S12 — No monitoring / drift capability
- Nothing in the codebase compares reference vs new data. Phase-7 requirement entirely absent.

### S13 — Error analysis exists but is never used
- `ModelEvaluator.analyze_prediction_errors` (`metrics.py:218-259`) is never called by `train.py` or the app. No FP/FN investigation artifacts.

---

## 2. Data & schema weaknesses

### D1 — Feature schema is internally inconsistent and does not match official UNSW-NB15 files
- `loader.py:28` comment claims "42 numeric + 7 categorical = 49"; the `NUMERIC_FEATURES` list actually contains **39** entries, and `CATEGORICAL_FEATURES` (`proto, state, sport, dsport`) **overlaps** the numeric list (`proto, sport, dsport` appear in both).
- Official UNSW-NB15 distributions:
  - **Raw partition CSVs** (`UNSW-NB15_1.csv` … `_4.csv`): 49 columns incl. `srcip, sport, dstip, dsport, Stime, Ltime, Sload, Dload, smeansz, dmeansz, res_bdy_len, Sintpkt, Dintpkt, Label` (capitalization differs).
  - **Processed training/testing sets** (`UNSW_NB15_training-set.csv`, 175,341 rows / `UNSW_NB15_testing-set.csv`, 82,332 rows): 45 columns incl. `id, service, sloss, dloss, sinpkt, dinpkt, tcprtt, synack, ackdat, attack_cat, label`.
- The loader supports **neither** schema explicitly: no column normalization, no `service`, no `sloss/dloss/tcprtt/synack/ackdat`, hex-encoded ports in raw files (`0x0050`) are not handled, and `sport/dsport` are treated as model features although they are identifiers (high-cardinality, non-generalizable; using them invites memorization).
- `SELECTED_NUMERIC_FEATURES` (`preprocessor.py:31-39`) lists 29 features, but only **18** exist in the sample CSV; the app silently trains on whatever intersection exists without reporting the dropped features.

### D2 — No dataset quality framework
- No feature-type validation (numeric columns actually numeric, categoricals in known vocabularies).
- No label/`attack_cat` consistency check (`label=1` ⇔ `attack_cat ≠ Normal`).
- No class-imbalance analysis beyond raw counts.
- No provenance (source type, file hash, row count, generation timestamp, generator version).
- No data versioning, no licensing/usage documentation file (only a 3-line note in the loader docstring).
- No explicit separation of synthetic vs real vs external results in artifacts (results JSONs carry no `data_source` field).

### D3 — Real dataset absent, no acquisition path documented
- Only `data/sample_unsw_nb15.csv` (synthetic, 10,000 rows) exists. No instructions for obtaining the real data, no checksums, no statement of what changes when real data is used.
- Verified during audit: `research.unsw.edu.au/projects/unsw-nb15-dataset` currently redirects to a staging "Find a researcher" page; the official CSV distribution requires interactive access (UNSW SharePoint / request form). Non-interactive download from this machine was **not possible** → the upgrade must (a) support the official formats when the user supplies them, and (b) state this limitation explicitly.

---

## 3. Architectural weaknesses

| # | Finding | Location |
|---|---|---|
| A1 | Monolithic 1,083-line `app.py`; all 8 pages + CSS + state in one file | `app.py` |
| A2 | **Prediction Playground is a stub**: "Manual Input" and "CSV Upload" only display `st.info(...)` and never predict | `app.py:802-818` |
| A3 | No API layer; uvicorn/starlette installed but unused; no independent inference interface | — |
| A4 | No central configuration; hyperparameters scattered across UI sliders and function defaults | `app.py`, `trainer.py` |
| A5 | `sys.path.insert` hacks in every entry point instead of a documented package layout | `app.py:27`, `train.py:25`, all tests |
| A6 | `docs/` and `notebooks/` referenced in README do not exist; no `src/monitoring`, no governance docs | `README.md:289-290` |
| A7 | `results/` is gitignored yet 9 result files are committed; artifacts environment-dependent (see §0) | `.gitignore:48`, `results/*` |
| A8 | `requirements.txt` unpinned; CI matrix (3.10–3.12) resolves different versions than the local venv (pandas 3.1, sklearn 1.10) → CI does not test what runs locally | `requirements.txt`, `.github/workflows/tests.yml` |
| A9 | Preprocessing re-runs implicitly on first visit to Training page; no caching of fitted artifacts; SHAP not cached (S10) | `app.py:486-507` |
| A10 | No experiment tracking (MLflow optional per spec — decision: keep file-based JSON artifacts + metadata, avoid the dependency weight on 8 GB RAM) | — |

---

## 4. Visual / UX weaknesses

- **V1** Gradient "metric-card" CSS (`app.py:62-68`) — decorative, unused class; emoji-heavy navigation; default Streamlit look. Not aligned with a professional design system (target: IBM Carbon-inspired light theme).
- **V2** Pie chart for binary class distribution (`app.py:374-380`) — a bar chart reads more accurately; pie + bar duplicate the same information.
- **V3** Correlation heatmap uses the *first 15 numeric columns* arbitrarily (`app.py:451`) instead of the model's feature set.
- **V4** No PR curves, no threshold visualization, no baseline row, no confidence intervals in Comparison page.
- **V5** No Monitoring page (spec requires 9 pages; app has 8).
- **V6** Tables lack captions/units; metrics shown as bare percentages without context (test vs validation).
- **V7** README screenshots (`assets/01..03.png`) show the old UI and the fabricated-metrics era; must be regenerated or clearly labeled.

---

## 5. README claim verification (claim → verdict)

| Claim | Location | Verdict |
|---|---|---|
| Clone URL `github.com/your-username/ThreatLens-ML` | `README.md:145` | ❌ placeholder; actual owner `madaniabdelkarim` |
| PowerShell activation `venv\Scripts\Activate.ps1` | `README.md:152` | ❌ venv dir is `.venv`; needs `.\` prefix + execution-policy note |
| LR ~0.85 acc / ~0.90 ROC-AUC; RF ~0.92 / ~0.96 | `README.md:212-213` | ❌ **fabricated**; actual committed results: 0.524 / 0.518 and 0.636 / 0.527 (no-signal synthetic data) |
| "tests-passing" badge | `README.md:7` | ⚠️ static badge, not linked to CI |
| "Uses 29 of 49 features" | `README.md:330` | ❌ on the sample data only 18 numeric + 2 categorical = 20 raw columns (25 after one-hot) are used |
| `notebooks/`, `docs/` directories | `README.md:289-290` | ❌ do not exist |
| "All transformations fit ONLY on training data" | `app.py:988`, `DEVELOPMENT_NOTES.md:79` | ❌ contradicted by pre-split imputation (S1) |
| "CI/CD pipeline" listed as *future* work | `README.md:348` | ⚠️ CI already exists (`.github/workflows/tests.yml`) |
| "Data leakage prevention" test coverage | `README.md:318` | ❌ test is vacuous (S6) |
| 9 attack types listed | `README.md:72` | ⚠️ true for the real dataset; synthetic generator only produces 7 |
| MIT license | `LICENSE` | ✅ present |
| Reproducible with `random_state=42` | `README.md:61` | ⚠️ partially: seeds fixed, but global RNG mutation + environment drift break exact reproducibility |

---

## 6. Testing weaknesses

- **T1** 53 tests pass, but: leakage test vacuous (S6); **no** SHAP tests, monitoring tests, API tests, or end-to-end `train.py` integration test; no fixture exercising missing values + unknown categories through the *full* pipeline.
- **T2** Deprecation warnings unaddressed (sklearn `C`, pandas `select_dtypes`).
- **T3** CI runs `train.py --n-samples 1000` but asserts nothing about the outputs.

---

## 7. Upgrade plan (mapped to spec phases)

| Phase | Action |
|---|---|
| 2 | Split-first three-way stratified split; imputation/encoding/scaling **inside** a ColumnTransformer fit on train only; remove pre-split imputation from all paths; dedicated statistical leakage tests (`tests/test_leakage.py`) |
| 3 | Correct UNSW-NB15 schema support (raw 49-col + processed 45-col, normalization, hex ports); validation/provenance/hash module; signal-bearing synthetic generator clearly labeled; licensing & usage docs |
| 4 | Config-driven hyperparameters; `alpha` instead of deprecated `C`; StratifiedKFold CV on train; IF fit on normal-only with score-based evaluation; threshold selection on **validation**; model bundles + metadata JSON |
| 5 | Baselines, bootstrap CIs, threshold analysis, per-class report, FP/FN error-analysis artifacts; test set evaluated exactly once |
| 6 | shap-0.54-correct shapes; LinearExplainer for LR; global mean-|SHAP| + summary data + local waterfall + additivity check; beginner-friendly text; causality disclaimer |
| 7 | `src/monitoring/drift.py`: PSI + KS + categorical TV + missing-rate drift, configurable alerts, JSON report; data-drift vs concept-drift documentation |
| 8 | `src/config.py`, `src/ui/` split, optional FastAPI inference API (`src/api/`), file-based experiment artifacts (no MLflow dependency — justified in docs) |
| 9 | Carbon-inspired light theme (`.streamlit/config.toml` + CSS), 9 pages incl. Monitoring, working Prediction Playground, cached SHAP, purposeful charts |
| 10 | `docs/AI_GOVERNANCE.md`, `DATA_GOVERNANCE.md`, `LEGAL_REFERENCES.md`, `MODEL_LIMITATIONS.md` (no compliance claims) |
| 11 | Expanded pytest suite + updated GitHub Actions CI |
| 12 | Honest README (real measured results, correct URLs/commands, architecture diagram, screenshots) + `LEARN_THREATLENS_FR.md` |
| 13 | Backup branch `backup/pre-upgrade-2026-12-24` (created before any edit); work on `upgrade/msc-portfolio`; no force-push; tests before commits |
| 14 | Detailed French beginner guide with code examples and interview Q&A |

**Non-negotiables carried through the upgrade:** never present synthetic results as real-world performance; never tune on the test set; every metric in docs must come from an executed experiment in this repository.