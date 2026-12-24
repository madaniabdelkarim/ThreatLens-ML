"""
Reproducible end-to-end experiment for ThreatLens ML.

Runs the FULL leakage-free pipeline and writes honest, labeled artifacts:

    load -> validate -> dedup -> split(train/val/test)
         -> fit preprocessing on TRAIN only
         -> train LR / RF / IF (IF on normals only)
         -> stratified CV on TRAIN
         -> select threshold on VALIDATION
         -> evaluate ONCE on TEST (+ baselines + bootstrap CIs)
         -> error analysis + SHAP
         -> save model bundle + monitoring reference

Usage:
    python train.py                          # synthetic demo data
    python train.py --data-path real.csv     # real UNSW-NB15 CSV
    python train.py --n-samples 20000 --rf-estimators 300

Every artifact records ``data_source`` (synthetic / real / external).
Synthetic results are NEVER presented as real-world performance.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).parent))

from src.config import ExperimentConfig
from src.data.loader import (
    UNSWNBDatasetLoader,
    create_sample_dataset,
    synthetic_provenance,
)
from src.preprocessing.preprocessor import DataPreprocessor
from src.features.feature_engineering import FeatureAnalyzer
from src.models.trainer import ModelTrainer
from src.evaluation.metrics import (
    ModelEvaluator,
    baseline_metrics,
    bootstrap_metric_ci,
    compute_threshold_metrics,
)
from src.explainability.explainer import ModelExplainer, SHAP_AVAILABLE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _dump(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train ThreatLens ML models (reproducible)")
    p.add_argument("--data-path", type=str, default=None, help="Real UNSW-NB15 CSV path")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--models-dir", type=str, default="models_saved")
    p.add_argument("--n-samples", type=int, default=10000, help="Synthetic sample size")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--rf-estimators", type=int, default=None)
    p.add_argument("--config", type=str, default=None, help="Optional JSON config file")
    p.add_argument("--no-shap", action="store_true", help="Skip SHAP computation")
    return p.parse_args(argv)


def main(argv=None) -> Dict:
    args = parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models_dir)

    config = ExperimentConfig.load(args.config) if args.config else ExperimentConfig()
    config.random_state = args.random_state
    if args.rf_estimators:
        config.random_forest["n_estimators"] = args.rf_estimators
    config.validate()

    logger.info("=" * 64)
    logger.info("ThreatLens ML — reproducible experiment")
    logger.info("=" * 64)

    # 1. LOAD ----------------------------------------------------------
    if args.data_path and Path(args.data_path).exists():
        loader = UNSWNBDatasetLoader(args.data_path)
        df = loader.load_data(source_type="real")
        provenance = loader.provenance
        logger.info("Loaded REAL dataset: %d rows", len(df))
    else:
        sample_path = out / "sample_dataset.csv"
        df = create_sample_dataset(str(sample_path), n_samples=args.n_samples,
                                   random_state=args.random_state)
        provenance = synthetic_provenance(sample_path, args.n_samples, args.random_state)
        logger.warning("Using SYNTHETIC data — demonstration only, not real performance.")
    data_source = provenance.get("source_type", "unknown")

    # 2. VALIDATE ------------------------------------------------------
    loader = UNSWNBDatasetLoader()
    loader.df = df
    loader.provenance = provenance
    validation = loader.validate_dataset()
    _dump(validation, out / "data_validation.json")
    logger.info("Shape=%s label_dist=%s", validation["shape"], validation.get("label_distribution"))

    # 3. DEDUP + SPLIT (before any fitted transform) -------------------
    prep = DataPreprocessor(
        random_state=config.random_state,
        test_size=config.test_size,
        val_size=config.val_size,
        use_derived_features=config.use_derived_features,
    )
    df = prep.remove_duplicates(df)
    train_df, val_df, test_df = prep.split_data(df)
    contamination = prep.check_split_contamination(train_df, val_df, test_df)
    if any(contamination.values()):
        raise RuntimeError(f"Train/val/test contamination detected: {contamination}")
    logger.info("Split contamination check: %s (all zero = good)", contamination)

    # 4. FIT PREPROCESSING ON TRAIN ONLY -------------------------------
    X_train, y_train = prep.prepare_features_and_target(train_df, fit=True)
    X_val, y_val = prep.prepare_features_and_target(val_df, fit=False)
    X_test, y_test = prep.prepare_features_and_target(test_df, fit=False)
    feature_names = prep.get_feature_names()
    (out / "preprocessing_report.txt").write_text(prep.get_preprocessing_report(), encoding="utf-8")
    logger.info("Train=%s Val=%s Test=%s features=%d",
                X_train.shape, X_val.shape, X_test.shape, len(feature_names))

    # 5. FEATURE ANALYSIS (train only) ---------------------------------
    analyzer = FeatureAnalyzer(random_state=config.random_state)
    importance = analyzer.compute_feature_importance(X_train, y_train, feature_names)
    pd.DataFrame(
        [{"Feature": k, "Importance": v} for k, v in importance.items()]
    ).to_csv(out / "feature_importance.csv", index=False)

    # 6. TRAIN ---------------------------------------------------------
    trainer = ModelTrainer(random_state=config.random_state, config=config)
    trainer.create_logistic_regression()
    trainer.create_random_forest()
    trainer.create_isolation_forest()
    trainer.train_model("logistic_regression", X_train, y_train, X_val, y_val)
    trainer.train_model("random_forest", X_train, y_train, X_val, y_val)
    trainer.train_model("isolation_forest", X_train, y_train)

    # 7. CV ON TRAIN ---------------------------------------------------
    cv_results = {}
    for name in ("logistic_regression", "random_forest"):
        cv_results[name] = trainer.cross_validate(name, X_train, y_train)
    _dump(cv_results, out / "cv_results.json")

    # 8. THRESHOLD ON VALIDATION ---------------------------------------
    threshold_tables = {}
    for name in ("logistic_regression", "random_forest"):
        res = trainer.select_threshold(name, X_val, y_val)
        threshold_tables[name] = res["table"].to_dict(orient="records")
    _dump({"thresholds": trainer.thresholds, "validation_tables": threshold_tables},
          out / "threshold_selection.json")

    # 9. FINAL TEST EVALUATION (once) ----------------------------------
    evaluator = ModelEvaluator()
    for name in ("logistic_regression", "random_forest"):
        y_pred = trainer.predict(name, X_test)
        y_proba = trainer.predict_proba(name, X_test)
        evaluator.evaluate_model(name, y_test, y_pred, y_proba,
                                 threshold=trainer.thresholds.get(name), split="test")
    # Isolation Forest: score-based ROC/PR + default binary decision
    if_scores = trainer.anomaly_score("isolation_forest", X_test)
    if_pred = trainer.predict("isolation_forest", X_test)
    evaluator.evaluate_model("isolation_forest", y_test, if_pred, if_scores, split="test")

    # Baselines
    baselines = baseline_metrics(y_train, y_test, seed=config.random_state)
    _dump(baselines, out / "baselines.json")

    # Bootstrap CIs on test
    cis = {}
    for name in ("logistic_regression", "random_forest"):
        scores = trainer.predict_proba(name, X_test)[:, 1]
        cis[name] = {
            m: bootstrap_metric_ci(y_test, scores, metric=m,
                                   n_boot=config.bootstrap_samples,
                                   seed=config.random_state,
                                   threshold=trainer.thresholds.get(name, 0.5))
            for m in ("roc_auc", "pr_auc", "f1")
        }
    _dump(cis, out / "confidence_intervals.json")

    comparison = evaluator.compare_models()
    comparison.to_csv(out / "model_comparison.csv", index=False)
    for name, r in evaluator.evaluation_results.items():
        _dump(r, out / f"{name}_results.json")
    logger.info("\n%s", comparison.to_string(index=False))

    # 10. ERROR ANALYSIS -----------------------------------------------
    error_analysis = {}
    for name in ("logistic_regression", "random_forest"):
        y_pred = trainer.predict(name, X_test)
        y_proba = trainer.predict_proba(name, X_test)
        error_analysis[name] = evaluator.analyze_prediction_errors(
            X_test, y_test, y_pred, feature_names, y_proba=y_proba
        )
    _dump(error_analysis, out / "error_analysis.json")

    # 11. SHAP ---------------------------------------------------------
    if SHAP_AVAILABLE and not args.no_shap:
        bg = X_train[: config.shap_background_samples]
        shap_summary = {}
        for name in ("random_forest", "logistic_regression"):
            expl = ModelExplainer(trainer.models[name], feature_names, model_type=name)
            expl.compute_global_importance()
            expl.initialize_shap(bg)
            vals = expl.compute_shap_values(X_test, max_samples=config.shap_max_samples)
            if len(vals):
                expl.global_shap_importance().to_csv(out / f"shap_global_{name}.csv", index=False)
                example = expl.explain_prediction(X_test, sample_index=0)
                shap_summary[name] = {
                    "n_explained": int(len(vals)),
                    "space": expl.shap_space,
                    "example_prediction": example,
                }
        _dump(shap_summary, out / "shap_summary.json")
        (out / "explainability_report.txt").write_text(
            "SHAP computed for Random Forest and Logistic Regression.\n"
            "See shap_global_*.csv and shap_summary.json.\n"
            "Explanations are associations, NOT causation or confirmed attacks.\n",
            encoding="utf-8",
        )
    else:
        logger.info("SHAP skipped (available=%s, no_shap=%s)", SHAP_AVAILABLE, args.no_shap)

    # 12. SAVE BUNDLE + MONITORING REFERENCE ---------------------------
    trainer.save_bundle(str(models_dir), preprocessor=prep,
                        feature_names=feature_names, provenance=provenance)
    reference = train_df.sample(min(2000, len(train_df)), random_state=config.random_state)
    reference.to_csv(models_dir / "monitoring_reference.csv", index=False)

    # 13. EXPERIMENT METADATA ------------------------------------------
    metadata = {
        "data_source": data_source,
        "provenance": provenance,
        "config": config.to_dict(),
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "split_contamination": contamination,
        "thresholds": trainer.thresholds,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "git_commit": _git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": ("SYNTHETIC DATA — results are demonstration-only, NOT real-world performance."
                    if data_source == "synthetic" else "Real/external data — see provenance."),
    }
    _dump(metadata, out / "experiment_metadata.json")
    _dump(metadata, models_dir / "experiment_metadata.json")

    logger.info("=" * 64)
    logger.info("DONE. Results in %s/ ; model bundle in %s/", out, models_dir)
    logger.info("DATA SOURCE: %s", data_source.upper())
    if data_source == "synthetic":
        logger.warning("These metrics are from SYNTHETIC data. Do NOT claim real-world performance.")
    return metadata


if __name__ == "__main__":
    main()
