"""
Session-state management and in-app experiment execution.

Mirrors train.py's protocol exactly:
dedup -> split -> fit on train -> CV on train -> threshold on validation
-> evaluate test ONCE -> error analysis. Everything is cached in
st.session_state so page navigation never refits or recomputes silently.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.config import ExperimentConfig
from src.data.loader import UNSWNBDatasetLoader, categorical_columns
from src.evaluation.metrics import (
    ModelEvaluator,
    baseline_metrics,
    bootstrap_metric_ci,
)
from src.explainability.explainer import ModelExplainer, SHAP_AVAILABLE
from src.models.trainer import ModelTrainer
from src.preprocessing.preprocessor import DataPreprocessor

logger = logging.getLogger(__name__)

DEFAULTS = {
    "df": None,
    "provenance": {},
    "validation": {},
    "prep": None,
    "splits": None,          # dict: train_df/val_df/test_df
    "arrays": None,          # dict: X_train/y_train/...
    "feature_names": [],
    "trainer": None,
    "eval_results": {},
    "cv_results": {},
    "threshold_tables": {},
    "baselines": {},
    "cis": {},
    "error_analysis": {},
    "shap_cache": {},        # model_name -> dict(explainer, values, X)
    "drift_report": None,
    "config": None,
    "contamination": {},
}


def init_state() -> None:
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v if not isinstance(v, (dict, list)) else (dict(v) if isinstance(v, dict) else list(v))
    if st.session_state.config is None:
        st.session_state.config = ExperimentConfig()


def reset_downstream() -> None:
    """Invalidate everything computed from a previous dataset."""
    for k in ("prep", "splits", "arrays", "feature_names", "trainer", "eval_results",
              "cv_results", "threshold_tables", "baselines", "cis", "error_analysis",
              "shap_cache", "drift_report", "contamination"):
        st.session_state[k] = DEFAULTS[k] if not isinstance(DEFAULTS[k], (dict, list)) else (
            dict(DEFAULTS[k]) if isinstance(DEFAULTS[k], dict) else list(DEFAULTS[k])
        )


def set_dataset(df: pd.DataFrame, provenance: Dict, validation: Dict) -> None:
    st.session_state.df = df
    st.session_state.provenance = provenance
    st.session_state.validation = validation
    reset_downstream()


def data_source() -> Optional[str]:
    return st.session_state.provenance.get("source_type")


def has_data() -> bool:
    return st.session_state.df is not None


def has_models() -> bool:
    return st.session_state.trainer is not None and bool(st.session_state.trainer.models)


# ---------------------------------------------------------------------------
def prepare_data(config: ExperimentConfig) -> Dict:
    """Dedup + split + fit preprocessing on TRAIN only."""
    df = st.session_state.df
    prep = DataPreprocessor(
        random_state=config.random_state,
        test_size=config.test_size,
        val_size=config.val_size,
        use_derived_features=config.use_derived_features,
    )
    df_clean = prep.remove_duplicates(df)
    train_df, val_df, test_df = prep.split_data(df_clean)
    contamination = prep.check_split_contamination(train_df, val_df, test_df)
    if any(contamination.values()):
        raise RuntimeError(f"Split contamination detected: {contamination}")

    X_train, y_train = prep.prepare_features_and_target(train_df, fit=True)
    X_val, y_val = prep.prepare_features_and_target(val_df, fit=False)
    X_test, y_test = prep.prepare_features_and_target(test_df, fit=False)

    st.session_state.prep = prep
    st.session_state.splits = {"train_df": train_df, "val_df": val_df, "test_df": test_df}
    st.session_state.arrays = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
    }
    st.session_state.feature_names = prep.get_feature_names()
    st.session_state.contamination = contamination
    st.session_state.config = config
    return {
        "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
        "n_features": len(st.session_state.feature_names),
        "contamination": contamination,
    }


def run_training(config: ExperimentConfig, models: List[str], progress=None) -> Dict:
    """Full training + evaluation protocol (same as train.py)."""
    if st.session_state.arrays is None:
        prepare_data(config)
    a = st.session_state.arrays
    X_train, y_train = a["X_train"], a["y_train"]
    X_val, y_val = a["X_val"], a["y_val"]
    X_test, y_test = a["X_test"], a["y_test"]

    trainer = ModelTrainer(random_state=config.random_state, config=config)
    evaluator = ModelEvaluator()
    cv_results, threshold_tables = {}, {}

    steps = len(models) * 3 + 2
    step = 0

    def _tick(msg):
        nonlocal step
        step += 1
        if progress is not None:
            progress(min(step / steps, 1.0), msg)

    for name in models:
        trainer.create_model(name)
        _tick(f"Training {name}…")
        if name == "isolation_forest":
            trainer.train_model(name, X_train, y_train)
        else:
            trainer.train_model(name, X_train, y_train, X_val, y_val)
            _tick(f"Cross-validating {name} on train…")
            cv_results[name] = trainer.cross_validate(name, X_train, y_train)
            _tick(f"Selecting threshold for {name} on validation…")
            res = trainer.select_threshold(name, X_val, y_val)
            threshold_tables[name] = res["table"]

    _tick("Evaluating on held-out test set (once)…")
    for name in models:
        if name == "isolation_forest":
            scores = trainer.anomaly_score(name, X_test)
            preds = trainer.predict(name, X_test)
            evaluator.evaluate_model(name, y_test, preds, scores, split="test")
        else:
            preds = trainer.predict(name, X_test)
            proba = trainer.predict_proba(name, X_test)
            evaluator.evaluate_model(name, y_test, preds, proba,
                                     threshold=trainer.thresholds.get(name), split="test")

    _tick("Computing baselines and confidence intervals…")
    baselines = baseline_metrics(y_train, y_test, seed=config.random_state)
    cis = {}
    for name in models:
        if name == "isolation_forest":
            continue
        scores = trainer.predict_proba(name, X_test)[:, 1]
        cis[name] = {
            m: bootstrap_metric_ci(y_test, scores, metric=m,
                                   n_boot=config.bootstrap_samples,
                                   seed=config.random_state,
                                   threshold=trainer.thresholds.get(name, 0.5))
            for m in ("roc_auc", "pr_auc", "f1")
        }

    error_analysis = {}
    for name in models:
        if name == "isolation_forest":
            continue
        preds = trainer.predict(name, X_test)
        proba = trainer.predict_proba(name, X_test)
        error_analysis[name] = evaluator.analyze_prediction_errors(
            X_test, y_test, preds, st.session_state.feature_names, y_proba=proba
        )

    trainer.preprocessor = st.session_state.prep
    trainer.feature_names = st.session_state.feature_names
    trainer.provenance = st.session_state.provenance

    st.session_state.trainer = trainer
    st.session_state.eval_results = evaluator.evaluation_results
    st.session_state.cv_results = cv_results
    st.session_state.threshold_tables = threshold_tables
    st.session_state.baselines = baselines
    st.session_state.cis = cis
    st.session_state.error_analysis = error_analysis
    st.session_state.shap_cache = {}
    if progress is not None:
        progress(1.0, "Done")
    splits = st.session_state.splits
    return {
        "models": models,
        "thresholds": trainer.thresholds,
        "n_train": len(splits["train_df"]),
        "n_val": len(splits["val_df"]),
        "n_test": len(splits["test_df"]),
        "n_features": len(st.session_state.feature_names),
    }


# ---------------------------------------------------------------------------
def get_shap(model_name: str, max_samples: int = 150) -> Optional[Dict]:
    """Compute (or return cached) SHAP values for a trained model."""
    if not SHAP_AVAILABLE or not has_models():
        return None
    cache = st.session_state.shap_cache
    if model_name in cache:
        return cache[model_name]
    trainer = st.session_state.trainer
    a = st.session_state.arrays
    expl = ModelExplainer(trainer.models[model_name], st.session_state.feature_names,
                          model_type=model_name)
    expl.compute_global_importance()
    expl.initialize_shap(a["X_train"][:100])
    vals = expl.compute_shap_values(a["X_test"], max_samples=max_samples)
    if vals is None or len(vals) == 0:
        return None
    entry = {"explainer": expl, "values": vals, "X": a["X_test"][:max_samples]}
    cache[model_name] = entry
    return entry


def predict_records(df_raw: pd.DataFrame, model_name: str) -> Dict:
    """Run raw records through the fitted pipeline + model."""
    trainer = st.session_state.trainer
    prep = st.session_state.prep
    X = prep.transform_features(df_raw)
    out: Dict = {"X": X}
    if model_name == "isolation_forest":
        out["scores"] = trainer.anomaly_score(model_name, X)
        out["preds"] = trainer.predict(model_name, X)
    else:
        out["proba"] = trainer.predict_proba(model_name, X)[:, 1]
        out["threshold"] = trainer.thresholds.get(model_name, 0.5)
        out["preds"] = trainer.predict(model_name, X)
    return out


def raw_feature_defaults() -> Dict:
    """Median/mode defaults from the TRAINING split for manual input."""
    train_df = st.session_state.splits["train_df"]
    prep = st.session_state.prep
    defaults = {}
    for col in prep.numeric_features:
        if col in train_df.columns and col not in ("byte_ratio", "pkt_ratio",
                                                    "bytes_per_pkt", "dur_per_pkt"):
            defaults[col] = float(train_df[col].median())
    for col in prep.categorical_features:
        if col in train_df.columns:
            mode = train_df[col].mode()
            defaults[col] = str(mode.iloc[0]) if len(mode) else "unknown"
    return defaults
