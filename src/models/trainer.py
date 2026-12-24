"""
Model training, threshold selection, persistence and version metadata.

Models
------
1. Logistic Regression — interpretable linear baseline (``alpha = 1/C``;
   scikit-learn >= 1.10 deprecates ``C``).
2. Random Forest — non-linear ensemble with impurity importance.
3. Isolation Forest — unsupervised anomaly detector. By default it is fit
   on NORMAL training rows only (one-class style) and scored with
   ``decision_function``; it never sees validation/test labels.

Separation of duties
--------------------
- Training: train split only.
- Cross-validation: stratified folds INSIDE the train split.
- Threshold selection: VALIDATION split only.
- Test split: evaluated once, after everything is frozen.
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

SUPERVISED_MODELS = ("logistic_regression", "random_forest")
ALL_MODELS = (*SUPERVISED_MODELS, "isolation_forest")


def _versions() -> Dict[str, str]:
    return {
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }


class ModelTrainer:
    """Train and manage ML models for intrusion detection."""

    def __init__(self, random_state: int = 42, config: Optional[ExperimentConfig] = None):
        self.random_state = random_state
        self.config = config or ExperimentConfig(random_state=random_state)
        self.models: Dict[str, Any] = {}
        self.training_history: Dict[str, Dict] = {}
        self.thresholds: Dict[str, float] = {}
        self.metadata: Dict[str, Dict] = {}
        # Bundle context (set by save_bundle/load_bundle)
        self.preprocessor = None
        self.feature_names: List[str] = []
        self.provenance: Dict = {}

    # ------------------------------------------------------------------
    # Creation
    # ------------------------------------------------------------------
    def _params(self, name: str, kwargs: Dict) -> Dict:
        base = dict(getattr(self.config, name))
        base.update(kwargs)
        base["random_state"] = self.random_state
        # Legacy C -> alpha translation for LogisticRegression (sklearn >= 1.10)
        if name == "logistic_regression" and "C" in base:
            c = base.pop("C")
            if "alpha" not in kwargs:
                base["alpha"] = 1.0 / float(c)
            logger.info("Translated legacy C=%s to alpha=%s", c, base["alpha"])
        return base

    def create_logistic_regression(self, **kwargs) -> LogisticRegression:
        params = self._params("logistic_regression", kwargs)
        model = LogisticRegression(**params)
        self.models["logistic_regression"] = model
        logger.info("Created Logistic Regression: %s", params)
        return model

    def create_random_forest(self, **kwargs) -> RandomForestClassifier:
        params = self._params("random_forest", kwargs)
        model = RandomForestClassifier(**params)
        self.models["random_forest"] = model
        logger.info("Created Random Forest: %s", params)
        return model

    def create_isolation_forest(self, **kwargs) -> IsolationForest:
        params = self._params("isolation_forest", kwargs)
        model = IsolationForest(**params)
        self.models["isolation_forest"] = model
        logger.info("Created Isolation Forest: %s", params)
        return model

    def create_model(self, name: str, **kwargs):
        if name == "logistic_regression":
            return self.create_logistic_regression(**kwargs)
        if name == "random_forest":
            return self.create_random_forest(**kwargs)
        if name == "isolation_forest":
            return self.create_isolation_forest(**kwargs)
        raise ValueError(f"Unknown model: {name}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train_model(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Dict:
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not created. Call create_*() first.")
        model = self.models[model_name]

        if model_name == "isolation_forest":
            if self.config.if_train_on_normal_only:
                mask = np.asarray(y_train) == 0
                X_fit = X_train[mask]
                logger.info(
                    "Isolation Forest: fitting on %d NORMAL training rows only "
                    "(one-class style; labels used solely to select normals).",
                    len(X_fit),
                )
            else:
                X_fit = X_train
            model.fit(X_fit)
            results = {
                "model_name": model_name,
                "n_train_samples": int(len(X_fit)),
                "n_features": int(X_train.shape[1]),
                "trained_on_normal_only": bool(self.config.if_train_on_normal_only),
            }
        else:
            logger.info("Training %s on %d samples...", model_name, len(X_train))
            model.fit(X_train, y_train)
            results = {
                "model_name": model_name,
                "n_train_samples": int(len(X_train)),
                "n_features": int(X_train.shape[1]),
            }
            if X_val is not None and y_val is not None:
                train_score = float(model.score(X_train, y_train))
                val_score = float(model.score(X_val, y_val))
                results["train_accuracy"] = train_score
                results["val_accuracy"] = val_score
                results["overfitting_gap"] = train_score - val_score
                logger.info(
                    "Train accuracy: %.4f, VALIDATION accuracy: %.4f",
                    train_score, val_score,
                )

        results["trained_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.training_history[model_name] = results
        return results

    # ------------------------------------------------------------------
    # Cross-validation (train split only)
    # ------------------------------------------------------------------
    def cross_validate(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        cv: Optional[int] = None,
        scoring: Optional[str] = None,
    ) -> Dict:
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not created.")
        if model_name == "isolation_forest":
            raise ValueError("Cross-validation with supervised scoring is not defined for Isolation Forest.")
        n_splits = cv or self.config.cv_folds
        scoring = scoring or self.config.cv_scoring
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=self.random_state
        )
        logger.info("Cross-validating %s (%d stratified folds, %s)...", model_name, n_splits, scoring)
        scores = cross_val_score(self.models[model_name], X, y, cv=splitter, scoring=scoring)
        results = {
            "model_name": model_name,
            "cv_folds": n_splits,
            "scoring": scoring,
            "mean_score": float(scores.mean()),
            "std_score": float(scores.std()),
            "scores": scores.tolist(),
        }
        logger.info("CV %s: %.4f (+/- %.4f)", scoring, results["mean_score"], results["std_score"])
        return results

    # ------------------------------------------------------------------
    # Threshold selection (VALIDATION only)
    # ------------------------------------------------------------------
    def select_threshold(
        self,
        model_name: str,
        X_val: np.ndarray,
        y_val: np.ndarray,
        metric: Optional[str] = None,
        thresholds: Optional[np.ndarray] = None,
    ) -> Dict:
        """Choose the decision threshold on VALIDATION data. Never on test."""
        if model_name not in SUPERVISED_MODELS:
            raise ValueError("Threshold selection applies to supervised models only.")
        from src.evaluation.metrics import compute_threshold_metrics, select_best_threshold

        metric = metric or self.config.threshold_metric
        proba = self.models[model_name].predict_proba(X_val)[:, 1]
        table = compute_threshold_metrics(y_val, proba, thresholds=thresholds)
        best = select_best_threshold(table, metric=metric)
        threshold = float(best["threshold"])
        self.thresholds[model_name] = threshold
        logger.info("Selected threshold %.2f for %s (max validation %s)", threshold, model_name, metric)
        return {"threshold": threshold, "metric": metric, "table": table, "best_row": best}

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, model_name: str, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        model = self.models[model_name]
        if model_name == "isolation_forest":
            # decision_function < 0 => anomaly (sklearn convention)
            return (model.decision_function(X) < 0).astype(int)
        thr = threshold if threshold is not None else self.thresholds.get(model_name, 0.5)
        proba = model.predict_proba(X)[:, 1]
        return (proba >= thr).astype(int)

    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        if model_name == "isolation_forest":
            raise ValueError("Isolation Forest does not support predict_proba; use anomaly_score().")
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        return self.models[model_name].predict_proba(X)

    def anomaly_score(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """Higher = more anomalous (negated decision_function). For ROC/PR."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        return -self.models[model_name].decision_function(X)

    # ------------------------------------------------------------------
    # Persistence + metadata
    # ------------------------------------------------------------------
    def _model_metadata(self, model_name: str) -> Dict:
        model = self.models[model_name]
        return {
            "model_name": model_name,
            "model_type": type(model).__name__,
            "parameters": model.get_params(),
            "versions": _versions(),
            "random_state": self.random_state,
            "trained_at_utc": self.training_history.get(model_name, {}).get("trained_at_utc"),
            "threshold": self.thresholds.get(model_name),
            "training_history": self.training_history.get(model_name, {}),
        }

    def save_model(self, model_name: str, filepath: str) -> None:
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models[model_name], filepath)
        meta = self._model_metadata(model_name)
        meta_path = filepath.with_name(filepath.stem + "_metadata.json")
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        self.metadata[model_name] = meta
        logger.info("Saved model '%s' (+metadata) to %s", model_name, filepath)

    def load_model(self, model_name: str, filepath: str) -> None:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        self.models[model_name] = joblib.load(filepath)
        meta_path = filepath.with_name(filepath.stem + "_metadata.json")
        if meta_path.exists():
            self.metadata[model_name] = json.loads(meta_path.read_text(encoding="utf-8"))
            thr = self.metadata[model_name].get("threshold")
            if thr is not None:
                self.thresholds[model_name] = float(thr)
        logger.info("Loaded model '%s' from %s", model_name, filepath)

    # ------------------------------------------------------------------
    # Bundles: preprocessor + models + thresholds + provenance
    # ------------------------------------------------------------------
    def save_bundle(
        self,
        directory: str,
        preprocessor=None,
        feature_names: Optional[List[str]] = None,
        provenance: Optional[Dict] = None,
    ) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if preprocessor is not None:
            self.preprocessor = preprocessor
            preprocessor.save(directory / "preprocessor.joblib")
        if feature_names is not None:
            self.feature_names = list(feature_names)
        if provenance is not None:
            self.provenance = dict(provenance)
        for name in self.models:
            self.save_model(name, str(directory / f"{name}.joblib"))
        bundle_meta = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "models": list(self.models.keys()),
            "thresholds": self.thresholds,
            "feature_names": self.feature_names,
            "config": self.config.to_dict(),
            "provenance": self.provenance,
            "versions": _versions(),
        }
        (directory / "bundle_metadata.json").write_text(
            json.dumps(bundle_meta, indent=2, default=str), encoding="utf-8"
        )
        logger.info("Saved model bundle to %s", directory)

    @classmethod
    def load_bundle(cls, directory: str) -> "ModelTrainer":
        directory = Path(directory)
        meta_path = directory / "bundle_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No bundle_metadata.json in {directory}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        config = ExperimentConfig.from_dict(meta.get("config", {}))
        trainer = cls(random_state=config.random_state, config=config)
        trainer.feature_names = meta.get("feature_names", [])
        trainer.provenance = meta.get("provenance", {})
        trainer.thresholds = {k: float(v) for k, v in meta.get("thresholds", {}).items()}
        pre_path = directory / "preprocessor.joblib"
        if pre_path.exists():
            from src.preprocessing.preprocessor import DataPreprocessor
            trainer.preprocessor = DataPreprocessor.load(pre_path)
        for name in meta.get("models", []):
            path = directory / f"{name}.joblib"
            if path.exists():
                trainer.load_model(name, str(path))
        logger.info("Loaded bundle from %s (models=%s)", directory, list(trainer.models))
        return trainer

    # ------------------------------------------------------------------
    def get_model_info(self, model_name: str) -> Dict:
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        model = self.models[model_name]
        info = {
            "model_name": model_name,
            "model_type": type(model).__name__,
            "parameters": model.get_params(),
            "threshold": self.thresholds.get(model_name),
        }
        if hasattr(model, "feature_importances_"):
            info["has_feature_importance"] = True
        if hasattr(model, "coef_"):
            info["has_coefficients"] = True
        return info


def create_model_pipeline(model_type: str, preprocessor=None, **kwargs) -> Pipeline:
    """Preprocessing + model as one Pipeline (CV-safe)."""
    trainer = ModelTrainer()
    model = trainer.create_model(model_type, **kwargs)
    steps = []
    if preprocessor is not None:
        steps.append(("preprocessor", preprocessor))
    steps.append(("classifier", model))
    return Pipeline(steps)
