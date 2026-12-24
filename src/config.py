"""
Central experiment configuration for ThreatLens ML.

A single JSON-serializable configuration object drives the training script,
the Streamlit dashboard and the inference API, so every entry point uses the
same seeds, splits and hyperparameters.

Design notes
------------
- ``val_size`` and ``test_size`` are fractions of the FULL dataset.
  Default: 60% train / 20% validation / 20% test (stratified).
- The validation set is used for decision-threshold selection and model
  monitoring during development. The test set is evaluated exactly ONCE,
  after all choices are frozen.
- scikit-learn >= 1.10 deprecates ``LogisticRegression(C=...)`` in favour of
  ``alpha = 1 / C``. We store ``alpha`` directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional


def _default_lr() -> Dict[str, Any]:
    return {
        "alpha": 1.0,            # alpha = 1/C ; alpha=1.0 <=> old C=1.0
        "max_iter": 2000,
        "class_weight": "balanced",
        "solver": "lbfgs",
    }


def _default_rf() -> Dict[str, Any]:
    return {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "n_jobs": -1,
    }


def _default_if() -> Dict[str, Any]:
    return {
        "n_estimators": 200,
        "max_samples": "auto",
        "contamination": "auto",
        "n_jobs": -1,
    }


@dataclass
class ExperimentConfig:
    """Reproducible configuration for one experiment run."""

    # Reproducibility & splits
    random_state: int = 42
    test_size: float = 0.2
    val_size: float = 0.2

    # Features
    use_derived_features: bool = True

    # Models
    logistic_regression: Dict[str, Any] = field(default_factory=_default_lr)
    random_forest: Dict[str, Any] = field(default_factory=_default_rf)
    isolation_forest: Dict[str, Any] = field(default_factory=_default_if)
    if_train_on_normal_only: bool = True

    # Validation / evaluation
    cv_folds: int = 5
    cv_scoring: str = "f1"
    threshold_metric: str = "f1"
    bootstrap_samples: int = 200          # bootstrap resamples for CIs (CPU-light)
    bootstrap_ci: float = 0.95

    # Explainability
    shap_max_samples: int = 200           # test rows explained
    shap_background_samples: int = 100    # background rows for LinearExplainer

    # Monitoring defaults
    drift_psi_threshold: float = 0.2      # PSI > 0.2 => significant drift
    drift_ks_threshold: float = 0.1       # KS statistic > 0.1 => flag
    drift_missing_delta: float = 0.05     # missing-rate change > 5pp => flag

    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be in (0, 1)")
        if not 0 < self.val_size < 1:
            raise ValueError("val_size must be in (0, 1)")
        if self.test_size + self.val_size >= 0.9:
            raise ValueError("train fraction would be <= 10%; reduce val/test sizes")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")


DEFAULT_CONFIG = ExperimentConfig()
