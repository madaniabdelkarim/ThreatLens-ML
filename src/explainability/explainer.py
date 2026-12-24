"""
Explainable AI for intrusion detection (SHAP + global importance).

What SHAP does — in plain language
----------------------------------
A model's prediction starts from a "base value" (the average model output
over the background data). Each feature then pushes that prediction up
(toward Attack) or down (toward Normal). SHAP values measure each push so
that, added together, they reconstruct the model output exactly
("local accuracy"). Positive SHAP => pushes toward Attack; negative =>
toward Normal; magnitude => strength of the push.

Important limits
----------------
- SHAP explains the MODEL, not the network. A large SHAP value is an
  association the model learned — NOT proof that the feature caused an
  attack, and NOT confirmation that an attack happened.
- TreeExplainer (Random Forest) is fast; LinearExplainer (Logistic
  Regression) is exact and near-instant. KernelExplainer is deliberately
  avoided (too slow on CPU for this project).
- Explanations are computed on a capped sample for memory/CPU reasons.
- For Logistic Regression, contributions live in log-odds (margin) space;
  for Random Forest with probability output they live in probability space.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    SHAP_AVAILABLE = False
    logger.warning("SHAP not available. Install with: pip install shap")


def _positive_class_shap(raw: Any) -> np.ndarray:
    """Normalize any shap output format to (n_samples, n_features) for class 1.

    Handles: ndarray (n,f,2) [shap>=0.45 tree probability output],
    ndarray (n,f) [linear/margin], list of two arrays [legacy],
    shap.Explanation objects.
    """
    if hasattr(raw, "values"):
        raw = raw.values
    if isinstance(raw, list):
        arr = np.asarray(raw[1]) if len(raw) == 2 else np.asarray(raw[0])
    else:
        arr = np.asarray(raw)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    return arr


class ModelExplainer:
    """Explain model predictions (global importance + local SHAP)."""

    def __init__(self, model: Any, feature_names: List[str], model_type: str = "random_forest"):
        self.model = model
        self.feature_names = list(feature_names)
        self.model_type = model_type
        self.global_importance: Optional[Dict[str, float]] = None
        self.shap_explainer: Optional[Any] = None
        self.shap_values: Optional[np.ndarray] = None      # (n, f), class 1
        self.expected_value: Optional[float] = None        # base value, class 1
        self.shap_space: str = "probability" if model_type == "random_forest" else "log-odds"

    # ------------------------------------------------------------------
    # Global importance (model-native)
    # ------------------------------------------------------------------
    def compute_global_importance(self) -> Dict[str, float]:
        if self.model_type == "random_forest":
            if not hasattr(self.model, "feature_importances_"):
                raise ValueError("Model doesn't have feature_importances_")
            imp = self.model.feature_importances_
        elif self.model_type == "logistic_regression":
            if not hasattr(self.model, "coef_"):
                raise ValueError("Model doesn't have coef_")
            imp = np.abs(self.model.coef_[0])
        else:
            logger.warning("Global importance not available for %s", self.model_type)
            self.global_importance = {}
            return self.global_importance
        self.global_importance = dict(
            sorted(zip(self.feature_names, imp), key=lambda x: x[1], reverse=True)
        )
        return self.global_importance

    def get_feature_importance_df(self, top_n: int = 20) -> pd.DataFrame:
        if self.global_importance is None:
            self.compute_global_importance()
        items = list(self.global_importance.items())[:top_n]
        return pd.DataFrame(items, columns=["Feature", "Importance"])

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------
    def initialize_shap(self, X_background: Optional[np.ndarray] = None) -> None:
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available; cannot initialize explainer.")
            return
        try:
            if self.model_type == "random_forest":
                self.shap_explainer = shap.TreeExplainer(self.model)
            elif self.model_type == "logistic_regression":
                if X_background is None:
                    logger.warning("LinearExplainer needs background data (training sample).")
                    return
                self.shap_explainer = shap.LinearExplainer(self.model, X_background)
                self.shap_space = "log-odds"
            else:
                logger.warning("SHAP not configured for %s", self.model_type)
                return
            logger.info("SHAP explainer initialized (%s)", type(self.shap_explainer).__name__)
        except Exception as e:
            logger.error("Failed to initialize SHAP: %s", e)
            self.shap_explainer = None

    def compute_shap_values(self, X: np.ndarray, max_samples: int = 100) -> np.ndarray:
        if not SHAP_AVAILABLE or self.shap_explainer is None:
            logger.warning("SHAP not available or not initialized")
            return np.array([])
        X_subset = np.asarray(X)[:max_samples]
        try:
            raw = self.shap_explainer.shap_values(X_subset)
            self.shap_values = _positive_class_shap(raw)
            self._X_display = X_subset
            ev = self.shap_explainer.expected_value
            ev_arr = np.asarray(ev)
            self.expected_value = float(ev_arr[1]) if ev_arr.ndim >= 1 and ev_arr.size == 2 else float(ev_arr.ravel()[0])
            return self.shap_values
        except Exception as e:
            logger.error("Failed to compute SHAP values: %s", e)
            return np.array([])

    def global_shap_importance(self) -> pd.DataFrame:
        """Mean |SHAP| per feature — global, direction-agnostic importance."""
        if self.shap_values is None or len(self.shap_values) == 0:
            return pd.DataFrame(columns=["Feature", "MeanAbsSHAP"])
        mean_abs = np.abs(self.shap_values).mean(axis=0)
        df = pd.DataFrame({"Feature": self.feature_names, "MeanAbsSHAP": mean_abs})
        return df.sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)

    def summary_plot_data(self, max_points: int = 2000) -> pd.DataFrame:
        """Long-format data for a beeswarm-style summary plot."""
        if self.shap_values is None or len(self.shap_values) == 0:
            return pd.DataFrame(columns=["Feature", "SHAP value", "Feature value"])
        sv = self.shap_values
        n, f = sv.shape
        rows = []
        # cap total points for browser performance
        per_feat = max(1, max_points // max(f, 1))
        for j, name in enumerate(self.feature_names):
            idx = np.arange(n)
            if n > per_feat:
                idx = np.linspace(0, n - 1, per_feat).astype(int)
            for i in idx:
                rows.append({"Feature": name, "SHAP value": float(sv[i, j]),
                             "Feature value": float(self._X_display[i, j]) if hasattr(self, "_X_display") else float("nan")})
        return pd.DataFrame(rows)

    def explain_prediction(self, X: np.ndarray, sample_index: int = 0) -> Dict:
        X = np.asarray(X)
        if sample_index >= len(X):
            raise ValueError(f"Sample index {sample_index} out of range")
        sample = X[sample_index]
        prediction = int(self.model.predict(sample.reshape(1, -1))[0])
        explanation: Dict = {
            "sample_index": sample_index,
            "prediction": prediction,
            "prediction_label": "Attack" if prediction == 1 else "Normal",
            "feature_values": dict(zip(self.feature_names, sample.tolist())),
            "shap_space": self.shap_space,
        }
        if hasattr(self.model, "predict_proba"):
            try:
                proba = self.model.predict_proba(sample.reshape(1, -1))[0]
                explanation["probabilities"] = {"Normal": float(proba[0]), "Attack": float(proba[1])}
            except Exception:
                pass

        if self.shap_values is not None and len(self.shap_values) > sample_index:
            vals = self.shap_values[sample_index]
            contrib = dict(zip(self.feature_names, vals.tolist()))
            explanation["shap_contributions"] = dict(
                sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
            )
            explanation["top_shap_features"] = list(explanation["shap_contributions"].keys())[:5]
            explanation["base_value"] = self.expected_value
            # Additivity check: base + sum(SHAP) ≈ model output in the
            # explainer's space (probability for RF, margin for LR).
            if self.model_type == "random_forest" and "probabilities" in explanation:
                output = explanation["probabilities"]["Attack"]
            elif hasattr(self.model, "decision_function"):
                output = float(self.model.decision_function(sample.reshape(1, -1))[0])
            else:
                output = None
            if output is not None and self.expected_value is not None:
                reconstructed = self.expected_value + float(vals.sum())
                explanation["model_output"] = float(output)
                explanation["shap_reconstruction"] = float(reconstructed)
                explanation["additivity_residual"] = float(abs(reconstructed - output))
        return explanation

    # ------------------------------------------------------------------
    def get_explanation_summary(self) -> str:
        summary = [
            "=" * 60,
            "Model Explainability Summary",
            "=" * 60,
            f"Model Type: {self.model_type}",
            f"Number of Features: {len(self.feature_names)}",
            "",
        ]
        if self.global_importance:
            summary.append("Top 10 Most Important Features (Global):")
            for i, (feat, score) in enumerate(list(self.global_importance.items())[:10]):
                summary.append(f"  {i + 1:2d}. {feat:30s} {score:.4f}")
        if SHAP_AVAILABLE and self.shap_explainer is not None:
            summary += ["", "SHAP: available for individual prediction explanations"]
            if self.shap_values is not None and len(self.shap_values):
                summary.append(f"SHAP computed for {len(self.shap_values)} samples "
                               f"({self.shap_space} space)")
        else:
            summary += ["", "SHAP: not available (install with: pip install shap)"]
        summary += [
            "",
            "Important Notes:",
            "  - Feature importance shows which features matter most overall",
            "  - SHAP shows how each feature contributes to individual predictions",
            "  - Importance/SHAP are associations, NOT causation",
            "  - Model predictions are statistical estimates, NOT confirmed attacks",
            "  - Always combine with domain expertise for real-world decisions",
        ]
        return "\n".join(summary)


def beginner_explanation_text() -> str:
    """Plain-language SHAP primer for the UI (accessible to beginners)."""
    return (
        "**How to read these explanations**\n\n"
        "Every prediction starts from a *base value* — the model's average output. "
        "Each feature then pushes the prediction toward **Attack** (positive SHAP value, "
        "shown in red) or toward **Normal** (negative SHAP value, shown in blue). "
        "The longer the bar, the stronger the push. Adding all the pushes to the base "
        "value reproduces the model's output exactly.\n\n"
        "**What this does NOT tell you**\n\n"
        "- A feature with a big SHAP value is not *proof* of an attack — it only shows "
        "what the model relied on.\n"
        "- SHAP explains the model's reasoning, not the real network. The model can be "
        "confidently wrong.\n"
        "- Explanations are computed on a limited sample because SHAP can be "
        "computationally expensive; TreeExplainer (Random Forest) is fast, while "
        "model-agnostic methods are avoided on CPU-only machines."
    )


def compare_model_explanations(
    models: Dict[str, Any], feature_names: List[str], X_sample: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """Side-by-side global importance across models (association, not causality)."""
    comparison: Dict[str, Any] = {"Feature": feature_names}
    for name, model in models.items():
        explainer = ModelExplainer(model, feature_names, model_type=name)
        importance = explainer.compute_global_importance()
        comparison[name] = [importance.get(f, 0.0) for f in feature_names]
    return pd.DataFrame(comparison)
