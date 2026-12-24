"""Tests for SHAP explainability (correct shapes, additivity, fallbacks)."""

import numpy as np
import pytest

from src.explainability.explainer import (
    SHAP_AVAILABLE,
    ModelExplainer,
    _positive_class_shap,
    compare_model_explanations,
)
from src.models.trainer import ModelTrainer

pytestmark = pytest.mark.skipif(not SHAP_AVAILABLE, reason="shap not installed")


@pytest.fixture
def rf_explainer(prepared):
    t = ModelTrainer(random_state=42)
    t.create_random_forest(n_estimators=30)
    t.train_model("random_forest", prepared["X_train"], prepared["y_train"])
    expl = ModelExplainer(t.models["random_forest"], prepared["feature_names"],
                          model_type="random_forest")
    return expl, prepared


class TestShapeNormalization:
    def test_3d_array(self):
        raw = np.random.default_rng(0).normal(size=(5, 4, 2))
        out = _positive_class_shap(raw)
        assert out.shape == (5, 4)
        np.testing.assert_allclose(out, raw[:, :, 1])

    def test_legacy_list(self):
        a = np.zeros((5, 4)); b = np.ones((5, 4))
        out = _positive_class_shap([a, b])
        np.testing.assert_allclose(out, b)

    def test_2d_array(self):
        raw = np.ones((5, 4))
        assert _positive_class_shap(raw).shape == (5, 4)


class TestRFExplainer:
    def test_shap_shape_and_additivity(self, rf_explainer):
        expl, prepared = rf_explainer
        expl.initialize_shap()
        vals = expl.compute_shap_values(prepared["X_test"], max_samples=25)
        assert vals.shape == (25, len(prepared["feature_names"]))
        explanation = expl.explain_prediction(prepared["X_test"], sample_index=0)
        assert "shap_contributions" in explanation
        assert "base_value" in explanation
        # RF probability-space additivity: base + sum(SHAP) ≈ P(attack)
        assert explanation["additivity_residual"] < 1e-6

    def test_global_shap_importance(self, rf_explainer):
        expl, prepared = rf_explainer
        expl.initialize_shap()
        expl.compute_shap_values(prepared["X_test"], max_samples=25)
        df = expl.global_shap_importance()
        assert len(df) == len(prepared["feature_names"])
        assert df["MeanAbsSHAP"].is_monotonic_decreasing

    def test_summary_plot_data(self, rf_explainer):
        expl, prepared = rf_explainer
        expl.initialize_shap()
        expl.compute_shap_values(prepared["X_test"], max_samples=20)
        df = expl.summary_plot_data(max_points=200)
        assert {"Feature", "SHAP value", "Feature value"} <= set(df.columns)
        assert len(df) <= 200 + len(prepared["feature_names"])

    def test_global_importance_native(self, rf_explainer):
        expl, _ = rf_explainer
        imp = expl.compute_global_importance()
        assert len(imp) > 0
        assert max(imp.values()) <= 1.0


class TestLRExplainer:
    def test_linear_explainer(self, prepared):
        t = ModelTrainer(random_state=42)
        t.create_logistic_regression()
        t.train_model("logistic_regression", prepared["X_train"], prepared["y_train"])
        expl = ModelExplainer(t.models["logistic_regression"], prepared["feature_names"],
                              model_type="logistic_regression")
        expl.initialize_shap(prepared["X_train"][:50])
        vals = expl.compute_shap_values(prepared["X_test"], max_samples=15)
        assert vals.shape == (15, len(prepared["feature_names"]))
        explanation = expl.explain_prediction(prepared["X_test"], sample_index=0)
        assert explanation["shap_space"] == "log-odds"
        assert explanation["additivity_residual"] < 1e-6

    def test_linear_requires_background(self, prepared):
        t = ModelTrainer(random_state=42)
        t.create_logistic_regression()
        t.train_model("logistic_regression", prepared["X_train"], prepared["y_train"])
        expl = ModelExplainer(t.models["logistic_regression"], prepared["feature_names"],
                              model_type="logistic_regression")
        expl.initialize_shap(None)
        assert expl.shap_explainer is None


class TestFallback:
    def test_no_shap_returns_empty(self, rf_explainer, monkeypatch):
        expl, prepared = rf_explainer
        monkeypatch.setattr("src.explainability.explainer.SHAP_AVAILABLE", False)
        expl.initialize_shap()
        assert expl.compute_shap_values(prepared["X_test"]) .size == 0

    def test_compare_models(self, prepared):
        t = ModelTrainer(random_state=42)
        t.create_random_forest(n_estimators=20)
        t.create_logistic_regression()
        t.train_model("random_forest", prepared["X_train"], prepared["y_train"])
        t.train_model("logistic_regression", prepared["X_train"], prepared["y_train"])
        df = compare_model_explanations(t.models, prepared["feature_names"])
        assert "random_forest" in df.columns and "logistic_regression" in df.columns
