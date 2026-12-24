"""End-to-end integration test: run the real experiment script on short data."""

import json

import pytest

import train
from src.models.trainer import ModelTrainer


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    models = tmp_path_factory.mktemp("models")
    meta = train.main([
        "--n-samples", "900",
        "--output-dir", str(out),
        "--models-dir", str(models),
        "--no-shap",
    ])
    return out, models, meta


class TestExperiment:
    def test_artifacts_exist(self, experiment):
        out, models, _ = experiment
        for name in ("data_validation.json", "model_comparison.csv",
                     "experiment_metadata.json", "cv_results.json",
                     "threshold_selection.json", "confidence_intervals.json",
                     "baselines.json", "error_analysis.json",
                     "preprocessing_report.txt", "feature_importance.csv"):
            assert (out / name).exists(), f"missing artifact {name}"
        assert (models / "bundle_metadata.json").exists()
        assert (models / "preprocessor.joblib").exists()
        assert (models / "monitoring_reference.csv").exists()

    def test_metadata_honesty(self, experiment):
        _, _, meta = experiment
        assert meta["data_source"] == "synthetic"
        assert "SYNTHETIC" in meta["warning"]
        assert all(v == 0 for v in meta["split_contamination"].values())
        assert meta["n_train"] > meta["n_val"] > 0
        assert "label" not in meta["feature_names"]

    def test_metrics_in_range(self, experiment):
        out, _, _ = experiment
        for name in ("logistic_regression", "random_forest", "isolation_forest"):
            r = json.loads((out / f"{name}_results.json").read_text())
            assert r["split"] == "test"
            assert 0 <= r["accuracy"] <= 1
            assert 0 <= r["roc_auc"] <= 1
            assert 0 <= r["pr_auc"] <= 1

    def test_thresholds_selected_on_validation(self, experiment):
        out, _, meta = experiment
        sel = json.loads((out / "threshold_selection.json").read_text())
        for name in ("logistic_regression", "random_forest"):
            assert 0 < sel["thresholds"][name] < 1
            assert meta["thresholds"][name] == sel["thresholds"][name]

    def test_bundle_reloads_and_predicts(self, experiment):
        _, models, _ = experiment
        trainer = ModelTrainer.load_bundle(str(models))
        assert trainer.preprocessor is not None
        assert len(trainer.feature_names) > 0
        import pandas as pd
        ref = pd.read_csv(models / "monitoring_reference.csv")
        X = trainer.preprocessor.transform_features(ref.head(10))
        preds = trainer.predict("random_forest", X)
        assert len(preds) == 10
        assert set(preds).issubset({0, 1})

    def test_synthetic_learnable(self, experiment):
        out, _, _ = experiment
        r = json.loads((out / "random_forest_results.json").read_text())
        # generator v2 has signal; a no-signal generator would give ~0.5
        assert r["roc_auc"] > 0.8
