"""Tests for model training, thresholds, persistence and bundles."""

import json

import numpy as np
import pytest

from src.config import ExperimentConfig
from src.models.trainer import ModelTrainer


@pytest.fixture
def trainer():
    return ModelTrainer(random_state=42)


class TestCreation:
    def test_lr_uses_alpha_not_deprecated_C(self, trainer):
        model = trainer.create_logistic_regression()
        assert model.alpha == 1.0
        assert model.random_state == 42

    def test_legacy_C_translated(self, trainer):
        model = trainer.create_logistic_regression(C=2.0)
        assert model.alpha == pytest.approx(0.5)

    def test_rf_params(self, trainer):
        model = trainer.create_random_forest(n_estimators=30)
        assert model.n_estimators == 30

    def test_if_params(self, trainer):
        model = trainer.create_isolation_forest()
        assert model.contamination == "auto"


class TestTraining:
    def test_lr_train_val_gap(self, trainer, prepared):
        trainer.create_logistic_regression()
        res = trainer.train_model("logistic_regression", prepared["X_train"],
                                  prepared["y_train"], prepared["X_val"], prepared["y_val"])
        assert "train_accuracy" in res and "val_accuracy" in res
        assert res["val_accuracy"] > 0.7

    def test_if_normal_only(self, trainer, prepared):
        trainer.create_isolation_forest()
        res = trainer.train_model("isolation_forest", prepared["X_train"], prepared["y_train"])
        n_normal = int((prepared["y_train"] == 0).sum())
        assert res["n_train_samples"] == n_normal
        assert res["trained_on_normal_only"] is True

    def test_predict_with_threshold(self, trainer, prepared):
        trainer.create_random_forest(n_estimators=30)
        trainer.train_model("random_forest", prepared["X_train"], prepared["y_train"])
        trainer.thresholds["random_forest"] = 0.9
        preds = trainer.predict("random_forest", prepared["X_test"])
        assert set(preds).issubset({0, 1})
        # higher threshold => fewer predicted attacks than at 0.1
        trainer.thresholds["random_forest"] = 0.1
        assert preds.sum() <= trainer.predict("random_forest", prepared["X_test"]).sum()

    def test_if_predict_and_score(self, trainer, prepared):
        trainer.create_isolation_forest()
        trainer.train_model("isolation_forest", prepared["X_train"], prepared["y_train"])
        preds = trainer.predict("isolation_forest", prepared["X_test"])
        scores = trainer.anomaly_score("isolation_forest", prepared["X_test"])
        assert set(preds).issubset({0, 1})
        assert len(scores) == len(preds)
        with pytest.raises(ValueError):
            trainer.predict_proba("isolation_forest", prepared["X_test"])

    def test_threshold_selection_on_validation(self, trainer, prepared):
        trainer.create_logistic_regression()
        trainer.train_model("logistic_regression", prepared["X_train"], prepared["y_train"])
        res = trainer.select_threshold("logistic_regression", prepared["X_val"], prepared["y_val"])
        assert 0 < res["threshold"] < 1
        assert "table" in res and len(res["table"]) > 5
        assert trainer.thresholds["logistic_regression"] == res["threshold"]

    def test_cross_validate(self, trainer, prepared):
        trainer.create_logistic_regression()
        res = trainer.cross_validate("logistic_regression", prepared["X_train"],
                                     prepared["y_train"], cv=3)
        assert len(res["scores"]) == 3
        assert res["mean_score"] > 0.5

    def test_reproducibility(self, prepared):
        preds = []
        for _ in range(2):
            t = ModelTrainer(random_state=42)
            t.create_random_forest(n_estimators=20)
            t.train_model("random_forest", prepared["X_train"], prepared["y_train"])
            preds.append(t.predict("random_forest", prepared["X_test"]))
        np.testing.assert_array_equal(preds[0], preds[1])


class TestPersistence:
    def test_save_load_with_metadata(self, trainer, prepared, tmp_path):
        trainer.create_random_forest(n_estimators=20)
        trainer.train_model("random_forest", prepared["X_train"], prepared["y_train"])
        trainer.thresholds["random_forest"] = 0.42
        path = tmp_path / "rf.joblib"
        trainer.save_model("random_forest", str(path))
        meta_path = tmp_path / "rf_metadata.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text())
        assert meta["threshold"] == 0.42
        assert "sklearn" in meta["versions"]

        t2 = ModelTrainer()
        t2.load_model("random_forest", str(path))
        assert t2.thresholds["random_forest"] == 0.42
        np.testing.assert_array_equal(
            trainer.predict("random_forest", prepared["X_test"]),
            t2.predict("random_forest", prepared["X_test"]),
        )

    def test_bundle_roundtrip(self, trainer, prepared, tmp_path):
        trainer.create_logistic_regression()
        trainer.create_random_forest(n_estimators=20)
        trainer.train_model("logistic_regression", prepared["X_train"], prepared["y_train"])
        trainer.train_model("random_forest", prepared["X_train"], prepared["y_train"])
        trainer.select_threshold("random_forest", prepared["X_val"], prepared["y_val"])
        trainer.save_bundle(str(tmp_path / "bundle"), preprocessor=prepared["prep"],
                            feature_names=prepared["feature_names"],
                            provenance={"source_type": "synthetic"})
        loaded = ModelTrainer.load_bundle(str(tmp_path / "bundle"))
        assert set(loaded.models) == {"logistic_regression", "random_forest"}
        assert loaded.provenance["source_type"] == "synthetic"
        X = loaded.preprocessor.transform_features(prepared["test_df"])
        np.testing.assert_allclose(
            loaded.predict_proba("random_forest", X),
            trainer.predict_proba("random_forest", prepared["X_test"]),
        )

    def test_unknown_model_raises(self, trainer, prepared):
        with pytest.raises(ValueError):
            trainer.train_model("nope", prepared["X_train"], prepared["y_train"])
