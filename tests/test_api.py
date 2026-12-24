"""Tests for the optional FastAPI inference service."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.models.trainer import ModelTrainer  # noqa: E402


@pytest.fixture
def client(prepared, tmp_path):
    trainer = ModelTrainer(random_state=42)
    trainer.create_random_forest(n_estimators=20)
    trainer.create_logistic_regression()
    trainer.create_isolation_forest()
    trainer.train_model("random_forest", prepared["X_train"], prepared["y_train"])
    trainer.train_model("logistic_regression", prepared["X_train"], prepared["y_train"])
    trainer.train_model("isolation_forest", prepared["X_train"], prepared["y_train"])
    trainer.select_threshold("random_forest", prepared["X_val"], prepared["y_val"])
    bundle = tmp_path / "bundle"
    trainer.save_bundle(str(bundle), preprocessor=prepared["prep"],
                        feature_names=prepared["feature_names"],
                        provenance={"source_type": "synthetic"})
    app = create_app(str(bundle))
    with TestClient(app) as c:
        yield c, prepared


class TestAPI:
    def test_health(self, client):
        c, _ = client
        r = c.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["data_source"] == "synthetic"
        assert "random_forest" in body["models"]

    def test_model_info(self, client):
        c, _ = client
        r = c.get("/model/info")
        assert r.status_code == 200
        body = r.json()
        assert "thresholds" in body
        assert "disclaimer" in body

    def test_predict_single(self, client):
        c, prepared = client
        record = prepared["test_df"].drop(columns=["label", "attack_cat"]).iloc[0].to_dict()
        r = c.post("/predict", json={"records": [record], "model": "random_forest"})
        assert r.status_code == 200
        body = r.json()
        assert body["n_records"] == 1
        assert body["data_source"] == "synthetic"
        res = body["results"][0]
        assert res["prediction"] in (0, 1)
        assert 0 <= res["attack_probability"] <= 1
        assert "disclaimer" in body

    def test_predict_batch(self, client):
        c, prepared = client
        records = prepared["test_df"].drop(columns=["label", "attack_cat"]).head(5).to_dict("records")
        r = c.post("/predict", json={"records": records, "model": "logistic_regression"})
        assert r.status_code == 200
        assert len(r.json()["results"]) == 5

    def test_predict_isolation_forest(self, client):
        c, prepared = client
        record = prepared["test_df"].drop(columns=["label", "attack_cat"]).iloc[0].to_dict()
        r = c.post("/predict", json={"records": [record], "model": "isolation_forest"})
        assert r.status_code == 200
        assert "anomaly_score" in r.json()["results"][0]

    def test_unknown_model_422(self, client):
        c, prepared = client
        record = prepared["test_df"].drop(columns=["label", "attack_cat"]).iloc[0].to_dict()
        r = c.post("/predict", json={"records": [record], "model": "nope"})
        assert r.status_code == 422

    def test_missing_features_422(self, client):
        c, _ = client
        r = c.post("/predict", json={"records": [{"dur": 1.0}], "model": "random_forest"})
        assert r.status_code == 422

    def test_empty_records_422(self, client):
        c, _ = client
        r = c.post("/predict", json={"records": []})
        assert r.status_code == 422

    def test_no_bundle_503(self, tmp_path):
        app = create_app(str(tmp_path / "nonexistent"))
        with TestClient(app) as c:
            assert c.get("/health").json()["status"] == "no_model"
            r = c.post("/predict", json={"records": [{"dur": 1.0}]})
            assert r.status_code == 503
