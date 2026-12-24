"""Tests for evaluation metrics, CIs, baselines, thresholds, error analysis."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (
    ModelEvaluator,
    baseline_metrics,
    bootstrap_metric_ci,
    compute_threshold_metrics,
    select_best_threshold,
)


@pytest.fixture
def evaluator():
    return ModelEvaluator()


@pytest.fixture
def preds():
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 0])
    y_proba = np.array([
        [0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7],
        [0.8, 0.2], [0.6, 0.4], [0.7, 0.3], [0.1, 0.9],
        [0.2, 0.8], [0.9, 0.1],
    ])
    return y_true, y_pred, y_proba


class TestMetrics:
    def test_keys_and_split(self, evaluator, preds):
        y_true, y_pred, y_proba = preds
        r = evaluator.evaluate_model("m", y_true, y_pred, y_proba, split="test")
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
                  "confusion_matrix", "false_positive_rate", "false_negative_rate"):
            assert k in r
        assert r["split"] == "test"

    def test_precision_recall_values(self, evaluator):
        y_true = np.array([0, 1, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        r = evaluator.evaluate_model("m", y_true, y_pred)
        assert r["tp"] == 2 and r["fp"] == 0 and r["fn"] == 1 and r["tn"] == 1
        assert r["precision"] == 1.0
        assert r["recall"] == pytest.approx(2 / 3)

    def test_cm_always_2x2(self, evaluator):
        r = evaluator.evaluate_model("m", np.zeros(5, int), np.zeros(5, int))
        assert np.array(r["confusion_matrix"]).shape == (2, 2)

    def test_fpr_fnr(self, evaluator):
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 1, 1])
        r = evaluator.evaluate_model("m", y_true, y_pred)
        assert r["false_positive_rate"] == 0.5

    def test_no_proba(self, evaluator):
        r = evaluator.evaluate_model("m", np.array([0, 1]), np.array([0, 1]))
        assert "roc_auc" not in r

    def test_compare_models(self, evaluator, preds):
        y_true, y_pred, y_proba = preds
        evaluator.evaluate_model("a", y_true, y_pred, y_proba)
        evaluator.evaluate_model("b", y_true, y_pred, y_proba)
        df = evaluator.compare_models()
        assert len(df) == 2 and "Model" in df.columns

    def test_error_analysis(self, evaluator):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(100, 4))
        y_true = (X[:, 0] > 0).astype(int)
        y_pred = y_true.copy()
        y_pred[:10] = 1 - y_pred[:10]
        names = ["a", "b", "c", "d"]
        proba = np.column_stack([1 - y_pred, y_pred]).astype(float)
        res = evaluator.analyze_prediction_errors(X, y_true, y_pred, names, y_proba=proba)
        assert res["n_false_positives"] + res["n_false_negatives"] == 10
        assert "top_fp_differing_features" in res or "top_fn_differing_features" in res
        assert "most_confident_errors" in res


class TestThresholds:
    def test_table_and_selection(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        proba = np.array([0.1, 0.4, 0.6, 0.8, 0.3, 0.7])
        table = compute_threshold_metrics(y_true, proba, np.array([0.3, 0.5, 0.7]))
        assert len(table) == 3
        assert {"fpr", "fnr"} <= set(table.columns)
        best = select_best_threshold(table, "f1")
        assert best["f1"] == table["f1"].max()

    def test_lower_threshold_more_recall(self):
        y_true = np.array([0, 0, 1, 1])
        proba = np.array([0.1, 0.2, 0.8, 0.9])
        low = compute_threshold_metrics(y_true, proba, np.array([0.15]))
        high = compute_threshold_metrics(y_true, proba, np.array([0.85]))
        assert low["recall"].iloc[0] >= high["recall"].iloc[0]


class TestUncertaintyAndBaselines:
    def test_bootstrap_ci_bounds(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 400)
        scores = np.clip(y * 0.6 + rng.normal(0, 0.25, 400), 0, 1)
        ci = bootstrap_metric_ci(y, scores, metric="roc_auc", n_boot=60, seed=1)
        assert 0 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1

    def test_bootstrap_f1(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, 300)
        scores = np.clip(y * 0.7 + rng.normal(0, 0.2, 300), 0, 1)
        ci = bootstrap_metric_ci(y, scores, metric="f1", n_boot=40, seed=2, threshold=0.5)
        assert 0 <= ci["ci_low"] <= ci["ci_high"] <= 1

    def test_baselines(self):
        rng = np.random.default_rng(3)
        y_train = rng.choice([0, 1], 500, p=[0.8, 0.2])
        y_test = rng.choice([0, 1], 200, p=[0.8, 0.2])
        b = baseline_metrics(y_train, y_test)
        assert "most_frequent" in b and "stratified" in b
        assert b["most_frequent"]["recall"] == 0.0  # never predicts attack
        assert b["most_frequent"]["accuracy"] >= 0.6
