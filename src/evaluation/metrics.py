"""
Rigorous evaluation for intrusion detection.

Metric semantics (why each matters for IDS)
-------------------------------------------
- Accuracy: overall correctness — MISLEADING under class imbalance
  (a "always Normal" model scores 95% on 95%-normal traffic).
- Precision: of flagged flows, how many are real attacks? Low precision
  => alert fatigue for analysts.
- Recall: of real attacks, how many were caught? Low recall => breaches.
- F1: harmonic mean of precision/recall at ONE threshold.
- ROC-AUC: ranking quality across thresholds; can look optimistic when
  negatives dominate.
- PR-AUC: precision/recall trade-off; the honest summary for imbalanced
  attack detection (baseline = attack prevalence).
- FPR / FNR: operational costs (false alarms vs missed attacks).

Split discipline
----------------
- TRAIN metrics diagnose fit (overfitting gap).
- VALIDATION metrics drive threshold selection.
- TEST metrics are computed ONCE, after all choices are frozen, and are
  the only numbers reported as final performance.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation for intrusion detection."""

    def __init__(self):
        self.evaluation_results: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    def evaluate_model(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        split: str = "test",
    ) -> Dict:
        """Compute metrics. ``split`` records WHICH data this is (train/val/test)."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        results: Dict = {
            "model_name": model_name,
            "split": split,
            "n_samples": int(len(y_true)),
            "threshold": threshold,
        }

        results["accuracy"] = float(accuracy_score(y_true, y_pred))
        results["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        results["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
        results["f1"] = float(f1_score(y_true, y_pred, zero_division=0))

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        results["confusion_matrix"] = cm.tolist()
        results["tn"], results["fp"] = int(cm[0, 0]), int(cm[0, 1])
        results["fn"], results["tp"] = int(cm[1, 0]), int(cm[1, 1])
        results["false_positive_rate"] = (
            results["fp"] / (results["fp"] + results["tn"])
            if (results["fp"] + results["tn"]) > 0 else 0.0
        )
        results["false_negative_rate"] = (
            results["fn"] / (results["fn"] + results["tp"])
            if (results["fn"] + results["tp"]) > 0 else 0.0
        )

        if y_proba is not None:
            try:
                y_proba = np.asarray(y_proba)
                scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                results["roc_auc"] = float(roc_auc_score(y_true, scores))
                results["pr_auc"] = float(average_precision_score(y_true, scores))
                fpr, tpr, roc_thr = roc_curve(y_true, scores)
                results["roc_curve"] = {
                    "fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": roc_thr.tolist(),
                }
                prec, rec, pr_thr = precision_recall_curve(y_true, scores)
                results["pr_curve"] = {
                    "precision": prec.tolist(), "recall": rec.tolist(), "thresholds": pr_thr.tolist(),
                }
            except Exception as e:  # single-class edge cases
                logger.warning("Could not compute ROC/PR metrics: %s", e)

        results["classification_report"] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        self.evaluation_results[model_name] = results
        return results

    # ------------------------------------------------------------------
    def compare_models(self) -> pd.DataFrame:
        if not self.evaluation_results:
            return pd.DataFrame()
        rows = []
        for name, r in self.evaluation_results.items():
            rows.append({
                "Model": name,
                "Split": r.get("split", "test"),
                "Accuracy": r.get("accuracy", 0),
                "Precision": r.get("precision", 0),
                "Recall": r.get("recall", 0),
                "F1-Score": r.get("f1", 0),
                "ROC-AUC": r.get("roc_auc", None),
                "PR-AUC": r.get("pr_auc", None),
                "False Positive Rate": r.get("false_positive_rate", 0),
                "False Negative Rate": r.get("false_negative_rate", 0),
                "True Positives": r.get("tp", 0),
                "False Positives": r.get("fp", 0),
                "True Negatives": r.get("tn", 0),
                "False Negatives": r.get("fn", 0),
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def get_evaluation_report(self, model_name: str) -> str:
        if model_name not in self.evaluation_results:
            return f"No evaluation results for {model_name}"
        r = self.evaluation_results[model_name]
        report = [
            "=" * 60,
            f"Evaluation Report: {model_name}  [split={r.get('split', '?')}]",
            "=" * 60,
            f"Samples: {r['n_samples']}",
            "",
            "Classification Metrics:",
            f"  Accuracy:  {r['accuracy']:.4f}",
            f"  Precision: {r['precision']:.4f}",
            f"  Recall:    {r['recall']:.4f}",
            f"  F1-Score:  {r['f1']:.4f}",
        ]
        if "roc_auc" in r:
            report.append(f"  ROC-AUC:   {r['roc_auc']:.4f}")
        if "pr_auc" in r:
            report.append(f"  PR-AUC:    {r['pr_auc']:.4f}")
        report += [
            "",
            "Confusion Matrix:",
            f"  True Positives:  {r['tp']}",
            f"  False Positives: {r['fp']}",
            f"  True Negatives:  {r['tn']}",
            f"  False Negatives: {r['fn']}",
            "",
            "Error Rates:",
            f"  False Positive Rate: {r['false_positive_rate']:.4f}",
            f"  False Negative Rate: {r['false_negative_rate']:.4f}",
            "",
            "Interpretation:",
            f"  - Precision {r['precision']:.2%}: of predicted attacks, this share were real.",
            f"  - Recall {r['recall']:.2%}: of real attacks, this share were detected.",
        ]
        if r["false_positive_rate"] > 0.1:
            report.append(
                f"  - WARNING: high FPR ({r['false_positive_rate']:.2%}) — alert fatigue risk."
            )
        if r["false_negative_rate"] > 0.2:
            report.append(
                f"  - WARNING: high FNR ({r['false_negative_rate']:.2%}) — many attacks missed."
            )
        return "\n".join(report)

    # ------------------------------------------------------------------
    def analyze_prediction_errors(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        feature_names: List[str],
        y_proba: Optional[np.ndarray] = None,
        top_k: int = 10,
    ) -> Dict:
        """FP/FN investigation: feature profiles + most confident mistakes."""
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        fp_mask = (y_pred == 1) & (y_true == 0)
        fn_mask = (y_pred == 0) & (y_true == 1)
        tp_mask = (y_pred == 1) & (y_true == 1)
        tn_mask = (y_pred == 0) & (y_true == 0)

        analysis: Dict = {
            "n_false_positives": int(fp_mask.sum()),
            "n_false_negatives": int(fn_mask.sum()),
        }

        def _means(mask):
            return dict(zip(feature_names, X[mask].mean(axis=0).tolist())) if mask.any() else {}

        analysis["false_positive_feature_means"] = _means(fp_mask)
        analysis["false_negative_feature_means"] = _means(fn_mask)
        analysis["true_positive_feature_means"] = _means(tp_mask)
        analysis["true_negative_feature_means"] = _means(tn_mask)

        # Standardized difference: which features distinguish errors from
        # correct predictions? (mean_err - mean_correct) / pooled_std
        correct_mask = tp_mask | tn_mask
        if correct_mask.any():
            std = X.std(axis=0) + 1e-12
            if fp_mask.any():
                diff = (X[fp_mask].mean(axis=0) - X[correct_mask].mean(axis=0)) / std
                order = np.argsort(-np.abs(diff))[:top_k]
                analysis["top_fp_differing_features"] = [
                    {"feature": feature_names[i], "std_diff": float(diff[i])} for i in order
                ]
            if fn_mask.any():
                diff = (X[fn_mask].mean(axis=0) - X[correct_mask].mean(axis=0)) / std
                order = np.argsort(-np.abs(diff))[:top_k]
                analysis["top_fn_differing_features"] = [
                    {"feature": feature_names[i], "std_diff": float(diff[i])} for i in order
                ]

        # Most confident errors (high probability, wrong label)
        if y_proba is not None:
            scores = np.asarray(y_proba)
            scores = scores[:, 1] if scores.ndim == 2 else scores
            err_mask = fp_mask | fn_mask
            err_idx = np.where(err_mask)[0]
            if len(err_idx):
                conf = np.where(y_pred[err_idx] == 1, scores[err_idx], 1 - scores[err_idx])
                order = err_idx[np.argsort(-conf)[:top_k]]
                analysis["most_confident_errors"] = [
                    {
                        "index": int(i),
                        "true_label": int(y_true[i]),
                        "predicted": int(y_pred[i]),
                        "attack_score": float(scores[i]),
                    }
                    for i in order
                ]
        return analysis


# ---------------------------------------------------------------------------
# Threshold analysis
# ---------------------------------------------------------------------------

def compute_threshold_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Precision/recall/F1/FPR/FNR across candidate thresholds."""
    if thresholds is None:
        thresholds = np.arange(0.05, 0.96, 0.05)
    y_true = np.asarray(y_true)
    scores = np.asarray(y_proba)
    scores = scores[:, 1] if scores.ndim == 2 else scores
    rows = []
    for thr in thresholds:
        y_pred = (scores >= thr).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        rows.append({
            "threshold": float(thr),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
            "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        })
    return pd.DataFrame(rows)


def select_best_threshold(threshold_df: pd.DataFrame, metric: str = "f1") -> Dict:
    """Row maximizing ``metric``. Call ONLY on validation-derived tables."""
    if metric not in threshold_df.columns:
        raise ValueError(f"Metric '{metric}' not in threshold table")
    best = threshold_df.loc[threshold_df[metric].idxmax()]
    return best.to_dict()


# ---------------------------------------------------------------------------
# Uncertainty & baselines
# ---------------------------------------------------------------------------

def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric: str = "roc_auc",
    n_boot: int = 200,
    ci: float = 0.95,
    seed: int = 42,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Percentile bootstrap CI for a test-set metric (CPU-light).

    ``metric`` in {roc_auc, pr_auc, f1, precision, recall, accuracy}.
    For threshold metrics, predictions = (score >= threshold).
    Resamples with a single class are skipped for AUC metrics.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(y_score)
    scores = scores[:, 1] if scores.ndim == 2 else scores
    rng = np.random.default_rng(seed)
    n = len(y_true)

    def _compute(idx):
        yt, ys = y_true[idx], scores[idx]
        if metric == "roc_auc":
            if len(np.unique(yt)) < 2:
                return None
            return roc_auc_score(yt, ys)
        if metric == "pr_auc":
            if len(np.unique(yt)) < 2:
                return None
            return average_precision_score(yt, ys)
        yp = (ys >= threshold).astype(int)
        if metric == "f1":
            return f1_score(yt, yp, zero_division=0)
        if metric == "precision":
            return precision_score(yt, yp, zero_division=0)
        if metric == "recall":
            return recall_score(yt, yp, zero_division=0)
        if metric == "accuracy":
            return accuracy_score(yt, yp)
        raise ValueError(f"Unknown metric: {metric}")

    point = _compute(np.arange(n))
    vals = []
    for _ in range(n_boot):
        v = _compute(rng.integers(0, n, n))
        if v is not None:
            vals.append(v)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(vals, [alpha, 1 - alpha]) if vals else (float("nan"), float("nan"))
    return {"point": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "ci_level": ci, "n_boot": n_boot, "metric": metric}


def baseline_metrics(y_train: np.ndarray, y_test: np.ndarray, seed: int = 42) -> Dict[str, Dict]:
    """Dummy baselines to contextualize model skill.

    - majority: always predicts the majority training class.
    - stratified: random predictions respecting training class priors.
    A model that cannot beat these has learned nothing useful.
    """
    out = {}
    for strategy in ("most_frequent", "stratified"):
        dummy = DummyClassifier(strategy=strategy, random_state=seed)
        dummy.fit(np.zeros((len(y_train), 1)), y_train)
        yp = dummy.predict(np.zeros((len(y_test), 1)))
        out[strategy] = {
            "accuracy": float(accuracy_score(y_test, yp)),
            "precision": float(precision_score(y_test, yp, zero_division=0)),
            "recall": float(recall_score(y_test, yp, zero_division=0)),
            "f1": float(f1_score(y_test, yp, zero_division=0)),
        }
    return out
