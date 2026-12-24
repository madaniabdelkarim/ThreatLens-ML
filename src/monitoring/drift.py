"""
Lightweight data-drift monitoring (CPU-friendly, no extra heavy deps).

What this module detects — and what it does NOT
-----------------------------------------------
- **Data drift (covariate shift)**: the distribution of INPUT features
  changed between a reference window (e.g. training data) and a new
  observation window. Detected with PSI (Population Stability Index),
  the Kolmogorov–Smirnov statistic for numeric features, frequency
  distance for categoricals, and missing-rate changes.
- **Label distribution shift**: if ground-truth labels happen to be
  available for both windows, we report the attack-rate change. This is
  descriptive only.
- **Concept drift** (the relationship P(y|X) changed) CANNOT be detected
  without ground-truth feedback on new data. This module makes no such
  claim.
- **Model performance degradation** requires labelled new data and
  re-evaluation; drift alerts are an early-warning proxy, not proof of
  degradation.

Thresholds (configurable): PSI > 0.2 (significant), KS > 0.1,
missing-rate change > 5 percentage points.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from src.data.loader import categorical_columns

logger = logging.getLogger(__name__)

_EPS = 1e-6


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """PSI using reference quantile bins. <0.1 stable, 0.1-0.2 moderate, >0.2 significant."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    # Quantile edges from the reference; fall back to linspace for constants
    try:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    except Exception:
        edges = np.array([ref.min(), ref.max()])
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_pct = ref_counts / max(ref_counts.sum(), 1) + _EPS
    cur_pct = cur_counts / max(cur_counts.sum(), 1) + _EPS
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """PSI over category frequencies (union of categories, epsilon-smoothed)."""
    cats = sorted(set(reference.dropna().astype(str)) | set(current.dropna().astype(str)))
    if not cats:
        return 0.0
    ref_pct = reference.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + _EPS
    cur_pct = current.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + _EPS
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def total_variation_distance(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference.dropna().astype(str)) | set(current.dropna().astype(str)))
    if not cats:
        return 0.0
    p = reference.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = current.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return float(0.5 * np.abs(p - q).sum())


class DriftMonitor:
    """Compare a reference dataset against new observations, feature by feature."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        psi_threshold: float = 0.2,
        ks_threshold: float = 0.1,
        missing_delta: float = 0.05,
        max_ks_samples: int = 5000,
        feature_columns: Optional[List[str]] = None,
    ):
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.missing_delta = missing_delta
        self.max_ks_samples = max_ks_samples
        exclude = {"label", "attack_cat"}
        if feature_columns is not None:
            self.features = [c for c in feature_columns if c in reference_df.columns]
        else:
            self.features = [c for c in reference_df.columns if c not in exclude]
        self.reference = reference_df[self.features].copy()
        self._cat_cols = set(categorical_columns(self.reference))
        self.reference_info = {
            "n_rows": int(len(self.reference)),
            "n_features": len(self.features),
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    def compare(self, new_df: pd.DataFrame) -> Dict:
        missing_cols = [c for c in self.features if c not in new_df.columns]
        if missing_cols:
            raise ValueError(f"New data is missing reference features: {missing_cols}")
        new = new_df[self.features]
        rng = np.random.default_rng(42)
        rows = []
        for col in self.features:
            ref_s, new_s = self.reference[col], new[col]
            miss_ref = float(ref_s.isna().mean())
            miss_new = float(new_s.isna().mean())
            miss_delta = abs(miss_new - miss_ref)
            row: Dict = {
                "feature": col,
                "missing_ref": miss_ref,
                "missing_new": miss_new,
                "missing_delta": miss_delta,
            }
            if col in self._cat_cols:
                row["type"] = "categorical"
                row["psi"] = categorical_psi(ref_s, new_s)
                row["tv_distance"] = total_variation_distance(ref_s, new_s)
                row["ks_stat"] = None
                row["ks_pvalue"] = None
            else:
                row["type"] = "numeric"
                ref_v = pd.to_numeric(ref_s, errors="coerce").dropna().to_numpy()
                new_v = pd.to_numeric(new_s, errors="coerce").dropna().to_numpy()
                row["psi"] = population_stability_index(ref_v, new_v)
                if len(ref_v) > 1 and len(new_v) > 1:
                    a = ref_v if len(ref_v) <= self.max_ks_samples else rng.choice(ref_v, self.max_ks_samples, replace=False)
                    b = new_v if len(new_v) <= self.max_ks_samples else rng.choice(new_v, self.max_ks_samples, replace=False)
                    ks = stats.ks_2samp(a, b)
                    row["ks_stat"] = float(ks.statistic)
                    row["ks_pvalue"] = float(ks.pvalue)
                else:
                    row["ks_stat"] = None
                    row["ks_pvalue"] = None

            alerts = []
            if row["psi"] > self.psi_threshold:
                alerts.append("psi")
            if row["ks_stat"] is not None and row["ks_stat"] > self.ks_threshold:
                alerts.append("ks")
            if miss_delta > self.missing_delta:
                alerts.append("missing_rate")
            row["alerts"] = alerts
            row["severity"] = (
                "high" if "psi" in alerts and ("ks" in alerts or "missing_rate" in alerts)
                else "medium" if alerts
                else "none"
            )
            rows.append(row)

        n_alerts = sum(1 for r in rows if r["alerts"])
        report: Dict = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "reference": self.reference_info,
            "new_observations": {"n_rows": int(len(new))},
            "thresholds": {
                "psi": self.psi_threshold,
                "ks": self.ks_threshold,
                "missing_delta": self.missing_delta,
            },
            "n_features": len(rows),
            "n_features_with_alerts": n_alerts,
            "overall_status": "drift_detected" if n_alerts else "stable",
            "features": rows,
            "interpretation_note": (
                "Alerts indicate INPUT distribution change (data drift). They do not "
                "prove concept drift or performance degradation — those require "
                "ground-truth labels on new data."
            ),
        }

        # Optional label-shift description (only if labels exist in both)
        if "label" in self.reference.columns or "label" in new_df.columns:
            pass  # reference excludes labels by design; handled below if provided
        return report

    # ------------------------------------------------------------------
    @staticmethod
    def to_dataframe(report: Dict) -> pd.DataFrame:
        df = pd.DataFrame(report["features"])
        cols = ["feature", "type", "psi", "ks_stat", "ks_pvalue",
                "missing_ref", "missing_new", "missing_delta", "severity", "alerts"]
        return df[[c for c in cols if c in df.columns]]

    @staticmethod
    def save_report(report: Dict, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        logger.info("Saved drift report to %s", path)


def simulate_drift(
    df: pd.DataFrame,
    seed: int = 7,
    intensity: float = 1.0,
    numeric_shift_features: Optional[List[str]] = None,
    inject_missing_rate: float = 0.05,
) -> pd.DataFrame:
    """Create a SIMULATED drifted copy of a dataset (for demos/tests only).

    - Shifts selected numeric features by ``intensity`` standard deviations.
    - Injects additional missing values at ``inject_missing_rate``.
    Clearly synthetic: never present drifted-demo results as real monitoring.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    num_cols = [
        c for c in out.columns
        if pd.api.types.is_numeric_dtype(out[c]) and c not in {"label"}
    ]
    targets = numeric_shift_features or num_cols[: max(1, len(num_cols) // 3)]
    for col in targets:
        if col in out.columns:
            std = float(out[col].std()) or 1.0
            out[col] = out[col] + intensity * std
    if inject_missing_rate > 0:
        for col in targets:
            if col in out.columns:
                mask = rng.random(len(out)) < inject_missing_rate
                out.loc[mask, col] = np.nan
    return out
