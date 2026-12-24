"""Tests for the lightweight drift monitoring module."""

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import (
    DriftMonitor,
    categorical_psi,
    population_stability_index,
    simulate_drift,
    total_variation_distance,
)


@pytest.fixture
def reference():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "dur": rng.exponential(5, 800),
        "rate": rng.exponential(50, 800),
        "proto": rng.choice(["tcp", "udp"], 800, p=[0.8, 0.2]),
        "label": rng.integers(0, 2, 800),
    })


class TestPSI:
    def test_identical_near_zero(self):
        x = np.random.default_rng(1).normal(size=1000)
        assert population_stability_index(x, x) < 0.01

    def test_shifted_large(self):
        rng = np.random.default_rng(2)
        ref = rng.normal(0, 1, 1000)
        cur = rng.normal(3, 1, 1000)
        assert population_stability_index(ref, cur) > 0.2

    def test_categorical_identical(self):
        s = pd.Series(["tcp", "udp"] * 100)
        assert categorical_psi(s, s) < 0.01

    def test_tv_distance(self):
        a = pd.Series(["tcp"] * 100)
        b = pd.Series(["udp"] * 100)
        assert total_variation_distance(a, b) == pytest.approx(1.0)


class TestDriftMonitor:
    def test_stable_on_identical(self, reference):
        mon = DriftMonitor(reference)
        report = mon.compare(reference)
        assert report["overall_status"] == "stable"
        assert report["n_features_with_alerts"] == 0
        assert "label" not in [f["feature"] for f in report["features"]]

    def test_detects_numeric_shift(self, reference):
        new = reference.copy()
        new["dur"] = new["dur"] + 20  # massive shift
        mon = DriftMonitor(reference)
        report = mon.compare(new)
        assert report["overall_status"] == "drift_detected"
        dur = next(f for f in report["features"] if f["feature"] == "dur")
        assert "psi" in dur["alerts"]
        assert dur["ks_stat"] > 0.1

    def test_detects_missing_drift(self, reference):
        new = reference.copy()
        new.loc[new.index[:300], "rate"] = np.nan
        mon = DriftMonitor(reference)
        report = mon.compare(new)
        rate = next(f for f in report["features"] if f["feature"] == "rate")
        assert "missing_rate" in rate["alerts"]

    def test_detects_categorical_drift(self, reference):
        new = reference.copy()
        new["proto"] = "icmp"  # entirely new category
        mon = DriftMonitor(reference)
        report = mon.compare(new)
        proto = next(f for f in report["features"] if f["feature"] == "proto")
        assert proto["psi"] > 0.2

    def test_missing_column_raises(self, reference):
        mon = DriftMonitor(reference)
        with pytest.raises(ValueError):
            mon.compare(reference.drop(columns=["dur"]))

    def test_report_serialization(self, reference, tmp_path):
        mon = DriftMonitor(reference)
        report = mon.compare(reference)
        path = tmp_path / "drift.json"
        DriftMonitor.save_report(report, path)
        assert path.exists()
        df = DriftMonitor.to_dataframe(report)
        assert "psi" in df.columns

    def test_no_concept_drift_claim(self, reference):
        mon = DriftMonitor(reference)
        report = mon.compare(reference)
        assert "do not" in report["interpretation_note"].lower() or \
               "not" in report["interpretation_note"].lower()


class TestSimulateDrift:
    def test_changes_distribution(self, reference):
        drifted = simulate_drift(reference, seed=7, intensity=2.0)
        assert drifted["dur"].mean() > reference["dur"].mean()
        assert drifted.isna().sum().sum() > 0

    def test_reproducible(self, reference):
        a = simulate_drift(reference, seed=7)
        b = simulate_drift(reference, seed=7)
        pd.testing.assert_frame_equal(a, b)
