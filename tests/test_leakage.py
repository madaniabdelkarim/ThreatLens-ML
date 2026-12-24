"""
Dedicated DATA-LEAKAGE tests.

These tests are designed to FAIL if preprocessing statistics are computed
on anything other than the training split. They verify actual fitted
statistics and transformation values — not just shapes or comments.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from src.features.feature_engineering import create_new_features
from src.preprocessing.preprocessor import DataPreprocessor, create_full_pipeline


def _make_leakage_frame():
    """Train median (2.0) differs from global median (50.0) for 'dur'.

    If a pipeline imputes with the GLOBAL median, training rows would be
    filled with 50 — these tests catch exactly that.
    """
    train = pd.DataFrame({
        "dur": [1.0, 2.0, 3.0, np.nan, 2.0, 3.0, 1.0, 2.0],
        "sbytes": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        "proto": ["tcp", "udp", "tcp", "udp", "tcp", "udp", "tcp", "udp"],
        "state": ["FIN", "CON", "FIN", "CON", "FIN", "CON", "FIN", "CON"],
        "label": [0, 1, 0, 1, 0, 1, 0, 1],
    })
    test = pd.DataFrame({
        "dur": [100.0, 200.0, np.nan, 300.0],
        "sbytes": [1000.0, 2000.0, 3000.0, 4000.0],
        "proto": ["tcp", "sctp", "udp", "tcp"],   # 'sctp' unseen in train
        "state": ["FIN", "INT", "CON", "FIN"],
        "label": [0, 1, 0, 1],
    })
    return train, test


class TestImputationLeakage:
    def test_imputer_uses_train_median_only(self):
        train, test = _make_leakage_frame()
        prep = DataPreprocessor(use_derived_features=False)
        prep.prepare_features_and_target(train, fit=True)
        stats = prep.get_fitted_statistics()
        dur_idx = stats["numeric_features"].index("dur")
        train_median = train["dur"].median()          # 2.0
        global_median = pd.concat([train, test])["dur"].median()  # != 2.0
        assert train_median != global_median          # premise of the test
        assert stats["numeric_imputer_statistics"][dur_idx] == pytest.approx(train_median)
        assert stats["numeric_imputer_statistics"][dur_idx] != pytest.approx(global_median)

    def test_scaler_center_is_train_median(self):
        train, test = _make_leakage_frame()
        prep = DataPreprocessor(use_derived_features=False)
        prep.prepare_features_and_target(train, fit=True)
        stats = prep.get_fitted_statistics()
        dur_idx = stats["numeric_features"].index("dur")
        # RobustScaler centers on the median of the IMPUTED training column
        imputed_train = train["dur"].fillna(train["dur"].median())
        assert stats["scaler_center"][dur_idx] == pytest.approx(imputed_train.median())

    def test_test_transform_uses_train_statistics(self):
        train, test = _make_leakage_frame()
        prep = DataPreprocessor(use_derived_features=False)
        prep.prepare_features_and_target(train, fit=True)
        stats = prep.get_fitted_statistics()
        X_test, _ = prep.prepare_features_and_target(test, fit=False)
        dur_idx = stats["numeric_features"].index("dur")
        center = stats["scaler_center"][dur_idx]
        scale = stats["scaler_scale"][dur_idx]
        # First test row: dur=100 must map to (100 - train_center)/train_scale
        expected = (100.0 - center) / scale
        assert X_test[0, dur_idx] == pytest.approx(expected)

    def test_extreme_test_values_do_not_change_train_transform(self):
        train, test = _make_leakage_frame()
        prep_a = DataPreprocessor(use_derived_features=False)
        X_train_a, _ = prep_a.prepare_features_and_target(train, fit=True)
        prep_a.prepare_features_and_target(test, fit=False)

        # Same training data, but test values multiplied by 1e6.
        poison = test.copy()
        poison["dur"] = poison["dur"] * 1e6
        poison["sbytes"] = poison["sbytes"] * 1e6
        prep_b = DataPreprocessor(use_derived_features=False)
        X_train_b, _ = prep_b.prepare_features_and_target(train, fit=True)
        prep_b.prepare_features_and_target(poison, fit=False)

        np.testing.assert_allclose(X_train_a, X_train_b)
        assert prep_a.get_fitted_statistics() == prep_b.get_fitted_statistics()


class TestEncoderLeakage:
    def test_categories_learned_from_train_only(self):
        train, test = _make_leakage_frame()
        prep = DataPreprocessor(use_derived_features=False)
        prep.prepare_features_and_target(train, fit=True)
        stats = prep.get_fitted_statistics()
        proto_idx = stats["categorical_features"].index("proto")
        learned = set(stats["encoder_categories"][proto_idx])
        assert learned == {"tcp", "udp"}
        assert "sctp" not in learned  # test-only category must NOT be learned

    def test_unknown_category_maps_to_zeros(self):
        train, test = _make_leakage_frame()
        prep = DataPreprocessor(use_derived_features=False)
        prep.prepare_features_and_target(train, fit=True)
        names = prep.get_feature_names()
        X_test, _ = prep.prepare_features_and_target(test, fit=False)
        proto_cols = [i for i, n in enumerate(names) if n.startswith("proto_")]
        sctp_row = 1  # second test row has proto='sctp'
        assert np.all(X_test[sctp_row, proto_cols] == 0)


class TestTargetLeakage:
    def test_label_never_in_features(self, prepared):
        assert "label" not in prepared["feature_names"]
        assert "attack_cat" not in prepared["feature_names"]

    def test_forbidden_frame_raises(self):
        train, _ = _make_leakage_frame()
        prep = DataPreprocessor(use_derived_features=False)
        prep.build_preprocessor(train)
        # Manually inject a forbidden column into the selected list
        prep.numeric_features = prep.numeric_features + ["label"]
        with pytest.raises(ValueError):
            prep.prepare_features_and_target(train, fit=True)


class TestDerivedFeaturesRowWise:
    def test_other_rows_do_not_affect_derived_values(self, sample_df):
        df = sample_df.head(20).copy()
        derived_before = create_new_features(df)["byte_ratio"].iloc[0]
        df.iloc[5:, df.columns.get_loc("sbytes")] *= 1e9  # perturb OTHER rows
        derived_after = create_new_features(df)["byte_ratio"].iloc[0]
        assert derived_before == pytest.approx(derived_after)


class TestCrossValidationLeakage:
    def test_pipeline_cv_refits_per_fold(self, sample_df):
        """A single Pipeline must run inside CV (each fold refits transforms)."""
        prep = DataPreprocessor()
        prep.build_preprocessor(sample_df)
        pipe = create_full_pipeline(
            LogisticRegression(alpha=1.0, max_iter=1000, random_state=42),
            numeric_features=prep.numeric_features,
            categorical_features=prep.categorical_features,
        )
        feature_cols = prep.numeric_features + prep.categorical_features
        feature_cols = [c for c in feature_cols if c in sample_df.columns]
        X = sample_df[feature_cols]
        y = sample_df["label"].to_numpy()
        scores = cross_val_score(pipe, X, y, cv=3, scoring="f1")
        assert len(scores) == 3
        assert (scores > 0.5).all()

    def test_folds_have_different_scaler_centers(self, sample_df):
        prep = DataPreprocessor()
        prep.build_preprocessor(sample_df)
        feature_cols = [c for c in prep.numeric_features + prep.categorical_features
                        if c in sample_df.columns]
        X = sample_df[feature_cols]
        y = sample_df["label"].to_numpy()
        pipe = create_full_pipeline(
            LogisticRegression(alpha=1.0, max_iter=1000, random_state=42),
            numeric_features=prep.numeric_features,
            categorical_features=prep.categorical_features,
        )
        pipe.fit(X.iloc[:400], y[:400])
        c1 = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].center_.copy()
        pipe.fit(X.iloc[400:800], y[400:800])
        c2 = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].center_
        assert not np.allclose(c1, c2), "different folds must fit different statistics"
