"""Tests for the split-first preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.preprocessor import DataPreprocessor


class TestSplit:
    def test_three_way_sizes(self, sample_df):
        prep = DataPreprocessor(test_size=0.2, val_size=0.2)
        tr, va, te = prep.split_data(sample_df)
        assert len(tr) + len(va) + len(te) == len(sample_df)
        assert abs(len(te) / len(sample_df) - 0.2) < 0.02
        assert abs(len(va) / len(sample_df) - 0.2) < 0.02

    def test_stratification(self, sample_df):
        prep = DataPreprocessor()
        tr, va, te = prep.split_data(sample_df)
        base = sample_df["label"].mean()
        for part in (tr, va, te):
            assert abs(part["label"].mean() - base) < 0.03

    def test_no_contamination(self, sample_df):
        prep = DataPreprocessor()
        df = prep.remove_duplicates(sample_df)
        tr, va, te = prep.split_data(df)
        overlap = prep.check_split_contamination(tr, va, te)
        assert all(v == 0 for v in overlap.values())

    def test_duplicates_removed_before_split(self):
        df = pd.DataFrame({
            "dur": [1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
            "sbytes": [10, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130],
            "label": [0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        })
        prep = DataPreprocessor()
        clean = prep.remove_duplicates(df)
        assert len(clean) == 13
        tr, va, te = prep.split_data(clean)
        assert all(v == 0 for v in prep.check_split_contamination(tr, va, te).values())

    def test_missing_target_raises(self, sample_df):
        prep = DataPreprocessor()
        with pytest.raises(ValueError):
            prep.split_data(sample_df.drop(columns=["label"]))

    def test_single_class_raises(self, sample_df):
        prep = DataPreprocessor()
        with pytest.raises(ValueError):
            prep.split_data(sample_df[sample_df.label == 0])

    def test_reproducible_split(self, sample_df):
        a = DataPreprocessor(random_state=42).split_data(sample_df)
        b = DataPreprocessor(random_state=42).split_data(sample_df)
        for x, y in zip(a, b):
            pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True))


class TestTransform:
    def test_shapes_and_names(self, prepared):
        assert prepared["X_train"].shape[1] == prepared["X_test"].shape[1]
        assert len(prepared["feature_names"]) == prepared["X_train"].shape[1]

    def test_transform_before_fit_raises(self, sample_df):
        prep = DataPreprocessor()
        with pytest.raises(RuntimeError):
            prep.prepare_features_and_target(sample_df, fit=False)

    def test_no_nan_after_transform(self, missing_df):
        prep = DataPreprocessor(use_derived_features=False)
        tr = missing_df.iloc[:6]
        te = missing_df.iloc[6:]
        prep.prepare_features_and_target(tr, fit=True)
        X_te, _ = prep.prepare_features_and_target(te, fit=False)
        assert not np.isnan(X_te).any()

    def test_forbidden_columns_excluded(self, prepared):
        names = prepared["feature_names"]
        for bad in ("label", "attack_cat", "sport", "dsport", "srcip", "dstip"):
            assert bad not in names

    def test_save_load_roundtrip(self, prepared, tmp_path):
        prep = prepared["prep"]
        path = tmp_path / "prep.joblib"
        prep.save(path)
        loaded = DataPreprocessor.load(path)
        X1 = prep.transform_features(prepared["test_df"])
        X2 = loaded.transform_features(prepared["test_df"])
        np.testing.assert_allclose(X1, X2)

    def test_inference_missing_feature_raises(self, prepared):
        bad = prepared["test_df"].drop(columns=["dur"])
        with pytest.raises(ValueError):
            prepared["prep"].transform_features(bad)
