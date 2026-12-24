"""Tests for data loading, validation, provenance and the synthetic generator."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.loader import (
    ATTACK_TYPES,
    UNSWNBDatasetLoader,
    create_sample_dataset,
    detect_schema,
    file_sha256,
    normalize_columns,
    synthetic_provenance,
)


class TestLoader:
    def test_create_and_load(self, tmp_path):
        path = tmp_path / "d.csv"
        df = create_sample_dataset(str(path), n_samples=300)
        loader = UNSWNBDatasetLoader(str(path))
        loaded = loader.load_data(source_type="synthetic")
        assert len(loaded) == 300
        assert loader.provenance["source_type"] == "synthetic"
        assert loader.provenance["sha256"] == file_sha256(path)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            UNSWNBDatasetLoader("nope.csv").load_data()

    def test_no_path(self):
        with pytest.raises(ValueError):
            UNSWNBDatasetLoader().load_data()

    def test_validate_report_keys(self, tmp_path):
        path = tmp_path / "d.csv"
        create_sample_dataset(str(path), n_samples=300)
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data(source_type="synthetic")
        rep = loader.validate_dataset()
        for key in ("shape", "missing_values", "duplicates", "label_distribution",
                    "imbalance_ratio", "feature_type_validation", "provenance"):
            assert key in rep
        assert rep["label_attack_cat_inconsistencies"] == 0
        assert rep["imbalance_ratio"] > 1

    def test_stratified_sample(self, tmp_path):
        path = tmp_path / "d.csv"
        create_sample_dataset(str(path), n_samples=300)
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data()
        s = loader.get_sample(n=5, stratified=True)
        assert set(s["label"].unique()) == {0, 1}


class TestSchema:
    def test_detect_processed(self):
        assert detect_schema(["id", "service", "label", "dur"]) == "processed_45"

    def test_detect_raw(self):
        assert detect_schema(["srcip", "dstip", "Sload", "Label"]) == "raw_49"

    def test_normalize_hex_ports(self):
        df = pd.DataFrame({"sport": ["0x0050", "0x01bb"], "dsport": ["80", "443"],
                           "Sload": [1.0, 2.0], "Label": [0, 1]})
        norm = normalize_columns(df)
        assert "sload" in norm.columns and "label" in norm.columns
        assert norm["sport"].tolist() == [80.0, 443.0]

    def test_no_identifier_features(self):
        from src.data.loader import IDENTIFIER_COLUMNS, MODEL_NUMERIC_FEATURES
        assert not set(IDENTIFIER_COLUMNS) & set(MODEL_NUMERIC_FEATURES)


class TestSyntheticSignal:
    def test_reproducible(self, tmp_path):
        a = create_sample_dataset(str(tmp_path / "a.csv"), n_samples=200, random_state=1)
        b = create_sample_dataset(str(tmp_path / "b.csv"), n_samples=200, random_state=1)
        pd.testing.assert_frame_equal(a, b)

    def test_all_nine_attack_types(self, tmp_path):
        df = create_sample_dataset(str(tmp_path / "d.csv"), n_samples=4000)
        present = set(df.loc[df.label == 1, "attack_cat"].unique())
        assert present == set(ATTACK_TYPES)

    def test_has_learnable_signal(self, tmp_path):
        """Generator v2 must carry signal (v1 had none => AUC ~0.5)."""
        df = create_sample_dataset(str(tmp_path / "d.csv"), n_samples=2500)
        feats = ["dur", "rate", "sload", "sttl", "ct_srv_src", "sjit", "sbytes"]
        X = df[feats].to_numpy()
        y = df["label"].to_numpy()
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
        rf = RandomForestClassifier(n_estimators=60, random_state=0, n_jobs=-1).fit(Xtr, ytr)
        auc = roc_auc_score(yte, rf.predict_proba(Xte)[:, 1])
        assert auc > 0.80, f"synthetic data should be learnable, got AUC={auc:.3f}"

    def test_label_noise_present(self, tmp_path):
        df = create_sample_dataset(str(tmp_path / "d.csv"), n_samples=4000)
        # attack_cat must stay consistent with observed label despite noise
        assert ((df.label == 0) & (df.attack_cat != "Normal")).sum() == 0

    def test_provenance_warning(self, tmp_path):
        path = tmp_path / "d.csv"
        create_sample_dataset(str(path), n_samples=100)
        prov = synthetic_provenance(path, 100, 42)
        assert prov["source_type"] == "synthetic"
        assert "SYNTHETIC" in prov["warning"]
