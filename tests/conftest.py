"""Shared pytest fixtures for ThreatLens ML."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import create_sample_dataset
from src.preprocessing.preprocessor import DataPreprocessor


@pytest.fixture
def sample_df(tmp_path):
    """Small synthetic dataset WITH signal (generator v2)."""
    path = tmp_path / "sample.csv"
    return create_sample_dataset(str(path), n_samples=1200, random_state=42)


@pytest.fixture
def prepared(sample_df):
    """Leakage-free prepared splits: returns dict with prep + arrays."""
    prep = DataPreprocessor(random_state=42, test_size=0.2, val_size=0.2)
    df = prep.remove_duplicates(sample_df)
    train_df, val_df, test_df = prep.split_data(df)
    X_train, y_train = prep.prepare_features_and_target(train_df, fit=True)
    X_val, y_val = prep.prepare_features_and_target(val_df, fit=False)
    X_test, y_test = prep.prepare_features_and_target(test_df, fit=False)
    return {
        "prep": prep,
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_names": prep.get_feature_names(),
    }


@pytest.fixture
def missing_df():
    """Tiny frame with missing values + an unseen category, for leakage tests."""
    import pandas as pd
    return pd.DataFrame({
        "dur": [1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0],
        "sbytes": [100.0, 200.0, np.nan, 400.0, 500.0, 600.0, 700.0, 800.0],
        "proto": ["tcp", "udp", "tcp", None, "udp", "tcp", "udp", "tcp"],
        "state": ["FIN", "CON", "FIN", "INT", "CON", "FIN", "CON", "FIN"],
        "label": [0, 1, 0, 1, 0, 1, 0, 1],
    })
