"""
Leakage-free preprocessing pipeline for UNSW-NB15.

Design (corrects the audited pre-split imputation leak)
-------------------------------------------------------
1. Duplicates are removed BEFORE splitting (prevents identical rows landing
   in both train and test).
2. The dataset is split FIRST into train / validation / test (stratified).
3. ALL fitted transformations (median imputation, RobustScaler, one-hot
   encoding) live inside a scikit-learn ``ColumnTransformer`` that is fit
   ONLY on the training split. Validation/test rows are transformed with
   training statistics, never refitted.
4. Derived features (byte/packet ratios) are ROW-WISE: each row's derived
   values depend only on that row, so computing them before the split
   cannot leak cross-row statistics. They are still computed inside the
   same transform path for consistency.
5. ``handle_missing_values`` (global pre-split imputation) was REMOVED —
   it was the leakage source identified in docs/INITIAL_AUDIT.md (S1).

Target-leakage guard: ``label`` and ``attack_cat`` are never part of the
feature matrix; identifier columns (IPs, ports, timestamps) are excluded.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.data.loader import (
    IDENTIFIER_COLUMNS,
    MODEL_CATEGORICAL_FEATURES,
    MODEL_NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.features.feature_engineering import create_new_features

logger = logging.getLogger(__name__)

SELECTED_NUMERIC_FEATURES = list(MODEL_NUMERIC_FEATURES)
SELECTED_CATEGORICAL_FEATURES = list(MODEL_CATEGORICAL_FEATURES)
DERIVED_FEATURES = ["byte_ratio", "pkt_ratio", "bytes_per_pkt", "dur_per_pkt"]

# Columns that must NEVER enter the feature matrix.
FORBIDDEN_FEATURES = {TARGET_COLUMN, "attack_cat", *IDENTIFIER_COLUMNS}


def build_column_transformer(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Impute + scale numeric; impute + one-hot categorical. Fit on train only."""
    transformers = []
    if numeric_features:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]),
            list(numeric_features),
        ))
    if categorical_features:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            list(categorical_features),
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


class DataPreprocessor:
    """Split-first, train-only-fitted preprocessing for intrusion detection."""

    def __init__(
        self,
        random_state: int = 42,
        test_size: float = 0.2,
        val_size: float = 0.2,
        use_derived_features: bool = True,
    ):
        self.random_state = random_state
        self.test_size = test_size
        self.val_size = val_size
        self.use_derived_features = use_derived_features

        self.preprocessor: Optional[ColumnTransformer] = None
        self.numeric_features: List[str] = list(SELECTED_NUMERIC_FEATURES)
        self.categorical_features: List[str] = list(SELECTED_CATEGORICAL_FEATURES)
        self.preprocessing_log: List[str] = []
        self.is_fitted_: bool = False

    # ------------------------------------------------------------------
    def _log(self, message: str) -> None:
        logger.info(message)
        self.preprocessing_log.append(message)

    # ------------------------------------------------------------------
    def validate_features(self, df: pd.DataFrame) -> Dict:
        available_numeric = [f for f in self.numeric_features if f in df.columns]
        missing_numeric = [f for f in self.numeric_features if f not in df.columns]
        available_categorical = [f for f in self.categorical_features if f in df.columns]
        missing_categorical = [f for f in self.categorical_features if f not in df.columns]
        forbidden_present = [c for c in df.columns if c in FORBIDDEN_FEATURES]
        return {
            "available_numeric": available_numeric,
            "missing_numeric": missing_numeric,
            "available_categorical": available_categorical,
            "missing_categorical": missing_categorical,
            "target_present": TARGET_COLUMN in df.columns,
            "forbidden_columns_present": forbidden_present,
        }

    # ------------------------------------------------------------------
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows BEFORE splitting (contamination guard)."""
        n_before = len(df)
        df_clean = df.drop_duplicates()
        n_removed = n_before - len(df_clean)
        if n_removed > 0:
            self._log(
                f"Removed {n_removed} duplicate rows ({n_removed / n_before * 100:.2f}%)"
            )
        return df_clean

    # ------------------------------------------------------------------
    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Stratified THREE-way split: train / validation / test.

        The validation set is used for threshold selection; the test set is
        held out untouched until final evaluation.
        """
        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")
        if df[TARGET_COLUMN].nunique() < 2:
            raise ValueError("Stratified split requires both classes present.")

        train_val_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=df[TARGET_COLUMN],
        )
        val_fraction_of_train_val = self.val_size / (1.0 - self.test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_fraction_of_train_val,
            random_state=self.random_state,
            stratify=train_val_df[TARGET_COLUMN],
        )
        self._log(
            f"Split data: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} "
            f"(test_size={self.test_size}, val_size={self.val_size}, stratified)"
        )
        return train_df, val_df, test_df

    # ------------------------------------------------------------------
    @staticmethod
    def check_split_contamination(
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict[str, int]:
        """Count identical rows shared between splits (must all be zero).

        Uses row hashes over ALL columns. Duplicate removal before splitting
        should guarantee zero overlap; this is the verification.
        """
        def _hashes(df: pd.DataFrame) -> set:
            return set(pd.util.hash_pandas_object(df, index=False).values.tolist())

        h_train, h_val, h_test = _hashes(train_df), _hashes(val_df), _hashes(test_df)
        return {
            "train_val_overlap": len(h_train & h_val),
            "train_test_overlap": len(h_train & h_test),
            "val_test_overlap": len(h_val & h_test),
        }

    # ------------------------------------------------------------------
    def build_preprocessor(self, df: pd.DataFrame) -> ColumnTransformer:
        """Build (unfitted) transformer restricted to columns present in df."""
        if self.use_derived_features:
            df = create_new_features(df)

        check = self.validate_features(df)
        self.numeric_features = check["available_numeric"]
        if self.use_derived_features:
            self.numeric_features += [f for f in DERIVED_FEATURES if f in df.columns]
        self.categorical_features = check["available_categorical"]

        dropped = check["missing_numeric"] + check["missing_categorical"]
        if dropped:
            self._log(f"Features absent from data (dropped): {dropped}")

        self.preprocessor = build_column_transformer(
            self.numeric_features, self.categorical_features
        )
        self._log(
            f"Built preprocessor with {len(self.numeric_features)} numeric and "
            f"{len(self.categorical_features)} categorical features"
        )
        return self.preprocessor

    # ------------------------------------------------------------------
    def _feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.use_derived_features:
            df = create_new_features(df)
        all_features = self.numeric_features + self.categorical_features
        available = [f for f in all_features if f in df.columns]
        missing = [f for f in all_features if f not in df.columns]
        if missing:
            raise ValueError(
                f"Input is missing model features: {missing}. "
                "Provide the same columns used at training time."
            )
        forbidden = [c for c in available if c in FORBIDDEN_FEATURES]
        if forbidden:
            raise ValueError(f"Forbidden columns in feature frame: {forbidden}")
        return df[available].copy()

    # ------------------------------------------------------------------
    def prepare_features_and_target(
        self, df: pd.DataFrame, fit: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (X, y). ``fit=True`` is ONLY ever called on training data."""
        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")
        if self.preprocessor is None:
            self.build_preprocessor(df)

        X_df = self._feature_frame(df)
        y = df[TARGET_COLUMN].to_numpy()

        if fit:
            X = self.preprocessor.fit_transform(X_df)
            self.is_fitted_ = True
            self._log(f"Fitted preprocessor on {len(X)} TRAINING samples only")
        else:
            if not self.is_fitted_:
                raise RuntimeError(
                    "Preprocessor is not fitted. Call with fit=True on training "
                    "data first; never fit on validation/test data."
                )
            X = self.preprocessor.transform(X_df)
        return X, y

    # ------------------------------------------------------------------
    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Inference path: transform raw rows with the fitted pipeline (no y)."""
        if not self.is_fitted_ or self.preprocessor is None:
            raise RuntimeError("Preprocessor is not fitted.")
        return self.preprocessor.transform(self._feature_frame(df))

    # ------------------------------------------------------------------
    def get_feature_names(self) -> List[str]:
        """Post-transform feature names (one-hot expanded, prefixes stripped)."""
        if self.preprocessor is None:
            return []
        if self.is_fitted_:
            names = self.preprocessor.get_feature_names_out()
            return [str(n).split("__", 1)[-1] for n in names]
        return list(self.numeric_features) + list(self.categorical_features)

    # ------------------------------------------------------------------
    def get_fitted_statistics(self) -> Dict:
        """Expose fitted training statistics (used by leakage tests/audit)."""
        if not self.is_fitted_ or self.preprocessor is None:
            raise RuntimeError("Preprocessor is not fitted.")
        stats: Dict = {}
        if "num" in self.preprocessor.named_transformers_:
            num = self.preprocessor.named_transformers_["num"]
            stats["numeric_imputer_statistics"] = num.named_steps["imputer"].statistics_.tolist()
            stats["scaler_center"] = num.named_steps["scaler"].center_.tolist()
            stats["scaler_scale"] = num.named_steps["scaler"].scale_.tolist()
            stats["numeric_features"] = list(self.numeric_features)
        if "cat" in self.preprocessor.named_transformers_:
            cat = self.preprocessor.named_transformers_["cat"]
            enc = cat.named_steps["encoder"]
            stats["encoder_categories"] = [list(c) for c in enc.categories_]
            stats["categorical_features"] = list(self.categorical_features)
        return stats

    # ------------------------------------------------------------------
    def get_preprocessing_report(self) -> str:
        report = ["=" * 60, "Preprocessing Report", "=" * 60]
        report.extend(self.preprocessing_log)
        if self.is_fitted_:
            report.append("")
            report.append("Fitted on TRAINING data only. Statistics:")
            stats = self.get_fitted_statistics()
            if "numeric_imputer_statistics" in stats:
                report.append(
                    f"  Numeric imputer medians ({len(stats['numeric_imputer_statistics'])} features)"
                )
            if "encoder_categories" in stats:
                for feat, cats in zip(stats["categorical_features"], stats["encoder_categories"]):
                    report.append(f"  {feat}: {len(cats)} categories learned from train")
        return "\n".join(report)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        self._log(f"Saved preprocessor to {path}")

    @staticmethod
    def load(path: str | Path) -> "DataPreprocessor":
        obj = joblib.load(Path(path))
        if not isinstance(obj, DataPreprocessor):
            raise TypeError("File does not contain a DataPreprocessor")
        return obj


def create_full_pipeline(
    model=None,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    use_derived_features: bool = True,
) -> Pipeline:
    """Preprocessing (+ optional model) as ONE Pipeline (CV-safe).

    Each ``cross_val_score`` fold refits every transformer on its own
    training portion — no CV leakage. The derived-features step is
    row-wise and therefore stateless.

    Pass ``numeric_features``/``categorical_features`` restricted to the
    columns actually present in your data (e.g. from
    ``DataPreprocessor.build_preprocessor``).
    """
    from sklearn.preprocessing import FunctionTransformer

    if numeric_features is None:
        numeric = list(SELECTED_NUMERIC_FEATURES)
        if use_derived_features:
            numeric += DERIVED_FEATURES
    else:
        numeric = list(numeric_features)
    cats = list(categorical_features if categorical_features is not None
                else SELECTED_CATEGORICAL_FEATURES)

    steps = []
    if use_derived_features:
        steps.append(("derived", FunctionTransformer(create_new_features)))
    steps.append(("preprocessor", build_column_transformer(numeric, cats)))
    if model is not None:
        steps.append(("classifier", model))
    return Pipeline(steps)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.loader import create_sample_dataset

    df = create_sample_dataset("data/test_preprocess.csv", n_samples=1000)
    prep = DataPreprocessor()
    df = prep.remove_duplicates(df)
    train_df, val_df, test_df = prep.split_data(df)
    print(prep.check_split_contamination(train_df, val_df, test_df))
    X_train, y_train = prep.prepare_features_and_target(train_df, fit=True)
    X_val, y_val = prep.prepare_features_and_target(val_df, fit=False)
    X_test, y_test = prep.prepare_features_and_target(test_df, fit=False)
    print(f"X_train {X_train.shape}, X_val {X_val.shape}, X_test {X_test.shape}")
    print(prep.get_preprocessing_report())
