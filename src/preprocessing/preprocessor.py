"""
Data preprocessing pipeline for UNSW-NB15 dataset.

This module handles:
- Missing value imputation
- Categorical encoding
- Numerical scaling
- Data leakage prevention
- Train/test splitting with stratification

Key Design Decisions:
- All transformations are fit ONLY on training data to prevent data leakage.
- Categorical variables are encoded using OneHotEncoder for tree models.
- Numerical variables are scaled using RobustScaler (less sensitive to outliers).
- Stratified splitting preserves class distribution.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import logging

logger = logging.getLogger(__name__)

# Features to use for modeling (selected based on UNSW-NB15 documentation)
SELECTED_NUMERIC_FEATURES = [
    'dur', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl', 'sload', 'dload',
    'spkts', 'dpkts', 'swin', 'dwin', 'smean', 'dmean',
    'trans_depth', 'response_body_len', 'sjit', 'djit',
    'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm',
    'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
    'ct_ftp_cmd', 'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst',
    'is_sm_ips_ports'
]

SELECTED_CATEGORICAL_FEATURES = ['proto', 'state']

TARGET_COLUMN = 'label'


class DataPreprocessor:
    """
    Complete preprocessing pipeline for UNSW-NB15 dataset.
    
    Prevents data leakage by fitting transformations only on training data.
    """
    
    def __init__(self, random_state: int = 42, test_size: float = 0.2):
        """
        Initialize preprocessor.
        
        Args:
            random_state: Random seed for reproducibility.
            test_size: Proportion of data for test set.
        """
        self.random_state = random_state
        self.test_size = test_size
        
        self.preprocessor: Optional[ColumnTransformer] = None
        self.pipeline: Optional[Pipeline] = None
        self.label_encoder: Optional[LabelEncoder] = None
        
        self.numeric_features = SELECTED_NUMERIC_FEATURES.copy()
        self.categorical_features = SELECTED_CATEGORICAL_FEATURES.copy()
        
        self.preprocessing_log: List[str] = []
        
    def _log(self, message: str):
        """Log preprocessing step."""
        logger.info(message)
        self.preprocessing_log.append(message)
    
    def validate_features(self, df: pd.DataFrame) -> Dict:
        """
        Check which features are available in the dataset.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            Dictionary with available/missing features.
        """
        available_numeric = [f for f in self.numeric_features if f in df.columns]
        missing_numeric = [f for f in self.numeric_features if f not in df.columns]
        
        available_categorical = [f for f in self.categorical_features if f in df.columns]
        missing_categorical = [f for f in self.categorical_features if f not in df.columns]
        
        return {
            'available_numeric': available_numeric,
            'missing_numeric': missing_numeric,
            'available_categorical': available_categorical,
            'missing_categorical': missing_categorical,
            'target_present': TARGET_COLUMN in df.columns,
        }
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Numeric: Fill with median (robust to outliers).
        - Categorical: Fill with mode.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            DataFrame with missing values handled.
        """
        df_clean = df.copy()
        
        # Numeric columns - fill with median
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            missing_count = df_clean[col].isnull().sum()
            if missing_count > 0:
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
                self._log(f"Filled {missing_count} missing values in '{col}' with median ({median_val:.4f})")
        
        # Categorical columns - fill with mode
        cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            missing_count = df_clean[col].isnull().sum()
            if missing_count > 0:
                mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 'unknown'
                df_clean[col] = df_clean[col].fillna(mode_val)
                self._log(f"Filled {missing_count} missing values in '{col}' with mode ('{mode_val}')")
        
        return df_clean
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate rows.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            DataFrame without duplicates.
        """
        n_before = len(df)
        df_clean = df.drop_duplicates()
        n_removed = n_before - len(df_clean)
        
        if n_removed > 0:
            self._log(f"Removed {n_removed} duplicate rows ({n_removed/n_before*100:.2f}%)")
        
        return df_clean
    
    def build_preprocessor(self, df: pd.DataFrame) -> ColumnTransformer:
        """
        Build the preprocessing transformer.
        
        This transformer will be fit ONLY on training data to prevent data leakage.
        
        Args:
            df: Training DataFrame (used to determine available features).
            
        Returns:
            Fitted ColumnTransformer.
        """
        feature_check = self.validate_features(df)
        
        # Update feature lists to only include available features
        self.numeric_features = feature_check['available_numeric']
        self.categorical_features = feature_check['available_categorical']
        
        transformers = []
        
        # Numeric pipeline: impute + scale
        if self.numeric_features:
            numeric_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', RobustScaler())
            ])
            transformers.append(('num', numeric_pipeline, self.numeric_features))
        
        # Categorical pipeline: impute + one-hot encode
        if self.categorical_features:
            categorical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            transformers.append(('cat', categorical_pipeline, self.categorical_features))
        
        self.preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
        
        self._log(f"Built preprocessor with {len(self.numeric_features)} numeric and "
                  f"{len(self.categorical_features)} categorical features")
        
        return self.preprocessor
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets with stratification.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            Tuple of (train_df, test_df).
        """
        if TARGET_COLUMN not in df.columns:
            raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")
        
        train_df, test_df = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=df[TARGET_COLUMN]
        )
        
        self._log(f"Split data: train={len(train_df)}, test={len(test_df)} "
                  f"(test_size={self.test_size}, stratified by '{TARGET_COLUMN}')")
        
        return train_df, test_df
    
    def prepare_features_and_target(
        self, 
        df: pd.DataFrame, 
        fit: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare feature matrix X and target vector y.
        
        Args:
            df: Input DataFrame.
            fit: If True, fit the preprocessor (use only for training data).
            
        Returns:
            Tuple of (X, y) as numpy arrays.
        """
        if self.preprocessor is None:
            self.build_preprocessor(df)
        
        # Select features
        all_features = self.numeric_features + self.categorical_features
        available_features = [f for f in all_features if f in df.columns]
        X_df = df[available_features].copy()
        
        # Get target
        y = df[TARGET_COLUMN].values
        
        # Transform features
        if fit:
            X = self.preprocessor.fit_transform(X_df)
            self._log(f"Fitted preprocessor on {len(X)} samples")
        else:
            X = self.preprocessor.transform(X_df)
        
        return X, y
    
    def get_feature_names(self) -> List[str]:
        """
        Get feature names after preprocessing (including one-hot encoded names).
        
        Returns:
            List of feature names.
        """
        if self.preprocessor is None:
            return []
        
        feature_names = []
        
        # Numeric features
        feature_names.extend(self.numeric_features)
        
        # Categorical features (one-hot encoded)
        if self.categorical_features:
            cat_transformer = self.preprocessor.named_transformers_['cat']
            encoder = cat_transformer.named_steps['encoder']
            cat_names = encoder.get_feature_names_out(self.categorical_features)
            feature_names.extend(cat_names)
        
        return feature_names
    
    def get_preprocessing_report(self) -> str:
        """
        Get formatted preprocessing report.
        
        Returns:
            String with preprocessing steps.
        """
        report = ["=" * 60, "Preprocessing Report", "=" * 60]
        report.extend(self.preprocessing_log)
        return "\n".join(report)


def create_full_pipeline(random_state: int = 42) -> Pipeline:
    """
    Create a complete preprocessing + model pipeline.
    
    This ensures no data leakage occurs during cross-validation.
    
    Args:
        random_state: Random seed.
        
    Returns:
        Scikit-learn Pipeline.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', RobustScaler())
            ]), SELECTED_NUMERIC_FEATURES),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), SELECTED_CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    
    # Note: Model will be added by the models module
    return Pipeline([
        ('preprocessor', preprocessor)
    ])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test with sample data
    from src.data.loader import create_sample_dataset
    
    df = create_sample_dataset("data/test_preprocess.csv", n_samples=1000)
    
    preprocessor = DataPreprocessor()
    preprocessor.handle_missing_values(df)
    train_df, test_df = preprocessor.split_data(df)
    
    X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
    X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
    
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"Feature names: {preprocessor.get_feature_names()[:10]}...")
    print(preprocessor.get_preprocessing_report())
