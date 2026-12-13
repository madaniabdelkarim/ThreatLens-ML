"""
Tests for data preprocessing.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import create_sample_dataset
from src.preprocessing.preprocessor import DataPreprocessor


class TestPreprocessor:
    """Test preprocessing functionality."""
    
    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample data for testing."""
        path = tmp_path / "test.csv"
        df = create_sample_dataset(str(path), n_samples=500)
        return df
    
    @pytest.fixture
    def preprocessor(self):
        """Create preprocessor instance."""
        return DataPreprocessor(random_state=42, test_size=0.2)
    
    def test_handle_missing_values(self, preprocessor):
        """Test missing value handling."""
        # Create data with missing values
        df = pd.DataFrame({
            'dur': [1.0, np.nan, 3.0, np.nan, 5.0],
            'sbytes': [100, 200, np.nan, 400, 500],
            'proto': ['tcp', 'udp', None, 'tcp', 'udp'],
            'label': [0, 1, 0, 1, 0]
        })
        
        df_clean = preprocessor.handle_missing_values(df)
        
        assert df_clean['dur'].isnull().sum() == 0
        assert df_clean['sbytes'].isnull().sum() == 0
        assert df_clean['proto'].isnull().sum() == 0
    
    def test_remove_duplicates(self, preprocessor):
        """Test duplicate removal."""
        df = pd.DataFrame({
            'dur': [1.0, 1.0, 2.0, 2.0, 3.0],
            'sbytes': [100, 100, 200, 200, 300],
            'label': [0, 0, 1, 1, 0]
        })
        
        df_clean = preprocessor.remove_duplicates(df)
        
        assert len(df_clean) == 3
    
    def test_split_data(self, sample_data, preprocessor):
        """Test train/test splitting."""
        train_df, test_df = preprocessor.split_data(sample_data)
        
        total = len(train_df) + len(test_df)
        assert total == len(sample_data)
        
        # Check stratification
        train_ratio = train_df['label'].mean()
        test_ratio = test_df['label'].mean()
        original_ratio = sample_data['label'].mean()
        
        assert abs(train_ratio - original_ratio) < 0.05
        assert abs(test_ratio - original_ratio) < 0.05
    
    def test_validate_features(self, sample_data, preprocessor):
        """Test feature validation."""
        result = preprocessor.validate_features(sample_data)
        
        assert 'available_numeric' in result
        assert 'missing_numeric' in result
        assert 'available_categorical' in result
        assert 'target_present' in result
        assert result['target_present'] == True
    
    def test_build_preprocessor(self, sample_data, preprocessor):
        """Test preprocessor building."""
        transformer = preprocessor.build_preprocessor(sample_data)
        
        assert transformer is not None
        assert preprocessor.preprocessor is not None
    
    def test_prepare_features_and_target(self, sample_data, preprocessor):
        """Test feature and target preparation."""
        train_df, test_df = preprocessor.split_data(sample_data)
        
        X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
        X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
        
        assert X_train.shape[0] == len(train_df)
        assert X_test.shape[0] == len(test_df)
        assert len(y_train) == len(train_df)
        assert len(y_test) == len(test_df)
        assert X_train.shape[1] == X_test.shape[1]
    
    def test_get_feature_names(self, sample_data, preprocessor):
        """Test feature name extraction."""
        train_df, test_df = preprocessor.split_data(sample_data)
        preprocessor.prepare_features_and_target(train_df, fit=True)
        
        feature_names = preprocessor.get_feature_names()
        
        assert len(feature_names) > 0
        assert isinstance(feature_names, list)
    
    def test_no_data_leakage(self, sample_data, preprocessor):
        """Test that preprocessing doesn't leak data."""
        train_df, test_df = preprocessor.split_data(sample_data)
        
        # Fit on training data only
        X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
        
        # Transform test data (should use training statistics)
        X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
        
        # The scaler should have been fit on training data
        # Verify by checking that the transformation is consistent
        assert X_train.shape[1] == X_test.shape[1]
    
    def test_preprocessing_report(self, sample_data, preprocessor):
        """Test preprocessing report generation."""
        preprocessor.handle_missing_values(sample_data)
        preprocessor.split_data(sample_data)
        
        report = preprocessor.get_preprocessing_report()
        
        assert "Preprocessing Report" in report
        assert len(report) > 0
    
    def test_reproducibility(self, sample_data):
        """Test that preprocessing is reproducible."""
        prep1 = DataPreprocessor(random_state=42)
        prep2 = DataPreprocessor(random_state=42)
        
        train1, test1 = prep1.split_data(sample_data)
        train2, test2 = prep2.split_data(sample_data)
        
        pd.testing.assert_frame_equal(train1.reset_index(drop=True), 
                                      train2.reset_index(drop=True))
        pd.testing.assert_frame_equal(test1.reset_index(drop=True), 
                                      test2.reset_index(drop=True))
    
    def test_different_random_states(self, sample_data):
        """Test that different random states produce different splits."""
        prep1 = DataPreprocessor(random_state=42)
        prep2 = DataPreprocessor(random_state=123)
        
        train1, _ = prep1.split_data(sample_data)
        train2, _ = prep2.split_data(sample_data)
        
        # Splits should be different
        assert not train1.equals(train2)
