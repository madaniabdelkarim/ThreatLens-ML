"""
Tests for data loading and validation.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import UNSWNBDatasetLoader, create_sample_dataset


class TestDatasetLoader:
    """Test dataset loading functionality."""
    
    @pytest.fixture
    def sample_dataset(self, tmp_path):
        """Create a temporary sample dataset."""
        path = tmp_path / "test_data.csv"
        df = create_sample_dataset(str(path), n_samples=100)
        return df, path
    
    def test_create_sample_dataset(self, tmp_path):
        """Test sample dataset creation."""
        path = tmp_path / "sample.csv"
        df = create_sample_dataset(str(path), n_samples=500)
        
        assert len(df) == 500
        assert 'label' in df.columns
        assert 'attack_cat' in df.columns
        assert path.exists()
    
    def test_load_data(self, sample_dataset):
        """Test data loading from CSV."""
        df, path = sample_dataset
        
        loader = UNSWNBDatasetLoader(str(path))
        loaded_df = loader.load_data()
        
        assert len(loaded_df) == len(df)
        assert list(loaded_df.columns) == list(df.columns)
    
    def test_validate_dataset(self, sample_dataset):
        """Test dataset validation."""
        df, path = sample_dataset
        
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data()
        validation = loader.validate_dataset()
        
        assert 'shape' in validation
        assert 'missing_values' in validation
        assert 'duplicates' in validation
        assert 'label_distribution' in validation
        assert validation['shape'][0] == 100
    
    def test_file_not_found(self):
        """Test error handling for missing file."""
        loader = UNSWNBDatasetLoader("nonexistent_file.csv")
        
        with pytest.raises(FileNotFoundError):
            loader.load_data()
    
    def test_no_path_provided(self):
        """Test error handling when no path is provided."""
        loader = UNSWNBDatasetLoader()
        
        with pytest.raises(ValueError):
            loader.load_data()
    
    def test_get_data_info(self, sample_dataset):
        """Test data info generation."""
        df, path = sample_dataset
        
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data()
        info = loader.get_data_info()
        
        assert "UNSW-NB15 Dataset Information" in info
        assert "Rows:" in info
        assert "Columns:" in info
    
    def test_get_sample(self, sample_dataset):
        """Test sampling functionality."""
        df, path = sample_dataset
        
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data()
        
        sample = loader.get_sample(n=10)
        assert len(sample) == 10
        
        stratified_sample = loader.get_sample(n=5, stratified=True)
        assert len(stratified_sample) > 0
    
    def test_label_distribution(self, sample_dataset):
        """Test that labels are properly distributed."""
        df, path = sample_dataset
        
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data()
        validation = loader.validate_dataset()
        
        assert 0 in validation['label_distribution']
        assert 1 in validation['label_distribution']
        total = sum(validation['label_distribution'].values())
        assert total == 100
    
    def test_no_missing_values_in_sample(self, sample_dataset):
        """Test that sample dataset has no missing values."""
        df, path = sample_dataset
        
        loader = UNSWNBDatasetLoader(str(path))
        loader.load_data()
        validation = loader.validate_dataset()
        
        total_missing = sum(validation['missing_values'].values())
        assert total_missing == 0


class TestSampleDatasetQuality:
    """Test quality of generated sample datasets."""
    
    def test_numeric_features_present(self, tmp_path):
        """Test that numeric features are present."""
        path = tmp_path / "test.csv"
        df = create_sample_dataset(str(path), n_samples=100)
        
        expected_features = ['dur', 'sbytes', 'dbytes', 'rate', 'spkts', 'dpkts']
        for feat in expected_features:
            assert feat in df.columns, f"Missing feature: {feat}"
    
    def test_categorical_features_present(self, tmp_path):
        """Test that categorical features are present."""
        path = tmp_path / "test.csv"
        df = create_sample_dataset(str(path), n_samples=100)
        
        assert 'proto' in df.columns
        assert 'state' in df.columns
    
    def test_attack_categories_valid(self, tmp_path):
        """Test that attack categories are valid."""
        path = tmp_path / "test.csv"
        df = create_sample_dataset(str(path), n_samples=200)
        
        valid_categories = {
            'Normal', 'Fuzzers', 'Analysis', 'Backdoors', 
            'DoS', 'Exploits', 'Generic', 'Reconnaissance'
        }
        
        actual_categories = set(df['attack_cat'].unique())
        assert actual_categories.issubset(valid_categories)
    
    def test_reproducibility(self, tmp_path):
        """Test that dataset generation is reproducible."""
        path1 = tmp_path / "test1.csv"
        path2 = tmp_path / "test2.csv"
        
        df1 = create_sample_dataset(str(path1), n_samples=100)
        df2 = create_sample_dataset(str(path2), n_samples=100)
        
        pd.testing.assert_frame_equal(df1, df2)
