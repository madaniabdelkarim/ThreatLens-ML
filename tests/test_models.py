"""
Tests for model training and prediction.
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import create_sample_dataset
from src.preprocessing.preprocessor import DataPreprocessor
from src.models.trainer import ModelTrainer


class TestModelTrainer:
    """Test model training functionality."""
    
    @pytest.fixture
    def prepared_data(self, tmp_path):
        """Prepare data for model testing."""
        path = tmp_path / "test.csv"
        df = create_sample_dataset(str(path), n_samples=500)
        
        preprocessor = DataPreprocessor(random_state=42)
        train_df, test_df = preprocessor.split_data(df)
        X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
        X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
        
        return X_train, y_train, X_test, y_test
    
    @pytest.fixture
    def trainer(self):
        """Create model trainer."""
        return ModelTrainer(random_state=42)
    
    def test_create_logistic_regression(self, trainer):
        """Test Logistic Regression creation."""
        model = trainer.create_logistic_regression()
        
        assert model is not None
        assert 'logistic_regression' in trainer.models
        assert model.random_state == 42
    
    def test_create_random_forest(self, trainer):
        """Test Random Forest creation."""
        model = trainer.create_random_forest(n_estimators=50)
        
        assert model is not None
        assert 'random_forest' in trainer.models
        assert model.n_estimators == 50
    
    def test_create_isolation_forest(self, trainer):
        """Test Isolation Forest creation."""
        model = trainer.create_isolation_forest()
        
        assert model is not None
        assert 'isolation_forest' in trainer.models
    
    def test_train_logistic_regression(self, trainer, prepared_data):
        """Test Logistic Regression training."""
        X_train, y_train, X_test, y_test = prepared_data
        
        trainer.create_logistic_regression()
        results = trainer.train_model('logistic_regression', X_train, y_train, X_test, y_test)
        
        assert 'train_accuracy' in results
        assert 'val_accuracy' in results
        assert results['train_accuracy'] > 0
        assert results['val_accuracy'] > 0
    
    def test_train_random_forest(self, trainer, prepared_data):
        """Test Random Forest training."""
        X_train, y_train, X_test, y_test = prepared_data
        
        trainer.create_random_forest(n_estimators=20)
        results = trainer.train_model('random_forest', X_train, y_train, X_test, y_test)
        
        assert 'train_accuracy' in results
        assert 'val_accuracy' in results
    
    def test_train_isolation_forest(self, trainer, prepared_data):
        """Test Isolation Forest training."""
        X_train, y_train, _, _ = prepared_data
        
        trainer.create_isolation_forest()
        results = trainer.train_model('isolation_forest', X_train, y_train)
        
        assert results['n_train_samples'] == len(X_train)
    
    def test_predict(self, trainer, prepared_data):
        """Test prediction generation."""
        X_train, y_train, X_test, y_test = prepared_data
        
        trainer.create_random_forest(n_estimators=20)
        trainer.train_model('random_forest', X_train, y_train)
        
        predictions = trainer.predict('random_forest', X_test)
        
        assert len(predictions) == len(X_test)
        assert set(predictions).issubset({0, 1})
    
    def test_predict_proba(self, trainer, prepared_data):
        """Test probability prediction."""
        X_train, y_train, X_test, y_test = prepared_data
        
        trainer.create_logistic_regression()
        trainer.train_model('logistic_regression', X_train, y_train)
        
        proba = trainer.predict_proba('logistic_regression', X_test)
        
        assert proba.shape[0] == len(X_test)
        assert proba.shape[1] == 2  # Binary classification
        assert np.allclose(proba.sum(axis=1), 1.0)
    
    def test_isolation_forest_predict(self, trainer, prepared_data):
        """Test Isolation Forest prediction."""
        X_train, y_train, X_test, _ = prepared_data
        
        trainer.create_isolation_forest()
        trainer.train_model('isolation_forest', X_train, y_train)
        
        predictions = trainer.predict('isolation_forest', X_test)
        
        assert len(predictions) == len(X_test)
        assert set(predictions).issubset({0, 1})
    
    def test_isolation_forest_no_proba(self, trainer, prepared_data):
        """Test that Isolation Forest raises error for predict_proba."""
        X_train, y_train, X_test, _ = prepared_data
        
        trainer.create_isolation_forest()
        trainer.train_model('isolation_forest', X_train, y_train)
        
        with pytest.raises(ValueError):
            trainer.predict_proba('isolation_forest', X_test)
    
    def test_save_and_load_model(self, trainer, prepared_data, tmp_path):
        """Test model saving and loading."""
        X_train, y_train, _, _ = prepared_data
        
        trainer.create_random_forest(n_estimators=20)
        trainer.train_model('random_forest', X_train, y_train)
        
        model_path = tmp_path / "test_model.joblib"
        trainer.save_model('random_forest', str(model_path))
        
        assert model_path.exists()
        
        # Load into new trainer
        new_trainer = ModelTrainer()
        new_trainer.load_model('loaded_rf', str(model_path))
        
        assert 'loaded_rf' in new_trainer.models
    
    def test_cross_validation(self, trainer, prepared_data):
        """Test cross-validation."""
        X_train, y_train, _, _ = prepared_data
        
        trainer.create_logistic_regression()
        results = trainer.cross_validate('logistic_regression', X_train, y_train, cv=3)
        
        assert 'mean_score' in results
        assert 'std_score' in results
        assert len(results['scores']) == 3
    
    def test_model_not_created_error(self, trainer, prepared_data):
        """Test error when model not created."""
        X_train, y_train, _, _ = prepared_data
        
        with pytest.raises(ValueError):
            trainer.train_model('nonexistent_model', X_train, y_train)
    
    def test_model_info(self, trainer, prepared_data):
        """Test model info retrieval."""
        X_train, y_train, _, _ = prepared_data
        
        trainer.create_random_forest(n_estimators=20)
        trainer.train_model('random_forest', X_train, y_train)
        
        info = trainer.get_model_info('random_forest')
        
        assert 'model_name' in info
        assert 'model_type' in info
        assert 'parameters' in info
        assert info['has_feature_importance'] == True
    
    def test_reproducibility(self, prepared_data):
        """Test that training is reproducible with same random state."""
        X_train, y_train, X_test, y_test = prepared_data
        
        trainer1 = ModelTrainer(random_state=42)
        trainer1.create_random_forest(n_estimators=20)
        trainer1.train_model('random_forest', X_train, y_train)
        pred1 = trainer1.predict('random_forest', X_test)
        
        trainer2 = ModelTrainer(random_state=42)
        trainer2.create_random_forest(n_estimators=20)
        trainer2.train_model('random_forest', X_train, y_train)
        pred2 = trainer2.predict('random_forest', X_test)
        
        np.testing.assert_array_equal(pred1, pred2)
