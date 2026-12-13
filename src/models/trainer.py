"""
Machine Learning models for network intrusion detection.

This module implements three complementary approaches:

1. Logistic Regression (LR):
   - Linear baseline model.
   - Interpretable coefficients.
   - Fast training and inference.
   - Good for understanding feature contributions.

2. Random Forest (RF):
   - Non-linear ensemble of decision trees.
   - Handles feature interactions automatically.
   - Built-in feature importance.
   - Robust to outliers and noisy features.

3. Isolation Forest (IF):
   - Unsupervised anomaly detection.
   - Does not require labeled data for training.
   - Useful for detecting novel/unknown attacks.
   - Complements supervised models.

Why these models?
- LR provides a simple, interpretable baseline.
- RF captures complex patterns and provides feature importance.
- IF detects anomalies without prior knowledge of attack types.
- Together, they demonstrate different ML paradigms (linear, ensemble, unsupervised).
"""

import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import logging

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and manage ML models for intrusion detection."""
    
    def __init__(self, random_state: int = 42):
        """
        Initialize model trainer.
        
        Args:
            random_state: Random seed for reproducibility.
        """
        self.random_state = random_state
        self.models: Dict[str, Any] = {}
        self.training_history: Dict[str, Dict] = {}
    
    def create_logistic_regression(self, **kwargs) -> LogisticRegression:
        """
        Create Logistic Regression model.
        
        Args:
            **kwargs: Additional parameters for LogisticRegression.
            
        Returns:
            Configured LogisticRegression model.
        """
        default_params = {
            'C': 1.0,
            'max_iter': 1000,
            'random_state': self.random_state,
            'solver': 'lbfgs',
            'class_weight': 'balanced',  # Handle class imbalance
        }
        default_params.update(kwargs)
        
        model = LogisticRegression(**default_params)
        self.models['logistic_regression'] = model
        
        logger.info(f"Created Logistic Regression: {default_params}")
        return model
    
    def create_random_forest(self, **kwargs) -> RandomForestClassifier:
        """
        Create Random Forest model.
        
        Args:
            **kwargs: Additional parameters for RandomForestClassifier.
            
        Returns:
            Configured RandomForestClassifier model.
        """
        default_params = {
            'n_estimators': 100,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': self.random_state,
            'class_weight': 'balanced',  # Handle class imbalance
            'n_jobs': -1
        }
        default_params.update(kwargs)
        
        model = RandomForestClassifier(**default_params)
        self.models['random_forest'] = model
        
        logger.info(f"Created Random Forest: {default_params}")
        return model
    
    def create_isolation_forest(self, **kwargs) -> IsolationForest:
        """
        Create Isolation Forest for anomaly detection.
        
        Args:
            **kwargs: Additional parameters for IsolationForest.
            
        Returns:
            Configured IsolationForest model.
        """
        default_params = {
            'n_estimators': 100,
            'max_samples': 'auto',
            'contamination': 0.3,  # Expected proportion of anomalies
            'random_state': self.random_state,
            'n_jobs': -1
        }
        default_params.update(kwargs)
        
        model = IsolationForest(**default_params)
        self.models['isolation_forest'] = model
        
        logger.info(f"Created Isolation Forest: {default_params}")
        return model
    
    def train_model(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Train a model and record training history.
        
        Args:
            model_name: Name of the model ('logistic_regression', 'random_forest', 'isolation_forest').
            X_train: Training features.
            y_train: Training labels.
            X_val: Validation features (optional).
            y_val: Validation labels (optional).
            
        Returns:
            Dictionary with training results.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not created. Call create_*() first.")
        
        model = self.models[model_name]
        
        logger.info(f"Training {model_name} on {len(X_train)} samples...")
        
        # Train
        model.fit(X_train, y_train)
        
        results = {
            'model_name': model_name,
            'n_train_samples': len(X_train),
            'n_features': X_train.shape[1],
        }
        
        # Validation scores
        if X_val is not None and y_val is not None and model_name != 'isolation_forest':
            train_score = model.score(X_train, y_train)
            val_score = model.score(X_val, y_val)
            results['train_accuracy'] = train_score
            results['val_accuracy'] = val_score
            results['overfitting_gap'] = train_score - val_score
            
            logger.info(f"Train accuracy: {train_score:.4f}, Val accuracy: {val_score:.4f}")
        
        self.training_history[model_name] = results
        return results
    
    def cross_validate(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5,
        scoring: str = 'f1_macro'
    ) -> Dict:
        """
        Perform cross-validation.
        
        Args:
            model_name: Name of the model.
            X: Feature matrix.
            y: Target vector.
            cv: Number of folds.
            scoring: Scoring metric.
            
        Returns:
            Dictionary with cross-validation results.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not created.")
        
        model = self.models[model_name]
        
        logger.info(f"Cross-validating {model_name} with {cv} folds...")
        
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        results = {
            'model_name': model_name,
            'cv_folds': cv,
            'scoring': scoring,
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores.tolist()
        }
        
        logger.info(f"CV {scoring}: {results['mean_score']:.4f} (+/- {results['std_score']:.4f})")
        
        return results
    
    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """
        Generate predictions.
        
        Args:
            model_name: Name of the model.
            X: Feature matrix.
            
        Returns:
            Predictions array.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        
        model = self.models[model_name]
        
        if model_name == 'isolation_forest':
            # Isolation Forest returns -1 for anomalies, 1 for normal
            predictions = model.predict(X)
            # Convert to binary: 0 for normal, 1 for anomaly
            return np.where(predictions == -1, 1, 0)
        else:
            return model.predict(X)
    
    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """
        Generate probability predictions (for supervised models).
        
        Args:
            model_name: Name of the model.
            X: Feature matrix.
            
        Returns:
            Probability array.
        """
        if model_name == 'isolation_forest':
            raise ValueError("Isolation Forest does not support predict_proba.")
        
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        
        model = self.models[model_name]
        return model.predict_proba(X)
    
    def save_model(self, model_name: str, filepath: str) -> None:
        """
        Save trained model to disk.
        
        Args:
            model_name: Name of the model.
            filepath: Path to save the model.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.models[model_name], filepath)
        logger.info(f"Saved model '{model_name}' to {filepath}")
    
    def load_model(self, model_name: str, filepath: str) -> None:
        """
        Load model from disk.
        
        Args:
            model_name: Name to register the model under.
            filepath: Path to the saved model.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.models[model_name] = joblib.load(filepath)
        logger.info(f"Loaded model '{model_name}' from {filepath}")
    
    def get_model_info(self, model_name: str) -> Dict:
        """
        Get model information and parameters.
        
        Args:
            model_name: Name of the model.
            
        Returns:
            Dictionary with model info.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found.")
        
        model = self.models[model_name]
        
        info = {
            'model_name': model_name,
            'model_type': type(model).__name__,
            'parameters': model.get_params(),
        }
        
        # Add feature importance if available
        if hasattr(model, 'feature_importances_'):
            info['has_feature_importance'] = True
        
        if hasattr(model, 'coef_'):
            info['has_coefficients'] = True
        
        return info


def create_model_pipeline(model_type: str, preprocessor=None, **kwargs) -> Pipeline:
    """
    Create a complete pipeline with preprocessing and model.
    
    Args:
        model_type: Type of model ('logistic_regression', 'random_forest').
        preprocessor: Fitted preprocessor (optional).
        **kwargs: Model parameters.
        
    Returns:
        Scikit-learn Pipeline.
    """
    trainer = ModelTrainer()
    
    if model_type == 'logistic_regression':
        model = trainer.create_logistic_regression(**kwargs)
    elif model_type == 'random_forest':
        model = trainer.create_random_forest(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    steps = []
    if preprocessor is not None:
        steps.append(('preprocessor', preprocessor))
    steps.append(('classifier', model))
    
    return Pipeline(steps)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test model training
    from src.data.loader import create_sample_dataset
    from src.preprocessing.preprocessor import DataPreprocessor
    
    df = create_sample_dataset("data/test_models.csv", n_samples=5000)
    
    preprocessor = DataPreprocessor()
    train_df, test_df = preprocessor.split_data(df)
    X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
    X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
    
    trainer = ModelTrainer()
    
    # Train Logistic Regression
    trainer.create_logistic_regression()
    lr_results = trainer.train_model('logistic_regression', X_train, y_train, X_test, y_test)
    print(f"LR Results: {lr_results}")
    
    # Train Random Forest
    trainer.create_random_forest(n_estimators=50)
    rf_results = trainer.train_model('random_forest', X_train, y_train, X_test, y_test)
    print(f"RF Results: {rf_results}")
    
    # Train Isolation Forest
    trainer.create_isolation_forest()
    if_results = trainer.train_model('isolation_forest', X_train, y_train)
    print(f"IF Results: {if_results}")
