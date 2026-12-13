"""
Model explainability for intrusion detection.

This module provides tools to understand model predictions:

1. Feature Importance (Global):
   - Random Forest: Built-in Gini importance.
   - Logistic Regression: Absolute coefficient values.
   - Shows which features matter most overall.

2. Individual Predictions (Local):
   - SHAP (SHapley Additive exPlanations): Game-theoretic approach.
   - Shows how each feature contributes to a specific prediction.
   - Can explain both correct and incorrect predictions.

3. Limitations:
   - Feature importance doesn't show direction of effect.
   - SHAP can be computationally expensive for large datasets.
   - Explanations are based on training data patterns.
   - Model predictions are NOT confirmed attacks - they are statistical estimates.

Important:
- Explanations help understand model behavior, not confirm attacks.
- Always combine model predictions with domain expertise.
- False positives/negatives are expected in real-world deployment.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)

# Try to import SHAP (may not be available in all environments)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not available. Install with: pip install shap")


class ModelExplainer:
    """Explain model predictions using various techniques."""
    
    def __init__(self, model: Any, feature_names: List[str], model_type: str = 'random_forest'):
        """
        Initialize explainer.
        
        Args:
            model: Trained scikit-learn model.
            feature_names: List of feature names.
            model_type: Type of model ('random_forest', 'logistic_regression', 'isolation_forest').
        """
        self.model = model
        self.feature_names = feature_names
        self.model_type = model_type
        
        self.global_importance: Optional[Dict[str, float]] = None
        self.shap_explainer: Optional[Any] = None
        self.shap_values: Optional[np.ndarray] = None
    
    def compute_global_importance(self) -> Dict[str, float]:
        """
        Compute global feature importance.
        
        Returns:
            Dictionary mapping feature names to importance scores.
        """
        logger.info(f"Computing global feature importance for {self.model_type}...")
        
        if self.model_type == 'random_forest':
            if not hasattr(self.model, 'feature_importances_'):
                raise ValueError("Model doesn't have feature_importances_ attribute")
            
            importances = self.model.feature_importances_
            self.global_importance = dict(zip(self.feature_names, importances))
            
        elif self.model_type == 'logistic_regression':
            if not hasattr(self.model, 'coef_'):
                raise ValueError("Model doesn't have coef_ attribute")
            
            # Use absolute values of coefficients
            coefs = np.abs(self.model.coef_[0])
            self.global_importance = dict(zip(self.feature_names, coefs))
            
        else:
            logger.warning(f"Global importance not available for {self.model_type}")
            self.global_importance = {}
        
        # Sort by importance
        self.global_importance = dict(
            sorted(self.global_importance.items(), key=lambda x: x[1], reverse=True)
        )
        
        return self.global_importance
    
    def get_feature_importance_df(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance as DataFrame.
        
        Args:
            top_n: Number of top features to return.
            
        Returns:
            DataFrame with feature names and importance scores.
        """
        if self.global_importance is None:
            self.compute_global_importance()
        
        items = list(self.global_importance.items())[:top_n]
        df = pd.DataFrame(items, columns=['Feature', 'Importance'])
        return df
    
    def initialize_shap(self, X_background: Optional[np.ndarray] = None) -> None:
        """
        Initialize SHAP explainer.
        
        Args:
            X_background: Background dataset for SHAP (optional, uses training data if not provided).
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not available. Cannot initialize SHAP explainer.")
            return
        
        logger.info("Initializing SHAP explainer...")
        
        try:
            if self.model_type in ['random_forest', 'logistic_regression']:
                # Use TreeExplainer for tree models, KernelExplainer for others
                if self.model_type == 'random_forest':
                    self.shap_explainer = shap.TreeExplainer(self.model)
                else:
                    # For linear models, use LinearExplainer or KernelExplainer
                    if X_background is not None:
                        self.shap_explainer = shap.KernelExplainer(
                            self.model.predict_proba, 
                            shap.kmeans(X_background, 50)
                        )
                    else:
                        logger.warning("Background data required for SHAP with linear models")
                        return
                
                logger.info("SHAP explainer initialized successfully")
                
        except Exception as e:
            logger.error(f"Failed to initialize SHAP: {e}")
            self.shap_explainer = None
    
    def compute_shap_values(self, X: np.ndarray, max_samples: int = 100) -> np.ndarray:
        """
        Compute SHAP values for samples.
        
        Args:
            X: Feature matrix.
            max_samples: Maximum number of samples to explain (for computational efficiency).
            
        Returns:
            SHAP values array.
        """
        if not SHAP_AVAILABLE or self.shap_explainer is None:
            logger.warning("SHAP not available or not initialized")
            return np.array([])
        
        logger.info(f"Computing SHAP values for {min(max_samples, len(X))} samples...")
        
        # Limit samples for computational efficiency
        X_subset = X[:max_samples]
        
        try:
            self.shap_values = self.shap_explainer.shap_values(X_subset)
            return self.shap_values
        except Exception as e:
            logger.error(f"Failed to compute SHAP values: {e}")
            return np.array([])
    
    def explain_prediction(
        self,
        X: np.ndarray,
        sample_index: int = 0
    ) -> Dict:
        """
        Explain a single prediction.
        
        Args:
            X: Feature matrix.
            sample_index: Index of sample to explain.
            
        Returns:
            Dictionary with explanation.
        """
        if sample_index >= len(X):
            raise ValueError(f"Sample index {sample_index} out of range")
        
        sample = X[sample_index]
        prediction = self.model.predict(sample.reshape(1, -1))[0]
        
        explanation = {
            'sample_index': sample_index,
            'prediction': int(prediction),
            'prediction_label': 'Attack' if prediction == 1 else 'Normal',
            'feature_values': dict(zip(self.feature_names, sample)),
        }
        
        # Add probabilities if available
        if hasattr(self.model, 'predict_proba'):
            try:
                proba = self.model.predict_proba(sample.reshape(1, -1))[0]
                explanation['probabilities'] = {
                    'Normal': float(proba[0]),
                    'Attack': float(proba[1])
                }
            except Exception:
                pass
        
        # Add SHAP explanation if available
        if self.shap_values is not None and len(self.shap_values) > sample_index:
            try:
                shap_vals = self.shap_values[sample_index]
                
                # For binary classification, SHAP returns values for each class
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]  # Use positive class
                
                shap_contributions = dict(zip(self.feature_names, shap_vals))
                sorted_contributions = dict(
                    sorted(shap_contributions.items(), key=lambda x: abs(x[1]), reverse=True)
                )
                
                explanation['shap_contributions'] = sorted_contributions
                explanation['top_shap_features'] = list(sorted_contributions.keys())[:5]
                
            except Exception as e:
                logger.warning(f"Could not extract SHAP explanation: {e}")
        
        return explanation
    
    def get_explanation_summary(self) -> str:
        """
        Get formatted explanation summary.
        
        Returns:
            Formatted string summary.
        """
        summary = []
        summary.append("=" * 60)
        summary.append("Model Explainability Summary")
        summary.append("=" * 60)
        summary.append(f"Model Type: {self.model_type}")
        summary.append(f"Number of Features: {len(self.feature_names)}")
        summary.append("")
        
        if self.global_importance:
            summary.append("Top 10 Most Important Features (Global):")
            items = list(self.global_importance.items())[:10]
            for i, (feat, score) in enumerate(items):
                summary.append(f"  {i+1:2d}. {feat:30s} {score:.4f}")
        
        if SHAP_AVAILABLE and self.shap_explainer is not None:
            summary.append("")
            summary.append("SHAP: Available for individual prediction explanations")
        else:
            summary.append("")
            summary.append("SHAP: Not available (install with: pip install shap)")
        
        summary.append("")
        summary.append("Important Notes:")
        summary.append("  - Feature importance shows which features matter most overall")
        summary.append("  - SHAP shows how each feature contributes to individual predictions")
        summary.append("  - Explanations are based on training data patterns")
        summary.append("  - Model predictions are statistical estimates, NOT confirmed attacks")
        summary.append("  - Always combine with domain expertise for real-world decisions")
        
        return "\n".join(summary)


def compare_model_explanations(
    models: Dict[str, Any],
    feature_names: List[str],
    X_sample: np.ndarray
) -> pd.DataFrame:
    """
    Compare feature importance across multiple models.
    
    Args:
        models: Dictionary of trained models.
        feature_names: List of feature names.
        X_sample: Sample data for SHAP (optional).
        
    Returns:
        DataFrame with feature importance from each model.
    """
    comparison_data = {'Feature': feature_names}
    
    for model_name, model in models.items():
        explainer = ModelExplainer(model, feature_names, model_type=model_name)
        importance = explainer.compute_global_importance()
        comparison_data[model_name] = [importance.get(feat, 0) for feat in feature_names]
    
    return pd.DataFrame(comparison_data)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test explainability
    from src.data.loader import create_sample_dataset
    from src.preprocessing.preprocessor import DataPreprocessor
    from src.models.trainer import ModelTrainer
    
    df = create_sample_dataset("data/test_explain.csv", n_samples=3000)
    
    preprocessor = DataPreprocessor()
    train_df, test_df = preprocessor.split_data(df)
    X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
    X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
    
    trainer = ModelTrainer()
    trainer.create_random_forest(n_estimators=50)
    trainer.train_model('random_forest', X_train, y_train)
    
    feature_names = preprocessor.get_feature_names()
    model = trainer.models['random_forest']
    
    explainer = ModelExplainer(model, feature_names, model_type='random_forest')
    importance = explainer.compute_global_importance()
    
    print(explainer.get_explanation_summary())
    
    # Explain a single prediction
    if len(X_test) > 0:
        explanation = explainer.explain_prediction(X_test, sample_index=0)
        print(f"\nPrediction: {explanation['prediction_label']}")
        print(f"Confidence: {explanation.get('probabilities', {})}")
