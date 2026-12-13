"""
Model evaluation and metrics for intrusion detection.

This module provides comprehensive evaluation including:
- Standard classification metrics (precision, recall, F1)
- Confusion matrix analysis
- ROC-AUC and PR-AUC for imbalanced data
- False positive/negative analysis
- Model comparison utilities

Why these metrics?
- Accuracy is misleading for imbalanced datasets.
- Precision: How many predicted attacks are actually attacks?
- Recall: How many actual attacks did we catch?
- F1: Balance between precision and recall.
- ROC-AUC: Performance across all thresholds.
- PR-AUC: Better than ROC-AUC for highly imbalanced data.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, roc_curve, precision_recall_curve
)
import logging

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation for intrusion detection."""
    
    def __init__(self):
        self.evaluation_results: Dict[str, Dict] = {}
    
    def evaluate_model(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            model_name: Name of the model.
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Predicted probabilities (optional, for ROC/PR curves).
            
        Returns:
            Dictionary with all metrics.
        """
        logger.info(f"Evaluating {model_name}...")
        
        results = {
            'model_name': model_name,
            'n_samples': len(y_true),
        }
        
        # Basic metrics
        results['accuracy'] = accuracy_score(y_true, y_pred)
        results['precision'] = precision_score(y_true, y_pred, zero_division=0)
        results['recall'] = recall_score(y_true, y_pred, zero_division=0)
        results['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix (ensure 2x2 even if one class is missing)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        results['confusion_matrix'] = cm.tolist()
        results['tn'] = int(cm[0, 0])
        results['fp'] = int(cm[0, 1])
        results['fn'] = int(cm[1, 0])
        results['tp'] = int(cm[1, 1])
        
        # False positive/negative rates
        results['false_positive_rate'] = results['fp'] / (results['fp'] + results['tn']) if (results['fp'] + results['tn']) > 0 else 0
        results['false_negative_rate'] = results['fn'] / (results['fn'] + results['tp']) if (results['fn'] + results['tp']) > 0 else 0
        
        # ROC-AUC and PR-AUC (if probabilities available)
        if y_proba is not None:
            try:
                # For binary classification, use probability of positive class
                if y_proba.ndim == 2:
                    y_proba_binary = y_proba[:, 1]
                else:
                    y_proba_binary = y_proba
                
                results['roc_auc'] = roc_auc_score(y_true, y_proba_binary)
                results['pr_auc'] = average_precision_score(y_true, y_proba_binary)
                
                # ROC curve
                fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba_binary)
                results['roc_curve'] = {
                    'fpr': fpr.tolist(),
                    'tpr': tpr.tolist(),
                    'thresholds': roc_thresholds.tolist()
                }
                
                # PR curve
                precision_vals, recall_vals, pr_thresholds = precision_recall_curve(y_true, y_proba_binary)
                results['pr_curve'] = {
                    'precision': precision_vals.tolist(),
                    'recall': recall_vals.tolist(),
                    'thresholds': pr_thresholds.tolist()
                }
                
            except Exception as e:
                logger.warning(f"Could not compute ROC/PR metrics: {e}")
        
        # Classification report
        results['classification_report'] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        
        self.evaluation_results[model_name] = results
        
        return results
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare all evaluated models.
        
        Returns:
            DataFrame with model comparison.
        """
        if not self.evaluation_results:
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, results in self.evaluation_results.items():
            row = {
                'Model': model_name,
                'Accuracy': results.get('accuracy', 0),
                'Precision': results.get('precision', 0),
                'Recall': results.get('recall', 0),
                'F1-Score': results.get('f1', 0),
                'ROC-AUC': results.get('roc_auc', None),
                'PR-AUC': results.get('pr_auc', None),
                'False Positive Rate': results.get('false_positive_rate', 0),
                'False Negative Rate': results.get('false_negative_rate', 0),
                'True Positives': results.get('tp', 0),
                'False Positives': results.get('fp', 0),
                'True Negatives': results.get('tn', 0),
                'False Negatives': results.get('fn', 0),
            }
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        return df
    
    def get_evaluation_report(self, model_name: str) -> str:
        """
        Get formatted evaluation report for a model.
        
        Args:
            model_name: Name of the model.
            
        Returns:
            Formatted string report.
        """
        if model_name not in self.evaluation_results:
            return f"No evaluation results for {model_name}"
        
        results = self.evaluation_results[model_name]
        
        report = []
        report.append("=" * 60)
        report.append(f"Evaluation Report: {model_name}")
        report.append("=" * 60)
        report.append(f"Samples: {results['n_samples']}")
        report.append("")
        
        report.append("Classification Metrics:")
        report.append(f"  Accuracy:  {results['accuracy']:.4f}")
        report.append(f"  Precision: {results['precision']:.4f}")
        report.append(f"  Recall:    {results['recall']:.4f}")
        report.append(f"  F1-Score:  {results['f1']:.4f}")
        
        if 'roc_auc' in results:
            report.append(f"  ROC-AUC:   {results['roc_auc']:.4f}")
        if 'pr_auc' in results:
            report.append(f"  PR-AUC:    {results['pr_auc']:.4f}")
        
        report.append("")
        report.append("Confusion Matrix:")
        report.append(f"  True Positives:  {results['tp']}")
        report.append(f"  False Positives: {results['fp']}")
        report.append(f"  True Negatives:  {results['tn']}")
        report.append(f"  False Negatives: {results['fn']}")
        
        report.append("")
        report.append("Error Rates:")
        report.append(f"  False Positive Rate: {results['false_positive_rate']:.4f}")
        report.append(f"  False Negative Rate: {results['false_negative_rate']:.4f}")
        
        report.append("")
        report.append("Interpretation:")
        report.append(f"  - Precision {results['precision']:.2%}: Of all predicted attacks, "
                     f"{results['precision']:.2%} were actual attacks.")
        report.append(f"  - Recall {results['recall']:.2%}: Of all actual attacks, "
                     f"{results['recall']:.2%} were detected.")
        
        if results['false_positive_rate'] > 0.1:
            report.append(f"  - WARNING: High false positive rate ({results['false_positive_rate']:.2%}). "
                         "This may cause alert fatigue in production.")
        
        if results['false_negative_rate'] > 0.2:
            report.append(f"  - WARNING: High false negative rate ({results['false_negative_rate']:.2%}). "
                         "Many attacks are being missed.")
        
        return "\n".join(report)
    
    def analyze_prediction_errors(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        feature_names: List[str]
    ) -> Dict:
        """
        Analyze false positives and false negatives.
        
        Args:
            X: Feature matrix.
            y_true: True labels.
            y_pred: Predicted labels.
            feature_names: List of feature names.
            
        Returns:
            Dictionary with error analysis.
        """
        # False positives: predicted attack, actually normal
        fp_mask = (y_pred == 1) & (y_true == 0)
        fp_samples = X[fp_mask]
        
        # False negatives: predicted normal, actually attack
        fn_mask = (y_pred == 0) & (y_true == 1)
        fn_samples = X[fn_mask]
        
        analysis = {
            'n_false_positives': int(fp_mask.sum()),
            'n_false_negatives': int(fn_mask.sum()),
        }
        
        # Analyze feature distributions for errors
        if len(fp_samples) > 0:
            fp_means = fp_samples.mean(axis=0)
            analysis['false_positive_feature_means'] = dict(zip(feature_names, fp_means))
        
        if len(fn_samples) > 0:
            fn_means = fn_samples.mean(axis=0)
            analysis['false_negative_feature_means'] = dict(zip(feature_names, fn_means))
        
        return analysis


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None
) -> pd.DataFrame:
    """
    Compute metrics at different probability thresholds.
    
    This helps understand the precision-recall tradeoff.
    
    Args:
        y_true: True labels.
        y_proba: Predicted probabilities (positive class).
        thresholds: Array of thresholds to evaluate.
        
    Returns:
        DataFrame with metrics at each threshold.
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.1)
    
    results = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        
        results.append({
            'threshold': threshold,
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
        })
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test evaluation
    from src.data.loader import create_sample_dataset
    from src.preprocessing.preprocessor import DataPreprocessor
    from src.models.trainer import ModelTrainer
    
    df = create_sample_dataset("data/test_eval.csv", n_samples=5000)
    
    preprocessor = DataPreprocessor()
    train_df, test_df = preprocessor.split_data(df)
    X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
    X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
    
    trainer = ModelTrainer()
    trainer.create_random_forest(n_estimators=50)
    trainer.train_model('random_forest', X_train, y_train)
    
    y_pred = trainer.predict('random_forest', X_test)
    y_proba = trainer.predict_proba('random_forest', X_test)
    
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_model('random_forest', y_test, y_pred, y_proba)
    
    print(evaluator.get_evaluation_report('random_forest'))
    print("\n" + evaluator.compare_models().to_string())
