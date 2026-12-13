"""
Tests for evaluation metrics.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import ModelEvaluator, compute_threshold_metrics


class TestModelEvaluator:
    """Test evaluation metrics."""
    
    @pytest.fixture
    def evaluator(self):
        """Create evaluator instance."""
        return ModelEvaluator()
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions for testing."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 0])
        y_proba = np.array([
            [0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7],
            [0.8, 0.2], [0.6, 0.4], [0.7, 0.3], [0.1, 0.9],
            [0.2, 0.8], [0.9, 0.1]
        ])
        return y_true, y_pred, y_proba
    
    def test_evaluate_model(self, evaluator, sample_predictions):
        """Test basic model evaluation."""
        y_true, y_pred, y_proba = sample_predictions
        
        results = evaluator.evaluate_model('test_model', y_true, y_pred, y_proba)
        
        assert 'accuracy' in results
        assert 'precision' in results
        assert 'recall' in results
        assert 'f1' in results
        assert 'confusion_matrix' in results
        assert 'roc_auc' in results
    
    def test_accuracy(self, evaluator):
        """Test accuracy calculation."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        
        results = evaluator.evaluate_model('perfect', y_true, y_pred)
        
        assert results['accuracy'] == 1.0
    
    def test_precision_recall(self, evaluator):
        """Test precision and recall calculation."""
        y_true = np.array([0, 1, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        
        results = evaluator.evaluate_model('test', y_true, y_pred)
        
        # TP=2, FP=0, FN=1, TN=1
        assert results['tp'] == 2
        assert results['fp'] == 0
        assert results['fn'] == 1
        assert results['tn'] == 1
        assert results['precision'] == 1.0  # TP/(TP+FP) = 2/2
        assert results['recall'] == 2/3  # TP/(TP+FN) = 2/3
    
    def test_confusion_matrix(self, evaluator, sample_predictions):
        """Test confusion matrix computation."""
        y_true, y_pred, _ = sample_predictions
        
        results = evaluator.evaluate_model('test', y_true, y_pred)
        
        cm = np.array(results['confusion_matrix'])
        assert cm.shape == (2, 2)
        assert cm.sum() == len(y_true)
    
    def test_roc_auc(self, evaluator, sample_predictions):
        """Test ROC-AUC computation."""
        y_true, y_pred, y_proba = sample_predictions
        
        results = evaluator.evaluate_model('test', y_true, y_pred, y_proba)
        
        assert 'roc_auc' in results
        assert 0 <= results['roc_auc'] <= 1
    
    def test_pr_auc(self, evaluator, sample_predictions):
        """Test PR-AUC computation."""
        y_true, y_pred, y_proba = sample_predictions
        
        results = evaluator.evaluate_model('test', y_true, y_pred, y_proba)
        
        assert 'pr_auc' in results
        assert 0 <= results['pr_auc'] <= 1
    
    def test_false_positive_rate(self, evaluator):
        """Test false positive rate calculation."""
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1, 1, 1])
        
        results = evaluator.evaluate_model('test', y_true, y_pred)
        
        # FP=2, TN=2, FPR = 2/4 = 0.5
        assert results['false_positive_rate'] == 0.5
    
    def test_false_negative_rate(self, evaluator):
        """Test false negative rate calculation."""
        y_true = np.array([0, 0, 1, 1, 1, 1])
        y_pred = np.array([0, 0, 1, 0, 1, 1])
        
        results = evaluator.evaluate_model('test', y_true, y_pred)
        
        # FN=1, TP=3, FNR = 1/4 = 0.25
        assert results['false_negative_rate'] == 0.25
    
    def test_compare_models(self, evaluator, sample_predictions):
        """Test model comparison."""
        y_true, y_pred, y_proba = sample_predictions
        
        evaluator.evaluate_model('model1', y_true, y_pred, y_proba)
        evaluator.evaluate_model('model2', y_true, y_pred, y_proba)
        
        comparison = evaluator.compare_models()
        
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == 2
        assert 'Model' in comparison.columns
        assert 'Accuracy' in comparison.columns
    
    def test_evaluation_report(self, evaluator, sample_predictions):
        """Test evaluation report generation."""
        y_true, y_pred, y_proba = sample_predictions
        
        evaluator.evaluate_model('test_model', y_true, y_pred, y_proba)
        report = evaluator.get_evaluation_report('test_model')
        
        assert "Evaluation Report" in report
        assert "test_model" in report
        assert "Accuracy" in report
    
    def test_no_proba(self, evaluator):
        """Test evaluation without probabilities."""
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1])
        
        results = evaluator.evaluate_model('test', y_true, y_pred)
        
        assert 'roc_auc' not in results
        assert 'pr_auc' not in results
    
    def test_zero_division_handling(self, evaluator):
        """Test handling of zero division in metrics."""
        y_true = np.array([0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0])
        
        results = evaluator.evaluate_model('test', y_true, y_pred)
        
        # Should not raise error, precision should be 0
        assert results['precision'] == 0 or results['precision'] == 1


class TestThresholdMetrics:
    """Test threshold-based metrics."""
    
    def test_compute_threshold_metrics(self):
        """Test threshold metrics computation."""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.4, 0.6, 0.8, 0.3, 0.7])
        
        thresholds = np.array([0.3, 0.5, 0.7])
        results = compute_threshold_metrics(y_true, y_proba, thresholds)
        
        assert isinstance(results, pd.DataFrame)
        assert len(results) == 3
        assert 'threshold' in results.columns
        assert 'precision' in results.columns
        assert 'recall' in results.columns
    
    def test_threshold_effects(self):
        """Test that thresholds affect metrics as expected."""
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.8, 0.9])
        
        # Low threshold: high recall, lower precision
        results_low = compute_threshold_metrics(y_true, y_proba, np.array([0.15]))
        
        # High threshold: high precision, lower recall
        results_high = compute_threshold_metrics(y_true, y_proba, np.array([0.85]))
        
        assert results_low['recall'].iloc[0] >= results_high['recall'].iloc[0]
