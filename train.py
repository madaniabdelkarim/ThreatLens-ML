"""
Reproducible training script for ThreatLens ML.

This script runs the complete ML pipeline independently of the Streamlit dashboard.
It can be used to reproduce experiments and generate evaluation results.

Usage:
    python train.py [--data-path PATH] [--output-dir DIR] [--n-samples N]

Example:
    python train.py --n-samples 10000 --output-dir results/
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.loader import UNSWNBDatasetLoader, create_sample_dataset
from src.preprocessing.preprocessor import DataPreprocessor
from src.features.feature_engineering import FeatureAnalyzer
from src.models.trainer import ModelTrainer
from src.evaluation.metrics import ModelEvaluator
from src.explainability.explainer import ModelExplainer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train ThreatLens ML models')
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to UNSW-NB15 CSV file')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--n-samples', type=int, default=10000,
                       help='Number of samples for synthetic dataset')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--rf-estimators', type=int, default=100,
                       help='Number of trees in Random Forest')
    return parser.parse_args()


def main():
    args = parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("ThreatLens ML - Training Pipeline")
    logger.info("=" * 60)
    logger.info(f"Random state: {args.random_state}")
    logger.info(f"Output directory: {output_dir}")
    
    # ========================================================================
    # 1. DATA LOADING
    # ========================================================================
    logger.info("\n[1/6] Loading dataset...")
    
    if args.data_path and Path(args.data_path).exists():
        loader = UNSWNBDatasetLoader(args.data_path)
        df = loader.load_data()
        logger.info(f"Loaded real dataset: {len(df)} rows")
    else:
        sample_path = output_dir / "sample_dataset.csv"
        df = create_sample_dataset(str(sample_path), n_samples=args.n_samples)
        logger.info(f"Created synthetic sample dataset: {len(df)} rows")
        logger.warning("⚠️  Using synthetic data. Results are for demonstration only.")
    
    # Validate
    loader = UNSWNBDatasetLoader()
    loader.df = df
    validation = loader.validate_dataset()
    logger.info(f"Dataset shape: {validation['shape']}")
    logger.info(f"Label distribution: {validation.get('label_distribution', 'N/A')}")
    
    # Save validation report
    with open(output_dir / "data_validation.json", 'w') as f:
        json.dump({k: str(v) if not isinstance(v, (int, float, list, dict, str)) else v 
                   for k, v in validation.items()}, f, indent=2, default=str)
    
    # ========================================================================
    # 2. DATA PREPROCESSING
    # ========================================================================
    logger.info("\n[2/6] Preprocessing data...")
    
    preprocessor = DataPreprocessor(random_state=args.random_state, test_size=0.2)
    
    # Handle missing values
    df_clean = preprocessor.handle_missing_values(df)
    
    # Remove duplicates
    df_clean = preprocessor.remove_duplicates(df_clean)
    
    # Split data (stratified)
    train_df, test_df = preprocessor.split_data(df_clean)
    
    # Prepare features
    X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
    X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
    
    feature_names = preprocessor.get_feature_names()
    
    logger.info(f"Training set: {X_train.shape}")
    logger.info(f"Test set: {X_test.shape}")
    logger.info(f"Features: {len(feature_names)}")
    
    # Save preprocessing report
    with open(output_dir / "preprocessing_report.txt", 'w') as f:
        f.write(preprocessor.get_preprocessing_report())
    
    # ========================================================================
    # 3. FEATURE ANALYSIS
    # ========================================================================
    logger.info("\n[3/6] Analyzing features...")
    
    analyzer = FeatureAnalyzer(random_state=args.random_state)
    importance = analyzer.compute_feature_importance(X_train, y_train, feature_names)
    analyzer.select_features(importance, method='top_k', k=20)
    
    # Save feature importance
    importance_df = pd.DataFrame([
        {'Feature': k, 'Importance': v}
        for k, v in importance.items()
    ])
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    
    logger.info(f"Top 5 features: {list(importance.keys())[:5]}")
    
    # ========================================================================
    # 4. MODEL TRAINING
    # ========================================================================
    logger.info("\n[4/6] Training models...")
    
    trainer = ModelTrainer(random_state=args.random_state)
    
    # Logistic Regression
    logger.info("Training Logistic Regression...")
    trainer.create_logistic_regression()
    lr_results = trainer.train_model('logistic_regression', X_train, y_train, X_test, y_test)
    
    # Random Forest
    logger.info(f"Training Random Forest ({args.rf_estimators} trees)...")
    trainer.create_random_forest(n_estimators=args.rf_estimators)
    rf_results = trainer.train_model('random_forest', X_train, y_train, X_test, y_test)
    
    # Isolation Forest
    logger.info("Training Isolation Forest...")
    trainer.create_isolation_forest()
    if_results = trainer.train_model('isolation_forest', X_train, y_train)
    
    # ========================================================================
    # 5. EVALUATION
    # ========================================================================
    logger.info("\n[5/6] Evaluating models...")
    
    evaluator = ModelEvaluator()
    
    # Evaluate Logistic Regression
    y_pred_lr = trainer.predict('logistic_regression', X_test)
    y_proba_lr = trainer.predict_proba('logistic_regression', X_test)
    lr_eval = evaluator.evaluate_model('logistic_regression', y_test, y_pred_lr, y_proba_lr)
    
    # Evaluate Random Forest
    y_pred_rf = trainer.predict('random_forest', X_test)
    y_proba_rf = trainer.predict_proba('random_forest', X_test)
    rf_eval = evaluator.evaluate_model('random_forest', y_test, y_pred_rf, y_proba_rf)
    
    # Print reports
    logger.info("\n" + evaluator.get_evaluation_report('logistic_regression'))
    logger.info("\n" + evaluator.get_evaluation_report('random_forest'))
    
    # Save comparison
    comparison_df = evaluator.compare_models()
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    
    # Save detailed results
    for model_name, results in evaluator.evaluation_results.items():
        # Convert non-serializable items
        clean_results = {}
        for k, v in results.items():
            if isinstance(v, (np.ndarray, np.integer, np.floating)):
                clean_results[k] = v.tolist() if hasattr(v, 'tolist') else float(v)
            elif isinstance(v, dict):
                clean_results[k] = {
                    kk: vv.tolist() if isinstance(vv, np.ndarray) else vv
                    for kk, vv in v.items()
                }
            else:
                clean_results[k] = v
        
        with open(output_dir / f"{model_name}_results.json", 'w') as f:
            json.dump(clean_results, f, indent=2, default=str)
    
    # ========================================================================
    # 6. EXPLAINABILITY
    # ========================================================================
    logger.info("\n[6/6] Generating explanations...")
    
    # Random Forest explanations
    rf_model = trainer.models['random_forest']
    rf_explainer = ModelExplainer(rf_model, feature_names, model_type='random_forest')
    rf_importance = rf_explainer.compute_global_importance()
    
    # Logistic Regression explanations
    lr_model = trainer.models['logistic_regression']
    lr_explainer = ModelExplainer(lr_model, feature_names, model_type='logistic_regression')
    lr_importance = lr_explainer.compute_global_importance()
    
    # Save explanations
    with open(output_dir / "explainability_report.txt", 'w') as f:
        f.write("Random Forest Feature Importance:\n")
        f.write(rf_explainer.get_explanation_summary())
        f.write("\n\nLogistic Regression Feature Importance:\n")
        f.write(lr_explainer.get_explanation_summary())
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"\nResults saved to: {output_dir}/")
    logger.info(f"  - data_validation.json")
    logger.info(f"  - preprocessing_report.txt")
    logger.info(f"  - feature_importance.csv")
    logger.info(f"  - model_comparison.csv")
    logger.info(f"  - logistic_regression_results.json")
    logger.info(f"  - random_forest_results.json")
    logger.info(f"  - explainability_report.txt")
    
    logger.info("\nModel Performance Summary:")
    logger.info(comparison_df.to_string(index=False))
    
    logger.info("\n⚠️  IMPORTANT NOTES:")
    logger.info("  - Results are based on synthetic sample data (if no real dataset provided)")
    logger.info("  - Do NOT use these results to claim real-world performance")
    logger.info("  - Model predictions are statistical estimates, NOT confirmed attacks")
    logger.info("  - Always validate with real network traffic data before deployment")


if __name__ == "__main__":
    main()
