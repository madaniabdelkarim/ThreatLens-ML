"""
Feature engineering and selection for UNSW-NB15 dataset.

This module implements:
- Feature importance analysis (model-based)
- Feature selection strategies
- Feature documentation

Feature Selection Rationale:
- UNSW-NB15 has 49 features, many of which are correlated.
- We select features based on domain knowledge (network traffic analysis)
  and empirical importance from Random Forest.
- Key feature categories:
  * Flow duration and timing features
  * Byte/packet counts (source and destination)
  * Window sizes (TCP flow control)
  * Connection statistics (ct_* features)
  * Protocol and port information
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
import logging

logger = logging.getLogger(__name__)

# Domain-knowledge-based feature groups
FEATURE_GROUPS = {
    'flow_duration': ['dur'],
    'byte_counts': ['sbytes', 'dbytes'],
    'packet_counts': ['spkts', 'dpkts'],
    'transfer_rates': ['rate', 'sload', 'dload'],
    'ttl_values': ['sttl', 'dttl'],
    'window_sizes': ['swin', 'dwin'],
    'mean_sizes': ['smean', 'dmean'],
    'jitter': ['sjit', 'djit'],
    'connection_depth': ['trans_depth', 'response_body_len'],
    'connection_stats': [
        'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm',
        'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
        'ct_src_ltm', 'ct_srv_dst'
    ],
    'protocol_info': ['proto', 'state', 'sport', 'dsport'],
    'special_indicators': ['is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd', 'is_sm_ips_ports'],
    'timing': ['stime', 'ltime', 'sintpkt', 'dintpkt'],
}

# Top features identified from UNSW-NB15 literature and experiments
TOP_FEATURES = [
    'dur', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl',
    'sload', 'dload', 'spkts', 'dpkts', 'swin', 'dwin',
    'smean', 'dmean', 'trans_depth', 'response_body_len',
    'sjit', 'djit', 'ct_srv_src', 'ct_state_ttl',
    'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
    'ct_dst_src_ltm', 'ct_src_ltm', 'ct_srv_dst',
    'is_sm_ips_ports', 'proto', 'state'
]


class FeatureAnalyzer:
    """Analyze and select features for intrusion detection."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.importance_scores: Optional[Dict] = None
        self.mutual_info_scores: Optional[Dict] = None
        self.selected_features: List[str] = []
    
    def compute_feature_importance(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        feature_names: List[str],
        n_estimators: int = 100
    ) -> Dict[str, float]:
        """
        Compute feature importance using Random Forest.
        
        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: List of feature names.
            n_estimators: Number of trees.
            
        Returns:
            Dictionary mapping feature names to importance scores.
        """
        logger.info(f"Computing feature importance with {n_estimators} trees...")
        
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
            max_depth=10  # Limit depth for memory efficiency
        )
        rf.fit(X, y)
        
        importances = rf.feature_importances_
        self.importance_scores = dict(zip(feature_names, importances))
        
        # Sort by importance
        sorted_importance = dict(
            sorted(self.importance_scores.items(), key=lambda x: x[1], reverse=True)
        )
        
        logger.info(f"Top 10 features: {list(sorted_importance.keys())[:10]}")
        
        return sorted_importance
    
    def compute_mutual_information(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str]
    ) -> Dict[str, float]:
        """
        Compute mutual information between features and target.
        
        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: List of feature names.
            
        Returns:
            Dictionary mapping feature names to MI scores.
        """
        logger.info("Computing mutual information...")
        
        mi_scores = mutual_info_classif(
            X, y, 
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.mutual_info_scores = dict(zip(feature_names, mi_scores))
        
        sorted_mi = dict(
            sorted(self.mutual_info_scores.items(), key=lambda x: x[1], reverse=True)
        )
        
        return sorted_mi
    
    def select_features(
        self,
        importance_scores: Dict[str, float],
        method: str = 'top_k',
        k: int = 20,
        threshold: float = 0.01
    ) -> List[str]:
        """
        Select features based on importance scores.
        
        Args:
            importance_scores: Feature importance dictionary.
            method: Selection method ('top_k' or 'threshold').
            k: Number of top features (for 'top_k').
            threshold: Minimum importance threshold (for 'threshold').
            
        Returns:
            List of selected feature names.
        """
        sorted_features = sorted(
            importance_scores.items(), key=lambda x: x[1], reverse=True
        )
        
        if method == 'top_k':
            self.selected_features = [f[0] for f in sorted_features[:k]]
        elif method == 'threshold':
            self.selected_features = [f[0] for f in sorted_features if f[1] >= threshold]
        else:
            raise ValueError(f"Unknown method: {method}")
        
        logger.info(f"Selected {len(self.selected_features)} features using {method}")
        
        return self.selected_features
    
    def get_feature_report(self) -> str:
        """
        Generate feature analysis report.
        
        Returns:
            Formatted string report.
        """
        report = ["=" * 60, "Feature Analysis Report", "=" * 60]
        
        if self.importance_scores:
            report.append("\nRandom Forest Feature Importance (Top 20):")
            sorted_imp = sorted(
                self.importance_scores.items(), key=lambda x: x[1], reverse=True
            )
            for i, (feat, score) in enumerate(sorted_imp[:20]):
                report.append(f"  {i+1:2d}. {feat:30s} {score:.4f}")
        
        if self.mutual_info_scores:
            report.append("\nMutual Information (Top 20):")
            sorted_mi = sorted(
                self.mutual_info_scores.items(), key=lambda x: x[1], reverse=True
            )
            for i, (feat, score) in enumerate(sorted_mi[:20]):
                report.append(f"  {i+1:2d}. {feat:30s} {score:.4f}")
        
        if self.selected_features:
            report.append(f"\nSelected Features ({len(self.selected_features)}):")
            for feat in self.selected_features:
                report.append(f"  - {feat}")
        
        return "\n".join(report)
    
    def get_feature_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute correlation matrix for numeric features.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            Correlation matrix.
        """
        numeric_cols = [f for f in TOP_FEATURES if f in df.columns]
        return df[numeric_cols].corr()
    
    def identify_highly_correlated_features(
        self, 
        corr_matrix: pd.DataFrame, 
        threshold: float = 0.9
    ) -> List[Tuple[str, str, float]]:
        """
        Identify pairs of highly correlated features.
        
        Args:
            corr_matrix: Correlation matrix.
            threshold: Correlation threshold.
            
        Returns:
            List of (feature1, feature2, correlation) tuples.
        """
        high_corr = []
        cols = corr_matrix.columns
        
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_val = abs(corr_matrix.iloc[i, j])
                if corr_val >= threshold:
                    high_corr.append((cols[i], cols[j], corr_val))
        
        high_corr.sort(key=lambda x: x[2], reverse=True)
        return high_corr


def create_new_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create additional derived features from raw data.
    
    These features capture network traffic patterns that may help
    distinguish between normal and malicious traffic.
    
    Args:
        df: Input DataFrame with raw features.
        
    Returns:
        DataFrame with additional features.
    """
    df_new = df.copy()
    
    # Byte ratio (source vs destination)
    if 'sbytes' in df.columns and 'dbytes' in df.columns:
        total_bytes = df['sbytes'] + df['dbytes']
        df_new['byte_ratio'] = np.where(
            total_bytes > 0,
            df['sbytes'] / (total_bytes + 1e-10),
            0.5
        )
    
    # Packet ratio
    if 'spkts' in df.columns and 'dpkts' in df.columns:
        total_pkts = df['spkts'] + df['dpkts']
        df_new['pkt_ratio'] = np.where(
            total_pkts > 0,
            df['spkts'] / (total_pkts + 1e-10),
            0.5
        )
    
    # Bytes per packet
    if 'sbytes' in df.columns and 'spkts' in df.columns:
        df_new['bytes_per_pkt'] = np.where(
            df['spkts'] > 0,
            df['sbytes'] / df['spkts'],
            0
        )
    
    # Duration per packet
    if 'dur' in df.columns and 'spkts' in df.columns:
        df_new['dur_per_pkt'] = np.where(
            df['spkts'] > 0,
            df['dur'] / df['spkts'],
            0
        )
    
    return df_new


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    from src.data.loader import create_sample_dataset
    from src.preprocessing.preprocessor import DataPreprocessor
    
    df = create_sample_dataset("data/test_features.csv", n_samples=5000)
    
    preprocessor = DataPreprocessor()
    train_df, test_df = preprocessor.split_data(df)
    X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
    
    feature_names = preprocessor.get_feature_names()
    
    analyzer = FeatureAnalyzer()
    importance = analyzer.compute_feature_importance(X_train, y_train, feature_names)
    analyzer.select_features(importance, method='top_k', k=15)
    
    print(analyzer.get_feature_report())
