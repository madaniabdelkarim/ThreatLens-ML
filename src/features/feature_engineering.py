"""
Feature engineering and selection for UNSW-NB15.

Leakage rules
-------------
- ``create_new_features`` is ROW-WISE: every derived value depends only on
  the same row (ratios of that row's bytes/packets/duration). It therefore
  cannot leak cross-row statistics and is safe to apply before splitting.
- ``FeatureAnalyzer`` (model-based importance, mutual information) must be
  fit on TRAINING data only. Any selection it produces must be applied
  inside the training path, never chosen using validation/test labels.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

logger = logging.getLogger(__name__)

# Domain-knowledge feature groups (canonical UNSW-NB15 names).
FEATURE_GROUPS = {
    "flow_duration": ["dur"],
    "byte_counts": ["sbytes", "dbytes"],
    "packet_counts": ["spkts", "dpkts"],
    "transfer_rates": ["rate", "sload", "dload"],
    "ttl_values": ["sttl", "dttl"],
    "window_sizes": ["swin", "dwin"],
    "tcp_base_sequence": ["stcpb", "dtcpb"],
    "mean_sizes": ["smean", "dmean"],
    "jitter": ["sjit", "djit"],
    "inter_packet": ["sinpkt", "dinpkt"],
    "tcp_timing": ["tcprtt", "synack", "ackdat"],
    "loss": ["sloss", "dloss"],
    "connection_depth": ["trans_depth", "response_body_len"],
    "connection_stats": [
        "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm",
        "ct_dst_sport_ltm", "ct_dst_src_ltm", "ct_src_ltm", "ct_srv_dst",
    ],
    "protocol_info": ["proto", "service", "state"],
    "special_indicators": ["is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "is_sm_ips_ports"],
}

TOP_FEATURES = [
    "dur", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload",
    "spkts", "dpkts", "swin", "dwin", "smean", "dmean", "trans_depth",
    "response_body_len", "sjit", "djit", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports", "proto", "state",
]


class FeatureAnalyzer:
    """Analyze and select features. Fit on TRAINING data only."""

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
        n_estimators: int = 100,
    ) -> Dict[str, float]:
        """Random-Forest impurity importance (training data only)."""
        logger.info("Computing feature importance with %d trees...", n_estimators)
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
            max_depth=10,
        )
        rf.fit(X, y)
        self.importance_scores = dict(zip(feature_names, rf.feature_importances_))
        return dict(sorted(self.importance_scores.items(), key=lambda x: x[1], reverse=True))

    def compute_mutual_information(
        self, X: np.ndarray, y: np.ndarray, feature_names: List[str]
    ) -> Dict[str, float]:
        logger.info("Computing mutual information...")
        mi = mutual_info_classif(X, y, random_state=self.random_state)
        self.mutual_info_scores = dict(zip(feature_names, mi))
        return dict(sorted(self.mutual_info_scores.items(), key=lambda x: x[1], reverse=True))

    def select_features(
        self,
        importance_scores: Dict[str, float],
        method: str = "top_k",
        k: int = 20,
        threshold: float = 0.01,
    ) -> List[str]:
        sorted_features = sorted(importance_scores.items(), key=lambda x: x[1], reverse=True)
        if method == "top_k":
            self.selected_features = [f for f, _ in sorted_features[:k]]
        elif method == "threshold":
            self.selected_features = [f for f, s in sorted_features if s >= threshold]
        else:
            raise ValueError(f"Unknown method: {method}")
        logger.info("Selected %d features using %s", len(self.selected_features), method)
        return self.selected_features

    def get_feature_report(self) -> str:
        report = ["=" * 60, "Feature Analysis Report", "=" * 60]
        if self.importance_scores:
            report.append("\nRandom Forest Feature Importance (Top 20):")
            for i, (feat, score) in enumerate(
                sorted(self.importance_scores.items(), key=lambda x: x[1], reverse=True)[:20]
            ):
                report.append(f"  {i + 1:2d}. {feat:30s} {score:.4f}")
        if self.mutual_info_scores:
            report.append("\nMutual Information (Top 20):")
            for i, (feat, score) in enumerate(
                sorted(self.mutual_info_scores.items(), key=lambda x: x[1], reverse=True)[:20]
            ):
                report.append(f"  {i + 1:2d}. {feat:30s} {score:.4f}")
        if self.selected_features:
            report.append(f"\nSelected Features ({len(self.selected_features)}):")
            report.extend(f"  - {f}" for f in self.selected_features)
        return "\n".join(report)

    def get_feature_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = [
            f for f in TOP_FEATURES
            if f in df.columns and pd.api.types.is_numeric_dtype(df[f])
        ]
        return df[numeric_cols].corr()

    def identify_highly_correlated_features(
        self, corr_matrix: pd.DataFrame, threshold: float = 0.9
    ) -> List[Tuple[str, str, float]]:
        high_corr = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_val = abs(corr_matrix.iloc[i, j])
                if corr_val >= threshold:
                    high_corr.append((cols[i], cols[j], float(corr_val)))
        high_corr.sort(key=lambda x: x[2], reverse=True)
        return high_corr


def create_new_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derived features (leakage-safe: no cross-row statistics).

    - byte_ratio   = sbytes / (sbytes + dbytes)      direction of data volume
    - pkt_ratio    = spkts / (spkts + dpkts)         direction of packet count
    - bytes_per_pkt = sbytes / spkts                 average source packet size
    - dur_per_pkt  = dur / spkts                     time per source packet
    """
    df_new = df.copy()
    if "sbytes" in df.columns and "dbytes" in df.columns:
        total = df["sbytes"] + df["dbytes"]
        df_new["byte_ratio"] = np.where(total > 0, df["sbytes"] / (total + 1e-10), 0.5)
    if "spkts" in df.columns and "dpkts" in df.columns:
        total = df["spkts"] + df["dpkts"]
        df_new["pkt_ratio"] = np.where(total > 0, df["spkts"] / (total + 1e-10), 0.5)
    if "sbytes" in df.columns and "spkts" in df.columns:
        df_new["bytes_per_pkt"] = np.where(df["spkts"] > 0, df["sbytes"] / df["spkts"], 0.0)
    if "dur" in df.columns and "spkts" in df.columns:
        df_new["dur_per_pkt"] = np.where(df["spkts"] > 0, df["dur"] / df["spkts"], 0.0)
    return df_new
