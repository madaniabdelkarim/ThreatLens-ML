"""
Dataset loader for UNSW-NB15 network intrusion dataset.

This module handles loading, validation, and basic inspection of the UNSW-NB15 dataset.
The dataset is publicly available from: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Dataset Description:
- The UNSW-NB15 dataset was created by the Australian Centre for Cyber Security (ACCS).
- It contains network traffic data with both normal and attack activities.
- Nine attack types: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance,
  Shellcode, and Worms.
- 49 features including flow statistics, packet counts, byte counts, and timing features.

License & Usage:
- The dataset is provided for research and educational purposes.
- Users must comply with the UNSW-NB15 dataset license terms.
- See: https://research.unsw.edu.au/projects/unsw-nb15-dataset for full terms.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# UNSW-NB15 feature names (42 numeric + 7 categorical = 49 total)
NUMERIC_FEATURES = [
    'dur', 'sbytes', 'dbytes', 'rate', 'sttl', 'dttl', 'sload', 'dload',
    'spkts', 'dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb', 'smean', 'dmean',
    'trans_depth', 'response_body_len', 'sjit', 'djit', 'stime', 'ltime',
    'sintpkt', 'dintpkt', 'proto', 'sport', 'dsport', 'ct_srv_src',
    'ct_state_ttl', 'ct_dst_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
    'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd', 'ct_flw_http_mthd',
    'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports'
]

CATEGORICAL_FEATURES = ['proto', 'state', 'sport', 'dsport']

# Attack labels
ATTACK_CATEGORIES = {
    0: 'Normal',
    1: 'Attack'
}

ATTACK_TYPES = {
    0: 'Normal',
    1: 'Fuzzers',
    2: 'Analysis',
    3: 'Backdoors',
    4: 'DoS',
    5: 'Exploits',
    6: 'Generic',
    7: 'Reconnaissance',
    8: 'Shellcode',
    9: 'Worms'
}


class UNSWNBDatasetLoader:
    """Loader for UNSW-NB15 dataset with validation and inspection capabilities."""
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize dataset loader.
        
        Args:
            data_path: Path to CSV file. If None, uses default location.
        """
        self.data_path = Path(data_path) if data_path else None
        self.df: Optional[pd.DataFrame] = None
        self.validation_report: Dict = {}
        
    def load_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load dataset from CSV file.
        
        Args:
            file_path: Path to CSV file. Overrides instance path if provided.
            
        Returns:
            Loaded DataFrame.
            
        Raises:
            FileNotFoundError: If file doesn't exist.
            ValueError: If file format is invalid.
        """
        path = Path(file_path) if file_path else self.data_path
        
        if path is None:
            raise ValueError("No data path provided")
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")
        
        logger.info(f"Loading dataset from: {path}")
        
        try:
            self.df = pd.read_csv(path)
            logger.info(f"Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
            return self.df
        except Exception as e:
            raise ValueError(f"Failed to load dataset: {e}")
    
    def validate_dataset(self) -> Dict:
        """
        Validate dataset structure and content.
        
        Returns:
            Dictionary with validation results.
        """
        if self.df is None:
            raise ValueError("No dataset loaded. Call load_data() first.")
        
        report = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'missing_percentage': (self.df.isnull().sum() / len(self.df) * 100).to_dict(),
            'duplicates': self.df.duplicated().sum(),
            'duplicate_percentage': self.df.duplicated().sum() / len(self.df) * 100,
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024 / 1024,
        }
        
        # Check for required columns
        required_cols = ['label', 'attack_cat']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        report['missing_required_columns'] = missing_cols
        
        # Check label distribution
        if 'label' in self.df.columns:
            report['label_distribution'] = self.df['label'].value_counts().to_dict()
            report['label_balance'] = self.df['label'].value_counts(normalize=True).to_dict()
        
        # Check attack category distribution
        if 'attack_cat' in self.df.columns:
            report['attack_cat_distribution'] = self.df['attack_cat'].value_counts().to_dict()
        
        self.validation_report = report
        return report
    
    def get_data_info(self) -> str:
        """
        Get formatted dataset information.
        
        Returns:
            String with dataset summary.
        """
        if self.df is None:
            return "No dataset loaded."
        
        info = []
        info.append("=" * 60)
        info.append("UNSW-NB15 Dataset Information")
        info.append("=" * 60)
        info.append(f"Rows: {len(self.df):,}")
        info.append(f"Columns: {len(self.df.columns)}")
        info.append(f"Memory Usage: {self.df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
        info.append("")
        
        if 'label' in self.df.columns:
            info.append("Label Distribution:")
            for label, count in self.df['label'].value_counts().items():
                pct = count / len(self.df) * 100
                info.append(f"  {label}: {count:,} ({pct:.2f}%)")
        
        info.append("")
        info.append("Missing Values:")
        missing = self.df.isnull().sum()
        missing_cols = missing[missing > 0]
        if len(missing_cols) > 0:
            for col, count in missing_cols.items():
                pct = count / len(self.df) * 100
                info.append(f"  {col}: {count:,} ({pct:.2f}%)")
        else:
            info.append("  No missing values")
        
        info.append("")
        info.append("Duplicates:")
        dup_count = self.df.duplicated().sum()
        info.append(f"  {dup_count:,} duplicate rows ({dup_count / len(self.df) * 100:.2f}%)")
        
        return "\n".join(info)
    
    def get_sample(self, n: int = 5, stratified: bool = False) -> pd.DataFrame:
        """
        Get sample of dataset.
        
        Args:
            n: Number of samples.
            stratified: If True, sample proportionally from each class.
            
        Returns:
            Sampled DataFrame.
        """
        if self.df is None:
            raise ValueError("No dataset loaded.")
        
        if stratified and 'label' in self.df.columns:
            # Stratified sampling
            return self.df.groupby('label', group_keys=False).apply(
                lambda x: x.sample(min(n, len(x)), random_state=42)
            )
        else:
            return self.df.sample(n=min(n, len(self.df)), random_state=42)


def create_sample_dataset(output_path: str, n_samples: int = 10000) -> pd.DataFrame:
    """
    Create a synthetic sample dataset for demonstration purposes.
    
    WARNING: This creates synthetic data for testing the pipeline only.
    It does NOT represent real network traffic or actual attacks.
    
    Args:
        output_path: Path to save the sample CSV.
        n_samples: Number of samples to generate.
        
    Returns:
        Generated DataFrame.
    """
    logger.warning("Creating synthetic sample dataset for demonstration only.")
    
    np.random.seed(42)
    
    # Generate synthetic features (simplified version of UNSW-NB15)
    data = {
        'dur': np.random.exponential(10, n_samples),
        'sbytes': np.random.exponential(1000, n_samples),
        'dbytes': np.random.exponential(500, n_samples),
        'rate': np.random.exponential(100, n_samples),
        'sttl': np.random.randint(0, 255, n_samples),
        'dttl': np.random.randint(0, 255, n_samples),
        'sload': np.random.exponential(50000, n_samples),
        'dload': np.random.exponential(50000, n_samples),
        'spkts': np.random.poisson(50, n_samples),
        'dpkts': np.random.poisson(50, n_samples),
        'swin': np.random.randint(0, 65535, n_samples),
        'dwin': np.random.randint(0, 65535, n_samples),
        'smean': np.random.exponential(100, n_samples),
        'dmean': np.random.exponential(100, n_samples),
        'trans_depth': np.random.randint(0, 10, n_samples),
        'response_body_len': np.random.exponential(500, n_samples),
        'sjit': np.random.exponential(10, n_samples),
        'djit': np.random.exponential(10, n_samples),
        'proto': np.random.choice(['tcp', 'udp', 'icmp'], n_samples),
        'state': np.random.choice(['CON', 'FIN', 'INT', 'ACC'], n_samples),
        'sport': np.random.randint(1024, 65535, n_samples),
        'dsport': np.random.choice([80, 443, 22, 21, 25, 53, 8080], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate labels (70% normal, 30% attack for demonstration)
    n_attack = int(n_samples * 0.3)
    labels = np.zeros(n_samples, dtype=int)
    labels[:n_attack] = 1
    np.random.shuffle(labels)
    df['label'] = labels
    
    # Generate attack categories for attack samples
    attack_cats = ['Normal'] * n_samples
    for i in range(n_samples):
        if labels[i] == 1:
            attack_cats[i] = np.random.choice([
                'Fuzzers', 'Analysis', 'Backdoors', 'DoS', 
                'Exploits', 'Generic', 'Reconnaissance'
            ])
    df['attack_cat'] = attack_cats
    
    # Save to CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved synthetic sample dataset to: {output_path}")
    
    return df


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create sample dataset for testing
    sample_path = "data/sample_unsw_nb15.csv"
    df = create_sample_dataset(sample_path, n_samples=10000)
    
    # Load and validate
    loader = UNSWNBDatasetLoader(sample_path)
    loader.load_data()
    validation = loader.validate_dataset()
    
    print(loader.get_data_info())
