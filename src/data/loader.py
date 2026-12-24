"""
Dataset ingestion, validation and provenance for UNSW-NB15 network intrusion data.

Official dataset
----------------
UNSW-NB15 was created by the Australian Centre for Cyber Security (ACCS) at
UNSW Canberra. Reference: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Two official CSV layouts exist:

1. **Raw partition files** (``UNSW-NB15_1.csv`` ... ``UNSW-NB15_4.csv``):
   49 columns, no header in the original distribution, including identifiers
   (``srcip``, ``sport``, ``dstip``, ``dsport``), timestamps (``Stime``,
   ``Ltime``) and capitalised names (``Sload``, ``Label``, ``smeansz``...).
   Ports may be hex-encoded strings (e.g. ``0x0050``).

2. **Processed training/testing sets** (``UNSW_NB15_training-set.csv`` with
   175,341 rows and ``UNSW_NB15_testing-set.csv`` with 82,332 rows):
   45 columns with an ``id`` column, lowercase names, a ``service`` column
   and ``attack_cat`` + ``label`` targets.

This loader normalises both layouts to canonical lowercase names, coerces
hex ports, and reports which schema it detected.

Provenance & licensing
----------------------
- The real dataset is distributed by UNSW for research/education under its
  own terms; see docs/DATA_GOVERNANCE.md and docs/LEGAL_REFERENCES.md.
- Every loaded dataset gets a provenance record: source type
  (``real`` / ``synthetic`` / ``external``), SHA-256 of the file, row count
  and timestamp. Synthetic data is ALWAYS labeled as such.
- The synthetic generator below produces data with a *deliberate, moderate
  statistical signal* so the pipeline can be demonstrated end-to-end.
  It is NOT real traffic and its metrics must never be presented as
  real-world detection performance.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SYNTHETIC_GENERATOR_VERSION = "2.0"

# ---------------------------------------------------------------------------
# Canonical UNSW-NB15 schema
# ---------------------------------------------------------------------------

# Columns of the official processed training/testing CSVs (45 columns).
PROCESSED_COLUMNS: List[str] = [
    "id", "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes",
    "dbytes", "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss",
    "sinpkt", "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin",
    "tcprtt", "synack", "ackdat", "smean", "dmean", "trans_depth",
    "response_body_len", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "is_ftp_login",
    "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports", "attack_cat", "label",
]

# Columns of the raw partition CSVs (49 columns, original capitalisation).
RAW_COLUMNS: List[str] = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes",
    "dbytes", "sttl", "dttl", "sloss", "dloss", "service", "Sload", "Dload",
    "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz",
    "trans_depth", "res_bdy_len", "Sjit", "Djit", "Stime", "Ltime", "Sintpkt",
    "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst",
    "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "attack_cat", "Label",
]

# Raw-name -> canonical-name mapping (applied after lowercasing).
_RAW_RENAMES = {
    "smeansz": "smean", "dmeansz": "dmean", "res_bdy_len": "response_body_len",
    "sintpkt": "sinpkt", "dintpkt": "dinpkt",
}

# Identifier / timestamp columns: NEVER used as model features.
# IPs and ports are high-cardinality identifiers; models would memorise
# addresses instead of learning generalisable traffic behaviour.
IDENTIFIER_COLUMNS: List[str] = [
    "id", "srcip", "dstip", "sport", "dsport", "stime", "ltime",
]

# Canonical numeric features eligible for modelling (processed schema).
MODEL_NUMERIC_FEATURES: List[str] = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean",
    "dmean", "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm",
    "ct_srv_dst", "is_sm_ips_ports",
]

MODEL_CATEGORICAL_FEATURES: List[str] = ["proto", "service", "state"]

# Backwards-compatible aliases (no overlap between the two lists anymore).
NUMERIC_FEATURES = MODEL_NUMERIC_FEATURES
CATEGORICAL_FEATURES = MODEL_CATEGORICAL_FEATURES

TARGET_COLUMN = "label"
ATTACK_CAT_COLUMN = "attack_cat"

ATTACK_TYPES: List[str] = [
    "Fuzzers", "Analysis", "Backdoors", "DoS", "Exploits", "Generic",
    "Reconnaissance", "Shellcode", "Worms",
]

ATTACK_CATEGORIES = {0: "Normal", 1: "Attack"}

# Known categorical vocabularies (used for validation warnings, not enforced:
# real captures contain rarer protocols/states).
KNOWN_PROTO = {
    "tcp", "udp", "icmp", "arp", "ospf", "sctp", "gre", "esp", "ah", "igmp",
    "ip", "ipv6", "unix", "rtp", "rtcp", "netblt", "mux", "br-sat-mon",
    "sun-nd", "wb-mon", "wb-expak", "iso-ip", "vmtp", "secure-vmtp",
    "vines", "ttp", "nsfnet-igp", "dgp", "tcf", "eigrp", "pup", "xtp",
    "idpr-cmtp", "ipv6-frag", "ipv6-route", "ipv6-opts", "ipnip", "ggp",
    "st2", "egp", "cbt", "emcon", "nvp", "igp", "xns-idp", "bbn-rcc",
    "iso-tp4", "mfe-nsp", "merit-inp", "dccp", "3pc", "idpr", "pri-enc",
    "sat-mon", "cftp", "sat-expak", "skip", "rvd", "il", "srp", "uti",
    "smp", "sm", "ptp", "fire", "crtp", "crudp", "sccopmce", "iplt",
    "sps", "pipe", "i-nlsp", "fc", "ddx", "iatp", "stp", "larp", "mtp",
    "ax.25", "ipip", "micp", "aes-sp3-d", "encap", "etherip", "any", "gmtp",
    "pim", "ddp", "idrp", "ifmp", "tp++", "a/n", "qnx", "scps", "snp",
    "ipcomp", "compaq-peer", "ipx-n-ip", "vrrp", "zero", "pgm", "l2tp",
    "irtp", "isis", "sdrp", "mhrp", "udplite", "shim6", "manet", "hip",
    "wesp", "rohc", "unas",
}
KNOWN_STATE = {"CON", "FIN", "INT", "ACC", "REQ", "RST", "ECO", "PAR", "URN", "no"}


def categorical_columns(df: pd.DataFrame) -> List[str]:
    """Version-safe selection of text/category columns (pandas 2 and 3)."""
    cols = []
    for c in df.columns:
        dt = df[c].dtype
        if isinstance(dt, pd.CategoricalDtype) or dt == object or pd.api.types.is_string_dtype(dt):
            cols.append(c)
    return cols


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (dataset fingerprint for provenance)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _hex_port_to_int(value) -> float:
    v = str(value).strip().lower()
    if v.startswith("0x"):
        v = v[2:]
    if v and all(ch in "0123456789abcdef" for ch in v):
        return float(int(v, 16))
    return float("nan")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise raw UNSW-NB15 column names to the canonical lowercase schema."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={c: c.lower() for c in df.columns})
    df = df.rename(columns={c: _RAW_RENAMES.get(c, c) for c in df.columns})
    # Hex-encoded ports in raw files (e.g. '0x0050')
    for col in ("sport", "dsport"):
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(_hex_port_to_int)
    return df


def detect_schema(columns: List[str]) -> str:
    cols = {str(c).lower() for c in columns}
    if {"srcip", "dstip"} & cols and ("sload" in cols or "smeansz" in cols):
        return "raw_49"
    if "id" in cols and "service" in cols and "label" in cols:
        return "processed_45"
    if "label" in cols and "dur" in cols and "sbytes" in cols:
        return "sample_subset"
    return "unknown"


class UNSWNBDatasetLoader:
    """Loader for UNSW-NB15 CSVs (official layouts or the project sample)."""

    def __init__(self, data_path: Optional[str] = None):
        self.data_path = Path(data_path) if data_path else None
        self.df: Optional[pd.DataFrame] = None
        self.validation_report: Dict = {}
        self.provenance: Dict = {}

    # ------------------------------------------------------------------
    def load_data(
        self,
        file_path: Optional[str] = None,
        source_type: str = "real",
        normalize: bool = True,
    ) -> pd.DataFrame:
        """Load a CSV.

        Args:
            file_path: overrides the instance path.
            source_type: 'real' (official UNSW files), 'external' (user upload
                of unknown origin) or 'synthetic'. Recorded in provenance.
            normalize: normalise raw column names / hex ports.
        """
        path = Path(file_path) if file_path else self.data_path
        if path is None:
            raise ValueError("No data path provided")
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path}")

        logger.info("Loading dataset from: %s", path)
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception as e:
            raise ValueError(f"Failed to load dataset: {e}") from e

        if normalize:
            df = normalize_columns(df)

        self.df = df
        self.provenance = {
            "source_type": source_type,
            "path": str(path),
            "sha256": file_sha256(path),
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "schema_detected": detect_schema(list(df.columns)),
            "loaded_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        logger.info(
            "Loaded %d rows, %d columns (schema=%s, source=%s)",
            len(df), df.shape[1], self.provenance["schema_detected"], source_type,
        )
        return df

    # ------------------------------------------------------------------
    def validate_dataset(self) -> Dict:
        """Structural + statistical validation report (no model fitting)."""
        if self.df is None:
            raise ValueError("No dataset loaded. Call load_data() first.")
        df = self.df
        n = len(df)

        report: Dict = {
            "shape": tuple(df.shape),
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "missing_values": {c: int(v) for c, v in df.isnull().sum().items()},
            "missing_percentage": {
                c: float(v) for c, v in (df.isnull().sum() / max(n, 1) * 100).items()
            },
            "duplicates": int(df.duplicated().sum()),
            "duplicate_percentage": float(df.duplicated().sum() / max(n, 1) * 100),
            "memory_usage_mb": float(df.memory_usage(deep=True).sum() / 1024 / 1024),
            "schema_detected": detect_schema(list(df.columns)),
        }

        report["missing_required_columns"] = [
            c for c in [TARGET_COLUMN] if c not in df.columns
        ]

        # Feature-type validation -------------------------------------
        numeric_violations = [
            c for c in MODEL_NUMERIC_FEATURES
            if c in df.columns and not pd.api.types.is_numeric_dtype(df[c])
        ]
        unknown_proto: List[str] = []
        unknown_state: List[str] = []
        if "proto" in df.columns:
            unknown_proto = sorted(
                set(df["proto"].dropna().astype(str).str.lower()) - KNOWN_PROTO
            )[:20]
        if "state" in df.columns:
            unknown_state = sorted(
                set(df["state"].dropna().astype(str)) - KNOWN_STATE
            )[:20]
        report["feature_type_validation"] = {
            "numeric_columns_checked": [c for c in MODEL_NUMERIC_FEATURES if c in df.columns],
            "numeric_type_violations": numeric_violations,
            "categorical_columns_present": [c for c in MODEL_CATEGORICAL_FEATURES if c in df.columns],
            "unknown_proto_values": unknown_proto,
            "unknown_state_values": unknown_state,
        }

        # Targets ------------------------------------------------------
        if TARGET_COLUMN in df.columns:
            labels = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
            report["label_invalid_values"] = int((~labels.isin([0, 1])).sum())
            report["label_distribution"] = {
                str(k): int(v) for k, v in labels.value_counts().items()
            }
            report["label_balance"] = {
                str(k): float(v) for k, v in labels.value_counts(normalize=True).items()
            }
            counts = labels.value_counts()
            report["imbalance_ratio"] = (
                float(counts.max() / counts.min())
                if len(counts) == 2 and counts.min() > 0 else None
            )

        if ATTACK_CAT_COLUMN in df.columns:
            report["attack_cat_distribution"] = {
                str(k): int(v) for k, v in df[ATTACK_CAT_COLUMN].value_counts().items()
            }
            if TARGET_COLUMN in df.columns:
                lab = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
                cat = df[ATTACK_CAT_COLUMN].astype(str).str.strip().str.lower()
                inconsistent = ((lab == 1) & (cat == "normal")) | (
                    (lab == 0) & (cat != "normal") & (cat != "nan")
                )
                report["label_attack_cat_inconsistencies"] = int(inconsistent.sum())

        report["identifier_columns_present"] = [c for c in IDENTIFIER_COLUMNS if c in df.columns]
        report["provenance"] = dict(self.provenance)

        self.validation_report = report
        return report

    # ------------------------------------------------------------------
    def get_data_info(self) -> str:
        if self.df is None:
            return "No dataset loaded."
        df = self.df
        info = [
            "=" * 60,
            "UNSW-NB15 Dataset Information",
            "=" * 60,
            f"Rows: {len(df):,}",
            f"Columns: {len(df.columns)}",
            f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
            f"Source type: {self.provenance.get('source_type', 'unknown')}",
            "",
        ]
        if TARGET_COLUMN in df.columns:
            info.append("Label Distribution:")
            for label, count in df[TARGET_COLUMN].value_counts().items():
                info.append(f"  {label}: {count:,} ({count / len(df) * 100:.2f}%)")
        info.append("")
        info.append("Missing Values:")
        missing = df.isnull().sum()
        missing_cols = missing[missing > 0]
        if len(missing_cols) > 0:
            for col, count in missing_cols.items():
                info.append(f"  {col}: {count:,} ({count / len(df) * 100:.2f}%)")
        else:
            info.append("  No missing values")
        info.append("")
        dup = int(df.duplicated().sum())
        info.append(f"Duplicates: {dup:,} duplicate rows ({dup / len(df) * 100:.2f}%)")
        return "\n".join(info)

    def get_sample(self, n: int = 5, stratified: bool = False) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("No dataset loaded.")
        if stratified and TARGET_COLUMN in self.df.columns:
            parts = [
                g.sample(min(n, len(g)), random_state=42)
                for _, g in self.df.groupby(TARGET_COLUMN)
            ]
            return pd.concat(parts)
        return self.df.sample(n=min(n, len(self.df)), random_state=42)


# ---------------------------------------------------------------------------
# Synthetic demonstration generator (v2 — WITH label signal)
# ---------------------------------------------------------------------------

def create_sample_dataset(
    output_path: str,
    n_samples: int = 10000,
    random_state: int = 42,
    attack_ratio: float = 0.3,
) -> pd.DataFrame:
    """Create a SYNTHETIC demonstration dataset with a moderate learnable signal.

    WARNING: synthetic data — NOT real network traffic. Metrics obtained on
    this data demonstrate the pipeline only and must never be presented as
    real-world detection performance.

    Unlike generator v1 (features independent of labels => ROC-AUC ~ 0.5),
    v2 draws features from class-conditional distributions with overlapping
    tails, plus per-attack-category signatures. The task is learnable but
    not trivially separable.

    Uses a LOCAL numpy Generator (no global RNG mutation).
    """
    logger.warning(
        "Creating SYNTHETIC sample dataset (generator v%s) — demonstration only.",
        SYNTHETIC_GENERATOR_VERSION,
    )
    rng = np.random.default_rng(random_state)
    n = int(n_samples)
    n_attack = int(round(n * attack_ratio))

    labels = np.zeros(n, dtype=int)
    labels[:n_attack] = 1
    labels = rng.permutation(labels)
    is_atk = labels == 1

    # --- Class-conditional base distributions (overlapping tails) ---------
    dur = np.where(is_atk, rng.exponential(4.0, n), rng.exponential(9.0, n))
    rate = np.where(is_atk, rng.exponential(220.0, n), rng.exponential(70.0, n))
    sload = np.where(is_atk, rng.exponential(110000, n), rng.exponential(35000, n))
    dload = np.where(is_atk, rng.exponential(45000, n), rng.exponential(30000, n))
    sbytes = np.where(is_atk, rng.gamma(2.2, 900, n), rng.gamma(2.0, 700, n))
    dbytes = np.where(is_atk, rng.gamma(1.8, 450, n), rng.gamma(2.0, 500, n))
    spkts = np.where(is_atk, rng.poisson(24, n), rng.poisson(30, n))
    dpkts = np.where(is_atk, rng.poisson(19, n), rng.poisson(28, n))
    sjit = np.where(is_atk, rng.exponential(22.0, n), rng.exponential(8.0, n))
    djit = np.where(is_atk, rng.exponential(18.0, n), rng.exponential(7.0, n))
    smean = np.where(is_atk, rng.exponential(160, n), rng.exponential(110, n))
    dmean = rng.exponential(100, n)
    trans_depth = np.where(is_atk, rng.poisson(3, n), rng.poisson(1, n))
    response_body_len = np.where(is_atk, rng.exponential(900, n), rng.exponential(400, n))

    sttl = np.where(
        is_atk,
        rng.choice([31, 62, 254], n, p=[0.45, 0.35, 0.20]),
        rng.choice([31, 62, 254], n, p=[0.22, 0.30, 0.48]),
    )
    dttl = np.where(
        is_atk,
        rng.choice([29, 60, 252], n, p=[0.42, 0.35, 0.23]),
        rng.choice([29, 60, 252], n, p=[0.25, 0.32, 0.43]),
    )
    # Window sizes: both classes mix "typical" values and uniform values so
    # the feature is informative but NOT a perfect separator.
    swin = np.where(
        is_atk,
        np.where(rng.random(n) < 0.55, rng.integers(0, 65535, n),
                 rng.choice([29200, 65535, 8192], n, p=[0.5, 0.35, 0.15])),
        np.where(rng.random(n) < 0.25, rng.integers(0, 65535, n),
                 rng.choice([29200, 65535, 8192], n, p=[0.5, 0.35, 0.15])),
    )
    dwin = np.where(
        is_atk,
        np.where(rng.random(n) < 0.55, rng.integers(0, 65535, n),
                 rng.choice([29200, 65535, 8192], n, p=[0.45, 0.4, 0.15])),
        np.where(rng.random(n) < 0.25, rng.integers(0, 65535, n),
                 rng.choice([29200, 65535, 8192], n, p=[0.45, 0.4, 0.15])),
    )

    proto = np.where(
        is_atk,
        rng.choice(["tcp", "udp", "icmp"], n, p=[0.52, 0.40, 0.08]),
        rng.choice(["tcp", "udp", "icmp"], n, p=[0.68, 0.27, 0.05]),
    )
    state = np.where(
        is_atk,
        rng.choice(["INT", "CON", "FIN", "ACC"], n, p=[0.35, 0.30, 0.25, 0.10]),
        rng.choice(["INT", "CON", "FIN", "ACC"], n, p=[0.15, 0.30, 0.45, 0.10]),
    )

    ct_srv_src = np.where(is_atk, rng.poisson(9, n), rng.poisson(5, n))
    ct_state_ttl = np.where(is_atk, rng.poisson(6, n), rng.poisson(3, n))
    ct_dst_ltm = np.where(is_atk, rng.poisson(7, n), rng.poisson(4, n))
    ct_src_dport_ltm = np.where(is_atk, rng.poisson(6, n), rng.poisson(3, n))
    ct_dst_sport_ltm = np.where(is_atk, rng.poisson(5, n), rng.poisson(3, n))
    ct_dst_src_ltm = np.where(is_atk, rng.poisson(6, n), rng.poisson(4, n))
    ct_src_ltm = np.where(is_atk, rng.poisson(8, n), rng.poisson(5, n))
    ct_srv_dst = np.where(is_atk, rng.poisson(7, n), rng.poisson(4, n))

    sport = rng.integers(1024, 65535, n)
    dsport = rng.choice(
        [80, 443, 22, 21, 25, 53, 8080], n,
        p=[0.3, 0.25, 0.1, 0.05, 0.05, 0.15, 0.1],
    )

    # --- Attack categories with per-category signatures -------------------
    cat_weights = np.array([0.12, 0.06, 0.04, 0.10, 0.20, 0.35, 0.10, 0.02, 0.01])
    cats = rng.choice(ATTACK_TYPES, n, p=cat_weights / cat_weights.sum())
    attack_cat = np.where(is_atk, cats, "Normal")

    def _boost(mask: np.ndarray, arr: np.ndarray, factor: float) -> np.ndarray:
        out = arr.copy()
        out[mask] = out[mask] * factor
        return out

    m = is_atk & (attack_cat == "DoS")
    sload = _boost(m, sload, 3.0); rate = _boost(m, rate, 2.0)
    m = is_atk & (attack_cat == "Generic")
    rate = _boost(m, rate, 2.5); sbytes = _boost(m, sbytes, 0.5)
    m = is_atk & (attack_cat == "Reconnaissance")
    ct_srv_src = _boost(m, ct_srv_src, 2.5); dur = _boost(m, dur, 0.4)
    m = is_atk & (attack_cat == "Exploits")
    sbytes = _boost(m, sbytes, 2.0); sttl = np.where(m, 31, sttl)
    m = is_atk & (attack_cat == "Fuzzers")
    sjit = _boost(m, sjit, 2.5); djit = _boost(m, djit, 2.0)
    m = is_atk & (attack_cat == "Analysis")
    trans_depth = _boost(m, trans_depth, 3.0)
    response_body_len = _boost(m, response_body_len, 2.0)
    m = is_atk & (attack_cat == "Backdoors")
    dbytes = _boost(m, dbytes, 2.5); state = np.where(m, "CON", state)
    m = is_atk & (attack_cat == "Shellcode")
    sbytes = _boost(m, sbytes, 1.5); dpkts = _boost(m, dpkts, 0.6)
    m = is_atk & (attack_cat == "Worms")
    ct_dst_src_ltm = _boost(m, ct_dst_src_ltm, 3.0)
    ct_srv_dst = _boost(m, ct_srv_dst, 2.0)

    # --- Measurement noise + label noise (realistic imperfection) --------
    # Multiplicative log-normal noise widens the class overlap so the task
    # is learnable but NOT perfectly separable.
    noise = lambda a: a * np.exp(rng.normal(0, 0.30, n))
    dur, rate, sload, dload = noise(dur), noise(rate), noise(sload), noise(dload)
    sbytes, dbytes = noise(sbytes), noise(dbytes)
    sjit, djit, smean, dmean = noise(sjit), noise(djit), noise(smean), noise(dmean)
    response_body_len = noise(response_body_len)

    # ~2% of observed labels are wrong (ambiguous/mislabeled flows).
    flip = rng.random(n) < 0.02
    labels = np.where(flip, 1 - labels, labels)
    # Keep attack_cat consistent with the OBSERVED label.
    attack_cat = np.where(labels == 1, attack_cat, "Normal")
    newly_attack = flip & (labels == 1) & (attack_cat == "Normal")
    attack_cat = np.where(
        newly_attack, rng.choice(ATTACK_TYPES, n), attack_cat
    )

    df = pd.DataFrame({
        "dur": dur, "sbytes": sbytes, "dbytes": dbytes, "rate": rate,
        "sttl": sttl.astype(int), "dttl": dttl.astype(int),
        "sload": sload, "dload": dload,
        "spkts": spkts.astype(int), "dpkts": dpkts.astype(int),
        "swin": swin.astype(int), "dwin": dwin.astype(int),
        "smean": smean, "dmean": dmean,
        "trans_depth": trans_depth.astype(int),
        "response_body_len": response_body_len,
        "sjit": sjit, "djit": djit,
        "ct_srv_src": ct_srv_src.astype(int), "ct_state_ttl": ct_state_ttl.astype(int),
        "ct_dst_ltm": ct_dst_ltm.astype(int), "ct_src_dport_ltm": ct_src_dport_ltm.astype(int),
        "ct_dst_sport_ltm": ct_dst_sport_ltm.astype(int), "ct_dst_src_ltm": ct_dst_src_ltm.astype(int),
        "ct_src_ltm": ct_src_ltm.astype(int), "ct_srv_dst": ct_srv_dst.astype(int),
        "proto": proto, "state": state,
        "sport": sport.astype(int), "dsport": dsport.astype(int),
        "label": labels.astype(int), "attack_cat": attack_cat,
    })

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved synthetic sample dataset to: %s", output_path)
    return df


def synthetic_provenance(path: str | Path, n_samples: int, random_state: int) -> Dict:
    """Provenance record for a freshly generated synthetic dataset."""
    path = Path(path)
    return {
        "source_type": "synthetic",
        "generator": "threatlens.create_sample_dataset",
        "generator_version": SYNTHETIC_GENERATOR_VERSION,
        "path": str(path),
        "sha256": file_sha256(path) if path.exists() else None,
        "n_rows": int(n_samples),
        "random_state": int(random_state),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": "SYNTHETIC DATA — not real network traffic. Results are demonstration-only.",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = create_sample_dataset("data/sample_unsw_nb15.csv", n_samples=10000)
    loader = UNSWNBDatasetLoader("data/sample_unsw_nb15.csv")
    loader.load_data(source_type="synthetic")
    loader.validate_dataset()
    print(loader.get_data_info())
