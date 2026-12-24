"""Data-facing pages: Overview, Dataset Explorer, EDA, Documentation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.loader import (
    ATTACK_CAT_COLUMN,
    TARGET_COLUMN,
    UNSWNBDatasetLoader,
    categorical_columns,
    file_sha256,
    normalize_columns,
    detect_schema,
)
from src.ui import state
from src.ui.theme import (
    CARBON,
    CLASS_COLORS,
    badge,
    data_source_badge,
    flow_diagram,
    model_label,
    page_header,
    section,
    synthetic_callout,
    tile,
)


# ===========================================================================
# OVERVIEW
# ===========================================================================
def page_overview() -> None:
    page_header(
        "ThreatLens ML",
        "An explainable machine-learning laboratory for network intrusion detection "
        "on UNSW-NB15. Educational project — predictions are statistical estimates, "
        "not confirmed attacks.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(tile("Dataset", "UNSW-NB15", "ACCS, UNSW Canberra"), unsafe_allow_html=True)
    with c2:
        st.markdown(tile("Models", "3", "Logistic Regression · Random Forest · Isolation Forest"),
                    unsafe_allow_html=True)
    with c3:
        src = state.data_source() or "not loaded"
        st.markdown(tile("Data source", src.upper(), "provenance tracked with SHA-256"),
                    unsafe_allow_html=True)

    section("Pipeline", "Every fitted transformation is learned on the training split only.")
    flow_diagram([
        "Load + validate", "Deduplicate", "Split train / val / test",
        "Fit preprocessing (train only)", "Train models", "CV on train",
        "Threshold on validation", "Evaluate test once", "SHAP + drift monitoring",
    ])

    section("Why these models?")
    st.markdown(
        "| Model | Paradigm | Role |\n|---|---|---|\n"
        "| Logistic Regression | Linear, supervised | Interpretable baseline; coefficients show feature effects |\n"
        "| Random Forest | Ensemble, supervised | Non-linear patterns; impurity importance |\n"
        "| Isolation Forest | Unsupervised anomaly detection | Fit on normal traffic only; scores novelty without attack labels |"
    )

    section("Scientific guarantees")
    st.markdown(
        "- **No preprocessing leakage** — imputation, scaling and encoding are fit inside a "
        "ColumnTransformer on training data only; dedicated statistical tests verify this.\n"
        "- **Honest evaluation** — thresholds are chosen on validation; the test set is "
        "evaluated exactly once; dummy baselines and bootstrap confidence intervals contextualize skill.\n"
        "- **Honest data labeling** — synthetic demonstration data is always flagged; its metrics "
        "are never presented as real-world performance.\n"
        "- **Explainability with limits** — SHAP explains the model, not the network; "
        "association is not causation."
    )

    st.markdown(
        '<div class="tl-callout"><b>Human review required.</b> This tool supports analysis; '
        'it must never trigger automatic punitive decisions or employee monitoring. '
        'See <code>docs/AI_GOVERNANCE.md</code>.</div>',
        unsafe_allow_html=True,
    )

    section("Quick start")
    st.markdown(
        "1. **Dataset Explorer** — load the synthetic sample or upload a UNSW-NB15 CSV.\n"
        "2. **Model Training** — prepare splits and train with one click.\n"
        "3. **Model Comparison / Explainability / Monitoring** — inspect results.\n\n"
        "Reproduce everything from the command line: `python train.py` then `pytest tests/ -v`."
    )


# ===========================================================================
# DATASET EXPLORER
# ===========================================================================
def page_dataset_explorer() -> None:
    page_header(
        "Dataset Explorer",
        "Load, validate and trace the provenance of network-traffic data. "
        "Real UNSW-NB15 files, external uploads and the synthetic sample are always distinguished.",
    )
    st.markdown(data_source_badge(state.data_source()), unsafe_allow_html=True)

    tab_sample, tab_upload, tab_validation = st.tabs(
        ["Sample dataset", "Upload CSV", "Validation & provenance"]
    )

    with tab_sample:
        st.markdown(
            "The bundled sample is **synthetic** (generator v2): class-conditional feature "
            "distributions with overlapping tails and ~2% label noise. It exercises the full "
            "pipeline but is not real traffic."
        )
        if st.button("Load synthetic sample", type="primary"):
            path = Path(__file__).resolve().parents[2] / "data" / "sample_unsw_nb15.csv"
            loader = UNSWNBDatasetLoader(str(path))
            df = loader.load_data(source_type="synthetic")
            validation = loader.validate_dataset()
            state.set_dataset(df, loader.provenance, validation)
            st.success(f"Loaded {len(df):,} rows × {df.shape[1]} columns (synthetic).")
            st.rerun()

    with tab_upload:
        st.markdown(
            "Upload an official UNSW-NB15 CSV (raw 49-column partitions or the processed "
            "45-column training/testing sets) or any compatible CSV. Column names are "
            "normalized; hex-encoded ports are converted. Uploads are labeled **external** "
            "until you verify their origin."
        )
        source_kind = st.radio("Label this upload as", ["external", "real"], horizontal=True,
                               help="'real' only if you obtained the file from UNSW's official distribution.")
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded is not None and st.button("Load uploaded CSV", type="primary"):
            try:
                raw_bytes = uploaded.getvalue()
                df = pd.read_csv(uploaded, low_memory=False)
                df = normalize_columns(df)
                import hashlib
                from datetime import datetime, timezone
                provenance = {
                    "source_type": source_kind,
                    "path": uploaded.name,
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "n_rows": int(len(df)),
                    "n_columns": int(df.shape[1]),
                    "schema_detected": detect_schema(list(df.columns)),
                    "loaded_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                loader = UNSWNBDatasetLoader()
                loader.df = df
                loader.provenance = provenance
                validation = loader.validate_dataset()
                state.set_dataset(df, provenance, validation)
                st.success(f"Loaded {len(df):,} rows ({source_kind}).")
                st.rerun()
            except Exception as e:
                st.error(f"Could not load CSV: {e}")

    with tab_validation:
        if not state.has_data():
            st.info("Load a dataset first.")
        else:
            v = st.session_state.validation
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(tile("Rows", f"{v['shape'][0]:,}"), unsafe_allow_html=True)
            c2.markdown(tile("Columns", str(v['shape'][1])), unsafe_allow_html=True)
            c3.markdown(tile("Duplicates", f"{v['duplicates']:,}",
                             f"{v['duplicate_percentage']:.2f}%"), unsafe_allow_html=True)
            c4.markdown(tile("Memory", f"{v['memory_usage_mb']:.1f} MB"), unsafe_allow_html=True)

            section("Target distribution", "Class balance drives metric choice: accuracy alone is misleading under imbalance.")
            if "label_distribution" in v:
                lab = pd.DataFrame({
                    "Class": ["Normal (0)", "Attack (1)"],
                    "Count": [v["label_distribution"].get("0", 0), v["label_distribution"].get("1", 0)],
                })
                lab["Share"] = lab["Count"] / lab["Count"].sum()
                fig = px.bar(lab, x="Class", y="Count", color="Class",
                             color_discrete_map={"Normal (0)": CARBON["blue"], "Attack (1)": CARBON["red"]},
                             text=lab["Share"].map(lambda p: f"{p:.1%}"))
                fig.update_layout(showlegend=False, yaxis_title="Flows")
                st.plotly_chart(fig, width="stretch")
                if v.get("imbalance_ratio"):
                    st.caption(f"Imbalance ratio (majority : minority) = {v['imbalance_ratio']:.2f} : 1")

            if "attack_cat_distribution" in v:
                section("Attack categories")
                cats = pd.DataFrame(
                    sorted(v["attack_cat_distribution"].items(), key=lambda kv: -kv[1]),
                    columns=["Category", "Count"],
                )
                fig = px.bar(cats, x="Category", y="Count", color_discrete_sequence=[CARBON["red"]])
                fig.update_layout(xaxis_tickangle=-35, yaxis_title="Flows")
                st.plotly_chart(fig, width="stretch")

            section("Missing values")
            miss = pd.DataFrame({
                "Column": list(v["missing_values"].keys()),
                "Missing": list(v["missing_values"].values()),
                "Missing %": [f"{p:.2f}" for p in v["missing_percentage"].values()],
            })
            miss = miss[miss["Missing"] > 0]
            if len(miss):
                st.dataframe(miss, width="stretch", hide_index=True)
            else:
                st.success("No missing values.")

            section("Feature-type validation")
            ftv = v.get("feature_type_validation", {})
            st.json(ftv, expanded=False)
            if v.get("label_attack_cat_inconsistencies", 0) > 0:
                st.warning(f"{v['label_attack_cat_inconsistencies']} rows have label/attack_cat inconsistencies.")

            section("Provenance", "Cryptographic fingerprint + origin label. Keep this with any published result.")
            st.json(v.get("provenance", {}), expanded=True)

    if state.has_data():
        section("Preview")
        st.dataframe(st.session_state.df.head(20), width="stretch", hide_index=True)
        with st.expander("Descriptive statistics"):
            st.dataframe(st.session_state.df.describe(), width="stretch")


# ===========================================================================
# EDA
# ===========================================================================
def page_eda() -> None:
    page_header(
        "Exploratory Data Analysis",
        "Understand distributions, class structure and feature relationships before modeling. "
        "Every chart here has an analytical purpose stated in its caption.",
    )
    if not state.has_data():
        st.info("Load a dataset first (Dataset Explorer).")
        return
    df = st.session_state.df
    synthetic_callout(state.data_source())

    if TARGET_COLUMN in df.columns:
        section("Class distribution", "Is the problem imbalanced? This determines whether accuracy is meaningful.")
        counts = df[TARGET_COLUMN].value_counts().sort_index()
        fig = go.Figure(go.Bar(
            x=["Normal", "Attack"], y=counts.values,
            marker_color=[CARBON["blue"], CARBON["red"]],
            text=[f"{c:,} ({c / counts.sum():.1%})" for c in counts.values],
            textposition="outside",
        ))
        fig.update_layout(yaxis_title="Flows", showlegend=False)
        st.plotly_chart(fig, width="stretch")

    if ATTACK_CAT_COLUMN in df.columns and TARGET_COLUMN in df.columns:
        section("Attack categories", "Which attack families dominate? Rare families are hard to learn.")
        atk = df[df[TARGET_COLUMN] == 1][ATTACK_CAT_COLUMN].value_counts()
        fig = px.bar(x=atk.index, y=atk.values, color_discrete_sequence=[CARBON["red"]],
                     labels={"x": "Attack category", "y": "Flows"})
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, width="stretch")

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                    if c not in {TARGET_COLUMN}]
    if numeric_cols:
        section("Feature distribution by class",
                "Separation between the two histograms hints at predictive power; overlap explains expected errors.")
        feat = st.selectbox("Feature", numeric_cols, key="eda_feat")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x=feat, color=TARGET_COLUMN if TARGET_COLUMN in df.columns else None,
                               nbins=50, barmode="overlay", opacity=0.65,
                               color_discrete_map={0: CARBON["blue"], 1: CARBON["red"]},
                               labels={TARGET_COLUMN: "Class"})
            fig.update_layout(title=f"Distribution of {feat}")
            st.plotly_chart(fig, width="stretch")
        with c2:
            if TARGET_COLUMN in df.columns:
                fig = px.box(df, x=TARGET_COLUMN, y=feat, color=TARGET_COLUMN,
                             color_discrete_map={0: CARBON["blue"], 1: CARBON["red"]},
                             labels={TARGET_COLUMN: "Class"})
                fig.update_xaxes(tickvals=[0, 1], ticktext=["Normal", "Attack"])
                fig.update_layout(title=f"{feat} by class (median, IQR, outliers)", showlegend=False)
                st.plotly_chart(fig, width="stretch")

        section("Correlation structure",
                "Highly correlated features carry redundant information; this motivates feature analysis.")
        corr_cols = numeric_cols[:18]
        corr = df[corr_cols].corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        aspect="auto", text_auto=".1f")
        fig.update_layout(title="Pearson correlation (numeric features)")
        st.plotly_chart(fig, width="stretch")


# ===========================================================================
# DOCUMENTATION
# ===========================================================================
def page_documentation() -> None:
    page_header(
        "Technical Documentation",
        "Methodology, metric semantics, governance and reproducibility. "
        "Full documents live in the docs/ directory of the repository.",
    )

    section("Experiment protocol")
    st.markdown(
        "1. **Load & validate** — schema detection, type checks, label consistency, provenance hash.\n"
        "2. **Deduplicate** — exact duplicates removed *before* splitting (contamination guard).\n"
        "3. **Split** — stratified 60/20/20 train/validation/test.\n"
        "4. **Preprocess** — median imputation + RobustScaler (numeric), mode imputation + "
        "one-hot (categorical), all fit on **train only** inside a ColumnTransformer.\n"
        "5. **Train** — LR, RF (class-weighted), IF on normal rows only.\n"
        "6. **Cross-validate** — stratified 5-fold on train.\n"
        "7. **Threshold** — selected on **validation** (max F1 by default).\n"
        "8. **Test** — evaluated **once**; baselines + bootstrap CIs reported.\n"
        "9. **Explain & monitor** — SHAP (Tree/Linear explainers), PSI/KS drift checks."
    )

    section("Metrics — when each matters for intrusion detection")
    st.markdown(
        "| Metric | Question it answers | IDS relevance |\n|---|---|---|\n"
        "| Accuracy | Overall correctness | Misleading under imbalance |\n"
        "| Precision | Of flagged flows, how many are attacks? | Low ⇒ alert fatigue |\n"
        "| Recall | Of attacks, how many caught? | Low ⇒ breaches |\n"
        "| F1 | Balance at one threshold | Single-number summary |\n"
        "| ROC-AUC | Ranking quality, all thresholds | Can look optimistic when negatives dominate |\n"
        "| PR-AUC | Precision/recall trade-off | Honest under imbalance (baseline = prevalence) |\n"
        "| FPR / FNR | Operational error costs | False alarms vs missed attacks |"
    )

    section("Governance & limitations")
    docs = Path(__file__).resolve().parents[2] / "docs"
    for name in ("AI_GOVERNANCE.md", "DATA_GOVERNANCE.md", "LEGAL_REFERENCES.md", "MODEL_LIMITATIONS.md"):
        p = docs / name
        if p.exists():
            with st.expander(name):
                st.markdown(p.read_text(encoding="utf-8")[:6000])
    st.markdown(
        "This project makes **no claim of legal compliance or production certification**. "
        "It is an educational laboratory."
    )

    section("Reproducibility")
    st.code(
        "# create environment\npython -m venv .venv\n"
        "# activate (PowerShell):  .\\.venv\\Scripts\\Activate.ps1\n"
        "# activate (bash):        source .venv/Scripts/activate\n"
        "python -m pip install -r requirements.txt\n\n"
        "# run the experiment (synthetic demo)\npython train.py\n"
        "# run the dashboard\nstreamlit run app.py\n"
        "# run the tests\npython -m pytest tests/ -v\n"
        "# optional inference API\nuvicorn src.api.app:app --port 8000",
        language="bash",
    )

    section("System information")
    import sklearn, shap
    st.json({
        "python": sys.version.split()[0],
        "scikit-learn": sklearn.__version__,
        "shap": shap.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "dataset_loaded": state.has_data(),
        "data_source": state.data_source(),
        "models_trained": list(st.session_state.trainer.models) if state.has_models() else [],
    })
