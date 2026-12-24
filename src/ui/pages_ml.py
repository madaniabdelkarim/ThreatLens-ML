"""ML-facing pages: Training, Comparison, Playground, Explainability, Monitoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import ExperimentConfig
from src.data.loader import TARGET_COLUMN, UNSWNBDatasetLoader, normalize_columns
from src.evaluation.metrics import compute_threshold_metrics
from src.explainability.explainer import SHAP_AVAILABLE, beginner_explanation_text, compare_model_explanations
from src.monitoring.drift import DriftMonitor, simulate_drift
from src.ui import state
from src.ui.theme import (
    CARBON,
    MODEL_COLORS,
    badge,
    model_label,
    page_header,
    section,
    synthetic_callout,
    tile,
)


# ===========================================================================
# MODEL TRAINING
# ===========================================================================
def page_model_training() -> None:
    page_header(
        "Model Training",
        "Prepare leakage-free splits and train the three detectors. Thresholds are chosen on "
        "validation; the test set is evaluated exactly once.",
    )
    if not state.has_data():
        st.info("Load a dataset first (Dataset Explorer).")
        return
    synthetic_callout(state.data_source())

    with st.expander("Experiment configuration", expanded=not state.has_models()):
        c1, c2, c3 = st.columns(3)
        seed = c1.number_input("Random seed", 0, 10000, 42)
        test_size = c2.slider("Test fraction", 0.1, 0.4, 0.2, 0.05)
        val_size = c3.slider("Validation fraction", 0.1, 0.4, 0.2, 0.05)
        c4, c5, c6 = st.columns(3)
        rf_trees = c4.slider("RF trees", 50, 400, 200, 50)
        rf_depth = c5.slider("RF max depth", 4, 30, 16, 2)
        lr_alpha = c6.number_input("LR alpha (=1/C)", 0.01, 100.0, 1.0, format="%.2f")
        derived = st.checkbox("Use row-wise derived features (byte/packet ratios)", value=True)

    m1, m2, m3 = st.columns(3)
    use_lr = m1.checkbox("Logistic Regression", value=True)
    use_rf = m2.checkbox("Random Forest", value=True)
    use_if = m3.checkbox("Isolation Forest", value=True)

    if st.button("Prepare data & train models", type="primary"):
        models = [n for n, ok in (("logistic_regression", use_lr),
                                  ("random_forest", use_rf),
                                  ("isolation_forest", use_if)) if ok]
        if not models:
            st.warning("Select at least one model.")
            return
        config = ExperimentConfig(
            random_state=int(seed), test_size=float(test_size), val_size=float(val_size),
            use_derived_features=derived,
        )
        config.random_forest.update(n_estimators=int(rf_trees), max_depth=int(rf_depth))
        config.logistic_regression.update(alpha=float(lr_alpha))
        config.validate()
        bar = st.progress(0.0, text="Preparing…")
        try:
            summary = state.run_training(config, models,
                                         progress=lambda p, msg: bar.progress(p, text=msg))
            st.success(
                f"Trained {len(models)} model(s). Train={summary['n_train']:,} · "
                f"Val={summary['n_val']:,} · Test={summary['n_test']:,} · "
                f"{summary['n_features']} features. Split contamination: all zero."
            )
        except Exception as e:
            st.error(f"Training failed: {e}")
            return

    if state.has_models():
        s = st.session_state.splits
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(tile("Train", f"{len(s['train_df']):,}", "fit everything here"), unsafe_allow_html=True)
        c2.markdown(tile("Validation", f"{len(s['val_df']):,}", "threshold selection"), unsafe_allow_html=True)
        c3.markdown(tile("Test", f"{len(s['test_df']):,}", "evaluated once"), unsafe_allow_html=True)
        c4.markdown(tile("Features", str(len(st.session_state.feature_names))), unsafe_allow_html=True)

        section("Cross-validation (train only)", "Stratified 5-fold F1 — stability of the fit, not final performance.")
        cv = st.session_state.cv_results
        if cv:
            cv_df = pd.DataFrame([
                {"Model": model_label(k), "CV F1 mean": v["mean_score"],
                 "Std": v["std_score"], "Folds": v["cv_folds"]}
                for k, v in cv.items()
            ])
            st.dataframe(cv_df, width="stretch", hide_index=True)

        section("Selected thresholds (validation)", "Chosen to maximize validation F1 — never tuned on test.")
        thr = st.session_state.trainer.thresholds
        if thr:
            st.dataframe(pd.DataFrame([{"Model": model_label(k), "Threshold": v} for k, v in thr.items()]),
                         width="stretch", hide_index=True)

        section("Final test metrics", "These are the only numbers reported as final performance.")
        for name, r in st.session_state.eval_results.items():
            with st.expander(f"{model_label(name)} — test results", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{r['accuracy']:.3f}")
                c2.metric("Precision", f"{r['precision']:.3f}")
                c3.metric("Recall", f"{r['recall']:.3f}")
                c4.metric("F1", f"{r['f1']:.3f}")
                if "roc_auc" in r:
                    c5, c6 = st.columns(2)
                    c5.metric("ROC-AUC", f"{r['roc_auc']:.4f}")
                    c6.metric("PR-AUC", f"{r['pr_auc']:.4f}")


# ===========================================================================
# MODEL COMPARISON
# ===========================================================================
def page_model_comparison() -> None:
    page_header(
        "Model Comparison",
        "Side-by-side test performance with baselines, confidence intervals, curves and error analysis.",
    )
    if not state.has_models():
        st.info("Train models first (Model Training).")
        return
    synthetic_callout(state.data_source())
    results = st.session_state.eval_results

    section("Performance table (test split)")
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": model_label(name), "Accuracy": r["accuracy"], "Precision": r["precision"],
            "Recall": r["recall"], "F1": r["f1"], "ROC-AUC": r.get("roc_auc"),
            "PR-AUC": r.get("pr_auc"), "FPR": r["false_positive_rate"], "FNR": r["false_negative_rate"],
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    section("Baselines", "A model that cannot beat these has learned nothing useful.")
    if st.session_state.baselines:
        b = st.session_state.baselines
        bdf = pd.DataFrame([
            {"Baseline": "Majority class", **b["most_frequent"]},
            {"Baseline": "Stratified random", **b["stratified"]},
        ])
        st.dataframe(bdf, width="stretch", hide_index=True)

    section("Confidence intervals (bootstrap on test)",
                f"{st.session_state.config.bootstrap_samples} resamples, 95% percentile CI.")
    if st.session_state.cis:
        ci_rows = []
        for name, metrics in st.session_state.cis.items():
            for m, ci in metrics.items():
                ci_rows.append({"Model": model_label(name), "Metric": m,
                                "Point": ci["point"], "CI low": ci["ci_low"], "CI high": ci["ci_high"]})
        st.dataframe(pd.DataFrame(ci_rows), width="stretch", hide_index=True)

    section("Metric comparison")
    metric_cols = ["Accuracy", "Precision", "Recall", "F1"]
    dfm = pd.DataFrame(rows)
    fig = go.Figure()
    for m in metric_cols:
        fig.add_trace(go.Bar(name=m, x=dfm["Model"], y=dfm[m]))
    fig.update_layout(barmode="group", yaxis_range=[0, 1], yaxis_title="Score")
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        section("ROC curves")
        fig = go.Figure()
        for name, r in results.items():
            if "roc_curve" in r:
                fig.add_trace(go.Scatter(x=r["roc_curve"]["fpr"], y=r["roc_curve"]["tpr"],
                                         name=f"{model_label(name)} ({r['roc_auc']:.3f})",
                                         line=dict(color=MODEL_COLORS.get(name))))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random",
                                 line=dict(dash="dash", color=CARBON["gray_30"])))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig, width="stretch")
    with c2:
        section("Precision–Recall curves", "More honest than ROC under class imbalance.")
        fig = go.Figure()
        for name, r in results.items():
            if "pr_curve" in r:
                fig.add_trace(go.Scatter(x=r["pr_curve"]["recall"], y=r["pr_curve"]["precision"],
                                         name=f"{model_label(name)} ({r['pr_auc']:.3f})",
                                         line=dict(color=MODEL_COLORS.get(name))))
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig, width="stretch")

    section("Confusion matrices (test)")
    cols = st.columns(len(results))
    for col, (name, r) in zip(cols, results.items()):
        with col:
            cm = np.array(r["confusion_matrix"])
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            x=["Normal", "Attack"], y=["Normal", "Attack"],
                            labels={"x": "Predicted", "y": "Actual"}, aspect="auto")
            fig.update_layout(title=model_label(name), coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")

    section("Threshold analysis (validation)",
                "How precision/recall/F1 move with the decision threshold. The chosen threshold maximizes validation F1.")
    tables = st.session_state.threshold_tables
    if tables:
        fig = go.Figure()
        for name, t in tables.items():
            for metric, dash in (("precision", "dot"), ("recall", "dash"), ("f1", "solid")):
                fig.add_trace(go.Scatter(x=t["threshold"], y=t[metric],
                                         name=f"{model_label(name)} {metric}",
                                         line=dict(color=MODEL_COLORS.get(name), dash=dash)))
            thr = st.session_state.trainer.thresholds.get(name)
            if thr is not None:
                fig.add_vline(x=thr, line_dash="dash", line_color=CARBON["gray_70"],
                              annotation_text=f"chosen {thr:.2f}")
        fig.update_layout(xaxis_title="Threshold", yaxis_title="Score", yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")

    section("Error analysis (test)", "False positives cause alert fatigue; false negatives are missed attacks.")
    ea = st.session_state.error_analysis
    if ea:
        err_rows = []
        for name, a in ea.items():
            err_rows.append({"Model": model_label(name),
                             "False positives": a["n_false_positives"],
                             "False negatives": a["n_false_negatives"]})
        st.dataframe(pd.DataFrame(err_rows), width="stretch", hide_index=True)
        for name, a in ea.items():
            with st.expander(f"{model_label(name)} — most confident mistakes"):
                if a.get("most_confident_errors"):
                    st.dataframe(pd.DataFrame(a["most_confident_errors"]),
                                 width="stretch", hide_index=True)
                if a.get("top_fn_differing_features"):
                    st.caption("Features most different in false negatives vs correct predictions (standardized):")
                    st.dataframe(pd.DataFrame(a["top_fn_differing_features"]),
                                 width="stretch", hide_index=True)


# ===========================================================================
# PREDICTION PLAYGROUND
# ===========================================================================
def _show_prediction(name: str, out: dict, idx: int = 0) -> None:
    pred = int(out["preds"][idx])
    label = "Attack" if pred == 1 else "Normal"
    color = CARBON["red"] if pred == 1 else CARBON["green"]
    st.markdown(
        f'<div class="tl-tile" style="border-left-color:{color}">'
        f'<div class="tl-tile-label">Prediction — {model_label(name)}</div>'
        f'<div class="tl-tile-value" style="color:{color}">{label}</div></div>',
        unsafe_allow_html=True,
    )
    if "proba" in out:
        p = float(out["proba"][idx])
        thr = out["threshold"]
        fig = go.Figure(go.Bar(x=[p], y=["P(attack)"], orientation="h",
                               marker_color=CARBON["red"] if p >= thr else CARBON["blue"],
                               text=[f"{p:.3f}"], textposition="outside"))
        fig.add_vline(x=thr, line_dash="dash", line_color=CARBON["gray_70"],
                      annotation_text=f"threshold {thr:.2f}")
        fig.update_layout(xaxis_range=[0, 1], height=140, margin=dict(l=10, r=10, t=20, b=30))
        st.plotly_chart(fig, width="stretch")
    elif "scores" in out:
        st.caption(f"Anomaly score: {float(out['scores'][idx]):.4f} (higher = more anomalous; <0 decision ⇒ attack)")
    st.caption("Statistical estimate — not a confirmed attack. Human review required.")


def page_prediction_playground() -> None:
    page_header(
        "Prediction Playground",
        "Score custom flows with the fitted pipeline. Inputs pass through the same "
        "train-fitted preprocessing used at evaluation time.",
    )
    if not state.has_models():
        st.info("Train models first (Model Training).")
        return
    synthetic_callout(state.data_source())

    names = list(st.session_state.trainer.models)
    name = st.selectbox("Model", names, format_func=model_label)
    method = st.radio("Input method", ["Manual input", "CSV upload", "Random test sample"], horizontal=True)

    if method == "Manual input":
        defaults = state.raw_feature_defaults()
        prep = st.session_state.prep
        st.caption("Edit the key features; remaining features use training-set medians/modes.")
        key_numeric = [f for f in ["dur", "sbytes", "dbytes", "rate", "spkts", "dpkts",
                                   "sttl", "dttl", "sload", "dload"] if f in defaults]
        vals = {}
        cols = st.columns(3)
        for i, f in enumerate(key_numeric):
            with cols[i % 3]:
                vals[f] = st.number_input(f, value=float(defaults[f]), key=f"man_{f}")
        cat_cols = st.columns(len(prep.categorical_features) or 1)
        for i, f in enumerate(prep.categorical_features):
            with cat_cols[i]:
                opts = sorted(st.session_state.splits["train_df"][f].dropna().astype(str).unique())
                default = defaults.get(f, opts[0] if opts else "unknown")
                vals[f] = st.selectbox(f, opts, index=opts.index(default) if default in opts else 0,
                                       key=f"man_{f}")
        if st.button("Predict", type="primary"):
            row = dict(defaults)
            row.update(vals)
            df_row = pd.DataFrame([row])
            try:
                out = state.predict_records(df_row, name)
                _show_prediction(name, out, 0)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

    elif method == "CSV upload":
        up = st.file_uploader("CSV with the same feature columns as training", type=["csv"], key="play_csv")
        if up is not None:
            df = normalize_columns(pd.read_csv(up, low_memory=False))
            st.dataframe(df.head(), width="stretch", hide_index=True)
            if st.button("Predict all rows", type="primary"):
                try:
                    out = state.predict_records(df, name)
                    res = pd.DataFrame({"prediction": out["preds"],
                                        "label": ["Attack" if p else "Normal" for p in out["preds"]]})
                    if "proba" in out:
                        res["attack_probability"] = out["proba"]
                    if "scores" in out:
                        res["anomaly_score"] = out["scores"]
                    st.dataframe(res, width="stretch", hide_index=True)
                    st.download_button("Download predictions CSV", res.to_csv(index=False),
                                       "predictions.csv", "text/csv")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    else:
        n = st.slider("Number of test samples", 1, 50, 10)
        if st.button("Predict random test samples", type="primary"):
            test_df = st.session_state.splits["test_df"]
            sample = test_df.sample(min(n, len(test_df)), random_state=42)
            out = state.predict_records(sample, name)
            res = pd.DataFrame({
                "True": ["Attack" if y else "Normal" for y in sample[TARGET_COLUMN]],
                "Predicted": ["Attack" if p else "Normal" for p in out["preds"]],
            })
            if "proba" in out:
                res["P(attack)"] = np.round(out["proba"], 3)
            res["Correct"] = np.where(sample[TARGET_COLUMN].to_numpy() == out["preds"], "yes", "no")
            st.dataframe(res, width="stretch", hide_index=True)
            acc = (sample[TARGET_COLUMN].to_numpy() == out["preds"]).mean()
            st.metric("Accuracy on this sample", f"{acc:.2%}")


# ===========================================================================
# EXPLAINABILITY
# ===========================================================================
def page_explainability() -> None:
    page_header(
        "Model Explainability",
        "Global importance and local SHAP explanations. Explanations describe the model's "
        "reasoning — they are associations, not causation, and not proof of an attack.",
    )
    if not state.has_models():
        st.info("Train models first (Model Training).")
        return
    synthetic_callout(state.data_source())

    supervised = [n for n in st.session_state.trainer.models if n != "isolation_forest"]
    if not supervised:
        st.info("Train a supervised model (LR or RF) to explain predictions.")
        return
    name = st.selectbox("Model", supervised, format_func=model_label, key="shap_model")
    trainer = st.session_state.trainer
    feature_names = st.session_state.feature_names

    section("Global feature importance (model-native)",
                "RF: impurity decrease. LR: |coefficient|. Global view — no direction, no per-sample detail.")
    from src.explainability.explainer import ModelExplainer
    expl_native = ModelExplainer(trainer.models[name], feature_names, model_type=name)
    imp_df = expl_native.get_feature_importance_df(top_n=20)
    fig = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                 color_discrete_sequence=[MODEL_COLORS.get(name, CARBON["blue"])])
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=480)
    st.plotly_chart(fig, width="stretch")

    section("SHAP analysis")
    if not SHAP_AVAILABLE:
        st.warning("SHAP is not installed. `pip install shap`.")
        return
    st.markdown(beginner_explanation_text())

    entry = state.get_shap(name, max_samples=150)
    if entry is None:
        st.info("SHAP could not be computed for this model.")
        return
    expl, vals, X = entry["explainer"], entry["values"], entry["X"]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Mean |SHAP| (global)**")
        g = expl.global_shap_importance().head(15)
        fig = px.bar(g, x="MeanAbsSHAP", y="Feature", orientation="h",
                     color_discrete_sequence=[CARBON["purple"]])
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Summary (beeswarm)** — each dot is one flow; color = feature value (red high, blue low).")
        rng = np.random.default_rng(0)
        top_feats = expl.global_shap_importance()["Feature"].head(12).tolist()
        fig = go.Figure()
        for j, feat in enumerate(top_feats):
            if feat not in feature_names:
                continue
            fi = feature_names.index(feat)
            fv = X[:, fi]
            lo, hi = np.nanmin(fv), np.nanmax(fv)
            norm = (fv - lo) / (hi - lo + 1e-12)
            jitter = rng.uniform(-0.18, 0.18, len(vals))
            fig.add_trace(go.Scatter(
                x=vals[:, fi], y=j + jitter, mode="markers", name=feat,
                marker=dict(size=5, color=norm, colorscale="RdBu_r", opacity=0.7,
                            colorbar=dict(title="feat val") if j == 0 else None),
                showlegend=False,
                hovertemplate=f"{feat}<br>SHAP=%{{x:.3f}}<extra></extra>",
            ))
        fig.update_layout(yaxis=dict(tickvals=list(range(len(top_feats))), ticktext=top_feats),
                          xaxis_title="SHAP value (push toward Attack →)", height=420)
        st.plotly_chart(fig, width="stretch")

    section("Explain one prediction", "Pick a test flow; bars show each feature's push from the base value.")
    idx = st.slider("Sample index", 0, len(vals) - 1, 0, key="shap_idx")
    explanation = expl.explain_prediction(X, sample_index=idx)
    c1, c2, c3 = st.columns(3)
    c1.markdown(tile("Prediction", explanation["prediction_label"]), unsafe_allow_html=True)
    if "probabilities" in explanation:
        c2.markdown(tile("P(attack)", f"{explanation['probabilities']['Attack']:.3f}"), unsafe_allow_html=True)
    if explanation.get("base_value") is not None:
        c3.markdown(tile("Base value", f"{explanation['base_value']:.3f}",
                         f"space: {explanation['shap_space']}"), unsafe_allow_html=True)

    contrib = explanation.get("shap_contributions", {})
    top = list(contrib.items())[:12]
    cdf = pd.DataFrame(top, columns=["Feature", "SHAP value"])
    cdf["color"] = np.where(cdf["SHAP value"] >= 0, CARBON["red"], CARBON["blue"])
    fig = go.Figure(go.Bar(x=cdf["SHAP value"], y=cdf["Feature"], orientation="h",
                           marker_color=cdf["color"]))
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=380,
                      xaxis_title="Contribution (red → Attack, blue → Normal)")
    st.plotly_chart(fig, width="stretch")
    if "additivity_residual" in explanation:
        st.caption(
            f"Additivity check: base + Σ SHAP = {explanation['shap_reconstruction']:.4f} vs "
            f"model output {explanation['model_output']:.4f} "
            f"(residual {explanation['additivity_residual']:.2e})."
        )

    section("Compare models' importance", "Different models rely on different features — agreement is not truth.")
    models = {n: trainer.models[n] for n in supervised}
    cmp_df = compare_model_explanations(models, feature_names)
    st.dataframe(cmp_df.head(20), width="stretch", hide_index=True)


# ===========================================================================
# MODEL MONITORING
# ===========================================================================
def page_monitoring() -> None:
    page_header(
        "Model Monitoring",
        "Lightweight data-drift detection: compare a reference window (training data) against "
        "new observations using PSI, KS and missing-rate checks.",
    )
    st.markdown(
        '<div class="tl-callout tl-callout-info"><b>Scope.</b> This detects <b>data drift</b> '
        '(input distribution change). It does <b>not</b> detect concept drift (P(y|X) change) — '
        'that requires ground-truth labels on new data. Drift alerts are an early-warning proxy, '
        'not proof of performance degradation.</div>',
        unsafe_allow_html=True,
    )

    # Reference
    ref = None
    if st.session_state.splits is not None:
        ref = st.session_state.splits["train_df"]
        st.caption("Reference: current training split.")
    else:
        ref_path = Path(__file__).resolve().parents[2] / "models_saved" / "monitoring_reference.csv"
        if ref_path.exists():
            ref = pd.read_csv(ref_path)
            st.caption("Reference: saved monitoring_reference.csv (from train.py).")
    if ref is None:
        st.info("Train models (or run train.py) to create a reference window.")
        return

    mode = st.radio("New observations", ["Test split", "Simulated drift", "Upload CSV"], horizontal=True)
    new = None
    if mode == "Test split":
        if st.session_state.splits is None:
            st.info("No test split available — train models first or use Upload.")
            return
        new = st.session_state.splits["test_df"]
    elif mode == "Simulated drift":
        intensity = st.slider("Shift intensity (std deviations)", 0.5, 3.0, 1.5, 0.25)
        new = simulate_drift(ref, seed=7, intensity=intensity)
        st.caption("Simulated drifted copy of the reference — for demonstration only.")
    else:
        up = st.file_uploader("New observations CSV", type=["csv"], key="drift_csv")
        if up is not None:
            new = normalize_columns(pd.read_csv(up, low_memory=False))

    if new is not None and st.button("Run drift check", type="primary"):
        try:
            cfg = st.session_state.config or ExperimentConfig()
            mon = DriftMonitor(ref, psi_threshold=cfg.drift_psi_threshold,
                               ks_threshold=cfg.drift_ks_threshold,
                               missing_delta=cfg.drift_missing_delta)
            st.session_state.drift_report = mon.compare(new)
        except Exception as e:
            st.error(f"Drift check failed: {e}")

    report = st.session_state.drift_report
    if report:
        status = report["overall_status"]
        kind = "synthetic" if status == "drift_detected" else "real"
        st.markdown(badge(status.replace("_", " ").upper(), kind), unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.markdown(tile("Features checked", str(report["n_features"])), unsafe_allow_html=True)
        c2.markdown(tile("Features with alerts", str(report["n_features_with_alerts"])), unsafe_allow_html=True)
        c3.markdown(tile("New rows", f"{report['new_observations']['n_rows']:,}"), unsafe_allow_html=True)

        df = DriftMonitor.to_dataframe(report)
        section("Per-feature drift indicators",
                    "PSI > 0.2 significant; KS > 0.1 flagged; missing-rate change > 5pp flagged.")
        st.dataframe(df, width="stretch", hide_index=True)

        section("Largest distribution shifts (PSI)")
        top = df.sort_values("psi", ascending=False).head(15)
        fig = px.bar(top, x="psi", y="feature", orientation="h",
                     color="psi", color_continuous_scale=["#198038", "#f1c21b", "#da1e28"],
                     range_color=[0, 0.5])
        fig.add_vline(x=report["thresholds"]["psi"], line_dash="dash", line_color=CARBON["gray_70"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
        st.plotly_chart(fig, width="stretch")

        import json
        st.download_button("Download drift report (JSON)",
                           json.dumps(report, indent=2, default=str),
                           "drift_report.json", "application/json")
