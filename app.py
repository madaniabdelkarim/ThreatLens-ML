"""
ThreatLens ML — Explainable Machine Learning for Network Intrusion Detection

Main Streamlit application providing an interactive dashboard for:
- Dataset exploration
- Exploratory Data Analysis
- Model training and comparison
- Prediction playground
- Model explainability
- Technical documentation

Author: MSc Cybersecurity & Data Science Student
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path
import logging
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.loader import UNSWNBDatasetLoader, create_sample_dataset
from src.preprocessing.preprocessor import DataPreprocessor
from src.features.feature_engineering import FeatureAnalyzer, create_new_features
from src.models.trainer import ModelTrainer
from src.evaluation.metrics import ModelEvaluator, compute_threshold_metrics
from src.explainability.explainer import ModelExplainer, SHAP_AVAILABLE

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="ThreatLens ML",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    """Initialize session state variables."""
    defaults = {
        'dataset_loaded': False,
        'df': None,
        'train_df': None,
        'test_df': None,
        'preprocessor': None,
        'X_train': None,
        'y_train': None,
        'X_test': None,
        'y_test': None,
        'feature_names': None,
        'models_trained': {},
        'evaluation_results': {},
        'sample_dataset_path': 'data/sample_unsw_nb15.csv',
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

def sidebar():
    """Create sidebar navigation."""
    st.sidebar.markdown("## 🛡️ ThreatLens ML")
    st.sidebar.markdown("Explainable ML for Network Intrusion Detection")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "Navigation",
        [
            "📊 Overview",
            "📁 Dataset Explorer",
            "🔍 Exploratory Data Analysis",
            "🤖 Model Training",
            "📈 Model Comparison",
            "🎯 Prediction Playground",
            "🧠 Model Explainability",
            "📚 Technical Documentation"
        ]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Dataset Status")
    if st.session_state.dataset_loaded:
        st.sidebar.success(f"✅ Dataset loaded ({len(st.session_state.df):,} rows)")
    else:
        st.sidebar.warning("⚠️ No dataset loaded")
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.info(
        "Built for MSc Cybersecurity & Data Science. "
        "Demonstrates ML pipeline for network intrusion detection."
    )
    
    return page


# ============================================================================
# PAGE: OVERVIEW
# ============================================================================

def page_overview():
    """Display project overview."""
    st.markdown('<p class="main-header">🛡️ ThreatLens ML</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Explainable Machine Learning for Network Intrusion Detection</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Project Overview
    
    ThreatLens ML is a complete Machine Learning pipeline for detecting network intrusions 
    using the **UNSW-NB15** dataset. This project demonstrates practical skills in:
    
    - **Data Science**: Data loading, validation, exploratory analysis
    - **Machine Learning**: Model training, evaluation, comparison
    - **Explainable AI**: Feature importance, SHAP explanations
    - **Software Engineering**: Modular code, testing, documentation
    
    ### Key Features
    
    | Feature | Description |
    |---------|-------------|
    | 📊 Dataset Explorer | Load and inspect network traffic data |
    | 🔍 EDA | Visualize distributions, correlations, class balance |
    | 🤖 Model Training | Train Logistic Regression, Random Forest, Isolation Forest |
    | 📈 Model Comparison | Compare models using multiple metrics |
    | 🎯 Prediction Playground | Test predictions on custom data |
    | 🧠 Explainability | Understand model decisions with SHAP |
    | 📚 Documentation | Technical details and methodology |
    
    ### Dataset
    
    **UNSW-NB15** is a public network intrusion dataset created by the Australian Centre 
    for Cyber Security (ACCS). It contains:
    
    - 49 features (flow statistics, packet counts, timing, etc.)
    - 9 attack types: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, 
      Reconnaissance, Shellcode, Worms
    - Binary labels: Normal (0) vs Attack (1)
    
    **Source**: [UNSW-NB15 Dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
    
    ### Models
    
    | Model | Type | Purpose |
    |-------|------|---------|
    | Logistic Regression | Linear | Interpretable baseline |
    | Random Forest | Ensemble | Captures complex patterns |
    | Isolation Forest | Unsupervised | Anomaly detection |
    
    ### Important Disclaimer
    
    ⚠️ **Model predictions are statistical estimates, NOT confirmed attacks.**
    
    - False positives and false negatives are expected.
    - Always combine model predictions with domain expertise.
    - This is a research/educational project, not a production security system.
    """)
    
    # Quick start guide
    st.markdown("### 🚀 Quick Start")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**1. Load Dataset**")
        st.info("Go to 'Dataset Explorer' to load the sample dataset or upload your own CSV.")
    
    with col2:
        st.markdown("**2. Train Models**")
        st.info("Navigate to 'Model Training' to train and evaluate ML models.")
    
    with col3:
        st.markdown("**3. Explore Results**")
        st.info("Check 'Model Comparison' and 'Explainability' for insights.")


# ============================================================================
# PAGE: DATASET EXPLORER
# ============================================================================

def page_dataset_explorer():
    """Dataset loading and exploration."""
    st.markdown("## 📁 Dataset Explorer")
    
    st.markdown("""
    Load and inspect the UNSW-NB15 network intrusion dataset. You can use the provided 
    sample dataset or upload your own CSV file.
    """)
    
    # Dataset loading options
    tab1, tab2, tab3 = st.tabs(["📦 Sample Dataset", "📤 Upload CSV", "🔍 Dataset Validation"])
    
    with tab1:
        st.markdown("### Load Sample Dataset")
        st.info("This loads a synthetic sample dataset for demonstration purposes. "
                "It does NOT represent real network traffic.")
        
        if st.button("Load Sample Dataset", type="primary"):
            with st.spinner("Creating sample dataset..."):
                try:
                    df = create_sample_dataset(
                        st.session_state.sample_dataset_path,
                        n_samples=10000
                    )
                    st.session_state.df = df
                    st.session_state.dataset_loaded = True
                    st.success(f"✅ Loaded {len(df):,} rows, {len(df.columns)} columns")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading dataset: {e}")
    
    with tab2:
        st.markdown("### Upload Your Own CSV")
        st.warning("⚠️ Ensure your CSV has the required columns for UNSW-NB15 format.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.df = df
                st.session_state.dataset_loaded = True
                st.success(f"✅ Loaded {len(df):,} rows, {len(df.columns)} columns")
                
                with st.expander("Preview Data"):
                    st.dataframe(df.head(10))
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
    
    with tab3:
        st.markdown("### Dataset Validation")
        
        if not st.session_state.dataset_loaded:
            st.warning("Please load a dataset first.")
            return
        
        df = st.session_state.df
        loader = UNSWNBDatasetLoader()
        loader.df = df
        validation = loader.validate_dataset()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Rows", f"{validation['shape'][0]:,}")
        with col2:
            st.metric("Columns", validation['shape'][1])
        with col3:
            st.metric("Memory", f"{validation['memory_usage_mb']:.1f} MB")
        with col4:
            st.metric("Duplicates", f"{validation['duplicates']:,}")
        
        st.markdown("### Data Types")
        dtypes_df = pd.DataFrame({
            'Column': list(validation['dtypes'].keys()),
            'Type': [str(t) for t in validation['dtypes'].values()]
        })
        st.dataframe(dtypes_df, use_container_width=True)
        
        st.markdown("### Missing Values")
        missing_df = pd.DataFrame({
            'Column': list(validation['missing_values'].keys()),
            'Missing Count': list(validation['missing_values'].values()),
            'Missing %': [f"{v:.2f}%" for v in validation['missing_percentage'].values()]
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        
        if len(missing_df) > 0:
            st.dataframe(missing_df, use_container_width=True)
        else:
            st.success("✅ No missing values detected")
        
        if 'label_distribution' in validation:
            st.markdown("### Label Distribution")
            label_df = pd.DataFrame({
                'Label': list(validation['label_distribution'].keys()),
                'Count': list(validation['label_distribution'].values()),
                'Percentage': [f"{v:.2%}" for v in validation['label_balance'].values()]
            })
            st.dataframe(label_df, use_container_width=True)
    
    # Data preview
    if st.session_state.dataset_loaded:
        st.markdown("### Data Preview")
        st.dataframe(st.session_state.df.head(20), use_container_width=True)
        
        # Basic statistics
        with st.expander("📊 Descriptive Statistics"):
            st.dataframe(st.session_state.df.describe(), use_container_width=True)


# ============================================================================
# PAGE: EXPLORATORY DATA ANALYSIS
# ============================================================================

def page_eda():
    """Exploratory Data Analysis with visualizations."""
    st.markdown("## 🔍 Exploratory Data Analysis")
    
    if not st.session_state.dataset_loaded:
        st.warning("Please load a dataset first (Dataset Explorer page).")
        return
    
    df = st.session_state.df
    
    # Class distribution
    st.markdown("### Class Distribution")
    
    if 'label' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            label_counts = df['label'].value_counts()
            fig = px.pie(
                values=label_counts.values,
                names=['Normal' if k == 0 else 'Attack' for k in label_counts.index],
                title="Traffic Classification",
                color_discrete_sequence=['#636EFA', '#EF553B']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(
                x=label_counts.index.map({0: 'Normal', 1: 'Attack'}),
                y=label_counts.values,
                title="Class Counts",
                labels={'x': 'Class', 'y': 'Count'}
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Attack category distribution
    if 'attack_cat' in df.columns:
        st.markdown("### Attack Type Distribution")
        attack_df = df[df['label'] == 1]
        
        if len(attack_df) > 0:
            attack_counts = attack_df['attack_cat'].value_counts()
            fig = px.bar(
                x=attack_counts.index,
                y=attack_counts.values,
                title="Attack Categories",
                labels={'x': 'Attack Type', 'y': 'Count'}
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
    
    # Feature distributions
    st.markdown("### Feature Distributions")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove non-feature columns
    exclude_cols = ['label', 'attack_cat']
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
    
    if numeric_cols:
        selected_feature = st.selectbox("Select Feature", numeric_cols[:20])
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                df,
                x=selected_feature,
                color='label' if 'label' in df.columns else None,
                color_discrete_map={0: '#636EFA', 1: '#EF553B'},
                title=f"Distribution of {selected_feature}",
                marginal='box',
                nbins=50
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if 'label' in df.columns:
                fig = px.box(
                    df,
                    x='label',
                    y=selected_feature,
                    color='label',
                    color_discrete_map={0: '#636EFA', 1: '#EF553B'},
                    title=f"{selected_feature} by Class",
                    labels={'label': 'Class', selected_feature: selected_feature}
                )
                fig.update_xaxes(tickvals=[0, 1], ticktext=['Normal', 'Attack'])
                st.plotly_chart(fig, use_container_width=True)
    
    # Correlation analysis
    st.markdown("### Correlation Analysis")
    
    if len(numeric_cols) > 1:
        top_features = numeric_cols[:15]
        corr_matrix = df[top_features].corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale='RdBu_r',
            title="Feature Correlation Matrix",
            aspect="auto"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Statistical summary
    with st.expander("📊 Statistical Summary"):
        st.dataframe(df.describe(), use_container_width=True)


# ============================================================================
# PAGE: MODEL TRAINING
# ============================================================================

def page_model_training():
    """Model training interface."""
    st.markdown("## 🤖 Model Training")
    
    if not st.session_state.dataset_loaded:
        st.warning("Please load a dataset first (Dataset Explorer page).")
        return
    
    st.markdown("""
    Train machine learning models on the network traffic dataset. Models are trained 
    with proper train/test splitting and preprocessing to prevent data leakage.
    """)
    
    # Data preparation
    if st.session_state.preprocessor is None:
        with st.spinner("Preparing data..."):
            preprocessor = DataPreprocessor(random_state=42, test_size=0.2)
            
            # Handle missing values
            df_clean = preprocessor.handle_missing_values(st.session_state.df)
            
            # Split data
            train_df, test_df = preprocessor.split_data(df_clean)
            
            # Prepare features
            X_train, y_train = preprocessor.prepare_features_and_target(train_df, fit=True)
            X_test, y_test = preprocessor.prepare_features_and_target(test_df, fit=False)
            
            st.session_state.preprocessor = preprocessor
            st.session_state.train_df = train_df
            st.session_state.test_df = test_df
            st.session_state.X_train = X_train
            st.session_state.y_train = y_train
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.feature_names = preprocessor.get_feature_names()
    
    st.success(f"✅ Data prepared: {len(st.session_state.X_train):,} training samples, "
               f"{len(st.session_state.X_test):,} test samples, "
               f"{len(st.session_state.feature_names)} features")
    
    # Model selection
    st.markdown("### Select Models to Train")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        train_lr = st.checkbox("Logistic Regression", value=True)
    with col2:
        train_rf = st.checkbox("Random Forest", value=True)
    with col3:
        train_if = st.checkbox("Isolation Forest", value=True)
    
    # Training parameters
    with st.expander("⚙️ Training Parameters"):
        rf_n_estimators = st.slider("Random Forest - Number of Trees", 50, 200, 100, step=10)
        rf_max_depth = st.slider("Random Forest - Max Depth", 5, 30, 15, step=5)
    
    # Train models
    if st.button("🚀 Train Models", type="primary"):
        trainer = ModelTrainer(random_state=42)
        evaluator = ModelEvaluator()
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        models_to_train = []
        if train_lr:
            models_to_train.append('logistic_regression')
        if train_rf:
            models_to_train.append('random_forest')
        if train_if:
            models_to_train.append('isolation_forest')
        
        total_models = len(models_to_train)
        
        for i, model_name in enumerate(models_to_train):
            status_text.text(f"Training {model_name}...")
            
            try:
                # Create model
                if model_name == 'logistic_regression':
                    trainer.create_logistic_regression()
                elif model_name == 'random_forest':
                    trainer.create_random_forest(
                        n_estimators=rf_n_estimators,
                        max_depth=rf_max_depth
                    )
                elif model_name == 'isolation_forest':
                    trainer.create_isolation_forest()
                
                # Train
                if model_name == 'isolation_forest':
                    trainer.train_model(model_name, st.session_state.X_train, st.session_state.y_train)
                else:
                    trainer.train_model(
                        model_name,
                        st.session_state.X_train,
                        st.session_state.y_train,
                        st.session_state.X_test,
                        st.session_state.y_test
                    )
                
                # Evaluate
                if model_name != 'isolation_forest':
                    y_pred = trainer.predict(model_name, st.session_state.X_test)
                    y_proba = trainer.predict_proba(model_name, st.session_state.X_test)
                    
                    results = evaluator.evaluate_model(
                        model_name,
                        st.session_state.y_test,
                        y_pred,
                        y_proba
                    )
                    
                    st.session_state.models_trained[model_name] = trainer.models[model_name]
                    st.session_state.evaluation_results[model_name] = results
                
                progress_bar.progress((i + 1) / total_models)
                
            except Exception as e:
                st.error(f"Error training {model_name}: {e}")
        
        status_text.text("✅ Training complete!")
        st.success(f"✅ Successfully trained {len(models_to_train)} model(s)")
        st.rerun()
    
    # Display training results
    if st.session_state.models_trained:
        st.markdown("### Training Results")
        
        for model_name, results in st.session_state.evaluation_results.items():
            with st.expander(f"📊 {model_name.replace('_', ' ').title()} Results"):
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{results['accuracy']:.2%}")
                with col2:
                    st.metric("Precision", f"{results['precision']:.2%}")
                with col3:
                    st.metric("Recall", f"{results['recall']:.2%}")
                with col4:
                    st.metric("F1-Score", f"{results['f1']:.2%}")
                
                if 'roc_auc' in results:
                    st.metric("ROC-AUC", f"{results['roc_auc']:.4f}")
                if 'pr_auc' in results:
                    st.metric("PR-AUC", f"{results['pr_auc']:.4f}")


# ============================================================================
# PAGE: MODEL COMPARISON
# ============================================================================

def page_model_comparison():
    """Compare trained models."""
    st.markdown("## 📈 Model Comparison")
    
    if not st.session_state.evaluation_results:
        st.warning("Please train models first (Model Training page).")
        return
    
    evaluator = ModelEvaluator()
    evaluator.evaluation_results = st.session_state.evaluation_results
    
    comparison_df = evaluator.compare_models()
    
    # Metrics comparison table
    st.markdown("### Performance Metrics")
    st.dataframe(comparison_df, use_container_width=True)
    
    # Visual comparisons
    st.markdown("### Visual Comparison")
    
    metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    available_metrics = [m for m in metric_cols if m in comparison_df.columns]
    
    if available_metrics:
        fig = go.Figure()
        
        for metric in available_metrics:
            fig.add_trace(go.Bar(
                name=metric,
                x=comparison_df['Model'],
                y=comparison_df[metric],
                text=[f"{v:.2%}" for v in comparison_df[metric]],
                textposition='auto'
            ))
        
        fig.update_layout(
            barmode='group',
            title="Model Performance Comparison",
            yaxis_title="Score",
            yaxis_range=[0, 1]
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ROC curves
    if any('roc_curve' in r for r in st.session_state.evaluation_results.values()):
        st.markdown("### ROC Curves")
        
        fig = go.Figure()
        
        for model_name, results in st.session_state.evaluation_results.items():
            if 'roc_curve' in results:
                roc = results['roc_curve']
                fig.add_trace(go.Scatter(
                    x=roc['fpr'],
                    y=roc['tpr'],
                    name=f"{model_name} (AUC={results.get('roc_auc', 0):.3f})",
                    mode='lines'
                ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            name='Random',
            mode='lines',
            line=dict(dash='dash', color='gray')
        ))
        
        fig.update_layout(
            title="Receiver Operating Characteristic (ROC) Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrices
    st.markdown("### Confusion Matrices")
    
    cols = st.columns(len(st.session_state.evaluation_results))
    
    for i, (model_name, results) in enumerate(st.session_state.evaluation_results.items()):
        with cols[i]:
            st.markdown(f"**{model_name.replace('_', ' ').title()}**")
            
            cm = np.array(results['confusion_matrix'])
            
            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale='Blues',
                title=f"Confusion Matrix",
                labels={'x': 'Predicted', 'y': 'Actual'},
                x=['Normal', 'Attack'],
                y=['Normal', 'Attack']
            )
            st.plotly_chart(fig, use_container_width=True)
    
    # Error analysis
    st.markdown("### Error Analysis")
    
    error_data = []
    for model_name, results in st.session_state.evaluation_results.items():
        error_data.append({
            'Model': model_name,
            'False Positives': results['fp'],
            'False Negatives': results['fn'],
            'FP Rate': f"{results['false_positive_rate']:.2%}",
            'FN Rate': f"{results['false_negative_rate']:.2%}"
        })
    
    error_df = pd.DataFrame(error_data)
    st.dataframe(error_df, use_container_width=True)
    
    st.info("""
    **Interpretation:**
    - **False Positives**: Normal traffic incorrectly flagged as attack (causes alert fatigue)
    - **False Negatives**: Actual attacks missed by the model (security risk)
    - Balance depends on use case: security-critical systems prioritize recall (catch all attacks)
    """)


# ============================================================================
# PAGE: PREDICTION PLAYGROUND
# ============================================================================

def page_prediction_playground():
    """Interactive prediction interface."""
    st.markdown("## 🎯 Prediction Playground")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first (Model Training page).")
        return
    
    st.markdown("""
    Test model predictions on custom network traffic data. Enter feature values 
    to see how the model classifies the traffic.
    """)
    
    # Model selection
    model_name = st.selectbox(
        "Select Model",
        list(st.session_state.models_trained.keys()),
        format_func=lambda x: x.replace('_', ' ').title()
    )
    
    # Input method
    input_method = st.radio("Input Method", ["Manual Input", "CSV Upload", "Random Sample"])
    
    if input_method == "Manual Input":
        st.markdown("### Enter Network Traffic Features")
        
        # Create input fields for key features
        feature_values = {}
        
        cols = st.columns(3)
        key_features = ['dur', 'sbytes', 'dbytes', 'rate', 'spkts', 'dpkts',
                       'sttl', 'dttl', 'sload', 'dload', 'swin', 'dwin']
        
        for i, feat in enumerate(key_features):
            with cols[i % 3]:
                if feat in ['dur', 'sbytes', 'dbytes', 'rate', 'sload', 'dload']:
                    feature_values[feat] = st.number_input(
                        feat,
                        min_value=0.0,
                        value=100.0,
                        step=10.0,
                        key=f"manual_{feat}"
                    )
                else:
                    feature_values[feat] = st.number_input(
                        feat,
                        min_value=0,
                        value=50,
                        step=10,
                        key=f"manual_{feat}"
                    )
        
        if st.button("🔮 Predict", type="primary"):
            # Create feature vector
            # Note: This is simplified - full implementation would use the preprocessor
            st.info("Prediction requires full preprocessing pipeline. "
                   "Use CSV upload or random sample for complete predictions.")
    
    elif input_method == "CSV Upload":
        uploaded_file = st.file_uploader("Upload CSV with network traffic data", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.dataframe(df.head(), use_container_width=True)
                
                if st.button("🔮 Predict All", type="primary"):
                    st.info("Full prediction pipeline requires matching feature columns. "
                           "Ensure CSV has the same features as training data.")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
    
    elif input_method == "Random Sample":
        n_samples = st.slider("Number of samples", 1, 100, 10)
        
        if st.button("🔮 Predict Random Samples", type="primary"):
            if st.session_state.X_test is not None:
                # Get random samples from test set
                indices = np.random.choice(
                    len(st.session_state.X_test),
                    size=min(n_samples, len(st.session_state.X_test)),
                    replace=False
                )
                
                X_sample = st.session_state.X_test[indices]
                y_true = st.session_state.y_test[indices]
                
                model = st.session_state.models_trained[model_name]
                y_pred = model.predict(X_sample)
                
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_sample)
                    
                    results_df = pd.DataFrame({
                        'Sample': range(len(indices)),
                        'True Label': ['Normal' if y == 0 else 'Attack' for y in y_true],
                        'Predicted': ['Normal' if y == 0 else 'Attack' for y in y_pred],
                        'Confidence': [f"{max(p):.2%}" for p in y_proba],
                        'Correct': ['✅' if yt == yp else '❌' for yt, yp in zip(y_true, y_pred)]
                    })
                else:
                    results_df = pd.DataFrame({
                        'Sample': range(len(indices)),
                        'True Label': ['Normal' if y == 0 else 'Attack' for y in y_true],
                        'Predicted': ['Normal' if y == 0 else 'Attack' for y in y_pred],
                        'Correct': ['✅' if yt == yp else '❌' for yt, yp in zip(y_true, y_pred)]
                    })
                
                st.dataframe(results_df, use_container_width=True)
                
                accuracy = (y_true == y_pred).mean()
                st.metric("Accuracy on Sample", f"{accuracy:.2%}")


# ============================================================================
# PAGE: MODEL EXPLAINABILITY
# ============================================================================

def page_explainability():
    """Model explainability with feature importance and SHAP."""
    st.markdown("## 🧠 Model Explainability")
    
    if not st.session_state.models_trained:
        st.warning("Please train models first (Model Training page).")
        return
    
    st.markdown("""
    Understand how models make predictions. Feature importance shows which features 
    matter most overall, while SHAP explains individual predictions.
    
    ⚠️ **Important**: Explanations help understand model behavior, NOT confirm attacks.
    """)
    
    # Model selection
    model_name = st.selectbox(
        "Select Model to Explain",
        [m for m in st.session_state.models_trained.keys() if m != 'isolation_forest'],
        format_func=lambda x: x.replace('_', ' ').title()
    )
    
    model = st.session_state.models_trained[model_name]
    feature_names = st.session_state.feature_names
    
    # Global feature importance
    st.markdown("### Global Feature Importance")
    
    explainer = ModelExplainer(model, feature_names, model_type=model_name)
    importance = explainer.compute_global_importance()
    
    importance_df = explainer.get_feature_importance_df(top_n=20)
    
    fig = px.bar(
        importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title=f"Top 20 Important Features ({model_name.replace('_', ' ').title()})",
        sort_values=True
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
    # SHAP explanation
    if SHAP_AVAILABLE:
        st.markdown("### SHAP Analysis")
        st.info("SHAP (SHapley Additive exPlanations) shows how each feature contributes "
               "to individual predictions.")
        
        if st.button("Compute SHAP Values", type="primary"):
            with st.spinner("Computing SHAP values (this may take a moment)..."):
                explainer.initialize_shap(st.session_state.X_train)
                
                if explainer.shap_explainer is not None:
                    shap_values = explainer.compute_shap_values(
                        st.session_state.X_test,
                        max_samples=50
                    )
                    
                    if len(shap_values) > 0:
                        st.success("✅ SHAP values computed")
                        
                        # Show explanation for a sample
                        sample_idx = st.slider("Select Sample to Explain", 0, len(shap_values)-1, 0)
                        
                        explanation = explainer.explain_prediction(
                            st.session_state.X_test,
                            sample_index=sample_idx
                        )
                        
                        st.markdown(f"**Prediction**: {explanation['prediction_label']}")
                        
                        if 'probabilities' in explanation:
                            st.markdown(f"**Confidence**: "
                                      f"Normal: {explanation['probabilities']['Normal']:.2%}, "
                                      f"Attack: {explanation['probabilities']['Attack']:.2%}")
                        
                        if 'shap_contributions' in explanation:
                            st.markdown("**Top Contributing Features:**")
                            contrib_df = pd.DataFrame([
                                {'Feature': k, 'SHAP Value': v}
                                for k, v in list(explanation['shap_contributions'].items())[:10]
                            ])
                            
                            fig = px.bar(
                                contrib_df,
                                x='SHAP Value',
                                y='Feature',
                                orientation='h',
                                title="Feature Contributions to This Prediction"
                            )
                            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("SHAP is not available. Install with: `pip install shap`")
    
    # Explanation summary
    st.markdown("### Explanation Summary")
    st.markdown(explainer.get_explanation_summary())


# ============================================================================
# PAGE: TECHNICAL DOCUMENTATION
# ============================================================================

def page_documentation():
    """Technical documentation and methodology."""
    st.markdown("## 📚 Technical Documentation")
    
    st.markdown("""
    ### Methodology
    
    #### Data Preprocessing
    
    1. **Missing Values**: Numeric features filled with median, categorical with mode
    2. **Duplicates**: Removed to prevent data leakage
    3. **Encoding**: One-hot encoding for categorical variables
    4. **Scaling**: RobustScaler for numeric features (less sensitive to outliers)
    5. **Train/Test Split**: 80/20 stratified split to preserve class distribution
    
    **Data Leakage Prevention**: All transformations are fit ONLY on training data.
    
    #### Model Selection
    
    | Model | Why Selected | Strengths | Limitations |
    |-------|--------------|-----------|-------------|
    | Logistic Regression | Interpretable baseline | Fast, coefficients show feature effects | Linear decision boundary |
    | Random Forest | Captures complex patterns | Handles non-linearity, built-in feature importance | Less interpretable, can overfit |
    | Isolation Forest | Unsupervised anomaly detection | No labels needed, detects novel attacks | Higher false positive rate |
    
    #### Evaluation Metrics
    
    - **Accuracy**: Overall correctness (misleading for imbalanced data)
    - **Precision**: Of predicted attacks, how many were actual attacks?
    - **Recall**: Of actual attacks, how many did we catch?
    - **F1-Score**: Harmonic mean of precision and recall
    - **ROC-AUC**: Performance across all classification thresholds
    - **PR-AUC**: Better than ROC-AUC for highly imbalanced datasets
    
    #### Explainability Methods
    
    - **Feature Importance**: Global view of which features matter most
    - **SHAP**: Local explanations for individual predictions using game theory
    
    ### Limitations
    
    1. **Synthetic Sample Data**: The sample dataset is synthetic, not real network traffic
    2. **Simplified Features**: Not all 49 UNSW-NB15 features are used
    3. **Binary Classification**: Multi-class attack type classification not implemented
    4. **No Temporal Analysis**: Does not consider time-series patterns
    5. **Computational Constraints**: Optimized for 8GB RAM, limits model complexity
    
    ### Reproducibility
    
    All experiments use `random_state=42` for reproducibility. The complete pipeline 
    can be reproduced using:
    
    ```bash
    # Install dependencies
    pip install -r requirements.txt
    
    # Run the dashboard
    streamlit run app.py
    
    # Run training script
    python train.py
    ```
    
    ### References
    
    - UNSW-NB15 Dataset: https://research.unsw.edu.au/projects/unsw-nb15-dataset
    - Scikit-learn Documentation: https://scikit-learn.org/
    - SHAP Documentation: https://shap.readthedocs.io/
    """)
    
    # System information
    st.markdown("### System Information")
    
    info_data = {
        'Python Version': sys.version.split()[0],
        'Dataset Loaded': 'Yes' if st.session_state.dataset_loaded else 'No',
        'Models Trained': len(st.session_state.models_trained),
        'SHAP Available': 'Yes' if SHAP_AVAILABLE else 'No',
    }
    
    st.json(info_data)


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application entry point."""
    page = sidebar()
    
    if page == "📊 Overview":
        page_overview()
    elif page == "📁 Dataset Explorer":
        page_dataset_explorer()
    elif page == "🔍 Exploratory Data Analysis":
        page_eda()
    elif page == "🤖 Model Training":
        page_model_training()
    elif page == "📈 Model Comparison":
        page_model_comparison()
    elif page == "🎯 Prediction Playground":
        page_prediction_playground()
    elif page == "🧠 Model Explainability":
        page_explainability()
    elif page == "📚 Technical Documentation":
        page_documentation()


if __name__ == "__main__":
    main()
