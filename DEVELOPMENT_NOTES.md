# Development Notes — ThreatLens ML

This document explains the Data Science and Machine Learning concepts used in each module. It's designed as a learning resource for understanding the methodology behind the project.

---

## Table of Contents

1. [Data Loading (src/data/loader.py)](#1-data-loading)
2. [Preprocessing (src/preprocessing/preprocessor.py)](#2-preprocessing)
3. [Feature Engineering (src/features/feature_engineering.py)](#3-feature-engineering)
4. [Model Training (src/models/trainer.py)](#4-model-training)
5. [Evaluation (src/evaluation/metrics.py)](#5-evaluation)
6. [Explainability (src/explainability/explainer.py)](#6-explainability)
7. [Key ML Concepts](#7-key-ml-concepts)

---

## 1. Data Loading

**File**: `src/data/loader.py`

### What it does
Loads the UNSW-NB15 dataset from CSV, validates its structure, and provides inspection tools.

### Key Concepts

#### Dataset Validation
Before any analysis, we validate:
- **Shape**: How many rows and columns?
- **Data types**: Are numeric columns actually numeric?
- **Missing values**: How much data is missing per column?
- **Duplicates**: Are there identical rows?
- **Class balance**: What's the ratio of Normal to Attack?

#### Why This Matters
- Garbage in, garbage out: Bad data leads to bad models
- Understanding the dataset helps choose appropriate preprocessing
- Class imbalance affects model selection and evaluation

#### Synthetic Data Generator
The `create_sample_dataset()` function generates synthetic data for testing. **Important**: This is NOT real network traffic — it's for pipeline verification only.

---

## 2. Preprocessing

**File**: `src/preprocessing/preprocessor.py`

### What it does
Cleans and transforms raw data into a format suitable for ML models.

### Key Concepts

#### Missing Value Imputation
- **Numeric features**: Fill with **median** (not mean) because median is robust to outliers
- **Categorical features**: Fill with **mode** (most frequent value)
- **Why not drop rows?**: We'd lose too much data, especially with many features

#### Categorical Encoding
- **One-Hot Encoding**: Converts categories like `proto=tcp` into binary columns `proto_tcp=1, proto_udp=0`
- **Why?**: ML models need numeric input, not text
- **handle_unknown='ignore'**: Handles new categories in test data gracefully

#### Feature Scaling
- **RobustScaler**: Uses median and IQR (Interquartile Range) instead of mean and std
- **Why RobustScaler?**: Network traffic data has extreme outliers (e.g., very large flows). StandardScaler would be heavily influenced by these outliers.
- **Formula**: `X_scaled = (X - median) / IQR`

#### Train/Test Splitting
- **Stratified split**: Preserves class distribution in both sets
- **80/20 ratio**: Standard split for training and evaluation
- **Random state=42**: Ensures reproducibility

#### Data Leakage Prevention ⚠️
**This is critical!** Data leakage occurs when information from the test set influences training.

**How we prevent it:**
1. Split data FIRST (before any preprocessing)
2. Fit preprocessing ONLY on training data
3. Transform test data using training statistics
4. Never peek at test labels during training

```python
# ❌ WRONG: Leakage
scaler.fit(X_all)  # Uses test data statistics!
X_train, X_test = split(X_all)

# ✅ CORRECT: No leakage
X_train, X_test = split(X_all)
scaler.fit(X_train)  # Only training data
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Uses training statistics
```

---

## 3. Feature Engineering

**File**: `src/features/feature_engineering.py`

### What it does
Analyzes which features are most important and creates derived features.

### Key Concepts

#### Feature Importance (Model-Based)
- **Random Forest importance**: Measures how much each feature reduces impurity (Gini) across all trees
- **Range**: 0 to 1, higher = more important
- **Limitation**: Doesn't show direction of effect (positive or negative correlation)

#### Mutual Information
- Measures how much knowing a feature reduces uncertainty about the target
- Captures non-linear relationships (unlike correlation)
- Range: 0 to infinity, higher = more informative

#### Feature Groups
We organize features by domain knowledge:
- **Flow duration**: `dur` — How long the connection lasted
- **Byte counts**: `sbytes`, `dbytes` — Data volume
- **Packet counts**: `spkts`, `dpkts` — Number of packets
- **Transfer rates**: `rate`, `sload`, `dload` — Speed of transfer
- **Connection stats**: `ct_*` — Repeated connection patterns

#### Derived Features
We create new features from existing ones:
- `byte_ratio = sbytes / (sbytes + dbytes)` — Direction of data flow
- `pkt_ratio = spkts / (spkts + dpkts)` — Packet direction
- `bytes_per_pkt = sbytes / spkts` — Average packet size

**Why?**: These capture patterns that individual features might miss.

---

## 4. Model Training

**File**: `src/models/trainer.py`

### What it does
Trains three different ML models for intrusion detection.

### Model 1: Logistic Regression

**Type**: Linear classifier

**How it works**:
- Computes a linear combination of features: `z = w₁x₁ + w₂x₂ + ... + b`
- Applies sigmoid function: `P(attack) = 1 / (1 + e^(-z))`
- Predicts attack if P(attack) > 0.5

**Why selected**:
- ✅ Interpretable: Coefficients show feature effects
- ✅ Fast: Trains in seconds
- ✅ Baseline: Simple model to compare against
- ❌ Limitation: Can only learn linear decision boundaries

**Key parameters**:
- `C`: Regularization strength (higher = less regularization)
- `class_weight='balanced'`: Automatically adjusts for class imbalance
- `max_iter=1000`: Maximum optimization iterations

### Model 2: Random Forest

**Type**: Ensemble of decision trees

**How it works**:
- Builds 100 decision trees, each on a random subset of data and features
- Each tree votes for a class
- Final prediction = majority vote

**Why selected**:
- ✅ Captures non-linear patterns
- ✅ Handles feature interactions automatically
- ✅ Built-in feature importance
- ✅ Robust to outliers and noisy features
- ❌ Limitation: Less interpretable, can overfit with too many trees

**Key parameters**:
- `n_estimators=100`: Number of trees
- `max_depth=15`: Maximum tree depth (prevents overfitting)
- `min_samples_split=5`: Minimum samples to split a node
- `class_weight='balanced'`: Handles class imbalance

### Model 3: Isolation Forest

**Type**: Unsupervised anomaly detection

**How it works**:
- Randomly selects a feature and a split value
- Isolates each point by building random trees
- Anomalies are isolated faster (fewer splits needed)
- Shorter path length = more anomalous

**Why selected**:
- ✅ No labels needed (unsupervised)
- ✅ Can detect novel/unknown attacks
- ✅ Fast and memory efficient
- ❌ Limitation: Higher false positive rate

**Key parameters**:
- `contamination=0.3`: Expected proportion of anomalies
- `n_estimators=100`: Number of isolation trees

### Cross-Validation

**What is it?**: Technique to estimate model performance on unseen data.

**How it works (k-fold)**:
1. Split data into k folds (e.g., 5)
2. Train on k-1 folds, test on 1 fold
3. Repeat k times, each fold used once as test
4. Average the k scores

**Why?**: 
- More robust than single train/test split
- Uses all data for both training and validation
- Reduces variance in performance estimates

**Computational cost**: k times slower than single training. We use k=5 as a balance.

---

## 5. Evaluation

**File**: `src/evaluation/metrics.py`

### What it does
Computes comprehensive metrics to evaluate model performance.

### Why Not Just Accuracy?

**Accuracy** = (TP + TN) / (TP + TN + FP + FN)

**Problem**: With imbalanced data (e.g., 95% normal, 5% attack), a model that always predicts "Normal" gets 95% accuracy but catches 0 attacks!

### Metrics We Use

#### Precision
**Formula**: TP / (TP + FP)

**Meaning**: Of all predicted attacks, how many were actual attacks?

**When it matters**: When false alarms are costly (alert fatigue)

#### Recall (Sensitivity)
**Formula**: TP / (TP + FN)

**Meaning**: Of all actual attacks, how many did we catch?

**When it matters**: When missing attacks is critical (security systems)

#### F1-Score
**Formula**: 2 × (Precision × Recall) / (Precision + Recall)

**Meaning**: Harmonic mean of precision and recall

**When to use**: When you need balance between precision and recall

#### ROC-AUC (Receiver Operating Characteristic - Area Under Curve)
**What it measures**: Model's ability to distinguish between classes across all thresholds

**Range**: 0.5 (random) to 1.0 (perfect)

**Why useful**: Threshold-independent, works well for balanced datasets

#### PR-AUC (Precision-Recall - Area Under Curve)
**What it measures**: Precision-recall tradeoff across all thresholds

**Why better than ROC-AUC for imbalanced data**: ROC-AUC can be overly optimistic when negative class dominates. PR-AUC focuses on the minority class.

### Confusion Matrix

```
                Predicted
              Normal  Attack
Actual Normal   TN      FP
        Attack  FN      TP
```

- **TP (True Positive)**: Correctly detected attack
- **TN (True Negative)**: Correctly identified normal
- **FP (False Positive)**: Normal flagged as attack (false alarm)
- **FN (False Negative)**: Attack missed (security risk)

### False Positive vs False Negative Analysis

**False Positives (FP)**:
- Normal traffic flagged as attack
- Causes: Alert fatigue, wasted investigation time
- Acceptable when: Security is critical, can tolerate false alarms

**False Negatives (FN)**:
- Actual attacks missed
- Causes: Security breach, data loss
- Acceptable when: False alarms are very costly

**Tradeoff**: You can't minimize both simultaneously. Lowering the threshold increases recall (catches more attacks) but decreases precision (more false alarms).

---

## 6. Explainability

**File**: `src/explainability/explainer.py`

### What it does
Explains model predictions using feature importance and SHAP.

### Feature Importance (Global)

**What it shows**: Which features matter most overall

**How it's computed**:
- **Random Forest**: Average decrease in Gini impurity when splitting on that feature
- **Logistic Regression**: Absolute value of coefficients

**Limitations**:
- Doesn't show direction (positive or negative effect)
- Doesn't explain individual predictions
- Can be biased toward high-cardinality features

### SHAP (SHapley Additive exPlanations)

**What it is**: Game-theoretic approach to explain individual predictions

**Core idea**: From cooperative game theory. Each feature is a "player" and the prediction is the "payout". SHAP values show how much each feature contributed to the payout.

**Properties**:
- **Local accuracy**: Sum of SHAP values = model prediction
- **Missingness**: Missing features have SHAP value = 0
- **Consistency**: If a feature's contribution increases, its SHAP value doesn't decrease

**How it works**:
1. For each feature, compute its marginal contribution across all possible feature combinations
2. Average these contributions (weighted by combination probability)
3. Result: SHAP value for each feature-sample pair

**Interpretation**:
- Positive SHAP value: Feature pushes prediction toward "Attack"
- Negative SHAP value: Feature pushes prediction toward "Normal"
- Magnitude: How strong the effect is

**Computational cost**: 
- **TreeExplainer**: Fast for tree models (Random Forest)
- **KernelExplainer**: Slow for other models (requires many model evaluations)

### Limitations of Explanations

1. **Correlation ≠ Causation**: SHAP shows association, not causation
2. **Training data dependent**: Explanations are based on training patterns
3. **Feature interactions**: SHAP values assume features are independent (not always true)
4. **Not confirmation**: Explanations help understand the model, NOT confirm attacks

---

## 7. Key ML Concepts

### Overfitting

**What is it?**: Model learns training data too well, including noise and patterns that don't generalize.

**Symptoms**:
- High training accuracy, low test accuracy
- Large gap between train and validation performance

**How to detect**:
- Compare train vs test scores
- Use cross-validation
- Learning curves (plot performance vs training set size)

**How to prevent**:
- Regularization (L1/L2 for linear models)
- Limit model complexity (max_depth for trees)
- More training data
- Early stopping
- Dropout (for neural networks)

### Class Imbalance

**What is it?**: When one class has significantly more samples than another.

**Problem**: Models tend to predict the majority class, ignoring the minority.

**Solutions**:
1. **Resampling**:
   - Oversample minority class (SMOTE)
   - Undersample majority class
2. **Class weights**: Penalize mistakes on minority class more
3. **Anomaly detection**: Treat minority class as anomalies
4. **Better metrics**: Use F1, PR-AUC instead of accuracy

**In our project**: We use `class_weight='balanced'` which automatically adjusts weights inversely proportional to class frequencies.

### Data Leakage

**What is it?**: When information from outside the training set influences model training.

**Types**:
1. **Target leakage**: Feature contains information about the target that won't be available at prediction time
2. **Train-test contamination**: Preprocessing uses test data statistics

**Examples**:
- Scaling before splitting (uses test data mean/std)
- Including future information as features
- Duplicate samples in both train and test

**How to prevent**:
- Split data FIRST, then preprocess
- Use pipelines (fit on train, transform test)
- Careful feature selection (no future information)
- Remove duplicates before splitting

### Distribution Shift

**Why models fail on unseen traffic**:
1. **Concept drift**: Attack patterns change over time
2. **Covariate shift**: Network traffic characteristics change
3. **Novel attacks**: New attack types not in training data
4. **Environment change**: Different network infrastructure

**Mitigation**:
- Regular model retraining
- Monitor performance in production
- Use ensemble methods
- Collect diverse training data
- Test on multiple datasets

---

## Summary

This project demonstrates a complete ML pipeline with:

✅ **Proper data handling**: Validation, cleaning, leakage prevention  
✅ **Multiple models**: Linear, ensemble, unsupervised  
✅ **Rigorous evaluation**: Beyond accuracy, using appropriate metrics  
✅ **Explainability**: Understanding model decisions  
✅ **Reproducibility**: Fixed seeds, documented methodology  
✅ **Software engineering**: Modular code, tests, documentation  

The key takeaway: **ML is not just about training models — it's about building reliable, interpretable, and maintainable systems that solve real problems.**

---

**Last updated**: December 2026  
**Author**: MSc Cybersecurity & Data Science Student
