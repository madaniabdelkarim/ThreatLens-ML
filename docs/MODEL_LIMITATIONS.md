# Model Limitations — ThreatLens ML

Read this before interpreting any metric or prediction. **Predictions are statistical estimates, not confirmed attacks.**

---

## 1. Data limitations

- **Synthetic by default.** The bundled sample and default experiment use generated data (generator v2). Its metrics demonstrate the pipeline; they are **not** real-world detection performance. Real UNSW-NB15 results will differ.
- **UNSW-NB15 is from 2015.** Attack techniques, protocols and traffic mixes have evolved. A model trained on it faces **concept drift** on modern networks; performance on today's traffic is not guaranteed.
- **Binary task only.** Normal vs Attack. The nine attack families are present as `attack_cat` but the models do **not** perform multi-class attack attribution.
- **Feature subset.** Only the columns present in the loaded data are used; identifiers (IPs, ports, timestamps) are deliberately excluded. On the sample, fewer than the full 49 raw features are available.
- **Label noise.** The synthetic generator injects ~2% wrong labels to mimic ambiguous flows; this caps achievable accuracy and is intentional.

## 2. Methodological limitations

- **No temporal modeling.** Flows are treated as independent rows; time-series / sequence patterns are ignored.
- **Class imbalance.** Handled with `class_weight='balanced'` and PR-AUC, but extreme real-world imbalance (≪1% attacks) is not represented by the 30% synthetic ratio.
- **Threshold transferability.** Decision thresholds are selected on the validation split of the *current* data distribution. They may not transfer to a different network or prevalence.
- **Isolation Forest** is an unsupervised novelty detector fit on normal traffic; it has a higher false-positive rate and its `contamination` setting is an assumption, not a measurement.
- **Batch only.** No streaming/real-time inference pipeline.

## 3. Explainability limitations

- **Association ≠ causation.** Feature importance and SHAP values describe what the *model* relied on, not what *caused* an attack.
- **SHAP explains the model, not the network.** A confidently explained prediction can still be wrong.
- **Computational caps.** SHAP is computed on a limited sample (TreeExplainer for RF, exact LinearExplainer for LR); model-agnostic KernelExplainer is avoided on CPU-only hardware.
- **Correlated features.** SHAP attributions can be split among correlated features; read them as a group, not in isolation.

## 4. Monitoring limitations

- Detects **data drift** (input distribution change) via PSI/KS/missing-rate only.
- Does **not** detect **concept drift** without ground-truth labels on new data.
- Drift alerts are an early-warning proxy, **not** proof of performance degradation.

## 5. Engineering / deployment limitations

- **CPU-only, ~8 GB RAM** target; model complexity and sample sizes are bounded accordingly.
- **Not production-hardened:** no authentication, rate limiting, HA, or adversarial-robustness testing in the optional API.
- **No legal compliance or certification** is claimed (see `docs/LEGAL_REFERENCES.md`).
- **Human review required** before any security decision; no automatic punitive actions; no employee monitoring.

## 6. What would strengthen the project

- Evaluate on the **real** UNSW-NB15 training/testing sets and report those numbers separately.
- Cross-dataset / temporal validation to probe generalization and drift.
- Multi-class attack attribution; calibrated probabilities; cost-sensitive thresholds.
- Adversarial robustness and evasion testing; streaming inference; authenticated, monitored deployment.

---

*Stating limitations plainly is a feature, not a weakness: it is what makes the project defensible in a technical interview.*
