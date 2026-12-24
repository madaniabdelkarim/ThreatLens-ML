# AI Governance — ThreatLens ML

**Status:** educational / research project. **No claim of legal compliance, conformity assessment, or production certification is made.**

This document defines how the project is intended to be used, how decisions are kept under human control, and which uses are explicitly out of scope.

---

## 1. Intended purpose

ThreatLens ML is a **teaching and portfolio laboratory** for explainable machine learning on network-traffic data (UNSW-NB15). It demonstrates:

- leakage-free preprocessing and honest evaluation,
- model explainability (SHAP) with stated limits,
- lightweight data-drift monitoring,
- transparent dataset provenance.

It is **not** a certified security product, not a production IDS, and not a tool for autonomous decision-making.

## 2. Human oversight (human-in-the-loop)

- Every model output is a **statistical estimate**, never a confirmed attack.
- The UI and API attach an explicit disclaimer to every prediction:
  *"Predictions are statistical estimates, NOT confirmed attacks. Human review is required before any security decision."*
- Any operational use of a score must be reviewed by a qualified analyst who can inspect the explanation (SHAP), the raw flow, and the model's known limitations before acting.
- **No automatic punitive decisions**: the system must never trigger blocking, sanctioning, disciplinary action, or access revocation on its own.

## 3. Prohibited uses

The project explicitly forbids and does not support:

1. **Employee or individual monitoring** — profiling people's behaviour, productivity, or communications.
2. **Automated punitive or adverse decisions** about individuals (employment, credit, access, discipline).
3. **Covert surveillance** or interception of traffic without a lawful basis and authorization.
4. **Unapproved external data transfer** — no telemetry, no cloud upload of datasets or predictions; everything runs locally.
5. Presenting **synthetic-data results as real-world performance**.

## 4. Transparency & explainability

- Model cards: each saved model ships a metadata sidecar (type, hyperparameters, library versions, seed, training timestamp, decision threshold, data provenance).
- Global importance and local SHAP explanations are provided, together with an explicit statement that **importance/SHAP are associations, not causation**, and that explanations describe the model, not the network.
- Limitations are documented in `docs/MODEL_LIMITATIONS.md` and surfaced in the UI.

## 5. Data minimization

- Identifier columns (source/destination IPs, ports, timestamps, row ids) are **excluded from model features** — the models learn traffic behaviour, not addresses.
- Only the features needed for the task are processed; no personal data is required for the demonstration (public research dataset or synthetic data).

## 6. Monitoring honesty

- The monitoring module detects **data drift** (input distribution change) only.
- It does **not** claim to detect **concept drift** (change in P(y|X)) — that requires ground-truth labels on new data, which this project does not assume.
- Drift alerts are an early-warning signal, not proof of performance degradation.

## 7. Risk context (EU AI Act)

Regulation (EU) 2024/1689 (AI Act) takes a risk-based approach. This educational project is not placed on the market or put into service as an AI system in a regulated high-risk category. **However**, uses such as employee monitoring or law-enforcement profiling could fall into high-risk or prohibited categories (Annex III / Article 5). Those uses are explicitly prohibited here (Section 3). See `docs/LEGAL_REFERENCES.md`.

## 8. Accountability

- Experiments are reproducible (`python train.py`, fixed seeds, recorded config + git commit + dataset SHA-256).
- Tests (including dedicated leakage tests) run in CI before changes are merged.
- The repository preserves history; upgrades happen on branches with a backup, never by force-push.

---

*This governance framework is a good-faith engineering practice for an educational project. It is not legal advice and does not assert regulatory compliance.*
