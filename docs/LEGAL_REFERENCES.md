# Legal References — ThreatLens ML

Introductory and authoritative references for the legal/ethical framework of this project.
**This document is informational, not legal advice. The project claims no legal compliance or certification.**

---

## 1. EU AI Act — Regulation (EU) 2024/1689

- **Official text (EUR-Lex, FR):** https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32024R1689
- **Official text (EUR-Lex, EN):** https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R1689
- **ELI permalink:** https://eur-lex.europa.eu/eli/reg/2024/1689/oj
- **Introductory material:** Wikipedia, "Artificial Intelligence Act" — https://en.wikipedia.org/wiki/Artificial_Intelligence_Act

Key points relevant here (summary, verify against the official text):
- Entered into force **1 August 2024**; provisions apply progressively (roughly 6–36 months).
- **Risk-based approach:** prohibited practices (Art. 5), high-risk systems (Art. 6 + Annex III), limited-risk transparency obligations, minimal-risk.
- High-risk categories (Annex III) include certain biometric, critical-infrastructure, education, **employment/worker-management**, essential-services, law-enforcement, migration and justice uses.
- **Relevance to ThreatLens ML:** an educational intrusion-detection laboratory is not placed on the market as a regulated high-risk system. Uses such as **employee monitoring** or **law-enforcement profiling** could engage high-risk or prohibited rules — those uses are explicitly prohibited by this project (`docs/AI_GOVERNANCE.md`).

## 2. GDPR — Regulation (EU) 2016/679

- **Official text (EUR-Lex, FR):** https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32016R0679
- **Official text (EUR-Lex, EN):** https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0679
- **ELI permalink:** https://eur-lex.europa.eu/eli/reg/2016/679/oj
- **Introductory material:** Wikipedia, "General Data Protection Regulation" — https://en.wikipedia.org/wiki/General_Data_Protection_Regulation

Key principles (Article 5) relevant to network data:
- Lawfulness, fairness, transparency; purpose limitation; **data minimization**; accuracy; storage limitation; integrity & confidentiality.
- Lawful basis required (Art. 6); IP addresses and traffic metadata can be **personal data**.
- Security of processing (Art. 32); DPIA for high-risk processing (Art. 35); rules on transfers outside the EU/EEA (Chapter V).
- **Relevance:** this project uses a public research dataset or synthetic data, excludes identifiers from features, and runs locally with no external transfer — minimizing personal-data exposure by design.

## 3. UNSW-NB15 dataset

- **Official project page:** https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Citation:** N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," *2015 Military Communications and Information Systems Conference (MilCIS)*, IEEE, 2015, pp. 1–6, doi: 10.1109/MilCIS.2015.7348942.
- **Usage:** research/education under UNSW's terms; cite the dataset; comply with the license on the official page.

## 4. Other references

- scikit-learn: https://scikit-learn.org/
- SHAP: https://shap.readthedocs.io/ (Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 2017).
- Streamlit: https://streamlit.io/
- IBM Carbon Design System (visual inspiration): https://carbondesignsystem.com/

---

## Source-access note (honesty about this audit)

During the upgrade, the build machine could reach Wikipedia (used for introductory summaries) but **could not non-interactively fetch** the EUR-Lex pages or the UNSW dataset download (the UNSW research URL redirected to a staging page; EUR-Lex timed out). The EUR-Lex and UNSW links above are the **authoritative sources** and should be consulted directly; the summaries here are good-faith recollections of well-known provisions, not verbatim quotations. No legal compliance is asserted.
