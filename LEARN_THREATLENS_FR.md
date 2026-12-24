# 🇫🇷 Apprendre ThreatLens ML — Guide du débutant

> Objectif : comprendre le projet **assez profondément pour le défendre en entretien technique**.
> Français simple, termes techniques en anglais. Chaque section se termine par l'essentiel à retenir.

---

## Table des matières

1. [C'est quoi la détection d'intrusion réseau ?](#1-cest-quoi-la-détection-dintrusion-réseau)
2. [Le dataset UNSW-NB15](#2-le-dataset-unsw-nb15)
3. [Ce que représente chaque feature](#3-ce-que-représente-chaque-feature)
4. [Le preprocessing (prétraitement)](#4-le-preprocessing-prétraitement)
5. [Pourquoi le split est crucial](#5-pourquoi-le-split-est-crucial)
6. [Éviter le data leakage](#6-éviter-le-data-leakage)
7. [Logistic Regression](#7-logistic-regression)
8. [Random Forest](#8-random-forest)
9. [Isolation Forest](#9-isolation-forest)
10. [Pourquoi comparer les modèles](#10-pourquoi-comparer-les-modèles)
11. [Precision, Recall, F1](#11-precision-recall-f1)
12. [ROC-AUC et PR-AUC](#12-roc-auc-et-pr-auc)
13. [SHAP : expliquer les prédictions](#13-shap--expliquer-les-prédictions)
14. [Data drift](#14-data-drift)
15. [Modifier un modèle / ajouter une feature](#15-modifier-un-modèle--ajouter-une-feature)
16. [Interpréter une prédiction incorrecte](#16-interpréter-une-prédiction-incorrecte)
17. [Questions d'entretien (avec réponses)](#17-questions-dentretien-avec-réponses)
18. [Lancer le projet pas à pas](#18-lancer-le-projet-pas-à-pas)

---

## 1. C'est quoi la détection d'intrusion réseau ?

Un **Network Intrusion Detection System (NIDS)** surveille le trafic d'un réseau pour repérer
des activités malveillantes : scans de ports, déni de service (DoS), exploits, backdoors, etc.

Deux grandes approches :
- **Signature-based** : on compare le trafic à des motifs d'attaques connus (comme un antivirus).
  Efficace contre le connu, aveugle face au nouveau.
- **Anomaly-based / ML** : on apprend à quoi ressemble le trafic *normal*, puis on signale ce qui
  s'en écarte. Peut détecter du nouveau, mais génère plus de **false positives**.

ThreatLens ML est une approche **Machine Learning supervisée + non supervisée** :
- supervisé (Logistic Regression, Random Forest) : on apprend à partir d'exemples **étiquetés**
  (Normal / Attack) ;
- non supervisé (Isolation Forest) : on apprend la structure du trafic normal sans étiquettes d'attaque.

**À retenir :** un modèle ML donne une **estimation statistique**, pas une preuve. Un analyste
humain doit toujours valider avant d'agir.

---

## 2. Le dataset UNSW-NB15

**UNSW-NB15** est un dataset public créé par l'**Australian Centre for Cyber Security (ACCS)**
à UNSW Canberra. Il contient du trafic réseau **normal** et **9 familles d'attaques** :
Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms.

- Chaque ligne = un **flow** (une connexion réseau résumée par des statistiques).
- Cible binaire : `label` = 0 (Normal) ou 1 (Attack).
- `attack_cat` donne la famille d'attaque (ou "Normal").

Deux formats officiels :
- **Raw** (`UNSW-NB15_1.csv`…`_4.csv`) : 49 colonnes, noms capitalisés, ports parfois en hexadécimal.
- **Processed** (`UNSW_NB15_training-set.csv` / `testing-set.csv`) : 45 colonnes, noms en minuscules.

⚠️ **Important :** le projet inclut un **échantillon synthétique** (généré, pas du vrai trafic).
Les chiffres obtenus dessus montrent que le pipeline fonctionne — **pas** la performance réelle.
Sur le vrai dataset, les résultats seraient différents et doivent être rapportés séparément.

**À retenir :** UNSW-NB15 = flows étiquetés, 9 attaques, cible binaire. Toujours distinguer
données **synthétiques** et **réelles**.

---

## 3. Ce que représente chaque feature

Les features décrivent un flow. Les principales :

| Feature | Signification | Pourquoi c'est utile |
|---|---|---|
| `dur` | Durée du flow (secondes) | Les attaques ont souvent des durées atypiques |
| `sbytes` / `dbytes` | Octets envoyés par la source / destination | Volume de données ; un DoS saturera la source |
| `spkts` / `dpkts` | Nombre de paquets source / destination | Un scan envoie beaucoup de petits paquets |
| `rate` | Paquets par seconde | Débit ; les DoS ont un rate élevé |
| `sload` / `dload` | Bits par seconde (source / dest) | Charge réseau |
| `sttl` / `dttl` | Time-To-Live des paquets | Valeurs inhabituelles = signature d'attaque |
| `swin` / `dwin` | Taille de fenêtre TCP | Contrôle de flux TCP |
| `smean` / `dmean` | Taille moyenne des paquets | Paquets minuscules = scan possible |
| `sjit` / `djit` | Jitter (variation de délai) | Irrégularité temporelle |
| `ct_srv_src`, `ct_dst_ltm`, … | Compteurs de connexions récentes | Beaucoup de connexions = scan / brute force |
| `proto` | Protocole (tcp, udp, icmp…) | Certaines attaques préfèrent un protocole |
| `state` | État de la connexion (FIN, CON, INT…) | États anormaux = activité suspecte |
| `trans_depth`, `response_body_len` | Profondeur HTTP, taille de réponse | Lié aux attaques web |

Le projet **exclut** les identifiants (`srcip`, `dstip`, `sport`, `dsport`, timestamps) :
un modèle qui mémorise des adresses IP n'apprend pas un comportement généralisable.

**Features dérivées** (calculées par ligne, sans fuite) :
- `byte_ratio = sbytes / (sbytes + dbytes)` → direction du volume ;
- `pkt_ratio = spkts / (spkts + dpkts)` → direction des paquets ;
- `bytes_per_pkt = sbytes / spkts` → taille moyenne de paquet source ;
- `dur_per_pkt = dur / spkts` → temps par paquet.

**À retenir :** chaque feature est une statistique du flow. Les `ct_*` (compteurs de connexions)
et le débit sont souvent très discriminants pour les scans et DoS.

---

## 4. Le preprocessing (prétraitement)

Les modèles ML ont besoin de nombres propres. Étapes :

1. **Valeurs manquantes (imputation)** :
   - numériques → **médiane** (robuste aux outliers, contrairement à la moyenne) ;
   - catégorielles → **mode** (valeur la plus fréquente).
2. **Encodage catégoriel** : `OneHotEncoder` transforme `proto=tcp` en colonnes binaires
   `proto_tcp=1, proto_udp=0, …`. `handle_unknown='ignore'` gère une catégorie jamais vue.
3. **Scaling** : `RobustScaler` = `(x - médiane) / IQR`. Robuste aux valeurs extrêmes
   (le trafic réseau a de gros outliers).
4. **Doublons** : supprimés **avant** le split (évite qu'une ligne identique soit en train et test).

Tout cela est dans un **`ColumnTransformer`** (pipeline scikit-learn) :
```python
numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler())])
categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))])
preprocessor = ColumnTransformer([("num", numeric, num_cols),
                                  ("cat", categorical, cat_cols)])
```

**À retenir :** imputation médiane/mode, one-hot, RobustScaler. Le `ColumnTransformer` est
**fit uniquement sur le train**.

---

## 5. Pourquoi le split est crucial

On sépare les données en **trois** ensembles stratifiés (même proportion de classes) :

| Ensemble | Part | Rôle |
|---|---|---|
| **Train** | 60 % | Apprendre les paramètres du modèle **et** du preprocessing |
| **Validation** | 20 % | Choisir le **seuil de décision** et surveiller l'overfitting |
| **Test** | 20 % | Évaluer **une seule fois**, à la fin, pour le chiffre final |

- **Stratifié** : chaque ensemble garde le ratio Normal/Attack (important si déséquilibré).
- Si on utilise le test pour régler le modèle, le chiffre final est **optimiste et faux** :
  le modèle a « vu » le test indirectement.

```python
train_val, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
train, val = train_test_split(train_val, test_size=0.25, stratify=train_val.label, random_state=42)
```

**À retenir :** train = apprendre, validation = régler, test = juger une seule fois.

---

## 6. Éviter le data leakage

Le **data leakage** = de l'information du test « fuite » dans l'entraînement. Le modèle semble
excellent mais s'effondre en production.

**Erreur classique (l'ancien code faisait ça !) :**
```python
# ❌ FAUX : imputer sur TOUT le dataset AVANT le split
df = imputer.fit_transform(df)   # la médiane utilise aussi le test !
train, test = split(df)
```
La médiane globale contient de l'info du test → fuite.

**Correct :**
```python
# ✅ Split d'abord, puis fit UNIQUEMENT sur le train
train, val, test = split(df)
preprocessor.fit(train[features])      # statistiques du train seulement
X_train = preprocessor.transform(train[features])
X_test  = preprocessor.transform(test[features])   # applique les stats du train
```

Le projet a des **tests dédiés** (`tests/test_leakage.py`) qui vérifient que :
- la médiane d'imputation = médiane du **train** (pas globale) ;
- modifier le test ne change **jamais** la transformation du train ;
- une catégorie inconnue → vecteur one-hot nul ;
- `label`, `attack_cat`, IP, ports n'entrent **jamais** dans les features.

**À retenir :** **split first, fit on train only**. C'est LA question piège d'entretien.

---

## 7. Logistic Regression

**Classifieur linéaire.** Il calcule un score linéaire puis le passe dans une sigmoïde :

```
z = w₁x₁ + w₂x₂ + … + b
P(attack) = 1 / (1 + e^(−z))
```
Si `P(attack) ≥ seuil` (0.5 par défaut) → Attack.

- **Avantages** : rapide, **interprétable** (le coefficient `wᵢ` indique l'effet de la feature),
  excellent **baseline**.
- **Limite** : frontière de décision **linéaire** ; ne capture pas les interactions complexes.
- `class_weight='balanced'` : pondère les classes pour gérer le déséquilibre.
- `alpha` (= 1/C) : régularisation. Grand `alpha` = plus régularisé (moins d'overfitting).
  (scikit-learn ≥ 1.10 utilise `alpha`, l'ancien `C` est déprécié.)

**À retenir :** baseline linéaire interprétable ; coefficients = effet des features.

---

## 8. Random Forest

**Ensemble d'arbres de décision.** Chaque arbre est entraîné sur un échantillon aléatoire des
données (bootstrap) et un sous-ensemble de features. La prédiction finale = **vote majoritaire**.

- **Avantages** : capture le **non-linéaire** et les interactions ; robuste aux outliers ;
  fournit une **feature importance** (baisse d'impureté Gini).
- **Limite** : moins interprétable qu'une LR ; peut overfitter si trop profond.
- Paramètres clés : `n_estimators` (nb d'arbres), `max_depth`, `min_samples_leaf`,
  `class_weight='balanced'`.

**À retenir :** beaucoup d'arbres qui votent ; puissant et robuste ; importance intégrée.

---

## 9. Isolation Forest

**Détection d'anomalies non supervisée.** Idée : une anomalie est **rare et différente**, donc
elle est **isolée plus vite** par des coupures aléatoires.

- On construit des arbres en choisissant au hasard une feature et une valeur de coupure.
- Un point anormal a un **chemin court** (peu de coupures pour l'isoler) → score d'anomalie élevé.
- Pas besoin d'étiquettes d'attaque. Dans le projet, on l'entraîne **sur le trafic normal uniquement**.
- `contamination` : proportion attendue d'anomalies (une hypothèse, pas une mesure).

**Avantages** : détecte du **nouveau**, rapide, économe en mémoire.
**Limite** : plus de **false positives** ; ne « connaît » pas les attaques.

**À retenir :** isole les points rares ; non supervisé ; complémentaire des modèles supervisés.

---

## 10. Pourquoi comparer les modèles

Aucun modèle n'est meilleur partout. Comparer sur le **même test set** avec les **mêmes métriques** :
- montre le compromis **interprétabilité vs performance** (LR vs RF) ;
- montre l'apport du **non supervisé** (IF) face au supervisé ;
- contextualise avec des **baselines** (majorité, aléatoire stratifié) : si un modèle ne bat pas
  la baseline, il n'a rien appris ;
- les **intervalles de confiance** (bootstrap) disent si la différence est réelle ou du bruit.

**À retenir :** comparer = comprendre les compromis, pas juste chercher le plus gros chiffre.

---

## 11. Precision, Recall, F1

Avec la **confusion matrix** : TP (attaque bien détectée), TN (normal bien vu),
FP (normal vu comme attaque = fausse alerte), FN (attaque ratée).

- **Precision = TP / (TP + FP)** : parmi les alertes, combien sont vraies ?
  Basse precision → **alert fatigue** (l'analyste croule sous les fausses alertes).
- **Recall = TP / (TP + FN)** : parmi les vraies attaques, combien détectées ?
  Basse recall → **brèches de sécurité** (attaques ratées).
- **F1 = 2·(P·R)/(P+R)** : moyenne harmonique, équilibre precision/recall.
- **Accuracy** = (TP+TN)/total : **trompeuse si déséquilibré** (95 % normal → « toujours Normal »
  donne 95 % d'accuracy mais 0 attaque détectée).

**Compromis :** baisser le seuil ↑ recall mais ↓ precision. On choisit le seuil sur la
**validation** selon le coût métier (rater une attaque vs fausse alerte).

**À retenir :** precision = qualité des alertes ; recall = couverture des attaques ; F1 = équilibre.

---

## 12. ROC-AUC et PR-AUC

- **ROC-AUC** : aire sous la courbe TPR (recall) vs FPR, à tous les seuils.
  0.5 = aléatoire, 1.0 = parfait. Mesure la capacité de **classement**.
  Peut être **optimiste** quand les négatifs dominent.
- **PR-AUC** : aire sous la courbe Precision vs Recall. Plus **honnête en déséquilibré** ;
  la baseline = prévalence de la classe positive (pas 0.5).

Pour un IDS où les attaques sont rares, **PR-AUC est la métrique reine**.

**À retenir :** ROC-AUC = classement global ; PR-AUC = référence quand la classe positive est rare.

---

## 13. SHAP : expliquer les prédictions

**SHAP (SHapley Additive exPlanations)** vient de la théorie des jeux. Chaque feature est un
« joueur » ; la prédiction est le « gain ». SHAP calcule la contribution de chaque feature.

- Chaque prédiction part d'une **base value** (sortie moyenne du modèle).
- Chaque feature pousse vers **Attack** (SHAP positif, rouge) ou **Normal** (négatif, bleu).
- **Additivité** : base + Σ SHAP = sortie du modèle (vérifié dans le projet).
- **Global** : moyenne des |SHAP| = importance globale. **Local** : waterfall d'une prédiction.

Outils : `TreeExplainer` (rapide pour RF), `LinearExplainer` (exact pour LR).
`KernelExplainer` (lent) est évité sur CPU.

**Limites essentielles :**
- SHAP explique le **modèle**, pas le réseau. Une explication convaincante peut être **fausse**.
- **Association ≠ causalité** : une grosse contribution SHAP n'est pas une preuve d'attaque.
- Features corrélées → contributions partagées ; lire en groupe.

**À retenir :** SHAP = contribution de chaque feature à UNE prédiction ; outil de debug, pas preuve.

---

## 14. Data drift

Les modèles se dégradent quand les données changent :
- **Data drift (covariate shift)** : la distribution des **features** change (ex : nouveau protocole
  majoritaire). Détectable **sans étiquettes**.
- **Concept drift** : la relation **P(y|X)** change (ce qui était normal devient attaque).
  Nécessite des **étiquettes** sur les nouvelles données → **non détectable** ici.
- **Performance degradation** : baisse des métriques ; nécessite des étiquettes pour être mesurée.

Le module `monitoring` compare une **référence** (train) à de **nouvelles observations** :
- **PSI** (Population Stability Index) : < 0.1 stable, 0.1–0.2 modéré, > 0.2 significatif ;
- **KS** (Kolmogorov–Smirnov) : écart max entre distributions ;
- **missing-rate** : changement du taux de valeurs manquantes.

**À retenir :** on détecte le **data drift** (PSI/KS), pas le concept drift sans vérité terrain.

---

## 15. Modifier un modèle / ajouter une feature

### Changer les hyperparamètres
Tout est dans `src/config.py` (`ExperimentConfig`) :
```python
config.random_forest["n_estimators"] = 300
config.random_forest["max_depth"] = 20
config.logistic_regression["alpha"] = 0.5
```
Ou via l'UI (page Model Training) ou `python train.py --rf-estimators 300`.

### Ajouter une feature dérivée (sans leakage)
Dans `src/features/feature_engineering.py`, fonction `create_new_features` (calcul **par ligne**) :
```python
if "sbytes" in df.columns and "spkts" in df.columns:
    df_new["bytes_per_pkt"] = np.where(df.spkts > 0, df.sbytes / df.spkts, 0)
```
Puis ajouter le nom à `DERIVED_FEATURES` dans `preprocessor.py`. Comme c'est par ligne,
pas de statistique cross-lignes → pas de fuite.

### Ajouter un nouveau modèle
1. Ajouter une méthode `create_*` dans `src/models/trainer.py`.
2. L'inclure dans `ALL_MODELS` / la config.
3. Écrire des tests (entraînement, prédiction, reproductibilité).

**À retenir :** config centralisée ; features dérivées par ligne = safe ; nouveau modèle = create + tests.

---

## 16. Interpréter une prédiction incorrecte

Deux types d'erreurs :
- **False Positive (FP)** : normal flaggé attaque. Regarder le **waterfall SHAP** : quelle feature
  a poussé vers Attack ? Souvent un `ct_*` élevé ou un `rate` atypique mais légitime.
- **False Negative (FN)** : attaque ratée. Quelles features auraient dû alerter ? L'attaque
  ressemble-t-elle au normal (attaque « low-and-slow ») ?

Le projet fournit une **error analysis** (`results/error_analysis.json`) :
- features qui distinguent le plus les erreurs des prédictions correctes ;
- **erreurs les plus confiantes** (le modèle était sûr mais faux) → les plus instructives.

Démarche : inspecter le flow brut → lire SHAP → comparer aux profils TP/TN → décider si c'est
un problème de feature, de seuil, de données ou une attaque réellement ambiguë.

**À retenir :** une erreur s'explique par les features + le seuil + les données ; SHAP aide à diagnostiquer.

---

## 17. Questions d'entretien (avec réponses)

**Q1. Qu'est-ce que le data leakage et comment l'éviter ?**
De l'info du test influence l'entraînement (ex : scaler fit sur tout le dataset). On évite en
**splitant d'abord**, puis en fitant preprocessing et modèle **uniquement sur le train**, via un
`Pipeline`/`ColumnTransformer`. Des tests vérifient que les statistiques fitées = celles du train.

**Q2. Pourquoi pas juste l'accuracy ?**
Avec des classes déséquilibrées, « toujours Normal » donne une accuracy élevée mais détecte 0 attaque.
On utilise precision, recall, F1, et surtout **PR-AUC**.

**Q3. Différence precision / recall ?**
Precision = parmi les alertes, part de vraies attaques (coût des fausses alertes).
Recall = parmi les attaques, part détectée (coût des attaques ratées). Compromis via le seuil.

**Q4. Pourquoi ROC-AUC peut être trompeur ?**
Il peut paraître excellent quand les négatifs dominent. PR-AUC se concentre sur la classe rare
et est plus honnête en déséquilibré.

**Q5. Pourquoi trois modèles ?**
LR = baseline interprétable ; RF = non-linéaire robuste ; IF = non supervisé pour le nouveau.
Comparer montre les compromis et contextualise via des baselines.

**Q6. Comment le Random Forest décide ?**
Vote majoritaire de nombreux arbres entraînés sur des échantillons bootstrap et des sous-ensembles
de features. Réduit la variance et capture le non-linéaire.

**Q7. Comment Isolation Forest détecte une anomalie ?**
Les anomalies sont isolées en peu de coupures aléatoires (chemin court) → score élevé. Non supervisé.

**Q8. Que montre SHAP ? Est-ce une preuve ?**
La contribution de chaque feature à une prédiction (base + Σ SHAP = sortie). C'est une **association**,
pas une causalité ni une preuve d'attaque ; ça explique le modèle, pas le réseau.

**Q9. Pourquoi RobustScaler plutôt que StandardScaler ?**
Le trafic a de gros outliers ; RobustScaler utilise médiane/IQR, moins sensible que moyenne/écart-type.

**Q10. Comment choisir le seuil de décision ?**
Sur la **validation** (max F1, ou selon le coût FP/FN), jamais sur le test. Le test ne sert qu'au chiffre final.

**Q11. Data drift vs concept drift ?**
Data drift = distribution des features change (détectable sans étiquettes, PSI/KS).
Concept drift = P(y|X) change (nécessite des étiquettes). Le projet ne prétend pas détecter le concept drift.

**Q12. Pourquoi exclure les IP/ports des features ?**
Ce sont des identifiants à forte cardinalité ; le modèle mémoriserait des adresses au lieu d'apprendre
un comportement généralisable. Data minimization + anti-overfitting.

**Q13. Comment garantir la reproductibilité ?**
Seeds fixes (`random_state=42`), config centralisée, versions des libs, SHA-256 du dataset,
commit git enregistrés dans les métadonnées ; RNG local (pas de mutation globale).

**Q14. Que faire face à un false positive ?**
Lire le waterfall SHAP, inspecter le flow, comparer aux profils corrects, ajuster le seuil ou la
feature si justifié — et toujours valider humainement avant action.

**Q15. Le projet est-il prêt pour la production ?**
Non : c'est un laboratoire éducatif. Pas d'auth, pas de robustesse adverse, données synthétiques par
défaut, pas de certification. Il faudrait validation sur données réelles, durcissement, supervision humaine.

---

## 18. Lancer le projet pas à pas

```bash
# 1. Cloner et entrer
git clone https://github.com/madaniabdelkarim/ThreatLens-ML.git
cd ThreatLens-ML

# 2. Environnement virtuel
python -m venv .venv
# Windows PowerShell :  .\.venv\Scripts\Activate.ps1
# Linux/macOS :         source .venv/bin/activate

# 3. Dépendances
python -m pip install -r requirements.txt

# 4. Expérience reproductible (synthétique)
python train.py

# 5. Dashboard
streamlit run app.py

# 6. Tests
python -m pytest tests/ -v
```

Dans le dashboard : **Dataset Explorer** → charger l'échantillon → **Model Training** → préparer
et entraîner → **Model Comparison**, **Explainability**, **Monitoring**.

---

**Conseil final :** en entretien, ne récite pas des chiffres. Explique la **démarche** :
split honnête, pas de leakage, métriques adaptées au déséquilibre, explainabilité avec ses limites,
et données synthétiques vs réelles clairement séparées. C'est ça qui fait un projet crédible. 🎯
