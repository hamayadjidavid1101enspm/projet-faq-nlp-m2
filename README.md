# Projet 1 (Master 2 DSC 5) — Génération automatique de FAQ : LDA vs BERTopic + RAG

Pipeline collaboratif complet réunissant sur `main` les travaux de **David** (`branche-DAVID` — approche classique RGPD + LDA) et **Kenzo** (`branche-KENZO` — approche moderne BERTopic + RAG Gemini), évalués sur le jeu **Bitext Customer Support** (`26 872` tickets, `11` catégories, `27` intentions) avec une graine fixe `SEED = 42`.

- **Approche classique (`branche-DAVID`)** : nettoyage structurel validé sur `400` emails réels Enron, anonymisation RGPD hybride (Regex + NER `spaCy`), vectorisation TF-IDF / BoW et clustering **LDA** (`K* = 28`, `32` questions FAQ représentatives).
- **Approche moderne (`branche-KENZO`)** : embeddings sémantiques `all-mpnet-base-v2` (768D), réduction **UMAP 5D** + **HDBSCAN / BERTopic** (`39` clusters sur le split d'entraînement, `50` sur le corpus complet dédoublonné) et génération de réponses **RAG + Gemini** avec règles anti-hallucination (`39` fiches FAQ).
- **Synthèse & comparaison (`main`)** : notebook comparatif exécuté ([`notebooks/04_commun_comparaison_faq.ipynb`](notebooks/04_commun_comparaison_faq.ipynb)) et rapport complet ([`docs/rapport_comparatif_lda_vs_bertopic.md`](docs/rapport_comparatif_lda_vs_bertopic.md)).

---

## Architecture du dépôt unifié (`main`)

```text
.
├── README.md
├── requirements.txt                         # Dépendances légères (déploiement Streamlit Cloud)
├── requirements-colab.txt                   # Dépendances complètes entraînement Google Colab (torch, BERTopic, spaCy, gensim)
├── .env.example
├── .streamlit/
│   └── config.toml                          # Charte graphique unifiée des apps Streamlit
├── docs/
│   ├── protocol_binome.md                      # Contrat de données et protocole d'évaluation
│   ├── rapport_lot_a_personne1.md              # Dossier technique Prétraitement RGPD & LDA (branche-DAVID)
│   ├── rapport_comparatif_lda_vs_bertopic.md   # Rapport comparatif complet LDA vs BERTopic
│   ├── rapport_comparatif_lda_vs_bertopic.pdf  # Export PDF illustré prêt à déposer
│   └── soutenance_binome_20min.md              # Support de soutenance orale (20 min) & Q&A jury
├── src/
│   ├── config.py                            # Seed globale (SEED=42), chemins, schéma commun
│   ├── evaluation.py                        # NPMI, Silhouette, couverture FAQ, grille humaine
│   ├── data_loader.py                       # branche-DAVID : Bitext, Enron, split 80/20
│   ├── preprocessing.py                     # branche-DAVID : nettoyage emails, Regex+NER, audit PII
│   ├── lda_pipeline.py                      # branche-DAVID : sweep K, LDA, FAQ, visuels pyLDAvis
│   ├── preprocessing_p2.py                  # branche-KENZO : nettoyage et double représentation
│   ├── embedding.py                         # branche-KENZO : encodage all-mpnet-base-v2 + cache
│   ├── topic_modeling.py                    # branche-KENZO : UMAP, grille HDBSCAN, BERTopic, NPMI
│   └── rag.py                               # branche-KENZO : retrieval intra-topic, Gemini, règles
├── streamlit_app.py                         # Point d'entrée racine (délègue à scripts/app_test_lot_a.py)
├── scripts/
│   ├── run_personne1.py                     # Exécution CLI du pipeline RGPD + LDA
│   ├── bertopic_views.py                    # Vues & appariement BERTopic + RAG Gemini
│   ├── app_test_lot_a.py                    # Application unifiée (Test direct, Résultats LDA/BERTopic, Comparaison, Notation)
│   └── app_test_lot_b.py                    # Vue autonome BERTopic & RAG Gemini
├── data/processed/                          # Artefacts FAQ, grilles et courbes comparatives
├── notebooks/
│   ├── 01_personne1_preprocessing_eda.ipynb # branche-DAVID : audit Enron & corpus Bitext
│   ├── 02_personne1_lda_clustering.ipynb    # branche-DAVID : optimisation K*=28, LDA & FAQ (32)
│   ├── 01_eda.ipynb                         # branche-KENZO : EDA & dédoublonnage Bitext
│   ├── 02_bertopic_v2_documented.ipynb      # branche-KENZO : exploration BERTopic (50 clusters)
│   ├── 03_faq_pipeline.ipynb                # branche-KENZO : split 80/20 -> BERTopic (39) -> RAG Gemini
│   └── 04_commun_comparaison_faq.ipynb      # Commun (`main`) : comparaison exécutée LDA vs BERTopic
└── tests/
    ├── test_evaluation.py                   # Tests métriques partagées
    ├── test_preprocessing.py                # Tests nettoyage & anonymisation RGPD
    └── test_lda_pipeline.py                 # Tests clustering LDA & pyLDAvis
```

---

## Synthèse comparative observée (LDA vs BERTopic + RAG)

| Méthode | Corpus / Split | Clusters (bruit) | NPMI (`c_npmi`) | Silhouette | NMI / ARI | FAQ générées |
|---|---|---:|---:|---|---|---:|
| **LDA (TF-IDF, `K*=28`)** *(`branche-DAVID`)* | `21 266` train (`26 586` tot.) | `28` (`0.0 %`) | `-0.0957` (`@10`) / `+0.0142` (`@5`) | `0.1298` *(TF-IDF)* / `0.8357` *(thèmes θ)* | `0.7018` / `0.4871` *(Pureté `0.6060`)* | `32` *(extractif MMR, note hum. `4.23/5`)* |
| **LDA (BoW, `K=28`)** *(`branche-DAVID`)* | `21 266` train | `28` (`0.0 %`) | `-0.0932` (`@10`) / **`+0.1015`** (`@5`) | `0.1446` *(TF-IDF)* | Non évalué *(étude ciblée BoW)* | Non extrait |
| **TF-IDF + SVD + KMeans (`k=27`)** *(Baseline)* | `24 096` uniques | `27` (`0.0 %`) | Non évalué | `0.175` *(SVD/TF-IDF)* | `0.740` / `0.555` | Non extrait |
| **BERTopic (`K=39`, split train)** *(`branche-KENZO`)* | `19 276` train (`24 096` uniques) | `39` (`6.5 %` bruit / `0.0 %` réaffecté) | **`+0.001`** *(Main)* / `-0.175` *(KeyBERT)* | **`0.731`** *(UMAP 5D)* / `0.677` *(réaff.)* | **`0.889`** / **`0.723`** | **`39`** *(RAG Gemini `0.894`, note hum. **`4.38/5`**)* |
| **BERTopic (`K=50`, corpus complet)** *(`branche-KENZO`)* | `24 096` uniques | `50` (`4.7 %` bruit) | Non évalué | `0.693` *(UMAP 5D)* | `0.867` / `0.664` | Non extrait |

> **Rapport complet & évaluation humaine (`32` fiches en aveugle, `0 %` hallucination) :** [`docs/rapport_comparatif_lda_vs_bertopic.pdf`](docs/rapport_comparatif_lda_vs_bertopic.pdf) ([source Markdown](docs/rapport_comparatif_lda_vs_bertopic.md)), [`data/processed/human_evaluation_lda_vs_bertopic.csv`](data/processed/human_evaluation_lda_vs_bertopic.csv) et [`notebooks/04_commun_comparaison_faq.ipynb`](notebooks/04_commun_comparaison_faq.ipynb).

---

## Organisation des branches & utilisation

- **`main`** : intégration complète des deux approches + comparaison finale (`04_commun_comparaison_faq.ipynb`) et rapport comparatif.
- **`branche-DAVID`** : branche dédiée au volet classique (Prétraitement RGPD + LDA).
- **`branche-KENZO`** : branche dédiée au volet moderne (BERTopic + RAG Gemini).

### Exécution locale & applications Streamlit

```bash
# 1. Vérifier les tests unitaires
pytest -v

# 2. Lancer notre application Streamlit (6 onglets : Test en direct, Résultats LDA, Résultats BERTopic, Comparaison, Notation humaine, Entraînement FR/CSV)
streamlit run streamlit_app.py
# (ou directement : streamlit run scripts/app_test_lot_a.py)

# 3. Vue historique dédiée — BERTopic + RAG Gemini (all-mpnet-base-v2 ou repli local)
cp .env.example .env
streamlit run scripts/app_test_lot_b.py
```

### Liens Google Colab

- [Notebook 01 (`branche-DAVID`) — Nettoyage RGPD & EDA](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/branche-DAVID/notebooks/01_personne1_preprocessing_eda.ipynb)
- [Notebook 02 (`branche-DAVID`) — LDA `K*=28` & FAQ](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/branche-DAVID/notebooks/02_personne1_lda_clustering.ipynb)
- [Notebook 03 (`branche-KENZO`) — Pipeline BERTopic + RAG Gemini](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/branche-KENZO/notebooks/03_faq_pipeline.ipynb)
- [Notebook 04 (`main`) — Comparaison unifiée LDA vs BERTopic](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/main/notebooks/04_commun_comparaison_faq.ipynb)
