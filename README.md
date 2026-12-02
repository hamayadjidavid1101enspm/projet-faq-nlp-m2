# Projet 1 (Master 2 DSC 5) — Génération automatique de FAQ à partir de communications historiques

Pipeline collaboratif complet réunissant sur `main` deux approches complémentaires évaluées sur le jeu **Bitext Customer Support** (`26 872` tickets, `11` catégories, `27` intentions) à `SEED = 42` :

- **Approche classique (`personne-1`)** : nettoyage structurel (emails Enron), anonymisation RGPD hybride (Regex + NER `spaCy`), TF-IDF / BoW et clustering **LDA** ($K^* = 28$, `32` questions FAQ représentatives).
- **Approche moderne (`personne-2`)** : embeddings sémantiques `all-mpnet-base-v2` (768D), réduction **UMAP 5D** + **HDBSCAN** / **BERTopic** (`39` clusters sur le split d'entraînement, `50` sur le corpus complet) et génération de réponses **RAG + Gemini** avec règles anti-hallucination (`39` fiches FAQ).
- **Synthèse & comparaison (`main`)** : notebook comparatif exécuté (`notebooks/04_commun_comparaison_faq.ipynb`) et rapport complet ([`docs/rapport_comparatif_lda_vs_bertopic.md`](docs/rapport_comparatif_lda_vs_bertopic.md)).

---

## Architecture du dépôt unifié (`main`)

```text
.
├── README.md
├── requirements.txt
├── .env.example
├── .streamlit/
│   └── config.toml                          # Charte graphique unifiée des apps Streamlit
├── docs/
│   ├── protocol_binome.md                   # Contrat de données et protocole d'évaluation
│   ├── rapport_lot_a_personne1.md           # Dossier technique Prétraitement RGPD & LDA
│   ├── rapport_comparatif_template.md       # Trame initiale du rapport
│   └── rapport_comparatif_lda_vs_bertopic.md # Rapport comparatif complet LDA vs BERTopic
├── src/
│   ├── config.py                            # Seed globale (SEED=42), chemins, schéma commun
│   ├── evaluation.py                        # NPMI, Silhouette, couverture FAQ, grille humaine
│   ├── data_loader.py                       # Personne 1 : Bitext, Enron, split 80/20
│   ├── preprocessing.py                     # Personne 1 : nettoyage emails, Regex+NER, audit PII
│   ├── lda_pipeline.py                      # Personne 1 : sweep K, LDA, FAQ, visuels pyLDAvis
│   ├── preprocessing_p2.py                  # Personne 2 : nettoyage et double représentation
│   ├── embedding.py                         # Personne 2 : encodage all-mpnet-base-v2 + cache
│   ├── topic_modeling.py                    # Personne 2 : UMAP, grille HDBSCAN, BERTopic, NPMI
│   └── rag.py                               # Personne 2 : retrieval intra-topic, Gemini, règles
├── scripts/
│   ├── run_personne1.py                     # Exécution CLI du pipeline RGPD + LDA
│   ├── app_test_lot_a.py                    # App Streamlit interactive — RGPD & LDA
│   └── app_test_lot_b.py                    # App Streamlit interactive — BERTopic & RAG Gemini
├── data/processed/                          # Artefacts FAQ, grilles et courbes (Personne 2 & commun)
├── notebooks/
│   ├── 01_personne1_preprocessing_eda.ipynb # Personne 1 : audit Enron & corpus Bitext
│   ├── 02_personne1_lda_clustering.ipynb    # Personne 1 : optimisation K*=28, LDA & FAQ (32)
│   ├── 01_eda.ipynb                         # Personne 2 : EDA & dédoublonnage Bitext
│   ├── 02_bertopic_v2_documented.ipynb      # Personne 2 : exploration BERTopic (50 clusters)
│   ├── 03_faq_pipeline.ipynb                # Personne 2 : split 80/20 -> BERTopic (39) -> RAG Gemini
│   └── 04_commun_comparaison_faq.ipynb      # Commun (`main`) : comparaison unifiée LDA vs BERTopic
└── tests/
    ├── test_evaluation.py                   # Tests métriques partagées
    ├── test_preprocessing.py                # Tests nettoyage & anonymisation RGPD
    └── test_lda_pipeline.py                 # Tests clustering LDA & pyLDAvis
```

---

## Synthèse comparative observée (LDA vs BERTopic + RAG)

| Méthode | Corpus / Split | Clusters (bruit) | NPMI (c_npmi) | Silhouette | NMI / ARI | FAQ générées |
|---|---|---:|---:|---:|---:|---:|
| **LDA (TF-IDF, $K^*=28$)** *(Personne 1)* | `21 266` train (`26 586` tot.) | `28` (`0.0 %`) | `-0.0957` (`@10`) / `+0.0142` (`@5`) | `0.1298` *(TF-IDF)* / `0.8357` *(thèmes $\theta$)* | `0.7018` / `0.4871` *(Pureté `0.6060`)* | `32` *(extractif MMR)* |
| **LDA (BoW, $K=28$)** *(Personne 1)* | `21 266` train | `28` (`0.0 %`) | `-0.0932` (`@10`) / **`+0.1015`** (`@5`) | `0.1446` *(TF-IDF)* | — | — |
| **TF-IDF + SVD + KMeans ($k=27$)** *(Baseline P2)* | `24 096` uniques | `27` (`0.0 %`) | — | `0.175` | `0.740` / `0.555` | — |
| **BERTopic ($K=39$, split train)** *(Personne 2)* | `19 276` train (`24 096` uniques) | `39` (`6.5 %` bruit / `0.0 %` réaffecté) | **`+0.001`** *(Main)* / `-0.175` *(KeyBERT)* | **`0.731`** *(UMAP 5D)* / `0.677` *(réaff.)* | **`0.889`** / **`0.723`** | **`39`** *(RAG Gemini, fidélité moy. `0.894`)* |
| **BERTopic ($K=50$, corpus complet)** *(Personne 2)* | `24 096` uniques | `50` (`4.7 %` bruit) | — | `0.693` *(UMAP 5D)* | `0.867` / `0.664` | — |

> **Rapport complet & analyse méthodologique** : consultez [`docs/rapport_comparatif_lda_vs_bertopic.md`](docs/rapport_comparatif_lda_vs_bertopic.md) et le notebook [`notebooks/04_commun_comparaison_faq.ipynb`](notebooks/04_commun_comparaison_faq.ipynb).

---

## Organisation des branches & utilisation

- **`main`** : intégration complète des deux approches + comparaison finale (`04_commun_comparaison_faq.ipynb`) et rapport comparatif.
- **`personne-1`** : branche dédiée à l'approche classique (RGPD + LDA).
- **`personne-2`** : branche dédiée à l'approche moderne (BERTopic + RAG Gemini).

### Exécution locale & applications Streamlit

```bash
# 1. Vérifier les tests unitaires
pytest -v

# 2. Interface interactive — Anonymisation RGPD & Clustering LDA (0 Mo réseau)
streamlit run scripts/app_test_lot_a.py

# 3. Interface interactive — BERTopic + RAG Gemini (all-mpnet-base-v2 + option .env GEMINI_API_KEY)
cp .env.example .env  # optionnel pour génération Gemini en direct
streamlit run scripts/app_test_lot_b.py
```

### Liens Google Colab

- [Notebook 01 (Personne 1) — Nettoyage RGPD & EDA](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/personne-1/notebooks/01_personne1_preprocessing_eda.ipynb)
- [Notebook 02 (Personne 1) — LDA K*=28 & FAQ](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/personne-1/notebooks/02_personne1_lda_clustering.ipynb)
- [Notebook 03 (Personne 2) — Pipeline BERTopic + RAG Gemini](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/personne-2/notebooks/03_faq_pipeline.ipynb)
- [Notebook 04 (Commun, `main`) — Comparaison unifiée LDA vs BERTopic](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/main/notebooks/04_commun_comparaison_faq.ipynb)
