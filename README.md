# Projet 1 (Master 2 DSC 5) — Génération automatique de FAQ à partir de communications historiques

Pipeline collaboratif en binôme comparant une **approche classique** (Nettoyage Regex/NER, TF-IDF, LDA) et une **approche moderne** (Embeddings Sentence-Transformers, BERTopic, RAG + LLM) pour construire une FAQ vivante d'au moins **30 questions** à partir de tickets/emails historiques.

---

## Architecture du dépôt

```text
.
├── README.md
├── requirements.txt
├── docs/
│   ├── protocol_binome.md               # Contrat de données et protocole d'évaluation commun
│   └── rapport_comparatif_template.md   # Trame du rapport comparatif + RGPD & limites
├── src/
│   ├── config.py                        # Seed globale (SEED=42), chemins, schéma commun (`main`)
│   ├── evaluation.py                    # Commun : NPMI, Silhouette, couverture test, grille (`main`)
│   ├── data_loader.py                   # Lot A : Bitext, Enron (streaming), split 80/20 (`personne1-lot-a`)
│   ├── preprocessing.py                 # Lot A : nettoyage emails, Regex + NER, audit PII (`personne1-lot-a`)
│   ├── lda_pipeline.py                  # Lot A : TF-IDF, choix de K, LDA, FAQ, visuels (`personne1-lot-a`)
│   ├── bertopic_pipeline.py             # Lot B : développé par Personne 2 (`personne2-lot-b`)
│   └── rag_pipeline.py                  # Lot B : développé par Personne 2 (`personne2-lot-b`)
├── scripts/
│   └── run_personne1.py                 # Exécution CLI reproductible du Lot A complet (`personne1-lot-a`)
├── notebooks/
│   ├── 01_personne1_preprocessing_eda.ipynb   # Lot A (`personne1-lot-a`)
│   ├── 02_personne1_lda_clustering.ipynb      # Lot A (`personne1-lot-a`)
│   └── 04_commun_comparaison_faq.ipynb        # Commun (`main`)
└── tests/
    ├── test_preprocessing.py            # Lot A (`personne1-lot-a`)
    ├── test_lda_pipeline.py             # Lot A (`personne1-lot-a`)
    └── test_evaluation.py               # Commun (`main`)
```

---

## Répartition en binôme

- **Personne 1 — Approche classique (Lot A, branche `personne1-lot-a`)** :
  - `src/data_loader.py`, `src/preprocessing.py`, `src/lda_pipeline.py`
  - Notebooks `01_personne1_preprocessing_eda.ipynb` et `02_personne1_lda_clustering.ipynb`
  - Livrables : validation nettoyage sur Enron + corpus commun anonymisé (`train`/`test`), pipeline TF-IDF + LDA (comparé à BoW), recherche de $K^*$, visualisations (`pyLDAvis`, courbes, heatmap), analyse d'erreurs, >= 32 questions représentatives.
- **Personne 2 — Approche moderne (Lot B, branche `personne2-lot-b`)** :
  - Développe ses propres modules (`bertopic_pipeline.py`, `rag_pipeline.py`, notebook Colab GPU T4) en respectant le contrat de sortie défini dans `docs/protocol_binome.md`.
  - Livrables : clustering `Sentence-Transformers` + `BERTopic`, base documentaire RAG sur les réponses historiques du `train`, génération LLM + refinement par règles, vérification d'ancrage.
- **Travail commun (branche `main`)** :
  - `src/config.py`, `src/evaluation.py` + `notebooks/04_commun_comparaison_faq.ipynb`
  - Comparaison LDA vs BERTopic (NPMI, Silhouette, couverture sur le même jeu de test), notation humaine des réponses, rapport comparatif et soutenance de 20 min.

---

## Reproductibilité

- **Seed fixée** : `SEED = 42` définie centralement dans `src/config.py` (`set_global_seed(42)`).
- **Split figé** : découpage stratifié `80% train / 20% test` effectué une seule fois lors de l'étape de préparation (`assign_train_test_split`), garantissant zéro fuite de données et l'évaluation de la couverture FAQ sur des tickets inédits identiques pour les deux approches.
- **Versions épinglées** : `requirements.txt` maintient `numpy<2.0` pour assurer la compatibilité de `gensim` et `pyLDAvis` sur Google Colab.

---

## Organisation des branches Git

- **`main`** : socle commun (`config.py`, `evaluation.py`, `docs/`, `04_commun_comparaison_faq.ipynb`) + branche d'intégration finale après fusion (Pull Requests) de `personne1-lot-a` et `personne2-lot-b`.
- **`personne1-lot-a`** : branche dédiée au travail de la **Personne 1** (`data_loader.py`, `preprocessing.py`, `lda_pipeline.py`, `scripts/run_personne1.py`, Notebooks `01` et `02`, tests Lot A).
- **`personne2-lot-b`** : branche dédiée au travail de la **Personne 2** (créée vierge depuis `main` pour que la Personne 2 y développe son propre Lot B : BERTopic + RAG + LLM).

## Utilisation sur Google Colab (en 1 clic)

Dépôt GitHub : `https://github.com/hamayadjidavid1101enspm/projet-faq-nlp-m2`

1. Définissez un dossier Google Drive partagé avec votre binôme (`DRIVE_PROJECT_DIR` dans les notebooks) afin que le corpus généré par la Personne 1 soit immédiatement accessible par la Personne 2.
2. **Personne 1 (branche `personne1-lot-a`, CPU suffit)** — exécutez dans l'ordre :
   - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/personne1-lot-a/notebooks/01_personne1_preprocessing_eda.ipynb) `notebooks/01_personne1_preprocessing_eda.ipynb` *(Nettoyage, anonymisation & v1 corpus)*
   - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/personne1-lot-a/notebooks/02_personne1_lda_clustering.ipynb) `notebooks/02_personne1_lda_clustering.ipynb` *(TF-IDF, choix de K, LDA, NPMI/Silhouette & FAQ)*
3. **Personne 2 (branche `personne2-lot-b`, Runtime GPU T4)** :
   - Part de la branche `personne2-lot-b` (issue du socle `main`), lit `corpus_anonymized.parquet` depuis Drive, utilise `src/evaluation.py` et exporte ses résultats dans `data/outputs/bertopic/` selon `docs/protocol_binome.md`.
4. **Ensemble (branche `main` après fusion des deux PR)** :
   - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hamayadjidavid1101enspm/projet-faq-nlp-m2/blob/main/notebooks/04_commun_comparaison_faq.ipynb) `notebooks/04_commun_comparaison_faq.ipynb` *(Comparaison LDA vs BERTopic & grille d'évaluation humaine)*

---

## Exécution locale / Tests unitaires

```bash
# Vérifier les tests unitaires
pytest -v

# Exécuter une démonstration rapide hors-ligne du Lot A sur des emails bruités
python scripts/run_personne1.py --mode demo

# Exécuter le pipeline complet Lot A (nécessite connexion HuggingFace + dépendances requirements.txt)
python scripts/run_personne1.py --mode full --enron-samples 400
```
