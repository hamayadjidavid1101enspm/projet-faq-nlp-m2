# Protocole d'intégration & contrat technique du binôme

Ce document formalise les interfaces et règles d'évaluation communes entre **`branche-DAVID` (Prétraitement RGPD & LDA)** et **`branche-KENZO` (BERTopic + RAG Gemini)** intégrées dans `main`.

## 1. Format du corpus commun anonymisé

Fichier généré par `notebooks/01_personne1_preprocessing_eda.ipynb` :

| Colonne | Type | Usage `branche-DAVID` (LDA) | Usage `branche-KENZO` (BERTopic + RAG) |
| --- | --- | --- | --- |
| `ticket_id` | `str` | Traçabilité | Traçabilité & citations sources RAG |
| `question` | `str` | Extraction FAQ lisible | Entrée embeddings / BERTopic / requête RAG |
| `response` | `str` | Export référence | Base documentaire historique du RAG |
| `question_lda` | `str` | Vectorisation TF-IDF + LDA | Tokenisation commune pour le calcul NPMI |
| `category` | `str` | Heatmap & analyse d'erreurs | Analyse d'erreurs uniquement |
| `intent` | `str` | Stratification split & évaluation externe | Évaluation externe & couverture par intention |
| `split` | `str` | `'train'` pour fit, `'test'` pour couverture | `'train'` pour fit/RAG, `'test'` pour couverture |

**Choix d'ingénierie retenu :** nous conservons la casse et la ponctuation naturelles sur `question` et `response` (anonymisées via `[PERSON]`, `[EMAIL]`, `[PHONE]`, `[ORDER_ID]`), et nous réservons la lemmatisation ainsi que la suppression des stopwords à `question_lda`.

## 2. Règles d'évaluation partagées (`src/evaluation.py`)

Nous avons aligné la comparaison **LDA vs BERTopic** sur les métriques et critères suivants :

1. **NPMI (`compute_npmi`)** : calculé via `gensim` (`c_npmi`) sur les tokens de chaque topic (`top_n=10`, complété par `NPMI@5` pour l'analyse LDA TF-IDF vs BoW).
2. **Silhouette (`compute_silhouette_metrics`)** :
   - Sur LDA (`branche-DAVID`) : mesurée dans l'espace TF-IDF (distance cosinus) et l'espace des thèmes θ.
   - Sur BERTopic (`branche-KENZO`) : mesurée dans l'espace UMAP 5D en excluant le cluster de bruit `-1`, tout en reportant explicitement le **pourcentage d'outliers (`outlier_ratio`)** et l'effet de leur réaffectation.
3. **Couverture FAQ (`compute_faq_coverage`)** : mesurée exclusivement sur `split == 'test'` (20 % des tickets inédits), pour un minimum de **30 questions FAQ** générées par chaque approche (`32` pour LDA, `39` pour BERTopic + RAG).
4. **Notation humaine** : réalisée sur une grille unifiée (`pertinence_1_5`, `fidelite_source_1_5`, `clarte_1_5`, `completude_1_5` et `hallucination_0_1`) sur les fiches générées.

## 3. Intégration finale (`notebooks/04_commun_comparaison_faq.ipynb`)

Nous avons intégré les deux branches dans `main`, exécuté le notebook commun `notebooks/04_commun_comparaison_faq.ipynb`, généré les graphiques et tableaux comparatifs unifiés dans `data/processed/`, et rédigé le rapport final dans `docs/rapport_comparatif_lda_vs_bertopic.md`.
