# Protocole d'intégration & contrat technique du binôme

Ce document verrouille les interfaces entre le **Lot A (Personne 1)** et le **Lot B (Personne 2)** afin d'éviter tout problème de fusion avant la soutenance.

## 1. Format du corpus commun anonymisé

Fichier généré par `01_personne1_preprocessing_eda.ipynb` dans `data/processed/corpus_anonymized.parquet` (et `.csv`) :

| Colonne | Type | Usage Personne 1 (LDA) | Usage Personne 2 (BERTopic + RAG) |
| --- | --- | --- | --- |
| `ticket_id` | `str` | Traçabilité | Traçabilité & citations sources RAG |
| `question` | `str` | Extraction FAQ lisible | Entrée directe embeddings / BERTopic / requête RAG |
| `response` | `str` | Export référence | Base documentaire historique du RAG |
| `question_lda` | `str` | Vectorisation TF-IDF + LDA | Tokenisation commune pour le calcul NPMI |
| `category` | `str` | Heatmap & analyse d'erreurs | Analyse d'erreurs uniquement |
| `intent` | `str` | Stratification split & éval externe | Évaluation externe & couverture par intention |
| `split` | `str` | `'train'` pour fit, `'test'` pour couverture | `'train'` pour fit/RAG, `'test'` pour couverture |

**Règle critique :** `question` et `response` conservent la casse et la ponctuation naturelles (anonymisées via `[PERSON]`, `[EMAIL]`, `[PHONE]`, `[ORDER_ID]`, etc.). Ne jamais appliquer la lemmatisation ou la suppression des stopwords sur `question`.

## 2. Règles d'évaluation partagées (`src/evaluation.py`)

Pour que la comparaison **LDA vs BERTopic** soit valide devant le jury :
1. **NPMI (`compute_npmi`)** : calculé sur les **mêmes textes tokenisés** (`train_df["question_lda"].str.split()`) avec `window_size=10` et `top_n=10`.
2. **Silhouette (`compute_silhouette_metrics`)** :
   - Sur LDA : mesurée dans l'espace TF-IDF (distance cosinus) et l'espace des thèmes $\theta$.
   - Sur BERTopic : mesurée dans l'espace des embeddings normalisés (cosinus) en excluant le cluster de bruit `-1`, tout en reportant explicitement le **pourcentage d'outliers (`outlier_ratio`)**.
3. **Couverture FAQ (`compute_faq_coverage`)** : mesurée exclusivement sur `split == 'test'` (20% des tickets jamais vus à l'entraînement), pour un minimum de **30 questions FAQ** générées par chaque approche.
4. **Notation humaine** : réalisée sur la même grille (`pertinence`, `fidélité aux sources`, `clarté`, `complétude` de 1 à 5 + indicateur d'`hallucination` 0/1) sur au moins 30 questions.

## 3. Intégration finale (`notebooks/04_commun_comparaison_faq.ipynb`)

Le notebook `04_commun_comparaison_faq.ipynb` est laissé volontairement en squelette neutre sur `main` : il sera complété **ensemble** après que la Personne 2 aura poussé son Lot B sur `personne2-lot-b` et que les deux branches auront été fusionnées dans `main`.
