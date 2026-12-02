# Génération automatique de FAQ par Topic Modeling (BERTopic) et RAG

Projet de génération de base de connaissances FAQ à partir d'un historique de support client (**Bitext Customer Support Dataset**, 26 872 paires question-réponse, 27 intentions, 11 catégories), combinant embeddings sémantiques, clustering BERTopic et synthèse RAG par LLM (Gemini) avec contrôle par règles.

## Architecture du dépôt

```text
faq_generation/
├── data/
│   ├── raw/                        # Jeu de données brut Bitext (26 872 lignes)
│   └── processed/                  # Caches (.npy), modèle BERTopic, FAQ et évaluations (.csv)
├── notebooks/
│   ├── 01_eda.ipynb                # Analyse exploratoire, anonymisation et dédoublonnage
│   ├── 02_bertopic_v2_documented.ipynb  # Exploration BERTopic (all-mpnet-base-v2 + UMAP + HDBSCAN) vs TF-IDF+SVD+KMeans
│   ├── 03_faq_pipeline.ipynb       # Pipeline complet reproductible (split train/test → BERTopic → RAG → évaluation)
│   └── 04_commun_comparaison_faq.ipynb  # Squelette de comparaison finale (branche main)
├── scripts/
│   └── app_test_lot_b.py           # Application Streamlit (tests interactifs + tableau de bord des résultats)
├── src/
│   ├── config.py                   # Configuration commune (branche main)
│   ├── evaluation.py               # Fonctions d'évaluation partagées (branche main)
│   ├── preprocessing_p2.py         # Anonymisation, normalisation des placeholders et double représentation
│   ├── embedding.py                # Chargement SentenceTransformer et cache d'embeddings normalisés
│   ├── topic_modeling.py           # UMAP, grille HDBSCAN, BERTopic, NPMI et sélection de questions représentatives
│   └── rag.py                      # Retrieval intra-topic, génération Gemini avec repli et règles anti-hallucination
├── tests/
│   └── test_evaluation.py          # Tests unitaires communs
├── .env.example                    # Modèle de configuration pour GEMINI_API_KEY
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

1. Créer ou activer un environnement Python (testé avec Python 3.13) puis installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Configurer la clé API Gemini pour la génération RAG :

```bash
cp .env.example .env
# Renseigner GEMINI_API_KEY=... dans .env
```

> Sans clé API, le pipeline reste exécutable en mode extractif (`LLM_BACKEND = "extractive"` dans `notebooks/03_faq_pipeline.ipynb`).

## Application Streamlit (Tests & Résultats)

Pour lancer l'interface interactive de test et le tableau de bord des métriques :

```bash
streamlit run scripts/app_test_lot_b.py
```

L'application permet :
- de tester une question utilisateur en temps réel (prétraitement, similarité cosinus avec les 39 fiches FAQ, réglage du seuil, et adaptation optionnelle via Gemini) ;
- de visualiser les métriques et graphiques (`comparison_methods.csv`, `coverage_test.csv`, `grid_hdbscan.csv`, projection UMAP) ;
- d'explorer et filtrer les 39 entrées de `data/processed/faq.csv`.

## Pipeline méthodologique

1. **Prétraitement (`src/preprocessing_p2.py`, `notebooks/01_eda.ipynb`)** :
   - Anonymisation des emails, URLs, numéros de téléphone et identifiants numériques longs.
   - Double représentation : `clean_instruction` (lisible, placeholders normalisés `[ORDER_NUMBER]`) pour l'indexation/dédoublonnage (`26 872` → `24 096` questions uniques) et `embed_text` (mots naturels `order number`) pour éviter de bruiter le tokenizer des embeddings.

2. **Topic Modeling (`src/embedding.py`, `src/topic_modeling.py`, `notebooks/02_bertopic_v2_documented.ipynb`, `notebooks/03_faq_pipeline.ipynb`)** :
   - Encodage avec `sentence-transformers/all-mpnet-base-v2` (768D normalisé L2).
   - Split stratifié train/test (`19 276` train / `4 820` test dans `data/processed/split_train_test.csv`) sans fuite de données : UMAP 5D (`n_neighbors=30`, `cosine`) et HDBSCAN ajustés uniquement sur le train.
   - Représentation c-TF-IDF + MMR + KeyBERT filtrée des formules génériques de support, des fautes fréquentes et des termes offensants (`min_df=2`, `max_df=0.6` sur les pseudo-documents par topic, mots d'au moins 3 lettres).
   - Sélection pour la FAQ des 3 questions les plus proches du centroïde de chaque topic (`>= 150` questions), en excluant les questions bruitées (`flags` `W`, `Z`, `Q`, `K`).

3. **Génération RAG & refinement (`src/rag.py`)** :
   - Récupération des 5 réponses historiques (`response`) les plus proches dans le même topic.
   - Synthèse d'une réponse FAQ générique et structurée via Gemini (`google-genai`, avec bascule automatique entre modèles Flash en cas de quota/indisponibilité).
   - Validation automatique (`check_rules`) : longueur (15–150 mots), absence d'URL/email/téléphone inventé, respect strict des `{{Placeholders}}` des sources, absence de formulations méta-IA. En cas d'échec après 2 corrections guidées, repli sur la source historique la plus proche.

## Résultats observés

### Comparaison clustering sur `corpus_B` (`data/processed/comparison_methods.csv`)

| Méthode | Clusters | Bruit (%) | NMI | ARI | Silhouette |
|---|---:|---:|---:|---:|---:|
| TF-IDF + SVD + KMeans (`k=27`) | 27 | 0.0 % | 0.740 | 0.555 | 0.175 |
| TF-IDF + SVD + KMeans (`k=50`) | 50 | 0.0 % | 0.686 | 0.392 | 0.236 |
| BERTopic (avec bruit) | 50 | 4.7 % | 0.867 | 0.664 | 0.693 |
| BERTopic (bruit réaffecté) | 50 | 0.0 % | 0.857 | 0.635 | 0.651 |

### Pipeline complet sur le split train/test (`notebooks/03_faq_pipeline.ipynb`)

- **BERTopic sur le train** (`min_cluster_size=200`, `min_samples=5`, `39` clusters) :
  - Avec bruit (`6.5 %`) : `NMI = 0.889`, `ARI = 0.723`, `Silhouette = 0.731`.
  - Bruit réaffecté (`0.0 %`) : `NMI = 0.885`, `ARI = 0.705`, `Silhouette = 0.677`.
  - Cohérence **NPMI** (`Main`) : `0.001` (`KeyBERT` : `-0.175`).
  - Couverture des intentions : `26 / 27` intents dominants (`track_refund` n'a pas de topic dédié à cette granularité).
- **Génération RAG Gemini (`data/processed/faq.csv`)** :
  - `39 / 39` réponses générées et validées par les règles (0 repli extractif).
  - Fidélité cosinus maximale par rapport aux sources : moyenne `0.894` (médiane `0.903`, min `0.719`, max `0.973`).
- **Couverture sur le jeu de test (`data/processed/coverage_test.csv`)** :
  - Seuil `0.5` : **94.0 %** de couverture, **85.6 %** de précision, **80.4 %** de questions bien servies.
  - Seuil `0.6` : **83.3 %** de couverture, **87.9 %** de précision, **73.3 %** de questions bien servies.

## Fichiers générés dans `data/processed/`

- `faq_seed.csv` : les 39 entrées candidates avec mots-clés et questions représentatives.
- `faq.csv` : FAQ finale avec réponses générées par Gemini, méthode et score de fidélité.
- `coverage_test.csv` : courbe de couverture/précision sur les 4 820 questions de test.
- `relecture_topics.csv` & `notation_humaine.csv` : grilles d'évaluation humaine à compléter.
