# Rapport Comparatif — Génération automatique de FAQ : Approche Classique (LDA) vs Approche Moderne (BERTopic + RAG)

> **Projet 1 (Master 2 DSC 5 — ML, NLP et IA appliquée)**  
> **Binôme** : David (`branche-DAVID` — Prétraitement RGPD & LDA) & Kenzo (`branche-KENZO` — BERTopic & RAG Gemini)  
> **Branche d'intégration** : `main` (`SEED = 42`)  
> **Sources vérifiées** : sorties exécutées de `notebooks/01_personne1_preprocessing_eda.ipynb`, `notebooks/02_personne1_lda_clustering.ipynb`, `notebooks/02_bertopic_v2_documented.ipynb`, `notebooks/03_faq_pipeline.ipynb`, `notebooks/04_commun_comparaison_faq.ipynb` et artefacts `data/processed/*.csv`.

---

## 1. Résumé exécutif

Dans ce projet, nous avons conçu, implémenté et comparé deux pipelines complets d'extraction et de synthèse de FAQ (>= 30 questions) à partir d'historiques de support client (**Bitext Customer Support Dataset** : `26 872` paires question/réponse, `11` catégories, `27` intentions) :

1. **Approche classique (`branche-DAVID`)** : nous avons construit un pipeline de nettoyage structurel (validé sur emails réels Enron) et d'anonymisation RGPD hybride (Regex + NER `spaCy`), suivi d'une vectorisation TF-IDF / Bag-of-Words et d'un clustering **LDA** optimisé par grille (`K* = 28` thèmes actifs, `32` questions FAQ représentatives).
2. **Approche moderne (`branche-KENZO`)** : nous avons encodé les tickets avec `sentence-transformers/all-mpnet-base-v2` (768 dimensions normalisées L2), réduit les vecteurs par **UMAP 5D**, découvert les thèmes via **HDBSCAN / BERTopic** (`39` clusters sur le jeu d'entraînement, `50` sur le corpus complet dédoublonné), puis généré `39` fiches FAQ via **RAG Gemini** encadrées par des règles anti-hallucination.

**Conclusion principale :** Sur des tickets courts (`8,69` mots en moyenne), l'approche sémantique **BERTopic + RAG surpasse nettement LDA** en séparation thématique (`NMI = 0.889` contre `0.7018`, `ARI = 0.723` contre `0.4871`), en couverture d'intentions (`26 / 27` contre `22 / 27`) et en qualité de restitution (`39 / 39` réponses synthétisées à `0.894` de fidélité cosinus aux sources historiques, `83.3 %` de questions test bien servies au seuil `0.30`, et une **note humaine moyenne en aveugle de `4.38 / 5` contre `4.23 / 5` sur `32` fiches évaluées avec `0.0 %` d'hallucination**). En revanche, **notre pipeline RGPD sur `branche-DAVID` assure une protection des données nettement supérieure** (validation sur `400` emails Enron réels et `0` fuite structurée sur Bitext, ainsi qu'une meilleure fidélité éditoriale aux placeholders normalisés `[ORDER_ID]` / `[PHONE]` en évaluation humaine : `4.69 / 5` contre `4.62 / 5` face aux balises `{{...}}` et aux `2` numéros `#37777` de `branche-KENZO`), tout en fonctionnant **100 % sur CPU sans clé API externe** et sans rejeter d'outliers (`0 %` de bruit). L'architecture de production optimale consiste donc à enchaîner le prétraitement RGPD de `branche-DAVID` en amont de BERTopic + RAG de `branche-KENZO`.

---

## 2. Cadrage des données, reproductibilité et prétraitement RGPD

### 2.1 Jeu de données commun et protocoles de préparation

Nous avons exploité le **même jeu Bitext brut (`26 872` lignes, `5` colonnes : `flags`, `instruction`, `category`, `intent`, `response`, aucune valeur manquante)** et appliqué un découpage stratifié par intention `80 % train / 20 % test` avec une graine fixe `SEED = 42`. Le tableau ci-dessous synthétise les choix de préparation retenus sur chaque branche :

| Critère | Approche Classique (`branche-DAVID`) | Approche Moderne (`branche-KENZO`) |
| --- | --- | --- |
| **Validation sur emails réels bruités** | Oui (`400` emails Enron : suppression de `1 094` en-têtes SMTP, `450` citations, `49` signatures, `2` mentions légales) | Non évaluée sur Enron (travail ciblé sur Bitext) |
| **Anonymisation PII** | Hybride **Regex + NER `spaCy`** (`en_core_web_sm`), casse conservée : `42 814` placeholders Bitext normalisés (`[ORDER_ID]`, `[PERSON]`, etc.), `1 618` `PERSON`, `516` `id_number`, `55` `email`, `5` `url`, `1` `phone` | **Regex uniquement** (`anonymize`) : `[EMAIL]`, `[URL]`, `[PHONE]`, `[NUMBER]`, et double représentation `clean_instruction` / `embed_text` |
| **Gestion des doublons Bitext** | Conservation des fréquences naturelles et retrait de `286` lignes à `question_lda` vide -> **`26 586` paires** | Dédoublonnage strict des instructions nettoyées (`2 776` doublons retirés) -> **`24 096` questions uniques** |
| **Découpage Train / Test (80 / 20)** | **`21 266` train** / **`5 320` test** | **`19 276` train** / **`4 820` test** |
| **Fuites PII résiduelles (audit Regex)** | **`0` sur Bitext** (`2` téléphones atypiques sur Enron) | `2` numéros longs `#37777` conservés dans `faq.csv` (issues de textes/placeholders `{{...}}`) |

### 2.2 Double représentation lexicale vs naturelle

Nos expérimentations montrent l'importance d'adapter la représentation textuelle à chaque algorithme :

- Pour **LDA (`branche-DAVID`)**, nous isolons une colonne normalisée `question_lda` (minuscules, sans stopwords ni balises `[PERSON]`/`[ORDER_ID]`) pour la matrice document-terme, tout en conservant `question` en casse naturelle pour l'affichage de la FAQ.
- Pour **BERTopic (`branche-KENZO`)**, nous transformons les balises entre crochets `[ORDER_NUMBER]` en mots naturels (`order number` dans `embed_text`), afin d'éviter que le tokenizer du Transformer ne fragmente les crochets et ne biaise la similarité cosinus.

---

## 3. Comparaison quantitative du clustering (LDA vs KMeans vs BERTopic)

La figure synthétique issue de `notebooks/04_commun_comparaison_faq.ipynb` ([`comparison_lda_vs_bertopic.png`](../data/processed/comparison_lda_vs_bertopic.png)) et le tableau ci-dessous regroupent toutes les configurations que nous avons évaluées :

| Méthode | Données | Clusters | Bruit (`-1`) | NPMI (`c_npmi`) | Silhouette | Espace Silhouette | NMI | ARI | Homogénéité | Complétude | Intents couverts (`/27`) |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- |
| **LDA TF-IDF (`K*=28`)** *(`branche-DAVID`)* | `21 266` train | `28` | `0.0 %` | `-0.0957` (`@10`) / `+0.0142` (`@5`) | `0.1298` *(et `0.8357` sur θ)* | TF-IDF cosinus | `0.7018` | `0.4871` | `0.6954` | `0.7084` | `22 / 27` |
| **LDA BoW (`K=28`)** *(`branche-DAVID`)* | `21 266` train | `28` | `0.0 %` | `-0.0932` (`@10`) / **`+0.1015`** (`@5`) | `0.1446` | BoW / TF-IDF | Non évalué *(étude ciblée BoW)* | Non évalué | Non évalué | Non évalué | Non extrait |
| **TF-IDF + SVD + KMeans (`k=27`)** *(Baseline)* | `24 096` uniques | `27` | `0.0 %` | Non évalué | `0.175` | SVD / TF-IDF | `0.740` | `0.555` | `0.736` | `0.743` | Non extrait |
| **TF-IDF + SVD + KMeans (`k=50`)** *(Baseline)* | `24 096` uniques | `50` | `0.0 %` | Non évalué | `0.236` | SVD / TF-IDF | `0.686` | `0.392` | `0.739` | `0.640` | Non extrait |
| **BERTopic (`K=50`, corpus complet)** *(`branche-KENZO`)* | `24 096` uniques | `50` | `4.7 %` | Non évalué | `0.693` | UMAP 5D | `0.867` | `0.664` | `0.936` | `0.808` | Non extrait |
| **BERTopic (`K=39` train, avec bruit `-1`)** *(`branche-KENZO`)* | `19 276` train | `39` | `6.5 %` | **`+0.001`** (`Main`) / `-0.175` (`KeyBERT`) | **`0.731`** | UMAP 5D | **`0.889`** | **`0.723`** | **`0.929`** | **`0.852`** | **`26 / 27`** |
| **BERTopic (`K=39` train, bruit réaffecté)** *(`branche-KENZO`)* | `19 276` train | `39` | `0.0 %` | `+0.001` (`Main`) | `0.677` | UMAP 5D | `0.885` | `0.705` | `0.920` | `0.852` | **`26 / 27`** |

### 3.1 Interprétation des écarts observés

1. **Supériorité sémantique de BERTopic sur textes courts :**
    - Les embeddings `all-mpnet-base-v2` regroupent des synonymes métier (`invoice` / `bill`, `refund` / `reimbursement`, `cancel` / `termination`) en îlots denses bien séparés (visualisés dans `data/processed/umap_topics_vs_intents.png`). BERTopic surperforme LDA de **+0.187 point de NMI** (`0.889` contre `0.7018`) et **+0.236 point d'ARI** (`0.723` contre `0.4871`).
    - Par rapport à la baseline linéaire `TF-IDF + SVD + KMeans` (`k=27`, `NMI = 0.740`), BERTopic conserve un gain de **+0.149 point de NMI**, ce qui démontre que l'amélioration provient bien de la représentation sémantique dense non linéaire et non uniquement du nombre de clusters.
2. **Analyse géométrique de l'indice Silhouette :**
    - La Silhouette élevée de BERTopic (`0.731`) est mesurée après projection non linéaire **UMAP 5D** et clustering par densité **HDBSCAN** (en excluant `6.5 %` de points bruités `-1`), un espace qui contracte naturellement les clusters. À l'opposé, la Silhouette de LDA (`0.1298`) est calculée directement dans l'espace creux **TF-IDF** de haute dimension (alors que dans son propre espace des distributions de thèmes `θ`, LDA obtient `0.8357`).
    - Pour une comparaison équitable des deux familles de modèles, nous privilégions donc les métriques externes **NMI**, **ARI**, **Homogénéité** et **Complétude**.
3. **Cohérence lexicale `NPMI` (`c_npmi`) et comportement TF-IDF vs BoW :**
    - En `NPMI@10`, BERTopic (`+0.001` via c-TF-IDF `Main`) devance LDA TF-IDF (`-0.0957`) grâce au filtrage explicite des formules génériques du support client (`TEMPLATE_WORDS` et `BITEXT_NOISE_WORDS` dans `src/topic_modeling.py`).
    - Par ailleurs, notre comparaison **BoW vs TF-IDF à `K=28`** sur `branche-DAVID` confirme la théorie de Blei et al. (2003) : sur des comptages bruts entiers (`BoW`), **LDA atteint `NPMI@5 = +0.1015`** et divise la perplexité par trois (`66.74` contre `202.87` en TF-IDF).

---

## 4. Extraction de la FAQ, génération RAG et couverture sur le jeu de test

### 4.1 Couverture des `27` intentions et appariement croisé des questions FAQ

- **Couverture par les clusters :**
  - **LDA (`28` clusters -> `32` FAQ)** couvre **`22 / 27`** intentions dominantes ; les `5` intentions absorbées dans d'autres groupes sont `change_order`, `delivery_options`, `place_order`, `switch_account` et `track_refund`.
  - **BERTopic (`39` clusters -> `39` FAQ)** couvre **`26 / 27`** intentions dominantes, isolant distinctement `change_order`, `delivery_options`, `place_order` et `switch_account`. Seule **`track_refund`** ne dispose d'un cluster dédié dans aucune des deux approches à cette granularité (`min_cluster_size = 200` / `K* = 28`).
- **Appariement lexical croisé (`notebooks/04_commun_comparaison_faq.ipynb`) :** en associant chaque question FAQ LDA à la question FAQ BERTopic la plus proche par similarité TF-IDF, **seules `53.1 %` des paires partagent la même intention** — illustrant la limite d'un rapprochement purement lexical face aux paraphrases.

### 4.2 Couverture sur les tickets de test inédits (comparaison sémantique et lexicale)

| Seuil cosinus | LDA (`32` FAQ, TF-IDF lexical sur `5 320` / `5 341` test) | BERTopic (`39` FAQ, **même métrique TF-IDF lexicale** sur `5 341` test) | BERTopic + RAG (`39` FAQ, cosinus dense `all-mpnet-base-v2` sur `4 820` test) | Précision d'intention BERTopic | Tickets bien servis BERTopic (couvert + bonne intention) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **0.30** | `24.08 %` *(local: `24.56 %`)* | `23.87 %` | **`99.7 %`** | `83.6 %` | **`83.3 %`** |
| **0.40** | `12.78 %` *(local: `13.11 %`)* | `12.58 %` | **`98.5 %`** | `84.0 %` | `82.7 %` |
| **0.50** | `6.22 %` *(local: `6.42 %`)* | `6.57 %` | **`94.0 %`** | `85.6 %` | `80.4 %` |
| **0.60** | `3.48 %` *(local: `3.71 %`)* | `4.18 %` | **`83.3 %`** | `87.9 %` | `73.3 %` |
| **0.70** | Non retenu (`>0.60` en lexical) | Non retenu | `66.1 %` | `90.8 %` | `60.0 %` |
| **0.80** | Non retenu (`>0.60` en lexical) | Non retenu | `40.7 %` | `94.2 %` | `38.3 %` |

Ce double test tranche une question méthodologique majeure : **évaluées sur la même métrique TF-IDF lexicale, les `32` questions LDA (`24.56 %` à `0.30`) et les `39` questions BERTopic (`23.87 %` à `0.30`) obtiennent des scores quasiment identiques**. L'écart spectaculaire observé jusqu'à **`99.7 %`** (`83.3 %` à `0.60`) provient donc directement du mécanisme d'appariement sémantique `all-mpnet-base-v2` à l'inférence, avec un **point de fonctionnement optimal entre `0.50` et `0.60`** (`83.3 %` à `94.0 %` de couverture pour `85.6 %` à `87.9 %` de précision d'intention).

### 4.3 Qualité des réponses et évaluation humaine en aveugle (`32` fiches)

- **Approche classique (`branche-DAVID`)** : extraction directe de `32` questions représentatives diversifiées MMR associées à leurs **`32` réponses historiques Bitext anonymisées** (`data/processed/lda_faq_reference.csv`) — `0` hallucination possible par construction, mais dépendance au style conversationnel des emails d'agents sources.
- **Approche moderne (`branche-KENZO`)** : synthèse RAG via Gemini (`google-genai`, bascule multi-modèles Flash) à partir des `5` réponses historiques les plus proches dans le même topic :
  - **`39 / 39` réponses générées et validées** par `check_rules` (`0` repli extractif final, longueur entre `31` et `147` mots, moyenne `81.1` mots).
  - **Fidélité cosinus maximale aux sources** : moyenne **`0.894`** (médiane `0.903`, min `0.719`, max `0.973`, écart-type `0.054`).
- **Résultats de l'évaluation humaine en aveugle (`n = 32` fiches : `16` `LDA` + `16` `BERTopic + RAG`) :** nous avons réalisé l'évaluation humaine sur `32` paires équilibrées extraites de **`data/processed/human_evaluation_lda_vs_bertopic.csv`** (`71` paires complètes au total) depuis l'onglet dédié en mode aveugle de `scripts/app_test_lot_a.py` :

| Méthode évaluée en aveugle | Fiches notées | Pertinence (`/5`) | Fidélité aux sources (`/5`) | Clarté (`/5`) | Complétude (`/5`) | Moyenne globale (`/5`) | Hallucinations (`0/1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LDA (extractif Bitext)** *(`LDA_FAQ_001..016`)* | `16` | `4.56` *(±0.51)* | **`4.69`** *(±0.60)* | `3.88` *(±0.62)* | `3.81` *(±1.05)* | `4.23 / 5` | **`0.0 %`** (`0 / 16`) |
| **BERTopic + RAG Gemini** *(`BT_FAQ_001..016`)* | `16` | **`4.81`** *(±0.40)* | `4.62` *(±0.50)* | **`4.00`** *(±0.73)* | **`4.06`** *(±1.00)* | **`4.38 / 5`** | **`0.0 %`** (`0 / 16`) |
| **Écart (`BERTopic + RAG` − `LDA`)** | `32` total | **`+0.25`** | `-0.06` | **`+0.12`** | **`+0.25`** | **`+0.14`** | `0.0 pt` |

- **Enseignements qualitatifs de l'annotation humaine :**
  1. **Supériorité de `BERTopic + RAG` en qualité FAQ (`4.38` vs `4.23 / 5`)** : la synthèse RAG élimine les formules conversationnelles type chat d'agent fréquentes dans les tickets bruts LDA (comme `LDA_FAQ_008`, `LDA_FAQ_009`, `LDA_FAQ_013` ou `LDA_FAQ_016`, qui renvoient vers un conseiller sans étapes autonomes) et fusionne efficacement plusieurs voies complémentaires (`BT_FAQ_008` combinant support + site, `BT_FAQ_011` sur les paiements), gagnant **`+0.25` point en pertinence** et **`+0.25` point en complétude**.
  2. **Avantage de `LDA` en fidélité éditoriale (`4.69` vs `4.62 / 5`)** : le prétraitement `branche-DAVID` normalise les identifiants (`[ORDER_ID]`, `[PHONE]`, `[URL]`), alors que les synthèses RAG de `branche-KENZO` conservent encore des accolades doubles brutes (`{{Currency Symbol}}`, `{{Settings}}`, `{{Date Range}}`, `{{Account Type}}`) issues des modèles Bitext non nettoyés en amont.
  3. **Absence totale d'hallucination (`0.0 %`)** : aucun fait inventé ni chiffre aberrant n'a été relevé sur les `32` fiches évaluées (`check_rules` bloque efficacement les dérives RAG, y compris pour des cas riches comme *Cash on Delivery* et *cryptocurrencies* vérifiés dans le corpus source).

---

## 5. Analyse critique des erreurs, RGPD et limites

### 5.1 Erreurs relevées dans les deux approches

- **Limites de LDA (`branche-DAVID`) :**
    1. **`8.3 %` (`1 766` tickets)** présentent une assignation incertaine (`prob < 0.35`).
    2. **Chevauchement lexical entre intentions proches** : le **Cluster 20** (`intent_purity = 0.2916`) fusionne `edit_account` (212), `switch_account` (193) et `delete_account` (182) autour du terme `account`, et le **Cluster 17** (`0.3063`) regroupe `payment_issue`, `track_refund` et `delivery_options`.
    3. **Bruit résiduel sur certaines FAQ extractives** : coquilles d'origine (`aq` dans `LDA_FAQ_022`, `porocessed` et `Currency Symbol[AMOUNT]` dans `LDA_FAQ_028`) et termes familiers captés par les topics `6` et `19`.
- **Limites de BERTopic + RAG (`branche-KENZO`) :**
    1. **`6.5 %` d'outliers (`-1`)** sur le jeu d'entraînement (`4.7 %` sur le corpus complet) nécessitant une réaffectation ou une revue humaine.
    2. **Sensibilité à `min_cluster_size`** : à `200`, l'intention `track_refund` est absorbée ; abaisser ce seuil fragmente excessivement l'espace (`77` à `235` clusters observés dans `grid_hdbscan.csv`).
    3. **Dépendance aux quotas API externes** : les logs d'exécution de `notebooks/03_faq_pipeline.ipynb` montrent des erreurs `429 RESOURCE_EXHAUSTED` / `404 NOT_FOUND`, contournées par le basculement automatique entre modèles et le mode `extractive`.
    4. **Placeholders semi-génériques dans les réponses synthétisées** : la fiche `topic = 0` de `faq.csv` génère par exemple `'{{Settings}}' / '{{Profile}}'` et demande une relecture éditoriale avant mise en ligne.

### 5.2 Audit RGPD comparé

Sur **Enron**, nous montrons que les expressions régulières seules laissent passer les noms propres et organisations (`1 059` `PERSON`, `1 000` `ORG`), et qu'après passage NER `spaCy`, `2` numéros de téléphone atypiques subsistent sur `400` emails réels. Sur **Bitext**, le prétraitement de `branche-DAVID` atteint **`0` fuite PII structurée**, alors que `data/processed/faq.csv` (`branche-KENZO`) conserve **`2` numéros de facture bruts (`#37777`)** ainsi que des balises `{{...}}` non uniformisées.

---

## 6. Verdict et architecture cible retenue

| Critère opérationnel | Solution retenue | Justification chiffrée |
| --- | --- | --- |
| **Nettoyage emails réels & RGPD** | **Pipeline `branche-DAVID`** (`src/preprocessing.py`) | Validé sur `400` emails Enron (`1 094` en-têtes, `1 059` `PERSON`) et `0` fuite structurée sur `26 586` tickets Bitext. |
| **Découverte de thèmes & clustering** | **BERTopic `branche-KENZO`** (`all-mpnet-base-v2` + UMAP + HDBSCAN) | Gain net sur textes courts (`NMI = 0.889` vs `0.7018`, `ARI = 0.723` vs `0.4871`, `26/27` intentions). |
| **Génération & ancrage des réponses** | **RAG Gemini + `check_rules` (`branche-KENZO`)** | `39/39` réponses validées, fidélité moyenne `0.894`, repli extractif garanti. |
| **Évaluation humaine en aveugle (`32` fiches)** | **BERTopic + RAG (`branche-KENZO`)** | **`4.38 / 5`** contre `4.23 / 5` (`Pertinence 4.81`, `Complétude 4.06`, `0 %` hallucination) ; LDA reste devant en normalisation RGPD (`Fidélité 4.69` vs `4.62`). |
| **Environnement CPU hors-ligne / sans API** | **LDA (`branche-DAVID`)** (`scripts/app_test_lot_a.py`) | Exécution locale `0 Mo réseau`, interprétable (`pyLDAvis`) et sans perte de données (`0 %` outliers). |

**Architecture cible de production :** nous recommandons d'enchaîner **`EmailTicketPreprocessor` (`branche-DAVID`) -> `all-mpnet-base-v2` + BERTopic -> RAG Gemini + `check_rules` (`branche-KENZO`) -> validation humaine finale sur la grille unifiée**.
