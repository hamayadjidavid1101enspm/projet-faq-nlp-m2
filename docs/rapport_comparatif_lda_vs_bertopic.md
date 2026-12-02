# Rapport Comparatif — Génération automatique de FAQ : Approche Classique (LDA) vs Approche Moderne (BERTopic + RAG)

> **Projet 1 (Master 2 DSC 5 — ML, NLP et IA appliquée)**  
> **Branche d'intégration** : `main` (`personne-1` LDA + `personne-2` BERTopic & RAG)  
> **Graine de reproductibilité** : `SEED = 42`  
> **Sources vérifiées** : sorties exécutées de `notebooks/01_personne1_preprocessing_eda.ipynb`, `notebooks/02_personne1_lda_clustering.ipynb`, `notebooks/02_bertopic_v2_documented.ipynb`, `notebooks/03_faq_pipeline.ipynb`, `notebooks/04_commun_comparaison_faq.ipynb` et fichiers de résultats `data/processed/*.csv`.

---

## 1. Résumé exécutif

Ce travail compare deux architectures complètes de génération et de maintenance d'une base FAQ (>= 30 questions) à partir de communications historiques du support client (**Bitext Customer Support Dataset** : `26 872` paires question/réponse, `11` catégories, `27` intentions) :

1. **L'approche classique (`personne-1`)** associe un prétraitement RGPD strict (nettoyage structurel d'emails + Regex + NER `spaCy`), une vectorisation TF-IDF / Bag-of-Words et un clustering **LDA** optimisé par recherche sur grille ($K^* = 28$ thèmes actifs, `32` questions FAQ représentatives).
2. **L'approche moderne (`personne-2`)** combine des embeddings denses `sentence-transformers/all-mpnet-base-v2` (768 dimensions normalisées L2), une réduction **UMAP 5D**, un clustering **HDBSCAN / BERTopic** (`39` clusters sur le jeu d'entraînement, `50` sur le corpus dédoublonné) et une génération de réponses **RAG via Gemini** encadrée par des règles anti-hallucination (`39` fiches FAQ).

**Conclusion principale :** Sur des tickets courts (`8,69` mots en moyenne), l'approche sémantique **BERTopic + RAG surpasse largement LDA** en séparation thématique (`NMI = 0.889` contre `0.7018`, `ARI = 0.723` contre `0.4871`), en couverture d'intentions (`26 / 27` contre `22 / 27`) et en qualité applicative (réponses rédigées à `0.894` de fidélité cosinus aux sources historiques, et `83.3 %` de questions test bien servies au seuil `0.30`). En contrepartie, **le pipeline RGPD de l'approche classique (`personne-1`) est nettement plus robuste** (validation sur `400` emails Enron réels et `0` fuite de numéro structuré sur Bitext, contre `2` numéros `#37777` non masqués conservés dans la FAQ issue de `personne-2`), **est 100 % exécutable sur CPU sans clé API externe** et garantit `0 %` d'outliers. La solution optimale pour un déploiement réel consiste donc à **chaîner le prétraitement RGPD de `personne-1` en amont de BERTopic + RAG `personne-2`**.

---

## 2. Cadrage des données, reproductibilité et prétraitement RGPD

### 2.1 Jeu de données commun et écarts de préparation

Les deux branches partent exactement du **même jeu Bitext brut (`26 872` lignes, `5` colonnes : `flags`, `instruction`, `category`, `intent`, `response`, aucune valeur manquante)** et appliquent un découpage stratifié par intention `80 % train / 20 % test` à `SEED = 42`. Deux choix méthodologiques distinguent toutefois la préparation :

| Critère | Approche Classique (`personne-1`) | Approche Moderne (`personne-2`) |
| --- | --- | --- |
| **Validation sur emails bruités réels** | **Oui** (`400` emails Enron réels : suppression de `1 094` en-têtes SMTP, `450` citations, `49` signatures, `2` mentions légales) | Non (concentrée sur Bitext) |
| **Anonymisation** | Hybride **Regex + NER `spaCy`** (`en_core_web_sm`), casse conservée : `42 814` placeholders Bitext normalisés (`[ORDER_ID]`, `[PERSON]`...), `1 618` `PERSON`, `516` `id_number`, `55` `email`, `5` `url`, `1` `phone` | **Regex uniquement** (`anonymize`) : `[EMAIL]`, `[URL]`, `[PHONE]`, `[NUMBER]`, plus double représentation `clean_instruction` / `embed_text` |
| **Traitement des doublons Bitext** | Conservation des fréquences naturelles + retrait de `286` lignes à `question_lda` vide -> **`26 586` paires** | Dédoublonnage strict des instructions nettoyées (`2 776` doublons retirés) -> **`24 096` questions uniques** |
| **Découpage Train / Test (80 / 20)** | **`21 266` train** / **`5 320` test** | **`19 276` train** / **`4 820` test** |
| **Fuites PII résiduelles (audit Regex)** | **`0` sur Bitext** (`2` téléphones atypiques sur Enron) | `2` numéros longs `#37777` conservés dans `faq.csv` (questions brutes/placeholders `{{...}}`) |

### 2.2 Apport critique du double encodage lexical vs naturel

Les deux approches confirment empiriquement un point d'ingénierie essentiel :
- Pour **LDA (`personne-1`)**, il faut isoler une colonne normalisée `question_lda` (minuscules, sans stopwords ni balises `[PERSON]`/`[ORDER_ID]`) tout en conservant `question` intacte pour afficher une FAQ lisible.
- Pour **BERTopic (`personne-2`)**, remplacer les tokens artificiels `[ORDER_NUMBER]` par des mots naturels (`order number` dans `embed_text`) évite que le tokenizer sous-lexical du Transformer ne fragmente les crochets et ne domine artificiellement la similarité cosinus.

---

## 3. Comparaison quantitative du clustering (LDA vs KMeans vs BERTopic)

La figure synthétique générée dans `notebooks/04_commun_comparaison_faq.ipynb` ([`comparison_lda_vs_bertopic.png`](../data/processed/comparison_lda_vs_bertopic.png)) et le tableau ci-dessous regroupent toutes les configurations évaluées dans le dépôt :

| Méthode | Données | Clusters | Bruit (`-1`) | `NPMI` (`c_npmi`) | Silhouette | Espace Silhouette | `NMI` | `ARI` | Homogénéité | Complétude | Intents couverts |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **LDA (TF-IDF, $K^*=28$)** *(P1)* | `21 266` train | `28` | `0.0 %` | `-0.0957` (`@10`) / `+0.0142` (`@5`) | `0.1298` *(et `0.8357` sur $\theta$)* | TF-IDF cosinus | `0.7018` | `0.4871` | `0.6954` | `0.7084` | `22 / 27` |
| **LDA (BoW, $K=28$)** *(P1)* | `21 266` train | `28` | `0.0 %` | `-0.0932` (`@10`) / **`+0.1015`** (`@5`) | `0.1446` | BoW / TF-IDF | — | — | — | — | — |
| **TF-IDF + SVD + KMeans ($k=27$)** *(Baseline P2)* | `24 096` uniques | `27` | `0.0 %` | — | `0.175` | SVD / TF-IDF | `0.740` | `0.555` | `0.736` | `0.743` | — |
| **TF-IDF + SVD + KMeans ($k=50$)** *(Baseline P2)* | `24 096` uniques | `50` | `0.0 %` | — | `0.236` | SVD / TF-IDF | `0.686` | `0.392` | `0.739` | `0.640` | — |
| **BERTopic ($K=50$, exploration)** *(P2)* | `24 096` uniques | `50` | `4.7 %` | — | `0.693` | UMAP 5D | `0.867` | `0.664` | `0.936` | `0.808` | — |
| **BERTopic ($K=39$, avec bruit `-1`)** *(P2 final)* | `19 276` train | `39` | `6.5 %` | **`+0.001`** *(Main)* / `-0.175` *(KeyBERT)* | **`0.731`** | UMAP 5D | **`0.889`** | **`0.723`** | **`0.929`** | **`0.852`** | **`26 / 27`** |
| **BERTopic ($K=39$, bruit réaffecté)** *(P2 final)* | `19 276` train | `39` | `0.0 %` | `+0.001` *(Main)* | `0.677` | UMAP 5D | `0.885` | `0.705` | `0.920` | `0.852` | `26 / 27` |

### 3.1 Analyse de l'écart de performance

1. **Supériorité sémantique de BERTopic sur textes courts :**
   - `all-mpnet-base-v2` projette des synonymes métier (`invoice` / `bill`, `refund` / `reimbursement`, `cancel` / `termination`) dans des voisinages denses très compacts (visualisé dans `data/processed/umap_topics_vs_intents.png`). BERTopic gagne **+0.187 point de NMI** (`0.889` vs `0.7018`) et **+0.236 point d'ARI** (`0.723` vs `0.4871`) par rapport à LDA.
   - Même comparé à une baseline linéaire SVD (`TF-IDF + SVD + KMeans`, `NMI = 0.740`), BERTopic reste supérieur de **+0.149 point de NMI**, prouvant que le gain provient de la représentation sémantique non linéaire et non du seul nombre de clusters.
2. **Précision méthodologique indispensable sur l'indice Silhouette :**
   - La Silhouette de BERTopic (`0.731`) est calculée après projection non linéaire **UMAP 5D** puis clustering par densité **HDBSCAN** (avec exclusion des `6.5 %` de points ambigus `-1`), ce qui comprime fortement les îlots de densité. À l'inverse, LDA est évalué directement dans l'espace **TF-IDF creux** (`0.1298`), naturellement pénalisé par la malédiction de la dimensionnalité (dans son propre espace des distributions de thèmes $\theta$, LDA obtient `0.8357`).
   - En soutenance, il faut donc s'appuyer en priorité sur **NMI**, **ARI** et **Homogénéité** pour comparer équitablement les deux familles d'algorithmes.
3. **Cohérence lexicale `NPMI` (`c_npmi`) et comparaison TF-IDF vs BoW :**
   - En représentation standard `NPMI@10`, BERTopic (`+0.001` via c-TF-IDF `Main`) dépasse LDA TF-IDF (`-0.0957`) grâce au filtrage explicite des formules génériques de support (`TEMPLATE_WORDS` et `BITEXT_NOISE_WORDS` dans `src/topic_modeling.py`).
   - Toutefois, l'expérience **BoW vs TF-IDF à $K=28$** menée côté Personne 1 montre qu'en comptages bruts entiers (`BoW`), **LDA atteint `NPMI@5 = +0.1015`** (et une perplexité divisée par 3 : `66.74` contre `202.87`), confirmant la formulation probabiliste originale de Blei et al. (2003).

---

## 4. Extraction de la FAQ, génération RAG et couverture sur le jeu de test

### 4.1 Couverture d'intentions et alignement des questions FAQ

- **Couverture des `27` intentions Bitext :**
  - **LDA (`28` clusters -> `32` FAQ)** couvre **`22 / 27`** intentions dominantes. Les 5 intentions absorbées sont `change_order`, `delivery_options`, `place_order`, `switch_account` et `track_refund`.
  - **BERTopic (`39` clusters -> `39` FAQ)** couvre **`26 / 27`** intentions dominantes, isolant nettement les 4 intentions que LDA fusionnait (`change_order`, `delivery_options`, `place_order`, `switch_account`). Seule **`track_refund`** reste sans topic dédié à `min_cluster_size = 200` dans les deux approches.
- **Appariement lexical croisé (`notebooks/04_commun_comparaison_faq.ipynb`) :** lorsqu'on associe chaque question FAQ de LDA à la question BERTopic la plus proche par TF-IDF, **seules `53.1 %` des correspondances pointent vers la même intention** — confirmant qu'un simple matching lexical rate près de la moitié des reformulations synonymiques.

### 4.2 Couverture sur les tickets de test inédits

| Seuil cosinus | LDA (`32` FAQ, cosinus TF-IDF lexical sur `5 320` tickets) | BERTopic + RAG (`39` FAQ, cosinus `all-mpnet-base-v2` sur `4 820` tickets) | Précision d'intention BERTopic | Tickets bien servies BERTopic (couvert + bonne intention) |
| ---: | ---: | ---: | ---: | ---: |
| **0.30** | `24.08 %` | **`99.7 %`** | `83.6 %` | **`83.3 %`** |
| **0.40** | `12.78 %` | **`98.5 %`** | `84.0 %` | `82.7 %` |
| **0.50** | `6.22 %` | **`94.0 %`** | `85.6 %` | `80.4 %` |
| **0.60** | `3.48 %` | **`83.3 %`** | `87.9 %` | `73.3 %` |
| **0.70** | — | `66.1 %` | `90.8 %` | `60.0 %` |
| **0.80** | — | `40.7 %` | `94.2 %` | `38.3 %` |

Là encore, l'interprétation doit rester nuancée : une similarité TF-IDF lexicale exige du recouvrement exact de mots-clés sur des questions de ~9 mots (`24.08 %` à `0.30`), alors que la similarité dense `all-mpnet-base-v2` capture la paraphrases (`99.7 %` à `0.30`), avec un **compromis opérationnel optimal autour de `0.50 – 0.60`** (`83 %–94 %` de couverture pour `85.6 %–87.9 %` de précision d'intention).

### 4.3 Qualité des réponses générées (RAG Gemini + Refinement)

- **Approche LDA (`personne-1`)** : extraction purement **extractive** (question représentative par cluster + réponse historique associée), aucune hallucination possible, mais formulation brute dépendante des tickets d'origine.
- **Approche BERTopic + RAG (`personne-2`)** : synthèse par Gemini (`google-genai`, bascule sur modèles Flash) guidée par les 5 sources historiques les plus proches dans le topic :
  - **`39 / 39` réponses générées et validées** par `check_rules` (`0` repli extractif final ; longueur entre `31` et `147` mots, moyenne `81.1` mots).
  - **Fidélité cosinus maximale aux sources** : moyenne **`0.894`** (médiane `0.903`, min `0.719`, max `0.973`, écart-type `0.054`).

### 4.4 Évaluation humaine unifiée

Les deux grilles d'évaluation humaine sont prêtes dans le dépôt :
- Grille initiale Lot B (`39` réponses Gemini) : `data/processed/notation_humaine.csv`.
- **Grille comparative unifiée (`71` fiches = `32` LDA + `39` BERTopic+RAG)** générée via `src/evaluation.py:create_human_evaluation_template` dans `notebooks/04_commun_comparaison_faq.ipynb` : **`data/processed/human_evaluation_lda_vs_bertopic.csv`** (colonnes `pertinence_1_5`, `fidelite_source_1_5`, `clarte_1_5`, `completude_1_5`, `hallucination_0_1`).
- *(Note de transparence : les colonnes chiffrées `1..5` des grilles CSV restent vierges à ce stade et doivent être renseignées manuellement par le binôme en relecture humaine avant soutenance.)*

---

## 5. Analyse des erreurs, RGPD et limites comparées

### 5.1 Erreurs observées par approche

- **Limites de LDA (`personne-1`) :**
  1. **`8.3 %` (`1 766` tickets)** à attribution incertaine (`prob < 0.35`).
  2. **Fusion d'intentions proches partageant le même lexique** : par exemple, le **Cluster 20** (`intent_purity = 0.2916`) mélange `edit_account` (212), `switch_account` (193) et `delete_account` (182) autour du mot `account`, et le **Cluster 17** (`0.3063`) mélange `payment_issue`, `track_refund` et `delivery_options`.
  3. **Bruit lexical brut des FAQ extractives** : coquilles issues de Bitext conservées telles quelles (`aq` dans `LDA_FAQ_022`, `porocessed` et `Currency Symbol[AMOUNT]` dans `LDA_FAQ_028`) et présence de vocabulaire familier dans quelques topics (`6`, `19`).
- **Limites de BERTopic + RAG (`personne-2`) :**
  1. **`6.5 %` d'outliers (`-1`)** produits par HDBSCAN sur le train (`4.7 %` sur le corpus complet) — nécessitant soit une étape de réaffectation, soit une file d'attente humaine.
  2. **Sensibilité à `min_cluster_size`** : au seuil `200`, l'intention `track_refund` est absorbée faute de volume isolé ; descendre ce seuil fragmente trop les clusters (`77` à `235` clusters dans `grid_hdbscan.csv`).
  3. **Dépendance opérationnelle à l'API LLM** : les traces d'exécution de `03_faq_pipeline.ipynb` montrent des erreurs `429 RESOURCE_EXHAUSTED` / `404 NOT_FOUND` nécessitant un mécanisme de repli multi-modèles et un mode `extractive` de secours.
  4. **Synthèse de placeholders semi-génériques** : dans `faq.csv` (topic 0), certaines réponses générées illustrent des champs génériques sous forme `'{{Settings}}' / '{{Profile}}'` ; bien qu'acceptées par `check_rules`, elles exigent une relecture éditoriale avant mise en production.

### 5.2 Risques RGPD et recommandation d'intégration en production

- Sur le jeu **Enron** (emails réels), le prétraitement de `personne-1` démontre que les Regex seules laissent passer les noms propres (`1 059` `PERSON`, `1 000` `ORG`) et que même après `spaCy`, `2` numéros de téléphone atypiques et un bloc cité Lotus/Enron peuvent subsister.
- Sur **Bitext**, `personne-1` obtient **`0` fuite structurée**, tandis que `faq.csv` (`personne-2`) conserve encore **`2` numéros de facture bruts (`#37777`)** ainsi que des syntaxes `{{...}}` non uniformisées dans les questions FAQ finales.

---

## 6. Verdict et architecture cible recommandée

| Critère opérationnel | Choix recommandé | Justification |
| --- | --- | --- |
| **Anonymisation & nettoyage emails réels** | **Pipeline `personne-1`** (`src/preprocessing.py`) | Seul pipeline validé sur emails Enron bruités (headers, quotes, signatures, NER `spaCy`, audit PII) avec `0` résidu sur Bitext. |
| **Clustering & découverte de thèmes** | **BERTopic `personne-2`** (`all-mpnet-base-v2` + UMAP + HDBSCAN) | Gain massif sur textes courts (`NMI 0.889` vs `0.702`, `26/27` intentions vs `22/27`). |
| **Génération de réponses FAQ** | **RAG Gemini + `check_rules` (`personne-2`)** | Réponses structurées, fidélité sources `0.894`, repli extractif garanti si API indisponible. |
| **Environnement contraint / CPU sans API** | **LDA (`personne-1`)** (`scripts/app_test_lot_a.py`) | Exécution locale `0 Mo réseau`, rapide sur CPU, interprétable (`pyLDAvis`) et audit RGPD intégré. |

**Architecture cible v2 :** combiner **`EmailTicketPreprocessor` (`personne-1`) $\rightarrow$ `all-mpnet-base-v2` + BERTopic $\rightarrow$ RAG Gemini + `check_rules` (`personne-2`) $\rightarrow$ relecture humaine finale sur grille unifiée**.
