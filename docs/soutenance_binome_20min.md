# Support de Soutenance (20 min) — Génération automatique de FAQ : LDA vs BERTopic + RAG

> **Projet 1 (Master 2 DSC 5 — ML, NLP et IA appliquée)**  
> **Binôme** : David (`branche-DAVID`) & Kenzo (`branche-KENZO`) — Branche d'intégration `main` (`SEED = 42`)

---

## 1. Répartition chronométrée de la présentation (20 minutes)

| Temps | Intervenant | Thème & diapositives clés | Chiffres & visuels appuyés |
| --- | --- | --- | --- |
| **0:00 – 2:30** | **David** (`branche-DAVID`) | Cadrage métier, données & reproductibilité | Enron (`400` emails) + Bitext (`26 872` -> `26 586` paires), split `80/20` (`SEED = 42`), schéma commun `question` vs `question_lda`. Figure : `eda_bitext_overview.png` (`Notebook 01`). |
| **2:30 – 5:30** | **David** (`branche-DAVID`) | Pipeline de nettoyage & anonymisation RGPD | Chaîne `Structure -> Regex -> NER spaCy` (casse conservée) ; `1 094` en-têtes, `450` citations, `1 059` `PERSON`, `1 000` `ORG` sur Enron (`2` résidus analysés) ; **`0` fuite structurée sur Bitext**. |
| **5:30 – 9:00** | **David** (`branche-DAVID`) | Modélisation LDA, choix de `K*` & TF-IDF vs BoW | Grille `K ∈ {8..40}` -> **`K* = 28`** (`NPMI@10 = -0.0957`, `NMI = 0.7018`, `ARI = 0.4871`, `Pureté = 0.6060`), BoW `NPMI@5 = +0.1015`, `32` FAQ extractives, clusters ambigus (`20`, `17`, `14`). Visuels : `lda_k_optimization.png`, `lda_top_keywords.png`, `lda_pyldavis.html`. |
| **9:00 – 12:30** | **Kenzo** (`branche-KENZO`) | Représentation sémantique & clustering BERTopic | Dédoublonnage (`24 096` uniques -> `19 276` train / `4 820` test), double encodage `embed_text`, `all-mpnet-base-v2` + UMAP 5D + HDBSCAN (`39` clusters, `6.5 %` bruit `-1`, **`NMI = 0.889`**, **`ARI = 0.723`**, **`26/27` intentions**). Visuel : `umap_topics_vs_intents.png`. |
| **12:30 – 15:30** | **Kenzo** (`branche-KENZO`) | Pipeline RAG Gemini, règles & couverture dense | `5` sources intra-topic + Gemini (`39/39` réponses validées par `check_rules`, fidélité moy. **`0.894`**, `0` repli) + courbe sémantique (`99.7 %` à `0.30`, `83.3 %` bien servies). |
| **15:30 – 18:00** | **Binôme** (`main`) | Comparaison unifiée, évaluation humaine & verdict | Figure 4 panneaux (`comparison_lda_vs_bertopic.png`), parité TF-IDF (`24.56 %` vs `23.87 %`), **évaluation humaine en aveugle (`32` fiches : `4.38/5` vs `4.23/5`, `0 %` hallucination)** et faille `#37777` corrigée en chaînant RGPD `branche-DAVID` + BERTopic/RAG `branche-KENZO`. |
| **18:00 – 20:00** | **Binôme** | Démonstration en direct Streamlit | Lancement rapide de `scripts/app_test_lot_a.py` : test live RGPD sur un email bruité, onglet `LDA vs BERTopic` (comparateur concret par intention) et grille `Notation humaine`. |

---

## 2. Démonstration en direct (2 minutes chrono)

1. Ouvrir `streamlit run streamlit_app.py` (ou `scripts/app_test_lot_a.py`).
2. **Onglet 1 (`Test en direct`)** : cliquer sur `Email bruité (EN)` puis `Analyser & comparer (LDA + BERTopic)` pour montrer simultanément la suppression RGPD (en-têtes/citations/PII à `0` fuite) et les réponses suggérées côte à côte par **LDA (`branche-DAVID`)** et **BERTopic + RAG (`branche-KENZO`)**.
3. **Onglets 2 & 3 (`Résultats LDA` puis `Résultats BERTopic & RAG`)** : montrer la symétrie complète des deux volets (`K* = 28`, TF-IDF vs BoW d'un côté ; grille HDBSCAN `12` configs, fidélité RAG `0.894`, `39` fiches et UMAP 2D de l'autre).
4. **Onglets 4 & 5 (`Comparaison LDA vs BERTopic` & `Notation humaine`)** : présenter les courbes `NMI/ARI/Couverture`, le comparateur concret par intention et vos résultats humains en aveugle (`32` fiches : `4.38/5` vs `4.23/5`, `0 %` hallucination).

---

## 3. Réponses préparées aux questions fréquentes du jury

1. **« Pourquoi BERTopic passe-t-il de `24 %` (LDA) à `99.7 %` de couverture au seuil `0.30` ? N'est-ce pas un biais d'échelle ? »**
   - Oui, partiellement : nous avons vérifié ce point dans `notebooks/04_commun_comparaison_faq.ipynb`. Évaluées sous la **même métrique TF-IDF lexicale**, les `32` FAQ LDA (`24.56 %`) et les `39` FAQ BERTopic (`23.87 %`) obtiennent des scores quasiment identiques à `0.30`. Le saut à `99.7 %` (`83.3 %` à `0.60`, avec `83.3 %` de bonnes intentions à `0.30`) provient de la capacité d'`all-mpnet-base-v2` à apparier des reformulations synonymiques.
2. **« La Silhouette de BERTopic (`0.731`) est-elle directement comparable à celle de LDA (`0.1298`) ? »**
   - Non, car les espaces géométriques diffèrent : BERTopic est mesuré après compression non linéaire **UMAP 5D** et exclusion de `6.5 %` de bruit HDBSCAN, tandis que LDA est mesuré dans l'espace creux **TF-IDF** (dans son espace des thèmes `θ`, LDA obtient `0.8357`). Nous appuyons donc la comparaison inter-modèles sur **NMI (`0.889` vs `0.7018`)**, **ARI (`0.723` vs `0.4871`)** et **Homogénéité (`0.929` vs `0.6954`)**.
3. **« Pourquoi TF-IDF avec LDA alors que LDA suppose théoriquement des comptages entiers (`BoW`) ? »**
   - Nous avons testé les deux représentations au même `K = 28` : conformément à la théorie Dirichlet-Multinomiale, **BoW obtient une cohérence courte `NPMI@5 = +0.1015` (contre `+0.0142`) et divise la perplexité par trois (`66.74` contre `202.87`)**, tandis que l'étude TF-IDF permet de comparer à représentation vectorielle homogène avec la baseline `TF-IDF + SVD + KMeans`.
4. **« Pourquoi conserver le pipeline RGPD de `branche-DAVID` si BERTopic domine le clustering ? »**
   - L'audit croisé prouve que `data/processed/faq.csv` (`branche-KENZO`) a laissé passer `2` numéros bruts (`#37777`) et n'a pas été testé sur des emails réels bruités, alors que `EmailTicketPreprocessor` (`branche-DAVID`) supprime en-têtes/citations/signatures sur `400` emails Enron et garantit **`0` fuite structurée sur Bitext**. L'architecture de production combine donc le prétraitement de `branche-DAVID` et le clustering/RAG de `branche-KENZO`.
