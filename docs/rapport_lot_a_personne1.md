# Dossier Technique — Volet Prétraitement RGPD & Clustering LDA (`branche-DAVID`)

> **Projet 1 (Master 2 DSC 5)** : Génération automatique de FAQ à partir de communications historiques  
> **Branche Git** : `branche-DAVID` (intégrée dans `main`, `SEED = 42`)  
> **Sources vérifiées** : sorties exécutées de `notebooks/01_personne1_preprocessing_eda.ipynb` et `notebooks/02_personne1_lda_clustering.ipynb`

---

## 1. Synthèse exécutive

1. **Validation RGPD sur emails réels (Enron)** : sur `400` emails réels nettoyés (`spacy:en_core_web_sm`), notre pipeline a supprimé `1 094` en-têtes SMTP, `450` blocs cités/transférés, `49` signatures et `2` mentions légales, puis masqué `1 059` personnes (`PERSON`), `1 000` organisations (`ORG`), `255` entités géopolitiques (`GPE`), `32` lieux (`LOC`), `128` numéros de téléphone, `67` URLs, `50` emails et `3` IBAN. L'audit post-anonymisation relève **`2` téléphones résiduels** (`0` email, `0` IBAN, `0` IP résiduel), démontrant la nécessité d'un contrôle humain sur des formats hétérogènes.
2. **Corpus commun anonymisé (Bitext Customer Support)** : nous avons analysé `26 872` tickets (`11` catégories, `27` intentions, longueur moyenne `8,69` mots / `46,89` caractères), puis filtré les lignes à `question_lda` vide (`286` lignes) pour produire **`26 586` paires** découpées en **`21 266` train (80 %)** et **`5 320` test (20 %)** stratifiés par intention, avec **`0` fuite PII résiduelle** (`42 814` placeholders Bitext normalisés, `1 618` `PERSON`, `516` `id_number`, `55` `email`, `5` `url`, `1` `phone`).
3. **Clustering LDA optimal (`K* = 28`)** : l'exploration sur la grille `K ∈ {8, 12, 16, 20, 24, 28, 32, 36, 40}` sélectionne **`K* = 28`** (score composite maximal `0.9105`), très proche des `27` intentions réelles du jeu de données, avec `28/28` clusters actifs (`NPMI@10 = -0.0957`, `NPMI@5 = 0.0142`, `Silhouette TF-IDF cosinus = 0.1298`, `Silhouette espace thèmes θ = 0.8357`, `ARI = 0.4871`, `NMI = 0.7018`, `Pureté = 0.6060`).
4. **Comparaison TF-IDF vs Bag-of-Words (`K = 28`)** : sur comptages bruts (`BoW`), la cohérence courte `NPMI@5` progresse de `0.0142` à **`0.1015`** et la perplexité chute de `202.87` à **`66.74`**, confirmant la formulation probabiliste Dirichlet-Multinomiale de LDA.
5. **FAQ extraite & couverture sur le jeu de test (`5 320` tickets)** : nous avons extrait **`32` questions représentatives** diversifiées par MMR couvrant `24,08 %` du jeu de test dès le seuil cosinus lexical `0.30` (`12,78 %` à `0.40`, `6,22 %` à `0.50`, `3,48 %` à `0.60`).

---

## 2. Résultats complets de la recherche de `K` (TF-IDF + LDA)

| K | `mean_npmi` (`NPMI@10`) | `mean_npmi_top5` | Silhouette TF-IDF (cosinus) | Silhouette thèmes θ | Perplexité | Clusters actifs | Score composite |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | -0.2345 | -0.0834 | 0.1109 | **0.8652** | **172.26** | 8 | 0.2312 |
| 12 | -0.2278 | -0.1532 | 0.0598 | 0.8164 | 205.90 | 12 | 0.0291 |
| 16 | -0.1754 | -0.0375 | 0.1053 | 0.8286 | 196.55 | 16 | 0.4615 |
| 20 | -0.1408 | -0.0376 | 0.1195 | 0.8407 | 193.13 | 20 | 0.6753 |
| 24 | -0.1396 | -0.0290 | 0.1190 | 0.8227 | 213.61 | 24 | 0.6784 |
| **28 (`K*`)** | **-0.0957** | 0.0142 | 0.1284 | 0.8347 | 202.87 | **28** | **0.9105** |
| 32 | -0.1004 | **0.0208** | 0.1254 | 0.8089 | 221.37 | 32 | 0.8767 |
| 36 (`K*_BoW`) | -0.1136 | 0.0154 | 0.1423 | 0.8050 | 238.39 | 36 | 0.8962 |
| 40 | -0.1408 | 0.0057 | **0.1482** | 0.8131 | 242.46 | 40 | 0.8049 |

> *Au modèle final réentraîné (`max_iter=35`) à `K* = 28`, nous obtenons `Silhouette TF-IDF = 0.1298` et `Silhouette thèmes θ = 0.8357`. Comparé à `BoW` au même `K = 28` : `mean_npmi = -0.0932`, `mean_npmi_top5 = 0.1015`, `Silhouette TF-IDF = 0.1446`, `Perplexité = 66.74`.*

---

## 3. Interprétation métier des 28 thèmes LDA (`K* = 28`)

| Cluster | Effectif (%) | Catégorie dominante (Pureté) | Intention dominante (Pureté) | NPMI thème | Thème métier identifié |
| ---: | ---: | --- | --- | ---: | --- |
| **12** | 1 675 (7,88 %) | `ORDER` (0.9719) | `cancel_order` (0.4460) | -0.0514 | Annulation et modification de commande |
| **23** | 1 399 (6,58 %) | `REFUND` (0.9421) | `get_refund` (0.5225) | -0.0003 | Demande et suivi de remboursement |
| **10** | 1 128 (5,30 %) | `PAYMENT` (0.6215) | `payment_issue` (0.6215) | -0.0130 | Incidents de paiement en ligne & inscription |
| **13** | 1 089 (5,12 %) | `ACCOUNT` (1.0000) | `create_account` (0.4683) | +0.0446 | Création et gestion de types de comptes |
| **27** | 1 079 (5,07 %) | `FEEDBACK` (0.6840) | `review` (0.6840) | -0.2061 | Avis clients et retours produit |
| **4** | 1 037 (4,88 %) | `ACCOUNT` (0.9894) | `edit_account` (0.3819) | +0.0368 | Modification d'informations de compte |
| **25** | 1 030 (4,84 %) | `ORDER` (0.7650) | `track_order` (0.6398) | -0.2334 | Suivi de statut et délai estimé de commande |
| **15** | 930 (4,37 %) | `ACCOUNT` (0.5086) | `registration_problems` (0.5086) | -0.2577 | Problèmes d'inscription et attente livraison |
| **26** | 846 (3,98 %) | `FEEDBACK` (0.9267) | `complaint` (0.9267) | **+0.2598** | Réclamations clients formelles |
| **11** | 837 (3,94 %) | `SUBSCRIPTION` (0.6237) | `newsletter_subscription` (0.6237) | -0.2347 | Désabonnement / gestion newsletter |
| **1** | 828 (3,89 %) | `DELIVERY` (0.5000) | `delivery_period` (0.5000) | -0.3189 | Délais de livraison et abonnements mixtes |
| **8** | 826 (3,88 %) | `SHIPPING` (0.8789) | `change_shipping_address` (0.6610) | +0.0668 | Mise à jour d'adresse de livraison |
| **3** | 822 (3,87 %) | `ACCOUNT` (1.0000) | `recover_password` (0.9562) | +0.1977 | Récupération mot de passe / code PIN |
| **16** | 777 (3,65 %) | `CONTACT` (0.9897) | `contact_customer_service` (0.9665) | +0.0472 | Horaires et contact du service client |
| **2** | 760 (3,57 %) | `PAYMENT` (0.7263) | `check_payment_methods` (0.7132) | +0.0691 | Consultation des options de paiement |
| **20** | 727 (3,42 %) | `ACCOUNT` (0.9642) | `edit_account` (0.2916) | -0.0559 | *(Ambigu)* Compte : modification / bascule / suppression |
| **24** | 697 (3,28 %) | `CONTACT` (0.8594) | `contact_human_agent` (0.8551) | -0.0966 | Escalade vers un conseiller humain |
| **21** | 695 (3,27 %) | `CANCEL` (0.8475) | `check_cancellation_fee` (0.8475) | -0.1032 | Frais de résiliation anticipée |
| **18** | 554 (2,61 %) | `INVOICE` (0.5144) | `check_invoice` (0.4910) | -0.3514 | Consultation rapide de factures |
| **5** | 521 (2,45 %) | `SHIPPING` (0.9501) | `set_up_shipping_address` (0.8848) | +0.1307 | Configuration d'une nouvelle adresse |
| **6** | 509 (2,39 %) | `PAYMENT` (0.4931) | `check_payment_methods` (0.4931) | -0.0365 | Vérification paiements / expédition (tickets familiers) |
| **0** | 459 (2,16 %) | `INVOICE` (0.8758) | `get_invoice` (0.8061) | -0.3159 | Téléchargement de facture |
| **19** | 442 (2,08 %) | `INVOICE` (0.8054) | `get_invoice` (0.4072) | -0.1697 | Accès factures (formulations familières) |
| **9** | 410 (1,93 %) | `SHIPPING` (0.7756) | `change_shipping_address` (0.4000) | +0.0779 | Modification d'adresse de livraison |
| **22** | 391 (1,84 %) | `REFUND` (0.5422) | `check_refund_policy` (0.4169) | -0.2406 | Conditions d'éligibilité au remboursement |
| **14** | 308 (1,45 %) | `ACCOUNT` (0.8214) | `delete_account` (0.3409) | -0.3224 | *(Ambigu)* Suppression / changement forfait standard |
| **7** | 268 (1,26 %) | `CANCEL` (0.5821) | `check_cancellation_fee` (0.5821) | -0.3451 | Vérification des frais de rétractation / pénalités |
| **17** | 222 (1,04 %) | `PAYMENT` (0.3063) | `payment_issue` (0.3063) | -0.2573 | *(Ambigu)* Erreurs de paiement, remboursement, livraison |

---

## 4. Les 32 questions représentatives de la FAQ LDA

| ID FAQ | Cluster | Prob. θ | Question représentative extraite |
| --- | ---: | ---: | --- |
| `LDA_FAQ_001` | 0 | 0.5998 | `I need to download my invoice [ID_NUMBER], can you help me?` |
| `LDA_FAQ_002` | 1 | 0.6758 | `how do I check how long it takes for the product to arrive?` |
| `LDA_FAQ_003` | 2 | 0.6444 | `I have to check your payment options, can you help me?` |
| `LDA_FAQ_004` | 3 | 0.7011 | `could you help me retrieving my user profile PIN code?` |
| `LDA_FAQ_005` | 4 | 0.6466 | `I have got to change to the Account Type account, how to do it?` |
| `LDA_FAQ_006` | 5 | 0.6766 | `could you help me set up the new shipping address?` |
| `LDA_FAQ_007` | 6 | 0.6446 | `I need to check the payment methods, how to do it?` |
| `LDA_FAQ_008` | 7 | 0.6412 | `I have to check the withdrawal charge, how can I do it?` |
| `LDA_FAQ_009` | 8 | 0.6772 | `my shipping address changed, can I update it?` |
| `LDA_FAQ_010` | 9 | 0.6453 | `where can I edit my delivery address?` |
| `LDA_FAQ_011` | 10 | 0.6767 | `can you help me report an issue with online payments?` |
| `LDA_FAQ_012` | 10 | 0.6470 | `where to inform of a sign-up error?` |
| `LDA_FAQ_013` | 11 | 0.6453 | `can you help me to unsubscribe to your corporate newsletter?` |
| `LDA_FAQ_014` | 12 | 0.6770 | `I ordered some products, how to cancel purchase [ORDER_ID]?` |
| `LDA_FAQ_015` | 12 | 0.6758 | `what do I have to do to change an item of purchase [ORDER_ID]?` |
| `LDA_FAQ_016` | 13 | 0.6777 | `I never use my Account Category account, could I cancel it?` |
| `LDA_FAQ_017` | 13 | 0.6465 | `I want to open a Account Type account for my son, how can I do it?` |
| `LDA_FAQ_018` | 14 | 0.6733 | `I never use the standard account, how can I remove it?` |
| `LDA_FAQ_019` | 15 | 0.6757 | `can you help me checking how soon can I expect my product?` |
| `LDA_FAQ_020` | 16 | 0.6987 | `can I check what hours I can contact customer service?` |
| `LDA_FAQ_021` | 17 | 0.6741 | `could ya help me solving an error with payments` |
| `LDA_FAQ_022` | 18 | 0.6454 | `where to take aq quick look at the invoices from [PERSON]?` |
| `LDA_FAQ_023` | 19 | 0.5985 | `where can I check my invoices from [PERSON]?` |
| `LDA_FAQ_024` | 20 | 0.6459 | `how can I switch to the Account Type account?` |
| `LDA_FAQ_025` | 21 | 0.6753 | `where do I check the early termination charge?` |
| `LDA_FAQ_026` | 22 | 0.6740 | `can I check in which situations can I request a refund?` |
| `LDA_FAQ_027` | 23 | 0.6456 | `how could I obtain rebates of money?` |
| `LDA_FAQ_028` | 23 | 0.6775 | `I am waiting for a refund of Currency Symbol[AMOUNT], has it been porocessed?` |
| `LDA_FAQ_029` | 24 | 0.6458 | `can you help me speaking with a human agent ?` |
| `LDA_FAQ_030` | 25 | 0.6977 | `how can I check purchase [ORDER_ID] current status?` |
| `LDA_FAQ_031` | 26 | 0.6782 | `how to file a consumer claim against your company?` |
| `LDA_FAQ_032` | 27 | 0.6463 | `I have to leave feedback for a product, can you help me?` |

---

## 5. Analyse critique des erreurs & limites (RGPD + Technique)

1. **Assignations ambiguës (`8,3 %` / `1 766` tickets à `prob < 0.35`)** :
   - **Cluster 20** (`intent_purity = 0.2916`) : mélange `edit_account` (212), `switch_account` (193) et `delete_account` (182) parce que le mot dominant `account` domine sans distinguer l'action fine sur des tickets courts (`~8,7` mots).
   - **Cluster 17** (`intent_purity = 0.3063`) : regroupe `payment_issue` (68), `track_refund` (36) et `delivery_options` (33) via du bruit lexical (`don`, `solve`, `experience`).
   - **Cluster 14** (`intent_purity = 0.3409`) : mélange `delete_account` (105), `switch_account` (73) et `create_account` (46).
2. **Limites de l'extraction non supervisée et de la qualité brute Bitext** :
   - Sur certains tickets, des coquilles d'origine survivent (`aq` dans `LDA_FAQ_022`, `porocessed` et `Currency Symbol[AMOUNT]` dans `LDA_FAQ_028`), et certains clusters captent du registre familier (`wanna`, `goddamn`, `fucking` dans les clusters `6` et `19`).
   - La couverture lexicale TF-IDF (`24,08 %` à `0.30`) sous-estime la vraie couverture sémantique car deux formulations synonymes sans mots communs ne matchent pas sans embeddings (ce qui est démontré par notre comparaison avec BERTopic sur `main`).
3. **Limites d'anonymisation & RGPD observées sur Enron** :
   - `2` numéros de téléphone résiduels restent détectés après passage sur Enron (`total_residual_pii_hits = 2`), et dans `ENRON_00002`, l'entête inline propriétaire de Lotus/Enron (`Melissa Hughes <...> on 10/01/99 ... To: ... cc: ... Subject: ...`) n'étant pas préfixé par `On ... wrote:`, son bloc cité reste dans le corps (bien que les noms propres et emails aient bien été masqués).
   - Conséquence RGPD : nous maintenons une revue humaine avant publication publique de la FAQ afin d'éviter toute fuite par quasi-identifiant métier.

---

## 6. Synthèse de présentation (Volet Prétraitement RGPD & LDA)

1. **Problématique & Jeu de données** : nous avons évalué Enron (emails réels bruités) et Bitext (`26 586` tickets nettoyés, split `80/20` figé à `SEED=42`), illustrés par `eda_bitext_overview.png`.
2. **Pipeline RGPD & Anonymisation** : nous appliquons l'ordre strict `Structure -> Regex -> NER spaCy (casse conservée) -> question_lda` et présentons l'audit avant/après sur Enron (`1 094` en-têtes, `450` citations, `49` signatures, `1 059` `PERSON`) face au résultat `0` fuite sur Bitext.
3. **Méthodologie LDA & Choix de `K*`** : nous justifions le choix de `K* = 28` (`lda_k_optimization.png`), présentons la comparaison **TF-IDF vs BoW** (`lda_tfidf_vs_bow.png`), puis interprétons les thèmes via `lda_top_keywords.png`, `lda_topic_category_heatmap.png` et `lda_pyldavis.html`.
4. **FAQ & Analyse critique** : nous analysons nos `32` questions diversifiées MMR, la couverture sur test, les clusters ambigus (`20`, `17`, `14`) et les limites du modèle sac de mots qui motivent le couplage avec l'approche sémantique BERTopic + RAG (`branche-KENZO`).
