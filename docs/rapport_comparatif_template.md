# Rapport Comparatif — Projet 1 : Génération automatique de FAQ

> **Binôme** : Personne 1 (Approche classique : Prétraitement & LDA) / Personne 2 (Approche moderne : BERTopic & RAG)  
> **Module** : Master 2 DSC 5 — ML, NLP et IA appliquée  
> **Seed de reproductibilité** : `42`

---

## 1. Cadrage & Jeu de données
- **Problématique métier** : automatiser la création et la mise à jour d'une FAQ vivante (>= 30 questions) à partir de tickets et emails support historiques.
- **Jeux de données retenus** :
  - Validation du nettoyage d'emails réels : échantillon **Enron** (en-têtes SMTP, fils cités, signatures, noms, numéros).
  - Pipeline FAQ complet : **Bitext Customer Support** (`26 872` paires question/réponse, 11 catégories, 27 intentions).
  - Découpage strict `80% train / 20% test` stratifié par intention (`SEED=42`).

## 2. Préparation, Nettoyage & Anonymisation (Lot A)
- **Pipeline ordonné** : nettoyage HTML/en-têtes/citations/signatures $\rightarrow$ anonymisation **Regex** (emails, téléphones, IBAN, IP, URL, identifiants préfixés) $\rightarrow$ anonymisation **NER `spaCy`** (casse conservée !) $\rightarrow$ normalisation dédiée LDA (`question_lda`).
- **Audit avant/après (Enron + Bitext)** :
  - Nombre de signatures supprimées : `[À compléter avec anonymization_audit_report.json]`
  - Nombre d'entités masquées par type (`PERSON`, `EMAIL`, `PHONE`, `ID_NUMBER`) : `[À compléter]`
  - Taux de fuite PII résiduelle après passage : `[0 attendu sur emails/IBAN/téléphones]`

## 3. Comparaison Clustering : LDA (Baseline) vs BERTopic (Moderne)

| Critère | LDA (TF-IDF, K*) | LDA (BoW, K*) | BERTopic (MiniLM + UMAP + HDBSCAN) |
| --- | --- | --- | --- |
| Nombre de clusters actifs | | | |
| Outliers non assignés (%) | 0.0% | 0.0% | |
| Cohérence NPMI moyenne (`c_npmi`) | | | |
| Silhouette (cosinus) | | | |
| ARI / NMI / Pureté (post-hoc) | | | |
| Temps d'exécution (Colab) | | | |

- **Justification du $K^*$ optimal pour LDA** : insérer `lda_k_optimization.png` et analyser le compromis NPMI / Silhouette / Perplexité.
- **Note méthodologique TF-IDF vs BoW** : expliquer pourquoi LDA repose théoriquement sur des comptages entiers (`BoW`) et comparer empiriquement les deux vectorisations.

## 4. Extraction FAQ, Génération RAG & Évaluation sur jeu de test
- **Couverture sur le jeu de test (`split == 'test'`)** aux seuils de similarité (0.30, 0.40, 0.50, 0.60) : comparer FAQ LDA vs FAQ BERTopic.
- **Qualité des réponses générées (RAG + Refinement par règles)** : scores humains moyens (pertinence, fidélité, clarté, complétude) et taux d'hallucination détecté.

## 5. Analyse des erreurs (obligatoire)
- **Erreurs LDA** : thèmes mélangés dus aux synonymes non capturés par TF-IDF, sensibilité aux textes courts (`~7-12` mots sur Bitext), confusion entre intentions proches (`cancel_order` vs `change_order`).
- **Erreurs BERTopic / RAG** : gestion des outliers `-1` par HDBSCAN, sensibilité à `min_topic_size`, dérives éventuelles du LLM corrigées par le module de refinement par règles.
- **Erreurs d'anonymisation** : faux négatifs NER sur noms rares / minuscules utilisateurs, faux positifs potentiels sur noms de services sans liste d'autorisation (`ORG_ALLOWLIST`).

## 6. Éthique, RGPD et Analyse critique des limites (obligatoire)
- **RGPD** : minimisation des données, séparation des identifiants, limites de l'anonymisation automatique (risque résiduel de ré-identification par quasi-identifiants ou contexte métier), nécessité d'une revue humaine avant publication publique de la FAQ.
- **Limites techniques** : hypothèse « sac de mots » de LDA, dérive sémantique d'une FAQ vivante dans le temps (nécessité de ré-indexation périodique), biais des réponses historiques apprises par le RAG.
