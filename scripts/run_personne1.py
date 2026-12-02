"""Script CLI bout-en-bout pour branche-DAVID (Prétraitement RGPD & Clustering LDA) :
1. Chargement Bitext + échantillon Enron (ou fixture démo hors-ligne)
2. Nettoyage structurel + Anonymisation Regex & NER + Audit PII
3. Split reproductible Train / Test (seed=42) + export du corpus commun
4. Optimisation K + Clustering TF-IDF/LDA + comparaison BoW + extraction FAQ >= 30 questions
5. Calcul NPMI, Silhouette, couverture sur jeu de test et génération des graphiques/livrables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    AUDIT_REPORT_JSON_NAME,
    CORPUS_CSV_NAME,
    CORPUS_PARQUET_NAME,
    ENRON_AUDIT_CSV_NAME,
    ProjectPaths,
    SEED,
    set_global_seed,
)
from src.data_loader import (  # noqa: E402
    assign_train_test_split,
    compute_eda_summary,
    get_noisy_email_demo_fixture,
    load_bitext_dataset,
    load_enron_sample,
)
from src.evaluation import (  # noqa: E402
    compute_faq_coverage,
    create_human_evaluation_template,
)
from src.lda_pipeline import (  # noqa: E402
    LDAClusterPipeline,
    analyze_lda_errors,
    find_optimal_k,
    plot_k_optimization,
    plot_topic_category_heatmap,
    plot_topic_keywords,
    save_lda_artifacts,
)
from src.preprocessing import EmailTicketPreprocessor, audit_residual_pii  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exécution complète du pipeline RGPD & LDA (branche-DAVID).")
    parser.add_argument(
        "--mode",
        choices=["full", "demo"],
        default="full",
        help="'full' charge Bitext + Enron depuis HuggingFace ; 'demo' utilise le jeu local bruité.",
    )
    parser.add_argument(
        "--max-bitext",
        type=int,
        default=None,
        help="Sous-échantillon stratifié de Bitext (ex: 5000 pour test rapide, None pour tout).",
    )
    parser.add_argument(
        "--enron-samples",
        type=int,
        default=300,
        help="Nombre d'emails Enron pour l'audit de nettoyage/anonymisation.",
    )
    parser.add_argument(
        "--spacy-model",
        type=str,
        default="en_core_web_sm",
        help="Modèle spaCy utilisé pour NER et lemmatisation.",
    )
    parser.add_argument(
        "--min-faq",
        type=int,
        default=32,
        help="Nombre minimum de questions représentatives à extraire (>= 30 exigé).",
    )
    parser.add_argument(
        "--skip-enron",
        action="store_true",
        help="Ignore l'étape Enron si déjà exécutée.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(SEED)
    paths = ProjectPaths.from_env()
    paths.ensure_dirs()

    print(f"[1/6] Initialisation (SEED={SEED}, mode={args.mode})")
    preprocessor = EmailTicketPreprocessor(spacy_model=args.spacy_model)
    print(f"      Backend NER actif : {preprocessor.ner_anonymizer.backend_name}")

    # --- Étape 1 : Audit nettoyage sur Enron (ou démo bruitée) ---
    enron_audit_summary = {}
    if args.mode == "demo":
        noisy_df = get_noisy_email_demo_fixture()
        noisy_clean, noisy_metrics = preprocessor.transform_dataframe(noisy_df)
        noisy_residual = audit_residual_pii(noisy_clean)
        enron_audit_summary = {
            "source": "noisy_email_demo_fixture",
            "cleaning_metrics": noisy_metrics.to_dict(),
            "residual_pii": noisy_residual,
        }
        noisy_export = pd.DataFrame(
            {
                "ticket_id": noisy_df["ticket_id"],
                "raw_question": noisy_df["raw_question"],
                "anonymized_question": noisy_clean["question"],
                "lda_normalized": noisy_clean["question_lda"],
            }
        )
        noisy_export.to_csv(paths.processed / ENRON_AUDIT_CSV_NAME, index=False, encoding="utf-8")
        raw_df = noisy_df
        k_candidates = [2, 3]
        min_faq = min(args.min_faq, len(raw_df))
    else:
        if not args.skip_enron:
            print(f"[2/6] Chargement et audit Enron ({args.enron_samples} emails)...")
            enron_df = load_enron_sample(n_samples=args.enron_samples, seed=SEED)
            enron_prep = EmailTicketPreprocessor(
                spacy_model=args.spacy_model,
                anonymize_org=True,
                anonymize_loc=True,
            )
            enron_clean, enron_metrics = enron_prep.transform_dataframe(
                enron_df,
                question_col="raw_question",
                response_col=None,
                include_lda_column=False,
            )
            enron_residual = audit_residual_pii(enron_clean, text_columns=("question",))
            enron_audit_summary = {
                "source": "enron_sample",
                "cleaning_metrics": enron_metrics.to_dict(),
                "residual_pii": enron_residual,
            }
            audit_samples = pd.DataFrame(
                {
                    "ticket_id": enron_df["ticket_id"],
                    "raw_email": enron_df["raw_question"],
                    "anonymized_email": enron_clean["question"],
                }
            )
            audit_samples.to_csv(paths.processed / ENRON_AUDIT_CSV_NAME, index=False, encoding="utf-8")

        print("[3/6] Chargement du corpus Bitext Customer Support...")
        raw_df = load_bitext_dataset(max_samples=args.max_bitext, seed=SEED)
        k_candidates = [8, 12, 16, 20, 24, 27, 30, 35]
        min_faq = args.min_faq

    # --- Étape 2 : EDA + Split Train/Test + Prétraitement complet ---
    raw_df = assign_train_test_split(raw_df, test_size=0.2, seed=SEED, stratify_col="intent")
    eda_raw = compute_eda_summary(raw_df, text_col="raw_question")

    print("[4/6] Nettoyage, anonymisation et normalisation du corpus commun...")
    corpus_df, bitext_metrics = preprocessor.transform_dataframe(raw_df)
    corpus_df = corpus_df[corpus_df["question_lda"].str.strip() != ""].reset_index(drop=True)
    corpus_residual = audit_residual_pii(corpus_df)

    try:
        corpus_df.to_parquet(paths.processed / CORPUS_PARQUET_NAME, index=False)
    except ImportError:
        print("      [Info] pyarrow absent : export Parquet ignoré, CSV sauvegardé.")
    corpus_df.to_csv(paths.processed / CORPUS_CSV_NAME, index=False, encoding="utf-8")

    audit_payload = {
        "seed": SEED,
        "eda_raw": eda_raw,
        "enron_validation": enron_audit_summary,
        "main_corpus_cleaning": bitext_metrics.to_dict(),
        "main_corpus_residual_pii": corpus_residual,
    }
    with open(paths.processed / AUDIT_REPORT_JSON_NAME, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False)

    # --- Étape 3 : Optimisation de K et Entraînement LDA sur Train uniquement ---
    train_df = corpus_df[corpus_df["split"] == "train"].reset_index(drop=True)
    test_df = corpus_df[corpus_df["split"] == "test"].reset_index(drop=True)
    if train_df.empty:
        train_df = corpus_df.copy()

    train_texts_lda = train_df["question_lda"].tolist()
    tokenized_train = [t.split() for t in train_texts_lda if t.strip()]

    print(f"[5/6] Recherche du K optimal parmi {k_candidates} (TF-IDF + LDA)...")
    best_k, sweep_df, best_pipe = find_optimal_k(
        texts=train_texts_lda,
        tokenized_texts=tokenized_train,
        k_candidates=k_candidates,
        vectorizer_type="tfidf",
        seed=SEED,
    )
    print(f"      K optimal sélectionné : K* = {best_k}")

    ref_intents = train_df["intent"].tolist() if "intent" in train_df.columns else None
    metrics = best_pipe.evaluate(
        tokenized_texts=tokenized_train,
        reference_labels=ref_intents,
    )

    # Comparaison rapide avec CountVectorizer (BoW) au même K* pour rigueur méthodologique
    bow_pipe = LDAClusterPipeline(n_topics=best_k, vectorizer_type="bow", seed=SEED).fit(train_texts_lda)
    bow_metrics = bow_pipe.evaluate(tokenized_texts=tokenized_train, reference_labels=ref_intents)
    metrics["bow_comparison_same_k"] = {
        "mean_npmi": bow_metrics["mean_npmi"],
        "silhouette_tfidf_cosine": bow_metrics["silhouette_tfidf_cosine"],
        "perplexity": bow_metrics["perplexity"],
    }

    # --- Étape 4 : Interprétation, Extraction FAQ et Couverture sur Test ---
    print("[6/6] Extraction des questions représentatives, couverture test et graphiques...")
    topic_summary_df = best_pipe.build_topic_summary(train_df, tokenized_train)
    faq_df = best_pipe.extract_representative_questions(
        train_df,
        min_total_questions=min_faq,
    )

    coverage = None
    if not test_df.empty and not faq_df.empty:
        coverage = compute_faq_coverage(
            test_questions=test_df["question"].tolist(),
            faq_questions=faq_df["representative_question"].tolist(),
            test_intents=test_df["intent"].tolist() if "intent" in test_df.columns else None,
        )
        metrics["test_faq_coverage"] = coverage

    error_analysis = analyze_lda_errors(best_pipe, train_df, topic_summary_df, coverage=coverage)

    save_lda_artifacts(
        output_dir=paths.lda_outputs,
        pipeline=best_pipe,
        train_df=train_df,
        metrics=metrics,
        sweep_df=sweep_df,
        topic_summary_df=topic_summary_df,
        faq_df=faq_df,
        error_analysis=error_analysis,
    )
    create_human_evaluation_template(
        faq_df,
        output_path=paths.lda_outputs / "human_evaluation_template_lda.csv",
    )

    plot_k_optimization(sweep_df, best_k, save_path=paths.lda_outputs / "lda_k_optimization.png")
    plot_topic_keywords(best_pipe, save_path=paths.lda_outputs / "lda_top_keywords.png")
    plot_topic_category_heatmap(
        train_df,
        best_pipe.get_doc_labels(),
        save_path=paths.lda_outputs / "lda_topic_category_heatmap.png",
    )
    pyldavis_ok = best_pipe.save_pyldavis_html(paths.lda_outputs / "lda_pyldavis.html")

    print("\n--- Résumé pipeline RGPD & LDA (branche-DAVID) ---")
    print(f"Corpus anonymisé : {paths.processed / CORPUS_PARQUET_NAME} ({len(corpus_df)} lignes)")
    print(f"Fuites PII résiduelles : {corpus_residual['total_residual_pii_hits']}")
    print(f"K* = {best_k} | NPMI = {metrics['mean_npmi']:.4f} | Silhouette = {metrics['silhouette_tfidf_cosine']}")
    print(f"Questions FAQ extraites : {len(faq_df)}")
    print(f"pyLDAvis exporté : {pyldavis_ok}")


if __name__ == "__main__":
    main()
