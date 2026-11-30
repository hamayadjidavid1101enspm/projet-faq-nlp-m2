"""Tests unitaires pour les métriques partagées (NPMI, Silhouette, couverture FAQ)."""

import numpy as np

from src.evaluation import (
    compute_external_cluster_metrics,
    compute_faq_coverage,
    compute_npmi,
    compute_silhouette_metrics,
)


def test_compute_npmi_handles_unigrams_and_bigrams():
    tokenized_texts = [
        ["cancel", "order", "refund", "payment"],
        ["cancel", "order", "shipping", "item"],
        ["reset", "password", "account", "login"],
        ["forgot", "password", "login", "email"],
        ["download", "invoice", "billing", "receipt"],
        ["monthly", "invoice", "billing", "pdf"],
    ]
    topics = [
        ["cancel order", "refund", "payment"],
        ["reset", "password", "login"],
    ]
    res = compute_npmi(topics, tokenized_texts, top_n=4, window_size=10, backend="numpy")
    assert res["n_topics_evaluated"] == 2
    assert -1.0 <= res["mean_npmi"] <= 1.0
    assert len(res["per_topic_npmi"]) == 2


def test_compute_silhouette_handles_bertopic_noise_cluster():
    features = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
            [0.05, 0.95],
            [0.5, 0.5],  # outlier -1
        ]
    )
    labels = np.array([0, 0, 1, 1, -1])
    res = compute_silhouette_metrics(features, labels, metric="cosine", sample_size=None)
    assert res["n_total"] == 5
    assert res["n_clustered"] == 4
    assert np.isclose(res["outlier_ratio"], 0.2)
    assert res["n_valid_clusters"] == 2
    assert res["silhouette_score"] > 0.7


def test_compute_faq_coverage_and_external_metrics():
    faq_questions = [
        "How can I cancel my order?",
        "How do I reset my password?",
    ]
    test_questions = [
        "I want to cancel my order please",
        "How to reset password for my account",
        "Where is your headquarters located?",
    ]
    cov = compute_faq_coverage(
        test_questions,
        faq_questions,
        thresholds=(0.25, 0.50),
        test_intents=["cancel_order", "reset_password", "other"],
    )
    assert cov["n_test_questions"] == 3
    assert cov["coverage_by_threshold"]["0.25"] >= 0.6
    assert "other" in cov["per_intent_coverage"]

    ext = compute_external_cluster_metrics([0, 0, 1, 1, -1], ["a", "a", "b", "b", "b"])
    assert ext["evaluated_samples"] == 4
    assert np.isclose(ext["purity"], 1.0)
    assert np.isclose(ext["ari"], 1.0)
