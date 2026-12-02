"""Tests unitaires pour le pipeline TF-IDF + LDA et l'extraction de questions FAQ."""

import sys
import types
import warnings

import pandas as pd

from src.config import SEED
from src.lda_pipeline import (
    LDAClusterPipeline,
    _question_readability_score,
    analyze_lda_errors,
    find_optimal_k,
)


def _make_synthetic_support_df() -> pd.DataFrame:
    rows = []
    templates = [
        ("ORDER", "cancel_order", "cancel order item purchase", "How do I cancel my recent order?"),
        ("ORDER", "cancel_order", "cancel pending order shipment", "Can I cancel a pending order before shipping?"),
        ("ORDER", "cancel_order", "order cancellation policy fee", "Is there a fee for order cancellation?"),
        ("ORDER", "cancel_order", "stop order before dispatch", "Please stop my order before dispatch."),
        ("REFUND", "get_refund", "refund money back credit card", "When will my refund arrive on my card?"),
        ("REFUND", "get_refund", "track refund status delay", "How can I track my refund status?"),
        ("REFUND", "get_refund", "partial refund damaged item", "I received a partial refund for a damaged item."),
        ("REFUND", "get_refund", "refund missing bank statement", "My refund is missing from my bank statement."),
        ("ACCOUNT", "reset_password", "reset password login locked", "How do I reset my forgotten password?"),
        ("ACCOUNT", "reset_password", "change account password email", "I cannot change my account password."),
        ("ACCOUNT", "reset_password", "password recovery link expired", "My password recovery link has expired."),
        ("ACCOUNT", "reset_password", "unlock login account password", "My login is locked after wrong password."),
        ("INVOICE", "get_invoice", "download monthly invoice pdf", "Where can I download my monthly invoice?"),
        ("INVOICE", "get_invoice", "billing invoice tax receipt", "I need a tax receipt and billing invoice."),
        ("INVOICE", "get_invoice", "correct address invoice billing", "How to update my address on the invoice?"),
        ("INVOICE", "get_invoice", "missing invoice billing portal", "My invoice is missing in the billing portal."),
    ]
    for i, (cat, intent, q_lda, q_raw) in enumerate(templates):
        rows.append(
            {
                "ticket_id": f"SYN_{i:03d}",
                "question": q_raw,
                "response": f"Historical response for {intent}.",
                "question_lda": q_lda,
                "category": cat,
                "intent": intent,
            }
        )
    return pd.DataFrame(rows)


def test_lda_pipeline_fit_evaluate_and_extract_faq():
    df = _make_synthetic_support_df()
    texts_lda = df["question_lda"].tolist()
    tokenized = [t.split() for t in texts_lda]

    best_k, sweep_df, best_pipe = find_optimal_k(
        texts=texts_lda,
        tokenized_texts=tokenized,
        k_candidates=[3, 4],
        vectorizer_type="tfidf",
        min_df=1,
        max_iter=15,
        seed=SEED,
    )
    assert best_k in {3, 4}
    assert len(sweep_df) == 2

    metrics = best_pipe.evaluate(tokenized, reference_labels=df["intent"].tolist())
    assert -1.0 <= metrics["mean_npmi"] <= 1.0
    assert -1.0 <= metrics["mean_npmi_top5"] <= 1.0
    assert metrics["silhouette_tfidf_cosine"] is not None

    summary = best_pipe.build_topic_summary(df, tokenized, top_n=5)
    assert not summary.empty
    assert "top_keywords" in summary.columns

    faq_df = best_pipe.extract_representative_questions(df, min_total_questions=8, max_per_cluster=4)
    assert len(faq_df) >= 8
    assert faq_df["representative_question"].is_unique
    assert {"faq_id", "cluster_id", "representative_question", "historical_response"}.issubset(
        faq_df.columns
    )

    err_report = analyze_lda_errors(best_pipe, df, summary)
    assert "low_confidence_pct" in err_report
    assert len(err_report["weakest_clusters"]) >= 1
    assert "top_mixed_intents" in err_report["weakest_clusters"][0]


def test_question_readability_prefers_clean_faq_phrasing():
    clean_q = "How can I check your accepted payment methods?"
    slang_q = "need to check ur accepted payment options"
    echo_q = "change information on Account Type account"
    assert _question_readability_score(clean_q) > _question_readability_score(slang_q)
    assert _question_readability_score(clean_q) > _question_readability_score(echo_q)


def test_lda_transform_new_documents():
    df = _make_synthetic_support_df()
    pipe = LDAClusterPipeline(n_topics=4, min_df=1, max_iter=10, seed=SEED).fit(
        df["question_lda"].tolist()
    )
    dtm, theta, labels = pipe.transform(["download invoice billing", "cancel order shipment"])
    assert dtm.shape[0] == 2
    assert theta.shape == (2, 4)
    assert len(labels) == 2


def test_save_pyldavis_html_isolates_warning_filters(tmp_path, monkeypatch):
    df = _make_synthetic_support_df()
    pipe = LDAClusterPipeline(n_topics=3, min_df=1, max_iter=10, seed=SEED).fit(
        df["question_lda"].tolist()
    )

    fake_pkg = types.ModuleType("pyLDAvis")
    fake_lda_mod = types.ModuleType("pyLDAvis.lda_model")

    def fake_prepare(*args, **kwargs):
        # Simule la réactivation globale de DeprecationWarning observée avec pyLDAvis sous Colab
        warnings.simplefilter("always", DeprecationWarning)
        return {"ok": True}

    def fake_save_html(panel, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("<html>ok</html>")

    fake_lda_mod.prepare = fake_prepare
    fake_pkg.save_html = fake_save_html
    fake_pkg.lda_model = fake_lda_mod
    monkeypatch.setitem(sys.modules, "pyLDAvis", fake_pkg)
    monkeypatch.setitem(sys.modules, "pyLDAvis.lda_model", fake_lda_mod)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        filters_before = list(warnings.filters)
        out_html = tmp_path / "pyldavis.html"
        assert pipe.save_pyldavis_html(out_html) is True
        assert out_html.read_text(encoding="utf-8") == "<html>ok</html>"
        assert list(warnings.filters) == filters_before
