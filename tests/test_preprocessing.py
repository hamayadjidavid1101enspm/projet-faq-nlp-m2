"""Tests unitaires pour le module de nettoyage et d'anonymisation (Tâche 1)."""

import logging

import pandas as pd

from src.data_loader import (
    _silence_unauthenticated_hf_warnings,
    assign_train_test_split,
    get_noisy_email_demo_fixture,
    load_twitter_support_kaggle,
)
from src.preprocessing import (
    EmailTicketPreprocessor,
    anonymize_with_regex,
    audit_residual_pii,
    clean_email_structure,
    detect_text_language,
)


def test_clean_email_structure_removes_headers_quotes_and_signatures():
    raw = (
        "From: alice@example.com\n"
        "Subject: Cancel order\n\n"
        "Hello,\n"
        "Please cancel my subscription today.\n\n"
        "Best regards,\n"
        "Alice Martin\n"
        "Tel: +33 6 12 34 56 78\n\n"
        "-----Original Message-----\n"
        "From: support@example.com\n"
        "> Old message content"
    )
    cleaned, stats = clean_email_structure(raw)
    assert "From:" not in cleaned
    assert "Alice Martin" not in cleaned
    assert "Old message content" not in cleaned
    assert "Please cancel my subscription today." in cleaned
    assert stats["headers"] >= 2
    assert stats["quoted_blocks"] >= 1
    assert stats["signatures"] == 1


def test_clean_email_structure_preserves_inline_thanks_question():
    raw = "Thanks, how do I reset my password?\n--\nBob Lee | 415-890-3321"
    cleaned, stats = clean_email_structure(raw)
    assert "Thanks, how do I reset my password?" in cleaned
    assert "Bob Lee" not in cleaned
    assert stats["signatures"] == 1


def test_anonymize_with_regex_masks_pii_and_keeps_dates():
    text = (
        "Contact me at john.doe@example.com or @AppleSupport or +1 (415) 890-3321 or 0612345678. "
        "Download monthly invoice INV-2026-991 for account ACC-44902 and ordering info. "
        "Order #ORD-784512 placed on 2026-11-30, IBAN FR76 3000 6000 0112 3456 7890 189, "
        "IP 192.168.1.10, portal https://help.example.com/123, {{Person Name}}."
    )
    anon, counts = anonymize_with_regex(text)
    assert "[EMAIL]" in anon
    assert "[USER_HANDLE]" in anon
    assert anon.count("[PHONE]") == 2
    assert "[ORDER_ID]" in anon
    assert "[INVOICE_ID]" in anon
    assert "[ACCOUNT_ID]" in anon
    assert "monthly invoice [INVOICE_ID]" in anon
    assert "for account [ACCOUNT_ID]" in anon
    assert "ordering info" in anon
    assert "#[ORDER_ID]" not in anon
    assert "[IBAN]" in anon
    assert "[IP_ADDRESS]" in anon
    assert "[URL]" in anon
    assert "[PERSON]" in anon
    assert "2026-11-30" in anon
    assert "john.doe@example.com" not in anon
    assert counts["email"] == 1
    assert counts["user_handle"] == 1
    assert counts["phone"] == 2


def test_load_twitter_support_kaggle_reconstructs_pairs(tmp_path):
    csv_path = tmp_path / "twcs.csv"
    pd.DataFrame(
        [
            {
                "tweet_id": "10",
                "author_id": "115858",
                "inbound": True,
                "text": "@AppleSupport my phone battery drains very fast since update",
                "response_tweet_id": "11",
            },
            {
                "tweet_id": "11",
                "author_id": "AppleSupport",
                "inbound": False,
                "text": "Hi there, please send us a DM with your device details.",
                "response_tweet_id": None,
            },
            {
                "tweet_id": "12",
                "author_id": "115859",
                "inbound": True,
                "text": "Thanks!",
                "response_tweet_id": "13",
            },
            {
                "tweet_id": "13",
                "author_id": "AppleSupport",
                "inbound": False,
                "text": "You are welcome!",
                "response_tweet_id": None,
            },
        ]
    ).to_csv(csv_path, index=False)

    paired = load_twitter_support_kaggle(csv_path, min_question_words=5)
    assert len(paired) == 1
    assert paired.loc[0, "ticket_id"] == "TWCS_10"
    assert paired.loc[0, "category"] == "AppleSupport"
    assert "battery drains" in paired.loc[0, "raw_question"]
    assert "send us a DM" in paired.loc[0, "raw_response"]


def test_full_preprocessor_zero_residual_pii_and_preserves_question_case():
    df = get_noisy_email_demo_fixture()
    df = assign_train_test_split(df, test_size=0.25, stratify_col=None)
    prep = EmailTicketPreprocessor(prefer_spacy=False)
    clean_df, metrics = prep.transform_dataframe(df)

    assert len(clean_df) == len(df)
    assert metrics.documents_processed == len(df)
    assert "John Miller" not in " ".join(clean_df["question"].tolist())
    assert "Marie Dupont" not in " ".join(clean_df["question"].tolist())
    assert "Marie Dupont" not in " ".join(clean_df["response"].tolist())

    # La colonne `question` conserve des majuscules naturelles pour BERTopic/RAG
    assert any(any(ch.isupper() for ch in q) for q in clean_df["question"])
    # La colonne `question_lda` est entièrement en minuscules et sans balises PII brutes
    assert all(q == q.lower() for q in clean_df["question_lda"])
    assert "[EMAIL]" not in " ".join(clean_df["question_lda"].tolist())

    residual = audit_residual_pii(clean_df)
    assert residual["total_residual_pii_hits"] == 0


def test_french_preprocessing_filters_french_stopwords_and_keeps_accents():
    df = pd.DataFrame(
        [
            {
                "ticket_id": "FR_001",
                "raw_question": (
                    "Bonjour Paul Martin,\n"
                    "Comment puis-je télécharger ma facture #FAC-2026-10 ? "
                    "Appelez-moi au 0612345678 ou paul@exemple.fr.\n"
                    "Cordialement,\nPaul Martin"
                ),
                "raw_response": "Votre facture est disponible dans l'espace client.",
                "category": "FACTURE",
                "intent": "telecharger_facture",
            }
        ]
    )
    prep = EmailTicketPreprocessor(spacy_model="fr_core_news_sm", prefer_spacy=False, language="fr")
    clean_df, _ = prep.transform_dataframe(df)

    q_clean = clean_df.loc[0, "question"]
    q_lda = clean_df.loc[0, "question_lda"]
    assert "[PERSON]" in q_clean
    assert "[PHONE]" in q_clean
    assert "[EMAIL]" in q_clean
    assert "Cordialement" not in q_clean
    assert "télécharger" in q_lda
    assert "facture" in q_lda
    assert "comment" not in q_lda.split()
    assert "bonjour" not in q_lda.split()
    assert audit_residual_pii(clean_df)["total_residual_pii_hits"] == 0


def test_formal_closing_yours_faithfully_and_honorifics_masked():
    df = pd.DataFrame(
        [
            {
                "ticket_id": "FORMAL_001",
                "raw_question": (
                    "Subject: Recommendation letter\n\n"
                    "Dear Sir or Madam,\n"
                    "I strongly recommend Mr. Mahmoudou and Dr. Claire Dupont for this role.\n\n"
                    "Yours faithfully,\n\n"
                    "Bouba\n"
                    "Student, ENSPM"
                ),
                "raw_response": "",
                "category": "OTHER",
                "intent": "other",
            }
        ]
    )
    prep = EmailTicketPreprocessor(prefer_spacy=False, language="en")
    clean_df, metrics = prep.transform_dataframe(df)
    cleaned = clean_df.loc[0, "question"]

    assert metrics.headers_removed == 1
    assert metrics.signatures_removed == 1
    assert "Mahmoudou" not in cleaned
    assert "Claire Dupont" not in cleaned
    assert "Bouba" not in cleaned
    assert "Yours faithfully" not in cleaned
    assert "Dear Sir or Madam" in cleaned
    assert "Mr. [PERSON]" in cleaned
    assert "Dr. [PERSON]" in cleaned


def test_silence_unauthenticated_hf_warnings_without_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_HUB_VERBOSITY", raising=False)
    _silence_unauthenticated_hf_warnings()
    assert logging.getLogger("huggingface_hub.utils._http").level == logging.ERROR


def test_detect_text_language_english_and_french():
    assert detect_text_language("Hello John, I ordered item #ORD-784512 and need my refund.") == "en"
    assert detect_text_language("Bonjour Marc, comment télécharger ma facture et changer mon adresse ?") == "fr"
    assert detect_text_language("Je veux annuler ma commande") == "fr"
    assert detect_text_language("") == "en"
