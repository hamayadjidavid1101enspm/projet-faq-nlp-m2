"""Chargement des datasets (Bitext, Enron, CSV personnalisé) et découpage Train/Test reproductible."""

from __future__ import annotations

import itertools
import logging
import os
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BITEXT_HF_DATASET,
    ENRON_FALLBACK_HF_DATASET,
    ENRON_HF_DATASET,
    SEED,
)


def _silence_unauthenticated_hf_warnings() -> None:
    """Masque l'avertissement HF_TOKEN lors de la lecture anonyme des datasets publics."""
    if os.environ.get("HF_TOKEN"):
        return
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    warnings.filterwarnings(
        "ignore",
        message=r".*unauthenticated requests to the HF Hub.*",
        category=UserWarning,
    )
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
    try:
        from huggingface_hub.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
    except Exception:
        pass


def load_bitext_dataset(
    max_samples: Optional[int] = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Charge le corpus Bitext Customer Support depuis Hugging Face.

    Retourne un DataFrame normalisé contenant :
    ticket_id, raw_question, raw_response, category, intent, source_dataset.
    """
    _silence_unauthenticated_hf_warnings()
    from datasets import load_dataset

    ds = load_dataset(BITEXT_HF_DATASET, split="train")
    df = ds.to_pandas()

    if max_samples is not None and max_samples < len(df):
        if "intent" in df.columns and df["intent"].nunique() > 1:
            df, _ = train_test_split(
                df,
                train_size=max_samples,
                stratify=df["intent"],
                random_state=seed,
            )
        else:
            df = df.sample(n=max_samples, random_state=seed)

    df = df.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "ticket_id": [f"BITEXT_{i:05d}" for i in range(len(df))],
            "raw_question": df["instruction"].fillna("").astype(str),
            "raw_response": df["response"].fillna("").astype(str),
            "category": df["category"].fillna("UNKNOWN").astype(str) if "category" in df.columns else "UNKNOWN",
            "intent": df["intent"].fillna("UNKNOWN").astype(str) if "intent" in df.columns else "UNKNOWN",
            "source_dataset": "bitext_customer_support",
        }
    )
    return out


def load_enron_sample(
    n_samples: int = 500,
    seed: int = SEED,
    min_chars: int = 60,
) -> pd.DataFrame:
    """Charge un échantillon d'emails Enron en streaming depuis Hugging Face.

    Le mode streaming évite de télécharger l'archive complète (>1 Go) sur Colab.
    Utilisé pour valider le nettoyage de vrais emails (en-têtes, signatures, téléphones, noms).
    """
    _silence_unauthenticated_hf_warnings()
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    dataset_used = ENRON_HF_DATASET

    try:
        stream = load_dataset(ENRON_HF_DATASET, split="train", streaming=True)
        stream = stream.shuffle(buffer_size=max(1000, n_samples * 3), seed=seed)
        for item in itertools.islice(stream, n_samples * 4):
            body = str(item.get("body") or "").strip()
            subject = str(item.get("subject") or "").strip()
            sender = str(item.get("from") or "").strip()
            if len(body) < min_chars:
                continue
            # Reconstitue un email réaliste avec en-tête si disponible pour tester le nettoyeur complet
            raw_email = (
                f"From: {sender}\nSubject: {subject}\n\n{body}"
                if sender or subject
                else body
            )
            rows.append(
                {
                    "ticket_id": f"ENRON_{len(rows):05d}",
                    "raw_question": raw_email,
                    "subject": subject,
                    "sender": sender,
                    "source_dataset": dataset_used,
                }
            )
            if len(rows) >= n_samples:
                break
    except Exception:
        dataset_used = ENRON_FALLBACK_HF_DATASET
        ds = load_dataset(ENRON_FALLBACK_HF_DATASET, split="train")
        ds = ds.shuffle(seed=seed)
        for item in itertools.islice(ds, n_samples * 2):
            body = str(item.get("email_body") or "").strip()
            subject = str(item.get("subject_line") or "").strip()
            if len(body) < min_chars:
                continue
            rows.append(
                {
                    "ticket_id": f"ENRON_{len(rows):05d}",
                    "raw_question": body,
                    "subject": subject,
                    "sender": "",
                    "source_dataset": dataset_used,
                }
            )
            if len(rows) >= n_samples:
                break

    return pd.DataFrame(rows)


def load_custom_dataset(
    path: str | Path,
    question_col: str = "question",
    response_col: Optional[str] = "response",
    id_col: Optional[str] = "ticket_id",
    category_col: Optional[str] = "category",
    intent_col: Optional[str] = "intent",
) -> pd.DataFrame:
    """Charge un dataset local (CSV, Parquet ou JSON/JSONL) et harmonise ses colonnes."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(file_path)
    elif suffix in {".json", ".jsonl"}:
        df = pd.read_json(file_path, lines=(suffix == ".jsonl"))
    else:
        raise ValueError(f"Format de fichier non supporté : {suffix}")

    if question_col not in df.columns:
        raise KeyError(f"Colonne question '{question_col}' absente de {file_path}")

    df = df.reset_index(drop=True)
    ticket_ids = (
        df[id_col].astype(str)
        if id_col and id_col in df.columns
        else [f"TICKET_{i:05d}" for i in range(len(df))]
    )
    responses = (
        df[response_col].fillna("").astype(str)
        if response_col and response_col in df.columns
        else pd.Series([""] * len(df))
    )
    categories = (
        df[category_col].fillna("UNKNOWN").astype(str)
        if category_col and category_col in df.columns
        else pd.Series(["UNKNOWN"] * len(df))
    )
    intents = (
        df[intent_col].fillna("UNKNOWN").astype(str)
        if intent_col and intent_col in df.columns
        else pd.Series(["UNKNOWN"] * len(df))
    )

    return pd.DataFrame(
        {
            "ticket_id": ticket_ids,
            "raw_question": df[question_col].fillna("").astype(str),
            "raw_response": responses,
            "category": categories,
            "intent": intents,
            "source_dataset": file_path.stem,
        }
    )


def load_twitter_support_kaggle(
    csv_path: str | Path,
    max_samples: Optional[int] = 25000,
    min_question_words: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Charge `twcs.csv` (Kaggle: thoughtvector/customer-support-on-twitter) et reconstruit
    les paires (question client inbound -> réponse support outbound).
    """
    df = pd.read_csv(
        csv_path,
        usecols=["tweet_id", "author_id", "inbound", "text", "response_tweet_id"],
        dtype={"tweet_id": str, "author_id": str, "text": str, "response_tweet_id": str},
    )
    df["inbound"] = df["inbound"].astype(str).str.lower().isin({"true", "1"})
    df["text"] = df["text"].fillna("").astype(str)

    outbound_df = df[~df["inbound"]].dropna(subset=["tweet_id"]).drop_duplicates("tweet_id")
    reply_text_map = dict(zip(outbound_df["tweet_id"], outbound_df["text"]))
    reply_brand_map = dict(zip(outbound_df["tweet_id"], outbound_df["author_id"].fillna("UNKNOWN")))

    inbound_df = df[df["inbound"] & df["response_tweet_id"].notna()].copy()
    inbound_df["first_reply_id"] = inbound_df["response_tweet_id"].str.split(",").str[0].str.strip()
    inbound_df["raw_response"] = inbound_df["first_reply_id"].map(reply_text_map)
    inbound_df["brand"] = inbound_df["first_reply_id"].map(reply_brand_map).fillna("UNKNOWN")

    paired = inbound_df[
        inbound_df["raw_response"].notna()
        & (inbound_df["text"].str.split().str.len() >= min_question_words)
        & (inbound_df["raw_response"].str.strip() != "")
    ].copy()

    if max_samples is not None and max_samples < len(paired):
        paired = paired.sample(n=max_samples, random_state=seed)

    paired = paired.reset_index(drop=True)
    return pd.DataFrame(
        {
            "ticket_id": "TWCS_" + paired["tweet_id"].astype(str),
            "raw_question": paired["text"],
            "raw_response": paired["raw_response"].astype(str),
            "category": paired["brand"].astype(str),
            "intent": "UNKNOWN",
            "source_dataset": "kaggle_twitter_support",
        }
    )


def get_noisy_email_demo_fixture() -> pd.DataFrame:
    """Jeu de démonstration synthétique réaliste (emails bruités EN/FR) pour tests et soutenance."""
    records = [
        {
            "ticket_id": "DEMO_001",
            "raw_question": (
                "From: john.miller@example.com\n"
                "Subject: Order cancellation request\n\n"
                "Hello Support,\n"
                "My name is John Miller and I would like to cancel my order #ORD-784512 placed yesterday.\n"
                "You can reach me at +1 (415) 890-3321 or john.miller@example.com.\n\n"
                "Best regards,\n"
                "John Miller\n"
                "Senior Product Analyst | Acme Corp\n"
                "Tel: 415-890-3321"
            ),
            "raw_response": (
                "Hi John Miller,\n"
                "We have cancelled order #ORD-784512. Contact support@shopdemo.com if needed.\n\n"
                "Kind regards,\n"
                "Sarah Connor\n"
                "Customer Care Team"
            ),
            "category": "ORDER",
            "intent": "cancel_order",
        },
        {
            "ticket_id": "DEMO_002",
            "raw_question": (
                "Hi,\n"
                "I still haven't received my refund on IBAN FR76 3000 6000 0112 3456 7890 189 "
                "for invoice INV-2026-991. Please check https://portal.example.org/status/991.\n\n"
                "-----Original Message-----\n"
                "From: billing@shopdemo.com\n"
                "Sent: Monday, Nov 10, 2026\n"
                "Subject: Re: Refund\n"
                "> Your refund is pending."
            ),
            "raw_response": (
                "Hello,\n"
                "Your refund for invoice INV-2026-991 has been processed to your bank account."
            ),
            "category": "REFUND",
            "intent": "track_refund",
        },
        {
            "ticket_id": "DEMO_003",
            "raw_question": (
                "Bonjour,\n"
                "Je n'arrive plus à réinitialiser mon mot de passe sur le portail depuis l'IP 192.168.14.22.\n"
                "Merci de me rappeler au 06 12 34 56 78.\n\n"
                "Cordialement,\n"
                "Marie Dupont\n"
                "Directrice Marketing"
            ),
            "raw_response": (
                "Bonjour Marie Dupont,\n"
                "Un lien de réinitialisation vient d'être envoyé à marie.dupont@client.fr."
            ),
            "category": "ACCOUNT",
            "intent": "recover_password",
        },
        {
            "ticket_id": "DEMO_004",
            "raw_question": (
                "Where can I download my monthly invoice for account ACC-44902?\n"
                "Thanks, how do I access billing history?\n"
                "-- \n"
                "David Chen | +44 20 7946 0921"
            ),
            "raw_response": (
                "You can download all monthly invoices directly from the Billing section of your account."
            ),
            "category": "INVOICE",
            "intent": "get_invoice",
        },
    ]
    df = pd.DataFrame(records)
    df["source_dataset"] = "noisy_email_demo"
    return df


def assign_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = SEED,
    stratify_col: Optional[str] = "intent",
) -> pd.DataFrame:
    """Assigne de façon déterministe un découpage train/test (80%/20%) pour évaluer la couverture FAQ."""
    result = df.copy()
    indices = np.arange(len(result))

    stratify_values = None
    if stratify_col and stratify_col in result.columns:
        counts = result[stratify_col].value_counts(dropna=False)
        if len(counts) > 1 and (counts >= 2).all():
            stratify_values = result[stratify_col]

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_values,
    )
    split_arr = np.empty(len(result), dtype=object)
    split_arr[train_idx] = "train"
    split_arr[test_idx] = "test"
    result["split"] = split_arr
    return result


def compute_eda_summary(df: pd.DataFrame, text_col: str = "raw_question") -> dict[str, Any]:
    """Calcule les statistiques descriptives de base pour la revue d'exploration (EDA)."""
    texts = df[text_col].fillna("").astype(str)
    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()

    summary: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_empty_texts": int((texts.str.strip() == "").sum()),
        "n_exact_duplicates": int(texts.duplicated().sum()),
        "char_length": {
            "mean": float(char_lens.mean()) if len(df) else 0.0,
            "median": float(char_lens.median()) if len(df) else 0.0,
            "p95": float(char_lens.quantile(0.95)) if len(df) else 0.0,
            "max": int(char_lens.max()) if len(df) else 0,
        },
        "word_length": {
            "mean": float(word_lens.mean()) if len(df) else 0.0,
            "median": float(word_lens.median()) if len(df) else 0.0,
            "p95": float(word_lens.quantile(0.95)) if len(df) else 0.0,
            "max": int(word_lens.max()) if len(df) else 0,
        },
    }
    if "category" in df.columns:
        summary["n_categories"] = int(df["category"].nunique())
        summary["top_categories"] = df["category"].value_counts().head(15).to_dict()
    if "intent" in df.columns:
        summary["n_intents"] = int(df["intent"].nunique())
    if "split" in df.columns:
        summary["split_counts"] = df["split"].value_counts().to_dict()
    return summary
