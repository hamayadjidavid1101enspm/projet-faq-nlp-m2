"""Module d'évaluation partagé (branche-DAVID & branche-KENZO) :
cohérence NPMI, score de Silhouette, couverture FAQ sur jeu de test et grille humaine.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.metrics.pairwise import cosine_similarity

from src.config import SEED


def _normalize_topic_words(
    topics: list[list[str]],
    valid_vocab: Optional[set[str]] = None,
    top_n: int = 10,
) -> list[list[str]]:
    """Convertit les termes de thèmes (y compris n-grammes) en unigrammes uniques compatibles NPMI."""
    normalized: list[list[str]] = []
    for topic in topics:
        seen: set[str] = set()
        tokens: list[str] = []
        for term in topic:
            for sub_tok in str(term).lower().split():
                if not sub_tok or sub_tok in seen:
                    continue
                if valid_vocab is not None and sub_tok not in valid_vocab:
                    continue
                seen.add(sub_tok)
                tokens.append(sub_tok)
                if len(tokens) >= top_n:
                    break
            if len(tokens) >= top_n:
                break
        if len(tokens) >= 2:
            normalized.append(tokens)
    return normalized


def _compute_npmi_sliding_window(
    topics: list[list[str]],
    tokenized_texts: list[list[str]],
    window_size: int = 10,
    eps: float = 1e-12,
) -> tuple[float, list[float]]:
    """Implémentation exacte de NPMI par fenêtre glissante (Röder et al., 2015)."""
    target_vocab = {w for topic in topics for w in topic}
    word_win_counts: Counter = Counter()
    pair_win_counts: Counter = Counter()
    total_windows = 0

    for doc in tokenized_texts:
        if not doc:
            continue
        if len(doc) <= window_size:
            windows = [doc]
        else:
            windows = [doc[i : i + window_size] for i in range(len(doc) - window_size + 1)]

        for win in windows:
            total_windows += 1
            unique_in_win = sorted(set(win) & target_vocab)
            for w in unique_in_win:
                word_win_counts[w] += 1
            for i in range(len(unique_in_win)):
                wi = unique_in_win[i]
                for j in range(i + 1, len(unique_in_win)):
                    pair_win_counts[(wi, unique_in_win[j])] += 1

    if total_windows == 0:
        return 0.0, [0.0 for _ in topics]

    per_topic_scores: list[float] = []
    for topic in topics:
        pair_scores: list[float] = []
        for i in range(len(topic)):
            for j in range(i + 1, len(topic)):
                w1, w2 = sorted((topic[i], topic[j]))
                p1 = word_win_counts[w1] / total_windows
                p2 = word_win_counts[w2] / total_windows
                p12 = pair_win_counts[(w1, w2)] / total_windows
                if p1 <= 0.0 or p2 <= 0.0 or p12 <= 0.0:
                    # Pénalité lissée si la paire ne co-occurre jamais dans la fenêtre
                    npmi = -1.0
                else:
                    pmi = math.log((p12 + eps) / (p1 * p2))
                    npmi = pmi / (-math.log(p12 + eps))
                pair_scores.append(float(np.clip(npmi, -1.0, 1.0)))
        per_topic_scores.append(float(np.mean(pair_scores)) if pair_scores else 0.0)

    mean_score = float(np.mean(per_topic_scores)) if per_topic_scores else 0.0
    return mean_score, per_topic_scores


def compute_npmi(
    topics: list[list[str]],
    tokenized_texts: list[list[str]],
    top_n: int = 10,
    window_size: int = 10,
    backend: str = "auto",
) -> dict[str, Any]:
    """Calcule la cohérence c_npmi sur un corpus tokenisé commun (Gensim ou fallback NumPy).

    Paramètres identiques requis entre LDA (branche-DAVID) et BERTopic (branche-KENZO)
    pour garantir une comparaison scientifiquement équitable.
    """
    vocab = {tok for doc in tokenized_texts for tok in doc}
    clean_topics = _normalize_topic_words(topics, valid_vocab=vocab, top_n=top_n)
    if not clean_topics or not tokenized_texts:
        return {
            "mean_npmi": 0.0,
            "per_topic_npmi": [],
            "n_topics_evaluated": 0,
            "backend": "empty",
        }

    use_gensim = backend in {"auto", "gensim"}
    if use_gensim:
        try:
            from gensim.corpora import Dictionary
            from gensim.models.coherencemodel import CoherenceModel

            dictionary = Dictionary(tokenized_texts)
            cm = CoherenceModel(
                topics=clean_topics,
                texts=tokenized_texts,
                dictionary=dictionary,
                coherence="c_npmi",
                window_size=window_size,
                processes=1,
            )
            per_topic = [float(x) for x in cm.get_coherence_per_topic()]
            mean_val = float(np.nanmean(per_topic)) if per_topic else 0.0
            return {
                "mean_npmi": mean_val,
                "per_topic_npmi": per_topic,
                "n_topics_evaluated": len(clean_topics),
                "backend": "gensim_c_npmi",
            }
        except Exception:
            if backend == "gensim":
                raise

    mean_val, per_topic = _compute_npmi_sliding_window(
        clean_topics,
        tokenized_texts,
        window_size=window_size,
    )
    return {
        "mean_npmi": mean_val,
        "per_topic_npmi": per_topic,
        "n_topics_evaluated": len(clean_topics),
        "backend": "sliding_window_numpy",
    }


def compute_silhouette_metrics(
    features: Any,
    labels: Iterable[int],
    metric: str = "cosine",
    sample_size: Optional[int] = 5000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Calcule le score de Silhouette en gérant proprement le cluster de bruit (-1 de BERTopic/HDBSCAN)."""
    label_arr = np.asarray(list(labels))
    n_total = len(label_arr)
    if n_total == 0:
        return {
            "silhouette_score": None,
            "n_total": 0,
            "n_clustered": 0,
            "outlier_ratio": 0.0,
            "n_valid_clusters": 0,
        }

    valid_mask = label_arr != -1
    n_clustered = int(valid_mask.sum())
    outlier_ratio = float(1.0 - (n_clustered / n_total))
    valid_labels = label_arr[valid_mask]
    unique_clusters = np.unique(valid_labels)

    if len(unique_clusters) < 2 or n_clustered <= len(unique_clusters):
        return {
            "silhouette_score": None,
            "n_total": n_total,
            "n_clustered": n_clustered,
            "outlier_ratio": outlier_ratio,
            "n_valid_clusters": int(len(unique_clusters)),
        }

    valid_features = features[valid_mask]
    eff_sample = min(sample_size, n_clustered) if sample_size is not None else None
    score = float(
        silhouette_score(
            valid_features,
            valid_labels,
            metric=metric,
            sample_size=eff_sample,
            random_state=seed,
        )
    )
    return {
        "silhouette_score": score,
        "n_total": n_total,
        "n_clustered": n_clustered,
        "outlier_ratio": outlier_ratio,
        "n_valid_clusters": int(len(unique_clusters)),
    }


def compute_external_cluster_metrics(
    predicted_labels: Iterable[int],
    reference_labels: Iterable[Any],
) -> dict[str, Any]:
    """Évaluation externe post-hoc (ARI, NMI, V-measure, Pureté) si des labels de référence existent."""
    pred = np.asarray(list(predicted_labels))
    ref = np.asarray(list(reference_labels), dtype=object)

    valid_mask = (pred != -1) & pd.notna(ref) & (ref != "UNKNOWN")
    if valid_mask.sum() < 2:
        return {"evaluated_samples": 0}

    pred_v = pred[valid_mask]
    ref_v = ref[valid_mask].astype(str)

    # Pureté des clusters : somme des effectifs majoritaires par cluster / total
    contingency = pd.crosstab(pred_v, ref_v)
    purity = float(contingency.max(axis=1).sum() / len(pred_v))

    return {
        "evaluated_samples": int(len(pred_v)),
        "ari": float(adjusted_rand_score(ref_v, pred_v)),
        "nmi": float(normalized_mutual_info_score(ref_v, pred_v)),
        "homogeneity": float(homogeneity_score(ref_v, pred_v)),
        "completeness": float(completeness_score(ref_v, pred_v)),
        "v_measure": float(v_measure_score(ref_v, pred_v)),
        "purity": purity,
    }


def compute_faq_coverage(
    test_questions: list[str],
    faq_questions: list[str],
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6),
    embedding_fn: Optional[Callable[[list[str]], np.ndarray]] = None,
    test_intents: Optional[list[str]] = None,
    stop_words: Optional[str | list[str]] = "english",
) -> dict[str, Any]:
    """Évalue la couverture de la FAQ générée sur le jeu de test inédit.

    Utilise par défaut la similarité cosinus TF-IDF (lexical), ou des embeddings
    denses si `embedding_fn` est fourni (sémantique, utilisé lors de la comparaison finale).
    """
    if not test_questions or not faq_questions:
        return {
            "n_test_questions": len(test_questions),
            "n_faq_questions": len(faq_questions),
            "coverage_by_threshold": {str(t): 0.0 for t in thresholds},
            "mean_max_similarity": 0.0,
            "median_max_similarity": 0.0,
            "uncovered_examples": [],
        }

    if embedding_fn is not None:
        test_vecs = np.asarray(embedding_fn(test_questions))
        faq_vecs = np.asarray(embedding_fn(faq_questions))
        mode = "dense_embeddings"
    else:
        vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            stop_words=stop_words,
        )
        vec.fit(test_questions + faq_questions)
        test_vecs = vec.transform(test_questions)
        faq_vecs = vec.transform(faq_questions)
        mode = "tfidf_cosine"

    sim_matrix = cosine_similarity(test_vecs, faq_vecs)
    best_faq_idx = sim_matrix.argmax(axis=1)
    max_sims = sim_matrix.max(axis=1)

    coverage_by_threshold = {
        f"{t:.2f}": float((max_sims >= t).mean()) for t in thresholds
    }

    mid_threshold = thresholds[len(thresholds) // 2]
    worst_order = np.argsort(max_sims)[:15]
    uncovered_examples = [
        {
            "test_question": test_questions[idx],
            "best_faq_match": faq_questions[int(best_faq_idx[idx])],
            "similarity": float(max_sims[idx]),
            "intent": test_intents[idx] if test_intents is not None else None,
        }
        for idx in worst_order
        if max_sims[idx] < mid_threshold
    ]

    intent_coverage: dict[str, float] = {}
    if test_intents is not None and len(test_intents) == len(test_questions):
        cov_df = pd.DataFrame(
            {
                "intent": test_intents,
                "covered": max_sims >= mid_threshold,
            }
        )
        intent_coverage = (
            cov_df.groupby("intent")["covered"].mean().sort_values().to_dict()
        )

    return {
        "similarity_mode": mode,
        "n_test_questions": len(test_questions),
        "n_faq_questions": len(faq_questions),
        "coverage_by_threshold": coverage_by_threshold,
        "reference_threshold": float(mid_threshold),
        "mean_max_similarity": float(np.mean(max_sims)),
        "median_max_similarity": float(np.median(max_sims)),
        "uncovered_examples": uncovered_examples,
        "per_intent_coverage": {str(k): float(v) for k, v in intent_coverage.items()},
    }


def create_human_evaluation_template(
    faq_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Construit la grille CSV d'évaluation humaine des réponses FAQ (critère 5 du sujet)."""
    template = pd.DataFrame(
        {
            "faq_id": faq_df["faq_id"].values if "faq_id" in faq_df.columns else range(len(faq_df)),
            "source_method": faq_df["source_method"].values if "source_method" in faq_df.columns else "LDA",
            "cluster_id": faq_df["cluster_id"].values if "cluster_id" in faq_df.columns else -1,
            "faq_question": faq_df["representative_question"].values
            if "representative_question" in faq_df.columns
            else faq_df.get("faq_question", ""),
            "generated_response": faq_df["generated_response"].values
            if "generated_response" in faq_df.columns
            else faq_df.get("historical_response", ""),
            "pertinence_1_5": "",
            "fidelite_source_1_5": "",
            "clarte_1_5": "",
            "completude_1_5": "",
            "hallucination_0_1": "",
            "commentaire_evaluateur": "",
        }
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        template.to_csv(output_path, index=False, encoding="utf-8")
    return template
