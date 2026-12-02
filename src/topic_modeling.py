"""Utilitaires UMAP, grille HDBSCAN, BERTopic, métriques et sélection FAQ."""

import itertools
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import umap
from bertopic import BERTopic
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance
from bertopic.vectorizers import ClassTfidfTransformer
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)

TEMPLATE_WORDS = {
    "help", "assistance", "assist", "want", "need", "wanna", "know", "like",
    "would", "ur", "got", "trying", "try", "possible", "ya", "gonna",
    "please", "hi", "hello", "hey", "sir", "madam", "tell", "use", "using",
    "getting", "checking", "check", "seeing", "looking", "make", "im", "ive",
    "question", "information", "calling",
}
BITEXT_NOISE_WORDS = {
    "don", "dont", "cant", "wont", "didnt", "doesnt", "isnt",
    "hte", "acn", "ned", "tyo", "helo", "fo", "na", "ot",
    "uhelp", "ushow", "ihave", "utell",
}
DEFAULT_OFFENSIVE_WORDS = {
    "bloody", "damn", "damned", "goddamn", "freaking", "frigging",
    "hell", "crap", "stupid", "fuck", "fucking", "shit", "bullshit",
    "bitch", "ass", "asshole", "bastard", "pissed", "wtf", "sucks", "suck",
}


def get_or_compute_umap(
    embeddings: np.ndarray,
    cache_path: Path | str | None = None,
    n_neighbors: int = 30,
    n_components: int = 5,
    min_dist: float = 0.0,
    metric: str = "cosine",
    random_state: int = 42,
) -> np.ndarray:
    """Réduit les embeddings avec UMAP (ou recharge le cache si compatible)."""
    path = Path(cache_path) if cache_path is not None else None
    if path is not None and path.exists():
        reduced = np.load(path)
        if reduced.shape == (len(embeddings), n_components):
            return reduced

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    reduced = reducer.fit_transform(embeddings)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, reduced)
    return reduced


def evaluate_clustering(
    labels: Sequence[int],
    X: np.ndarray,
    y_true: Sequence,
    sample_size: int = 5000,
    random_state: int = 42,
) -> dict:
    """Calcule les métriques externes (NMI, ARI, homogénéité, complétude) et silhouette."""
    labels_arr = np.asarray(labels)
    y_arr = np.asarray(y_true)
    mask = labels_arr != -1
    n_clusters = len(set(labels_arr[mask]))
    res = {
        "n_clusters": n_clusters,
        "noise_%": round(float(100 * (~mask).mean()), 1),
    }
    if mask.sum() > 1 and n_clusters > 1:
        res["NMI"] = round(float(normalized_mutual_info_score(y_arr[mask], labels_arr[mask])), 3)
        res["ARI"] = round(float(adjusted_rand_score(y_arr[mask], labels_arr[mask])), 3)
        h, c, _ = homogeneity_completeness_v_measure(y_arr[mask], labels_arr[mask])
        res["homogeneity"] = round(float(h), 3)
        res["completeness"] = round(float(c), 3)
        res["silhouette"] = round(
            float(
                silhouette_score(
                    X[mask],
                    labels_arr[mask],
                    sample_size=min(sample_size, int(mask.sum())),
                    random_state=random_state,
                )
            ),
            3,
        )
    return res


def grid_search_hdbscan(
    reduced: np.ndarray,
    y_true: Sequence,
    min_cluster_sizes: Iterable[int] = (40, 80, 120, 200),
    min_samples_list: Iterable[int] = (5, 10, 20),
    random_state: int = 42,
) -> pd.DataFrame:
    """Évalue une grille (min_cluster_size, min_samples) HDBSCAN sur l'espace réduit."""
    rows = []
    for mcs, ms in itertools.product(min_cluster_sizes, min_samples_list):
        labels = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric="euclidean",
            cluster_selection_method="eom",
        ).fit_predict(reduced)
        rows.append(
            {"min_cluster_size": mcs, "min_samples": ms}
            | evaluate_clustering(labels, reduced, y_true, random_state=random_state)
        )
    return (
        pd.DataFrame(rows)
        .sort_values("NMI", ascending=False)
        .reset_index(drop=True)
    )


def select_hdbscan_params(
    grid: pd.DataFrame,
    min_clusters: int = 20,
    max_clusters: int = 80,
    max_noise: float = 20.0,
) -> pd.Series:
    """Sélectionne la meilleure configuration respectant la plage de clusters et le bruit max."""
    ok = grid[
        grid["n_clusters"].between(min_clusters, max_clusters)
        & (grid["noise_%"] < max_noise)
    ]
    return (ok if len(ok) else grid).iloc[0]


def build_bertopic_model(
    embedding_model,
    min_cluster_size: int,
    min_samples: int,
    extra_stop_words: Iterable[str] | None = None,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | float = 2,
    max_df: int | float = 0.6,
    token_pattern: str = r"(?u)\b[a-zA-Z]{3,}\b",
    top_n_words: int = 10,
    verbose: bool = True,
) -> tuple[BERTopic, CountVectorizer, ClassTfidfTransformer, dict]:
    """Construit un modèle BERTopic pré-réduit avec représentation c-TF-IDF + MMR + KeyBERT."""
    stop_words = set(ENGLISH_STOP_WORDS) | TEMPLATE_WORDS | BITEXT_NOISE_WORDS | DEFAULT_OFFENSIVE_WORDS
    if extra_stop_words:
        stop_words |= set(extra_stop_words)

    vectorizer = CountVectorizer(
        stop_words=list(stop_words),
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        token_pattern=token_pattern,
    )
    ctfidf = ClassTfidfTransformer(reduce_frequent_words=True)
    representation = {
        "MMR": MaximalMarginalRelevance(diversity=0.3),
        "KeyBERT": KeyBERTInspired(),
    }
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        ),
        vectorizer_model=vectorizer,
        ctfidf_model=ctfidf,
        representation_model=representation,
        top_n_words=top_n_words,
        calculate_probabilities=False,
        verbose=verbose,
    )
    return topic_model, vectorizer, ctfidf, representation


def compute_npmi(
    topic_model: BERTopic,
    docs: Sequence[str],
    vectorizer: CountVectorizer,
    top_n: int = 10,
) -> dict[str, float]:
    """Calcule la cohérence c_npmi pour les aspects Main, MMR et KeyBERT."""
    analyzer = vectorizer.build_analyzer()
    tokens = [analyzer(d) for d in docs]
    dico = Dictionary(tokens)

    def _npmi_for(topic_dict):
        tw = [
            [w for w, _ in ws[:top_n] if w in dico.token2id]
            for t, ws in topic_dict.items()
            if t != -1
        ]
        tw = [w for w in tw if len(w) > 1]
        if not tw:
            return float("nan")
        return round(
            float(
                CoherenceModel(
                    topics=tw, texts=tokens, dictionary=dico, coherence="c_npmi"
                ).get_coherence()
            ),
            3,
        )

    aspects = topic_model.get_topics(full=True)
    return {name: _npmi_for(aspects[name]) for name in ("Main", "MMR", "KeyBERT") if name in aspects}


def representative_ids(
    df: pd.DataFrame,
    emb: np.ndarray,
    k: int = 3,
    bad_flags: tuple[str, ...] = ("W", "Z", "Q", "K"),
) -> dict[int, list[int]]:
    """
    Retourne {topic: [positions des k questions les plus proches du centroïde]}
    en privilégiant les questions sans fautes/bruit (`bad_flags`).
    """
    clean = ~df["flags"].fillna("").apply(lambda f: any(c in f for c in bad_flags)).values
    out = {}
    for t, idx in df[df["topic"] != -1].groupby("topic").indices.items():
        cand = idx[clean[idx]]
        if len(cand) < k:
            cand = idx
        centroid = emb[cand].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        out[int(t)] = [int(i) for i in cand[np.argsort(-(emb[cand] @ centroid))[:k]]]
    return out
