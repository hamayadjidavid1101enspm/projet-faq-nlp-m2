"""Lot A (Personne 1) — Tâche 2 : Vectorisation TF-IDF, optimisation de K,
clustering LDA, interprétation des thèmes, extraction des questions représentatives et visualisations.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import SEED
from src.evaluation import (
    compute_external_cluster_metrics,
    compute_npmi,
    compute_silhouette_metrics,
)


def _minmax_norm(values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return values
    vmin, vmax = float(np.min(values)), float(np.max(values))
    if math.isclose(vmin, vmax):
        return np.ones_like(values, dtype=float) * 0.5
    return (values - vmin) / (vmax - vmin)


_SLANG_RE = re.compile(r"\b(?:ur|u|pls|plz|thx|idk|asap|gonna|wanna)\b", re.IGNORECASE)
_ECHO_WORD_RE = re.compile(r"\b([a-z]{3,})\s+\1\b", re.IGNORECASE)
_PLACEHOLDER_RE = re.compile(r"\[[A-Z_]+\]")


def _question_readability_score(text: str) -> float:
    """Heuristique non supervisée (0..1) favorisant les questions FAQ bien formulées."""
    clean = str(text or "").strip()
    if not clean:
        return 0.0
    score = 0.5
    word_count = len(clean.split())
    if clean.endswith("?"):
        score += 0.25
    if 6 <= word_count <= 20:
        score += 0.15
    if clean[0].isupper():
        score += 0.05
    if _SLANG_RE.search(clean):
        score -= 0.30
    if _ECHO_WORD_RE.search(clean):
        score -= 0.25
    if _PLACEHOLDER_RE.search(clean):
        score -= 0.15
    return float(np.clip(score, 0.0, 1.0))


class LDAClusterPipeline:
    """Pipeline complet TF-IDF + LDA pour le Lot A."""

    def __init__(
        self,
        n_topics: int = 20,
        vectorizer_type: str = "tfidf",
        max_features: int = 5000,
        min_df: int | float = 10,
        max_df: float = 0.85,
        ngram_range: tuple[int, int] = (1, 1),
        learning_method: str = "batch",
        max_iter: int = 35,
        doc_topic_prior: Optional[float] = None,
        topic_word_prior: Optional[float] = None,
        seed: int = SEED,
    ) -> None:
        if vectorizer_type not in {"tfidf", "bow"}:
            raise ValueError("vectorizer_type doit être 'tfidf' ou 'bow'")

        self.n_topics = n_topics
        self.vectorizer_type = vectorizer_type
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range
        self.learning_method = learning_method
        self.max_iter = max_iter
        self.doc_topic_prior = doc_topic_prior
        self.topic_word_prior = topic_word_prior
        self.seed = seed

        self.vectorizer: Optional[TfidfVectorizer | CountVectorizer] = None
        self.lda_model: Optional[LatentDirichletAllocation] = None
        self.doc_term_matrix: Any = None
        self.doc_topic_matrix: Optional[np.ndarray] = None
        self.feature_names: Optional[np.ndarray] = None
        self.valid_mask_: Optional[np.ndarray] = None

    def _build_vectorizer(self, n_docs: int) -> TfidfVectorizer | CountVectorizer:
        eff_min_df = self.min_df
        if isinstance(eff_min_df, int) and n_docs < max(30, eff_min_df * 5):
            eff_min_df = 1
        eff_max_df = self.max_df if n_docs >= 10 else 1.0

        common_kwargs = {
            "max_features": self.max_features,
            "min_df": eff_min_df,
            "max_df": eff_max_df,
            "ngram_range": self.ngram_range,
            "lowercase": True,
            "token_pattern": r"(?u)\b[a-zA-ZÀ-ÿ][a-zA-ZÀ-ÿ]+\b",
        }
        if self.vectorizer_type == "tfidf":
            return TfidfVectorizer(**common_kwargs, sublinear_tf=True)
        return CountVectorizer(**common_kwargs)

    def fit(self, texts: list[str]) -> "LDAClusterPipeline":
        """Vectorise les textes et entraîne le modèle LDA."""
        clean_texts = [str(t or "").strip() for t in texts]
        self.valid_mask_ = np.array([len(t) > 0 for t in clean_texts], dtype=bool)
        if not self.valid_mask_.any():
            raise ValueError("Aucun document non vide pour entraîner LDA.")

        self.vectorizer = self._build_vectorizer(len(clean_texts))
        self.doc_term_matrix = self.vectorizer.fit_transform(clean_texts)
        self.feature_names = self.vectorizer.get_feature_names_out()

        self.lda_model = LatentDirichletAllocation(
            n_components=self.n_topics,
            doc_topic_prior=self.doc_topic_prior,
            topic_word_prior=self.topic_word_prior,
            learning_method=self.learning_method,
            max_iter=self.max_iter,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.doc_topic_matrix = self.lda_model.fit_transform(self.doc_term_matrix)
        return self

    def transform(self, texts: list[str]) -> tuple[Any, np.ndarray, np.ndarray]:
        """Projette de nouveaux documents dans l'espace vectoriel et les thèmes LDA."""
        if self.vectorizer is None or self.lda_model is None:
            raise RuntimeError("Le modèle doit d'abord être entraîné via fit().")
        clean_texts = [str(t or "").strip() for t in texts]
        dtm = self.vectorizer.transform(clean_texts)
        theta = self.lda_model.transform(dtm)
        labels = theta.argmax(axis=1)
        return dtm, theta, labels

    def get_doc_labels(self) -> np.ndarray:
        if self.doc_topic_matrix is None:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        return self.doc_topic_matrix.argmax(axis=1)

    def get_doc_max_probs(self) -> np.ndarray:
        if self.doc_topic_matrix is None:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        return self.doc_topic_matrix.max(axis=1)

    def get_topics(self, top_n: int = 10) -> list[list[str]]:
        """Retourne la liste des top_n mots-clés pour chaque thème."""
        if self.lda_model is None or self.feature_names is None:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        topics: list[list[str]] = []
        for comp in self.lda_model.components_:
            top_indices = np.argsort(comp)[::-1][:top_n]
            topics.append([str(self.feature_names[idx]) for idx in top_indices])
        return topics

    def get_topic_weights(self, top_n: int = 10) -> list[list[tuple[str, float]]]:
        """Retourne les paires (mot, probabilité normalisée) pour chaque thème."""
        if self.lda_model is None or self.feature_names is None:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        weighted_topics: list[list[tuple[str, float]]] = []
        for comp in self.lda_model.components_:
            norm_comp = comp / (comp.sum() + 1e-12)
            top_indices = np.argsort(norm_comp)[::-1][:top_n]
            weighted_topics.append(
                [(str(self.feature_names[idx]), float(norm_comp[idx])) for idx in top_indices]
            )
        return weighted_topics

    def evaluate(
        self,
        tokenized_texts: list[list[str]],
        reference_labels: Optional[list[str]] = None,
        top_n_npmi: int = 10,
        silhouette_sample_size: Optional[int] = 5000,
    ) -> dict[str, Any]:
        """Calcule NPMI, Silhouette (TF-IDF et espace thèmes), Perplexité et métriques externes."""
        if self.lda_model is None or self.doc_topic_matrix is None:
            raise RuntimeError("Le modèle n'est pas entraîné.")

        labels = self.get_doc_labels()
        topics = self.get_topics(top_n=top_n_npmi)
        topics_top5 = [t[:5] for t in topics]

        npmi_res = compute_npmi(topics, tokenized_texts, top_n=top_n_npmi)
        npmi_top5_res = compute_npmi(topics_top5, tokenized_texts, top_n=5)
        sil_tfidf = compute_silhouette_metrics(
            self.doc_term_matrix,
            labels,
            metric="cosine",
            sample_size=silhouette_sample_size,
            seed=self.seed,
        )
        sil_topic = compute_silhouette_metrics(
            self.doc_topic_matrix,
            labels,
            metric="cosine",
            sample_size=silhouette_sample_size,
            seed=self.seed,
        )

        metrics: dict[str, Any] = {
            "n_topics": self.n_topics,
            "vectorizer_type": self.vectorizer_type,
            "n_documents": int(self.doc_topic_matrix.shape[0]),
            "vocab_size": int(len(self.feature_names)) if self.feature_names is not None else 0,
            "mean_npmi": float(npmi_res["mean_npmi"]),
            "mean_npmi_top5": float(npmi_top5_res["mean_npmi"]),
            "per_topic_npmi": npmi_res["per_topic_npmi"],
            "npmi_backend": npmi_res["backend"],
            "silhouette_tfidf_cosine": sil_tfidf["silhouette_score"],
            "silhouette_topic_cosine": sil_topic["silhouette_score"],
            "n_active_clusters": sil_tfidf["n_valid_clusters"],
            "perplexity": float(self.lda_model.perplexity(self.doc_term_matrix)),
            "log_likelihood": float(self.lda_model.score(self.doc_term_matrix)),
        }

        if reference_labels is not None:
            metrics["external_metrics"] = compute_external_cluster_metrics(labels, reference_labels)
        return metrics

    def build_topic_summary(
        self,
        df: pd.DataFrame,
        tokenized_texts: list[list[str]],
        top_n: int = 8,
    ) -> pd.DataFrame:
        """Construit un tableau interprétable des thèmes (effectif, mots-clés, NPMI, catégorie dominante)."""
        labels = self.get_doc_labels()
        topics = self.get_topics(top_n=10)
        npmi_res = compute_npmi(topics, tokenized_texts, top_n=10)
        per_topic_npmi = npmi_res["per_topic_npmi"]

        rows: list[dict[str, Any]] = []
        total_docs = len(df)
        for k in range(self.n_topics):
            mask = labels == k
            count = int(mask.sum())
            kw_str = ", ".join(topics[k][:top_n])
            row: dict[str, Any] = {
                "cluster_id": k,
                "doc_count": count,
                "share_pct": round(100.0 * count / max(1, total_docs), 2),
                "top_keywords": kw_str,
                "topic_npmi": round(float(per_topic_npmi[k]), 4) if k < len(per_topic_npmi) else None,
            }
            if "category" in df.columns and count > 0:
                cat_counts = df.loc[mask, "category"].value_counts()
                row["dominant_category"] = str(cat_counts.index[0])
                row["category_purity"] = round(float(cat_counts.iloc[0] / count), 4)
            if "intent" in df.columns and count > 0:
                int_counts = df.loc[mask, "intent"].value_counts()
                row["dominant_intent"] = str(int_counts.index[0])
                row["intent_purity"] = round(float(int_counts.iloc[0] / count), 4)
            rows.append(row)

        return pd.DataFrame(rows).sort_values("doc_count", ascending=False).reset_index(drop=True)

    def extract_representative_questions(
        self,
        df: pd.DataFrame,
        min_total_questions: int = 32,
        max_per_cluster: int = 4,
        diversity_lambda: float = 0.7,
        question_col: str = "question",
        response_col: str = "response",
    ) -> pd.DataFrame:
        """Extrait les questions représentatives de chaque cluster avec diversité MMR.

        Garantit au moins 1 question par cluster actif, puis complète proportionnellement
        à la taille des clusters afin d'atteindre >= `min_total_questions` (exigence >= 30 FAQ).
        """
        if self.doc_topic_matrix is None or self.doc_term_matrix is None:
            raise RuntimeError("Le modèle doit d'abord être entraîné via fit().")

        labels = self.get_doc_labels()
        probs = self.get_doc_max_probs()
        topics = self.get_topics(top_n=6)

        active_clusters = [k for k in range(self.n_topics) if int((labels == k).sum()) > 0]
        if not active_clusters:
            return pd.DataFrame()

        # Allocation du nombre de questions à extraire par cluster
        cluster_sizes = {k: int((labels == k).sum()) for k in active_clusters}
        quotas = {k: 1 for k in active_clusters}
        remaining = max(0, min_total_questions - len(active_clusters))

        sorted_by_size = sorted(active_clusters, key=lambda k: cluster_sizes[k], reverse=True)
        while remaining > 0:
            progressed = False
            for k in sorted_by_size:
                if quotas[k] < min(max_per_cluster, cluster_sizes[k]):
                    quotas[k] += 1
                    remaining -= 1
                    progressed = True
                    if remaining == 0:
                        break
            if not progressed:
                break

        faq_rows: list[dict[str, Any]] = []
        seen_questions_norm: set[str] = set()

        for k in active_clusters:
            idx_k = np.where(labels == k)[0]
            sub_matrix = self.doc_term_matrix[idx_k]
            centroid = np.asarray(sub_matrix.mean(axis=0))
            centroid_sims = cosine_similarity(sub_matrix, centroid).ravel()
            cluster_probs = probs[idx_k]

            # Score de centralité combiné (probabilité thème + centroïde + qualité rédactionnelle)
            readability = np.array(
                [_question_readability_score(str(df.iloc[int(i)][question_col])) for i in idx_k],
                dtype=float,
            )
            base_scores = (
                0.50 * _minmax_norm(cluster_probs)
                + 0.40 * _minmax_norm(centroid_sims)
                + 0.10 * readability
            )
            pair_sims = cosine_similarity(sub_matrix)

            selected_local: list[int] = []
            target_q = quotas[k]

            # Sélection MMR itérative évitant les doublons quasi-identiques
            candidate_order = np.argsort(base_scores)[::-1]
            while len(selected_local) < target_q and len(selected_local) < len(idx_k):
                best_local = None
                best_mmr = -1e9
                for local_i in candidate_order:
                    if local_i in selected_local:
                        continue
                    global_i = int(idx_k[local_i])
                    q_text = str(df.iloc[global_i][question_col]).strip()
                    q_key = q_text.lower()
                    if not q_text or q_key in seen_questions_norm:
                        continue

                    if not selected_local:
                        mmr_score = float(base_scores[local_i])
                    else:
                        max_redundancy = float(np.max(pair_sims[local_i, selected_local]))
                        mmr_score = (
                            diversity_lambda * float(base_scores[local_i])
                            - (1.0 - diversity_lambda) * max_redundancy
                        )
                    if mmr_score > best_mmr:
                        best_mmr = mmr_score
                        best_local = local_i

                if best_local is None:
                    break
                selected_local.append(int(best_local))
                g_idx = int(idx_k[best_local])
                q_text = str(df.iloc[g_idx][question_col]).strip()
                seen_questions_norm.add(q_text.lower())

                row = {
                    "faq_id": f"LDA_FAQ_{len(faq_rows) + 1:03d}",
                    "source_method": "LDA",
                    "cluster_id": int(k),
                    "rank_in_cluster": len(selected_local),
                    "ticket_id": str(df.iloc[g_idx]["ticket_id"]),
                    "topic_keywords": ", ".join(topics[k]),
                    "representative_question": q_text,
                    "historical_response": (
                        str(df.iloc[g_idx][response_col]).strip()
                        if response_col in df.columns
                        else ""
                    ),
                    "topic_prob": round(float(cluster_probs[best_local]), 4),
                    "centroid_similarity": round(float(centroid_sims[best_local]), 4),
                    "cluster_size": cluster_sizes[k],
                }
                if "category" in df.columns:
                    row["category"] = str(df.iloc[g_idx]["category"])
                if "intent" in df.columns:
                    row["intent"] = str(df.iloc[g_idx]["intent"])
                faq_rows.append(row)

        return pd.DataFrame(faq_rows)

    def save_pyldavis_html(self, output_path: Path, mds: str = "pcoa") -> bool:
        """Génère la visualisation interactive pyLDAvis si le module est disponible."""
        if self.lda_model is None or self.doc_term_matrix is None or self.vectorizer is None:
            raise RuntimeError("Le modèle doit d'abord être entraîné via fit().")

        # Isole pyLDAvis dans catch_warnings pour éviter qu'il ne réactive les
        # DeprecationWarning globaux (ex. jupyter_client/session.py sous Colab Python 3.13).
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            prepare_fn = None
            save_html_fn = None
            try:
                import pyLDAvis
                import pyLDAvis.lda_model as pyldavis_sk

                prepare_fn = pyldavis_sk.prepare
                save_html_fn = pyLDAvis.save_html
            except Exception:
                try:
                    import pyLDAvis
                    import pyLDAvis.sklearn as pyldavis_sk

                    prepare_fn = pyldavis_sk.prepare
                    save_html_fn = pyLDAvis.save_html
                except Exception:
                    return False

            output_path.parent.mkdir(parents=True, exist_ok=True)
            panel = prepare_fn(
                self.lda_model,
                self.doc_term_matrix,
                self.vectorizer,
                mds=mds,
                sort_topics=False,
            )
            save_html_fn(panel, str(output_path))
            return True


def find_optimal_k(
    texts: list[str],
    tokenized_texts: list[list[str]],
    k_candidates: list[int] = (8, 12, 16, 20, 24, 28, 32, 36, 40),
    vectorizer_type: str = "tfidf",
    max_features: int = 5000,
    min_df: int | float = 10,
    max_df: float = 0.85,
    ngram_range: tuple[int, int] = (1, 1),
    max_iter: int = 35,
    selection_strategy: str = "composite",
    silhouette_sample_size: Optional[int] = 4000,
    seed: int = SEED,
) -> tuple[int, pd.DataFrame, LDAClusterPipeline]:
    """Teste plusieurs valeurs de K et sélectionne le nombre optimal de thèmes."""
    results: list[dict[str, Any]] = []
    pipelines: dict[int, LDAClusterPipeline] = {}

    for k in k_candidates:
        if k >= len(texts):
            continue
        pipe = LDAClusterPipeline(
            n_topics=k,
            vectorizer_type=vectorizer_type,
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            max_iter=max_iter,
            seed=seed,
        ).fit(texts)
        metrics = pipe.evaluate(
            tokenized_texts=tokenized_texts,
            silhouette_sample_size=silhouette_sample_size,
        )
        results.append(
            {
                "k": k,
                "mean_npmi": metrics["mean_npmi"],
                "mean_npmi_top5": metrics["mean_npmi_top5"],
                "silhouette_tfidf_cosine": metrics["silhouette_tfidf_cosine"] or 0.0,
                "silhouette_topic_cosine": metrics["silhouette_topic_cosine"] or 0.0,
                "perplexity": metrics["perplexity"],
                "log_likelihood": metrics["log_likelihood"],
                "n_active_clusters": metrics["n_active_clusters"],
            }
        )
        pipelines[k] = pipe

    sweep_df = pd.DataFrame(results)
    if sweep_df.empty:
        raise ValueError("Aucune valeur candidate de K valide pour la taille du corpus.")

    norm_npmi = _minmax_norm(sweep_df["mean_npmi"].to_numpy())
    norm_sil = _minmax_norm(sweep_df["silhouette_tfidf_cosine"].to_numpy())
    sweep_df["composite_score"] = 0.6 * norm_npmi + 0.4 * norm_sil

    if selection_strategy == "npmi":
        best_idx = int(sweep_df["mean_npmi"].idxmax())
    elif selection_strategy == "silhouette":
        best_idx = int(sweep_df["silhouette_tfidf_cosine"].idxmax())
    else:
        best_idx = int(sweep_df["composite_score"].idxmax())

    best_k = int(sweep_df.loc[best_idx, "k"])
    return best_k, sweep_df, pipelines[best_k]


def plot_k_optimization(
    sweep_df: pd.DataFrame,
    best_k: int,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Trace les courbes NPMI, Silhouette et Perplexité pour justifier le choix de K."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(sweep_df["k"], sweep_df["mean_npmi"], marker="o", linewidth=2, color="#1f77b4", label="NPMI@10")
    if "mean_npmi_top5" in sweep_df.columns:
        axes[0].plot(sweep_df["k"], sweep_df["mean_npmi_top5"], marker="s", linewidth=1.8, linestyle="--", color="#17becf", label="NPMI@5")
    axes[0].axvline(best_k, color="#d62728", linestyle="--", label=f"K* = {best_k}")
    axes[0].set_title("Cohérence NPMI (plus haut = meilleur)")
    axes[0].set_xlabel("Nombre de thèmes (K)")
    axes[0].set_ylabel("c_npmi moyen")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        sweep_df["k"],
        sweep_df["silhouette_tfidf_cosine"],
        marker="s",
        linewidth=2,
        color="#2ca02c",
        label="Espace TF-IDF",
    )
    axes[1].plot(
        sweep_df["k"],
        sweep_df["silhouette_topic_cosine"],
        marker="^",
        linewidth=1.8,
        linestyle=":",
        color="#ff7f0e",
        label="Espace thèmes θ",
    )
    axes[1].axvline(best_k, color="#d62728", linestyle="--")
    axes[1].set_title("Score de Silhouette (cosinus)")
    axes[1].set_xlabel("Nombre de thèmes (K)")
    axes[1].set_ylabel("Silhouette")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(sweep_df["k"], sweep_df["perplexity"], marker="d", linewidth=2, color="#9467bd")
    axes[2].axvline(best_k, color="#d62728", linestyle="--")
    axes[2].set_title("Perplexité LDA (plus bas = meilleur)")
    axes[2].set_xlabel("Nombre de thèmes (K)")
    axes[2].set_ylabel("Perplexité")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_topic_keywords(
    pipeline: LDAClusterPipeline,
    save_path: Optional[Path] = None,
    max_topics: int = 12,
    top_n: int = 8,
) -> plt.Figure:
    """Affiche les mots-clés les plus probables des principaux thèmes LDA."""
    weighted_topics = pipeline.get_topic_weights(top_n=top_n)[:max_topics]
    n_show = len(weighted_topics)
    ncols = 3
    nrows = math.ceil(n_show / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, topic_pairs in enumerate(weighted_topics):
        ax = axes_flat[idx]
        words = [w for w, _ in reversed(topic_pairs)]
        weights = [p for _, p in reversed(topic_pairs)]
        ax.barh(words, weights, color="#3b75af")
        ax.set_title(f"Thème {idx}", fontsize=10, fontweight="bold")
        ax.tick_params(axis="both", labelsize=8)

    for idx in range(n_show, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Top mots-clés par thème LDA", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_topic_category_heatmap(
    df: pd.DataFrame,
    labels: np.ndarray,
    category_col: str = "category",
    save_path: Optional[Path] = None,
) -> Optional[plt.Figure]:
    """Visualise la matrice de correspondance clusters LDA vs catégories réelles (analyse d'erreurs)."""
    if category_col not in df.columns:
        return None
    ct = pd.crosstab(pd.Series(labels, name="Cluster LDA"), df[category_col].values, normalize="index")
    fig, ax = plt.subplots(figsize=(12, max(5, 0.35 * len(ct))))
    sns.heatmap(ct, cmap="YlGnBu", annot=False, ax=ax)
    ax.set_title("Alignement Clusters LDA vs Catégories (normalisé par cluster)")
    ax.set_xlabel(category_col.capitalize())
    ax.set_ylabel("Cluster LDA")
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def analyze_lda_errors(
    pipeline: LDAClusterPipeline,
    train_df: pd.DataFrame,
    topic_summary_df: pd.DataFrame,
    coverage: Optional[dict[str, Any]] = None,
    low_prob_threshold: float = 0.35,
    top_n_clusters: int = 5,
) -> dict[str, Any]:
    """Construit le diagnostic automatisé des erreurs et faiblesses de LDA pour le rapport."""
    labels = pipeline.get_doc_labels()
    probs = pipeline.get_doc_max_probs()
    low_mask = probs < low_prob_threshold

    weak_sorted = topic_summary_df.sort_values(
        by=[c for c in ("intent_purity", "topic_npmi") if c in topic_summary_df.columns] or ["doc_count"],
        ascending=True,
    )
    strong_sorted = topic_summary_df.sort_values(
        by=[c for c in ("intent_purity", "topic_npmi") if c in topic_summary_df.columns] or ["doc_count"],
        ascending=False,
    )

    weakest_clusters: list[dict[str, Any]] = []
    for _, row in weak_sorted.head(top_n_clusters).iterrows():
        cid = int(row["cluster_id"])
        entry: dict[str, Any] = {
            "cluster_id": cid,
            "doc_count": int(row["doc_count"]),
            "top_keywords": str(row["top_keywords"]),
            "topic_npmi": row.get("topic_npmi"),
            "intent_purity": row.get("intent_purity"),
        }
        if "intent" in train_df.columns:
            confused = train_df.loc[labels == cid, "intent"].value_counts().head(3).to_dict()
            entry["top_mixed_intents"] = {str(k): int(v) for k, v in confused.items()}
        weakest_clusters.append(entry)

    strongest_clusters = [
        {
            "cluster_id": int(row["cluster_id"]),
            "doc_count": int(row["doc_count"]),
            "top_keywords": str(row["top_keywords"]),
            "topic_npmi": row.get("topic_npmi"),
            "intent_purity": row.get("intent_purity"),
        }
        for _, row in strong_sorted.head(top_n_clusters).iterrows()
    ]

    analysis: dict[str, Any] = {
        "n_train_documents": int(len(probs)),
        "low_prob_threshold": low_prob_threshold,
        "low_confidence_count": int(low_mask.sum()),
        "low_confidence_pct": round(100.0 * float(low_mask.mean()), 2) if len(probs) else 0.0,
        "strongest_clusters": strongest_clusters,
        "weakest_clusters": weakest_clusters,
    }
    if coverage is not None:
        analysis["uncovered_test_examples"] = coverage.get("uncovered_examples", [])[:10]
    return analysis


def save_lda_artifacts(
    output_dir: Path,
    pipeline: LDAClusterPipeline,
    train_df: pd.DataFrame,
    metrics: dict[str, Any],
    sweep_df: pd.DataFrame,
    topic_summary_df: pd.DataFrame,
    faq_df: pd.DataFrame,
    error_analysis: Optional[dict[str, Any]] = None,
) -> dict[str, Path]:
    """Sauvegarde tous les livrables de la Tâche 2 (métriques, tables, assignations, graphiques)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    metrics_path = output_dir / "lda_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    paths["metrics"] = metrics_path

    sweep_path = output_dir / "lda_k_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False, encoding="utf-8")
    paths["k_sweep"] = sweep_path

    summary_path = output_dir / "lda_topic_summary.csv"
    topic_summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    paths["topic_summary"] = summary_path

    assign_df = train_df[["ticket_id", "question"]].copy()
    assign_df["cluster_id"] = pipeline.get_doc_labels()
    assign_df["topic_prob"] = pipeline.get_doc_max_probs()
    for opt in ("category", "intent"):
        if opt in train_df.columns:
            assign_df[opt] = train_df[opt].values
    assign_path = output_dir / "lda_assignments.csv"
    assign_df.to_csv(assign_path, index=False, encoding="utf-8")
    paths["assignments"] = assign_path

    faq_csv_path = output_dir / "lda_representative_questions.csv"
    faq_df.to_csv(faq_csv_path, index=False, encoding="utf-8")
    paths["faq_csv"] = faq_csv_path

    faq_json_path = output_dir / "lda_representative_questions.json"
    faq_df.to_json(faq_json_path, orient="records", indent=2, force_ascii=False)
    paths["faq_json"] = faq_json_path

    if error_analysis is not None:
        err_path = output_dir / "lda_error_analysis.json"
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump(error_analysis, f, indent=2, ensure_ascii=False)
        paths["error_analysis"] = err_path

    return paths
