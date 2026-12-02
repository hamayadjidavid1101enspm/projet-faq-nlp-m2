"""Vues et moteur de recherche BERTopic + RAG Gemini pour la plateforme unifiée.

Fournit :
- Le chargement en cache des artefacts BERTopic + RAG (`faq.csv`, `faq_seed.csv`,
  `coverage_test.csv`, `comparison_methods.csv`, `grid_hdbscan.csv`,
  `relecture_topics.csv`, `human_evaluation_summary.csv`, figures PNG).
- L'inférence sémantique (`all-mpnet-base-v2` si `sentence-transformers` et le
  modèle local sont disponibles, sinon repli TF-IDF hybride mots + sous-mots
  sur les centroïdes `question + alternatives + mots-clés c-TF-IDF`).
- Les graphiques Altair interactifs et l'onglet dédié « Résultats BERTopic & RAG ».
"""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing_p2 import clean_text, embed_text
from src.rag import check_rules, generate_answer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_NUMBER_RE = re.compile(r"#\d{4,}")
BRACE_PH_RE = re.compile(r"\{\{.*?\}\}")


def _parse_alternatives(raw_val: object) -> tuple[str, ...]:
    """Convertit la colonne `alternatives` (chaîne de liste Python) en tuple immuable."""
    if isinstance(raw_val, (list, tuple)):
        return tuple(str(x).strip() for x in raw_val if str(x).strip())
    txt = str(raw_val or "").strip()
    if txt.startswith("["):
        try:
            parsed = ast.literal_eval(txt)
            if isinstance(parsed, list):
                return tuple(str(x).strip() for x in parsed if str(x).strip())
        except (ValueError, SyntaxError):
            return ()
    return ()


@st.cache_data(max_entries=2, show_spinner=False)
def load_bertopic_artifacts() -> dict:
    """Charge les artefacts BERTopic + RAG Gemini et calcule les métadonnées d'audit."""
    artifacts: dict = {
        "faq_df": pd.DataFrame(),
        "seed_df": pd.DataFrame(),
        "cov_df": pd.DataFrame(),
        "comp_df": pd.DataFrame(),
        "grid_df": pd.DataFrame(),
        "relecture_df": pd.DataFrame(),
        "human_summary_df": pd.DataFrame(),
        "umap_img": None,
    }
    csv_map = {
        "faq_df": PROCESSED_DIR / "faq.csv",
        "seed_df": PROCESSED_DIR / "faq_seed.csv",
        "cov_df": PROCESSED_DIR / "coverage_test.csv",
        "comp_df": PROCESSED_DIR / "comparison_methods.csv",
        "grid_df": PROCESSED_DIR / "grid_hdbscan.csv",
        "relecture_df": PROCESSED_DIR / "relecture_topics.csv",
        "human_summary_df": PROCESSED_DIR / "human_evaluation_summary.csv",
    }
    for key, path in csv_map.items():
        if path.exists():
            artifacts[key] = pd.read_csv(path)

    faq_df = artifacts["faq_df"]
    seed_df = artifacts["seed_df"]
    if not faq_df.empty:
        merged = faq_df.copy()
        if not seed_df.empty and "topic" in seed_df.columns:
            seed_cols = [c for c in ("topic", "size", "alternatives") if c in seed_df.columns]
            merged = merged.merge(seed_df[seed_cols], on="topic", how="left")
        else:
            merged["size"] = np.nan
            merged["alternatives"] = "[]"

        merged["alternatives_list"] = merged["alternatives"].apply(_parse_alternatives)
        merged["answer_words"] = merged["answer"].fillna("").astype(str).apply(lambda s: len(s.split()))
        merged["raw_num_count"] = (
            merged["question"].fillna("").astype(str).apply(lambda s: len(RAW_NUMBER_RE.findall(s)))
            + merged["answer"].fillna("").astype(str).apply(lambda s: len(RAW_NUMBER_RE.findall(s)))
        )
        merged["brace_ph_count"] = (
            merged["question"].fillna("").astype(str).apply(lambda s: len(BRACE_PH_RE.findall(s)))
            + merged["answer"].fillna("").astype(str).apply(lambda s: len(BRACE_PH_RE.findall(s)))
        )
        merged["rgpd_status"] = np.where(
            merged["raw_num_count"] > 0,
            "Numéro brut à masquer",
            np.where(merged["brace_ph_count"] > 0, "Balises {{...}} brutes", "Propre"),
        )
        artifacts["faq_df"] = merged

    umap_path = PROCESSED_DIR / "umap_topics_vs_intents.png"
    if umap_path.exists():
        artifacts["umap_img"] = umap_path.read_bytes()

    return artifacts


@st.cache_resource(show_spinner=False)
def _try_load_local_mpnet():
    """Charge `all-mpnet-base-v2` uniquement s'il est déjà présent hors-ligne."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("sentence-transformers/all-mpnet-base-v2", local_files_only=True)
    except Exception:
        return None


def get_bertopic_backend_label() -> tuple[str, bool]:
    """Indique quel moteur d'appariement BERTopic est disponible sans bloquer le réseau."""
    if _try_load_local_mpnet() is not None:
        return "all-mpnet-base-v2 (sémantique dense local)", True
    return "TF-IDF hybride mots + sous-mots sur centroïdes BERTopic (hors-ligne)", False


@st.cache_data(max_entries=2, show_spinner=False)
def _build_local_bertopic_index(topic_texts: tuple[str, ...]):
    """Construit deux vectoriseurs TF-IDF (mots + char_wb) sur les fiches BERTopic."""
    word_vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, stop_words="english", sublinear_tf=True)
    char_vec = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    w_mat = word_vec.fit_transform(list(topic_texts))
    c_mat = char_vec.fit_transform(list(topic_texts))
    return word_vec, w_mat, char_vec, c_mat


def _topic_search_documents(faq_df: pd.DataFrame) -> tuple[str, ...]:
    """Assemble question canonique, alternatives, c-TF-IDF et extrait de réponse."""
    docs: list[str] = []
    for _, row in faq_df.iterrows():
        q_clean = embed_text(clean_text(str(row.get("question", ""))))
        parts = [q_clean, q_clean]
        for alt_q in row.get("alternatives_list", ()) or _parse_alternatives(row.get("alternatives", "[]")):
            parts.append(embed_text(clean_text(alt_q)))
        label = str(row.get("label", "")).strip()
        if label:
            parts.append(label)
        ans_head = " ".join(embed_text(clean_text(str(row.get("answer", "")))).split()[:30])
        if ans_head:
            parts.append(ans_head)
        docs.append(" ".join(p for p in parts if p))
    return tuple(docs)


@st.cache_data(max_entries=2, show_spinner=False)
def _compute_mpnet_centroids(_faq_df: pd.DataFrame) -> np.ndarray | None:
    """Calcule les centroïdes dense L2 (question + alternatives) si `all-mpnet-base-v2` est présent."""
    model = _try_load_local_mpnet()
    if model is None or _faq_df.empty:
        return None
    vecs: list[np.ndarray] = []
    for _, row in _faq_df.iterrows():
        texts = [embed_text(clean_text(str(row.get("question", ""))))]
        alts = row.get("alternatives_list", ()) or _parse_alternatives(row.get("alternatives", "[]"))
        texts.extend(embed_text(clean_text(a)) for a in alts if a)
        embs = model.encode(texts, normalize_embeddings=True)
        centroid = embs.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        vecs.append(centroid / norm if norm > 0 else centroid)
    return np.vstack(vecs)


def match_query_to_bertopic_faq(
    query_text: str,
    faq_df: pd.DataFrame,
    top_k: int = 3,
) -> tuple[pd.DataFrame, str, bool]:
    """Apparie une requête à la base des 39 fiches BERTopic + RAG.

    Retourne `(df_top_k, libelle_backend, uses_dense_mpnet)`.
    """
    if faq_df.empty or not query_text.strip():
        return pd.DataFrame(), "Indisponible", False

    q_clean = clean_text(query_text)
    q_embed = embed_text(q_clean)
    if not q_embed.strip():
        return pd.DataFrame(), "Requête vide après nettoyage", False

    mpnet_centroids = _compute_mpnet_centroids(faq_df)
    model = _try_load_local_mpnet()
    if model is not None and mpnet_centroids is not None:
        q_vec = model.encode([q_embed], normalize_embeddings=True)
        sims = (mpnet_centroids @ q_vec[0]).ravel()
        backend_lbl = "all-mpnet-base-v2 (sémantique dense)"
        is_dense = True
    else:
        docs = _topic_search_documents(faq_df)
        word_vec, w_mat, char_vec, c_mat = _build_local_bertopic_index(docs)
        w_sims = cosine_similarity(word_vec.transform([q_embed]), w_mat).ravel()
        c_sims = cosine_similarity(char_vec.transform([q_embed]), c_mat).ravel()
        sims = 0.80 * w_sims + 0.20 * c_sims
        backend_lbl = "TF-IDF hybride (mots + sous-mots sur centroïdes BERTopic)"
        is_dense = False

    out = faq_df.copy()
    out["similarite_bertopic"] = np.round(sims, 4)
    return (
        out.sort_values("similarite_bertopic", ascending=False).head(top_k).reset_index(drop=True),
        backend_lbl,
        is_dense,
    )


def build_bertopic_coverage_chart(cov_df: pd.DataFrame, palette: dict[str, str]) -> alt.Chart:
    """Construit le graphique multi-séries couverture / précision / bien servies (BERTopic)."""
    melted = cov_df.melt(
        id_vars=["seuil"],
        value_vars=["couverture_%", "précision_%", "bien_servies_%"],
        var_name="metric",
        value_name="value",
    )
    label_map = {
        "couverture_%": "Couverture test (%)",
        "précision_%": "Précision d'intention (%)",
        "bien_servies_%": "Tickets bien servis (%)",
    }
    melted["Indicateur"] = melted["metric"].map(label_map)
    domain = ["Couverture test (%)", "Précision d'intention (%)", "Tickets bien servis (%)"]
    colors = [palette["secondary"], palette["primary"], palette["highlight"]]

    lines = (
        alt.Chart(melted)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=65), strokeWidth=2.3)
        .encode(
            x=alt.X("seuil:Q", title="Seuil de similarité cosinus (mpnet)", axis=alt.Axis(values=cov_df["seuil"].tolist())),
            y=alt.Y("value:Q", title="Pourcentage (%)", scale=alt.Scale(domain=[30, 105]), axis=alt.Axis(labelPadding=6)),
            color=alt.Color(
                "Indicateur:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(orient="top", title=None, columns=3, labelLimit=180),
            ),
            tooltip=[
                alt.Tooltip("Indicateur:N", title="Série"),
                alt.Tooltip("seuil:Q", title="Seuil", format=".2f"),
                alt.Tooltip("value:Q", title="Score (%)", format=".1f"),
            ],
        )
    )
    opt_rule = (
        alt.Chart(pd.DataFrame({"seuil": [0.5]}))
        .mark_rule(strokeDash=[5, 4], color=palette["neutral"])
        .encode(x="seuil:Q")
    )
    return (lines + opt_rule).properties(
        height=280,
        padding={"left": 12, "right": 10, "top": 6, "bottom": 6},
    )


def build_bertopic_top_topics_chart(
    faq_df: pd.DataFrame,
    palette: dict[str, str],
    max_rows: int = 12,
) -> alt.Chart:
    """Affiche les Top-N clusters BERTopic triés par volume de tickets."""
    plot_df = faq_df.dropna(subset=["size"]).copy()
    if plot_df.empty:
        plot_df = faq_df.copy()
        plot_df["size"] = 1
    plot_df = plot_df.sort_values("size", ascending=False).head(max_rows)
    plot_df["topic_label"] = (
        "T" + plot_df["topic"].astype(int).astype(str) + " · " + plot_df["intent_dominant"].astype(str)
    )

    return (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=palette["secondary"])
        .encode(
            x=alt.X("size:Q", title="Nombre de tickets dans le cluster"),
            y=alt.Y("topic_label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
            tooltip=[
                alt.Tooltip("topic:Q", title="Topic"),
                alt.Tooltip("intent_dominant:N", title="Intent dominant"),
                alt.Tooltip("size:Q", title="Tickets", format=",d"),
                alt.Tooltip("fidélité_max_cos:Q", title="Fidélité RAG", format=".3f"),
                alt.Tooltip("label:N", title="Mots-clés c-TF-IDF"),
            ],
        )
        .properties(height=max(290, len(plot_df) * 28), padding={"left": 6, "right": 10, "top": 6, "bottom": 6})
    )


def build_rag_fidelity_chart(faq_df: pd.DataFrame, palette: dict[str, str]) -> alt.Chart:
    """Histogramme interactif de la fidélité cosinus aux 5 sources historiques (RAG Gemini)."""
    fid_df = faq_df.dropna(subset=["fidélité_max_cos"]).copy()
    mean_val = float(fid_df["fidélité_max_cos"].mean()) if not fid_df.empty else 0.894

    bars = (
        alt.Chart(fid_df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color=palette["secondary"], opacity=0.88)
        .encode(
            x=alt.X("fidélité_max_cos:Q", bin=alt.Bin(maxbins=12), title="Fidélité cosinus max aux sources"),
            y=alt.Y("count():Q", title="Nombre de fiches FAQ"),
            tooltip=[alt.Tooltip("count():Q", title="Fiches")],
        )
    )
    mean_rule = (
        alt.Chart(pd.DataFrame({"mean_val": [mean_val]}))
        .mark_rule(strokeDash=[5, 4], strokeWidth=2, color=palette["highlight"])
        .encode(x="mean_val:Q", tooltip=[alt.Tooltip("mean_val:Q", title="Moyenne", format=".3f")])
    )
    return (bars + mean_rule).properties(height=250, padding={"left": 10, "right": 10, "top": 6, "bottom": 6})


def build_hdbscan_grid_chart(grid_df: pd.DataFrame, palette: dict[str, str]) -> alt.Chart:
    """Visualise l'impact de `min_cluster_size` sur NMI, ARI et Silhouette HDBSCAN."""
    agg = (
        grid_df.groupby("min_cluster_size", as_index=False)[["NMI", "ARI", "silhouette", "n_clusters"]]
        .mean()
        .sort_values("min_cluster_size")
    )
    melted = agg.melt(
        id_vars=["min_cluster_size", "n_clusters"],
        value_vars=["NMI", "ARI", "silhouette"],
        var_name="metric",
        value_name="score",
    )
    return (
        alt.Chart(melted)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=65), strokeWidth=2.3)
        .encode(
            x=alt.X(
                "min_cluster_size:Q",
                title="Paramètre HDBSCAN min_cluster_size",
                axis=alt.Axis(values=agg["min_cluster_size"].tolist()),
            ),
            y=alt.Y("score:Q", title="Score moyen [0 - 1]", scale=alt.Scale(domain=[0.2, 1.0])),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(
                    domain=["NMI", "ARI", "silhouette"],
                    range=[palette["secondary"], palette["primary"], palette["highlight"]],
                ),
                legend=alt.Legend(orient="top", title=None, columns=3),
            ),
            tooltip=[
                alt.Tooltip("min_cluster_size:Q", title="min_cluster_size"),
                alt.Tooltip("n_clusters:Q", title="Clusters moy.", format=".0f"),
                alt.Tooltip("metric:N", title="Métrique"),
                alt.Tooltip("score:Q", title="Score", format=".3f"),
            ],
        )
        .properties(height=250, padding={"left": 12, "right": 10, "top": 6, "bottom": 6})
    )


def build_human_eval_summary_chart(human_sum_df: pd.DataFrame, palette: dict[str, str]) -> alt.Chart | None:
    """Construit le diagramme comparatif des 5 indicateurs humains issus du Notebook 04."""
    if human_sum_df.empty:
        return None
    short_names = {
        "Pertinence (/5)": "Pertinence",
        "Fidélité sources (/5)": "Fidélité",
        "Clarté (/5)": "Clarté",
        "Complétude (/5)": "Complétude",
        "Moyenne globale (/5)": "Moyenne",
    }
    available = [c for c in short_names if c in human_sum_df.columns]
    if not available:
        return None
    melted = human_sum_df.melt(
        id_vars=["Méthode"],
        value_vars=available,
        var_name="Critère_raw",
        value_name="Note",
    )
    melted["Critère"] = melted["Critère_raw"].map(short_names)
    sort_labels = [short_names[c] for c in available]
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Critère:N", sort=sort_labels, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False)),
            y=alt.Y("Note:Q", scale=alt.Scale(domain=[0, 5.4]), title="Note moyenne (/5)"),
            xOffset="Méthode:N",
            color=alt.Color(
                "Méthode:N",
                scale=alt.Scale(range=[palette["primary"], palette["secondary"]]),
                legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=200),
            ),
            tooltip=[
                alt.Tooltip("Méthode:N"),
                alt.Tooltip("Critère:N"),
                alt.Tooltip("Note:Q", format=".2f"),
            ],
        )
        .properties(height=275, padding={"left": 12, "right": 10, "top": 22, "bottom": 8})
    )


def render_bertopic_single_match_panel(
    query_text: str,
    faq_df: pd.DataFrame,
    threshold: float,
    top_k: int,
    has_gemini_key: bool,
) -> None:
    """Affiche le volet BERTopic + RAG dans le banc de test interactif en direct."""
    bt_matches, backend_lbl, is_dense = match_query_to_bertopic_faq(query_text, faq_df, top_k=top_k)
    if bt_matches.empty:
        st.warning("Base `data/processed/faq.csv` (39 fiches BERTopic) introuvable.")
        return

    badge_color = "green" if is_dense else "blue"
    st.badge(f"Moteur actif : {backend_lbl}", icon=":material/memory:", color=badge_color)

    best_row = bt_matches.iloc[0]
    best_score = float(best_row["similarite_bertopic"])
    eff_threshold = threshold if is_dense else min(threshold, 0.25)

    if best_score >= eff_threshold:
        st.success(
            f"Intention : `{best_row['intent_dominant']}` · Topic {int(best_row['topic'])} "
            f"(similarité {best_score:.4f} >= {eff_threshold:.2f}).",
            icon=":material/check_circle:",
        )
    elif best_score >= 0.12:
        st.warning(
            f"Correspondance partielle ({best_score:.4f} < {eff_threshold:.2f}) — meilleure fiche indicative ci-dessous.",
            icon=":material/help:",
        )
    else:
        st.error(
            f"Hors périmètre FAQ ({best_score:.4f} < 0.12) : ticket à escalader vers un conseiller.",
            icon=":material/support_agent:",
        )

    if not is_dense:
        st.caption(
            "Exécution hors-ligne rapide via TF-IDF hybride sur `(question + alternatives + c-TF-IDF)` ; "
            "l'environnement Colab utilise `all-mpnet-base-v2` (94,0 % de couverture test à 0,50)."
        )

    for rank, (_, row) in enumerate(bt_matches.iterrows(), start=1):
        score = float(row["similarite_bertopic"])
        with st.container(border=True):
            st.markdown(
                f"**Top {rank} · Topic {int(row['topic'])}** · :green-badge[{row['intent_dominant']}] "
                f":gray-badge[{row.get('method', 'gemini')}]"
            )
            st.markdown(f"**Question FAQ :** {row['question']}")
            st.progress(
                float(min(max(score, 0.0), 1.0)),
                text=f"Similarité BERTopic : {score:.4f} · Fidélité sources : {float(row.get('fidélité_max_cos', 0.0)):.3f}",
            )
            if rank == 1:
                st.markdown("**Réponse synthétisée RAG :**")
                st.write(row["answer"])
            else:
                with st.expander("Voir la réponse synthétisée RAG"):
                    st.write(row["answer"])
            st.caption(f"Mots-clés c-TF-IDF : `{row.get('label', '')}`")

    if has_gemini_key:
        if st.button("Adapter la réponse en direct via Gemini", icon=":material/auto_awesome:", key="bt_live_gemini"):
            try:
                with st.spinner("Synthèse Gemini en cours..."):
                    top_answers = bt_matches["answer"].astype(str).tolist()
                    ans, method, probs = generate_answer(query_text.strip(), top_answers, backend="gemini")
                st.success(f"Réponse adaptée (`{method}`)")
                st.write(ans)
                if probs:
                    st.caption(f"Alertes règles : {probs}")
            except Exception as exc:
                st.warning(f"Appel Gemini indisponible dans cet environnement : {exc}")


def render_tab_bertopic(bt_arts: dict, palette: dict[str, str]) -> None:
    """Onglet dédié : Résultats complets de l'approche moderne (BERTopic + RAG Gemini)."""
    faq_df = bt_arts.get("faq_df", pd.DataFrame())
    cov_df = bt_arts.get("cov_df", pd.DataFrame())
    comp_df = bt_arts.get("comp_df", pd.DataFrame())
    grid_df = bt_arts.get("grid_df", pd.DataFrame())
    relecture_df = bt_arts.get("relecture_df", pd.DataFrame())
    umap_img = bt_arts.get("umap_img")

    if faq_df.empty:
        st.info("Artefacts BERTopic (`data/processed/faq.csv`) introuvables. Exécutez `notebooks/03_faq_pipeline.ipynb`.")
        return

    subview = (
        st.segmented_control(
            "Vue BERTopic & RAG",
            ["Synthèse interactive", "Explorateur des 39 FAQ & topics", "Projection UMAP 2D & Audit qualité"],
            default="Synthèse interactive",
            label_visibility="collapsed",
            key="bertopic_subview",
        )
        or "Synthèse interactive"
    )

    if subview == "Synthèse interactive":
        mean_fid = float(faq_df["fidélité_max_cos"].mean()) if "fidélité_max_cos" in faq_df.columns else 0.894
        cov_05 = cov_df[cov_df["seuil"] == 0.5] if not cov_df.empty else pd.DataFrame()
        cov_txt = f"{cov_05['couverture_%'].iloc[0]} %" if not cov_05.empty else "94.0 %"
        bs_txt = f"{cov_05['bien_servies_%'].iloc[0]} % bien servies" if not cov_05.empty else "80.4 % bien servies"

        k_cols = st.columns(4, gap="small")
        k_cols[0].metric("Topics & FAQ (train)", f"{len(faq_df)} / 39", delta="50 sur corpus complet", delta_color="off", delta_arrow="off", border=True)
        k_cols[1].metric("Intents couverts", f"{faq_df['intent_dominant'].nunique()} / 27", delta="NMI 0.889 · ARI 0.723", delta_color="off", delta_arrow="off", border=True)
        k_cols[2].metric("Fidélité RAG moyenne", f"{mean_fid:.3f}", delta="39/39 validées · 0 repli", delta_color="off", delta_arrow="off", border=True)
        k_cols[3].metric("Couverture test @ 0.50", cov_txt, delta=bs_txt, delta_color="off", delta_arrow="off", border=True)

        c_l, c_r = st.columns(2, gap="medium")
        with c_l.container(border=True, height="stretch"):
            st.subheader(":material/trending_up: Couverture & précision test (`4 820` tickets)")
            if not cov_df.empty:
                st.altair_chart(build_bertopic_coverage_chart(cov_df, palette), width="stretch")
                st.caption("Zone optimale entre `0.50` et `0.60` (`83.3 %` à `94.0 %` couvert pour `85.6 %` à `87.9 %` de précision).")

        with c_r.container(border=True, height="stretch"):
            st.subheader(":material/bar_chart: Principaux topics BERTopic (Top 12)")
            st.altair_chart(build_bertopic_top_topics_chart(faq_df, palette, max_rows=12), width="stretch")

        c2_l, c2_r = st.columns(2, gap="medium")
        with c2_l.container(border=True, height="stretch"):
            st.subheader(":material/verified: Ancrage RAG Gemini (`fidélité_max_cos`)")
            st.altair_chart(build_rag_fidelity_chart(faq_df, palette), width="stretch")
            st.caption(
                f"Fidélité cosinus aux 5 réponses sources : moyenne `{mean_fid:.3f}`, "
                f"min `{faq_df['fidélité_max_cos'].min():.3f}`, max `{faq_df['fidélité_max_cos'].max():.3f}`."
            )

        with c2_r.container(border=True, height="stretch"):
            st.subheader(":material/compare_arrows: Baseline TF-IDF+SVD+KMeans vs BERTopic")
            if not comp_df.empty:
                st.dataframe(
                    comp_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "n_clusters": st.column_config.NumberColumn("K", format="%d"),
                        "noise_%": st.column_config.NumberColumn("Bruit (%)", format="%.1f%%"),
                        "NMI": st.column_config.NumberColumn(format="%.3f"),
                        "ARI": st.column_config.NumberColumn(format="%.3f"),
                        "silhouette": st.column_config.NumberColumn("Silh.", format="%.3f"),
                    },
                )
                st.caption("BERTopic (UMAP 5D + HDBSCAN) gagne +0.127 NMI dès le corpus complet vs TF-IDF+SVD+KMeans.")

        if not grid_df.empty:
            with st.container(border=True):
                st.subheader(":material/tune: Grille d'optimisation HDBSCAN (`12` configurations)")
                g_c1, g_c2 = st.columns([1.15, 1], gap="medium")
                with g_c1:
                    st.altair_chart(build_hdbscan_grid_chart(grid_df, palette), width="stretch")
                    st.caption("`min_cluster_size = 200` maximise NMI (`0.867`) et ARI (`0.664`) tout en évitant la fragmentation (`235` clusters à 40).")
                with g_c2:
                    st.dataframe(
                        grid_df,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "min_cluster_size": st.column_config.NumberColumn("min_size", format="%d"),
                            "min_samples": st.column_config.NumberColumn("samples", format="%d"),
                            "n_clusters": st.column_config.NumberColumn("K", format="%d"),
                            "noise_%": st.column_config.NumberColumn("Bruit %", format="%.1f"),
                            "NMI": st.column_config.ProgressColumn("NMI", min_value=0.0, max_value=1.0, format="%.3f"),
                            "ARI": st.column_config.ProgressColumn("ARI", min_value=0.0, max_value=1.0, format="%.3f"),
                        },
                    )

    elif subview == "Explorateur des 39 FAQ & topics":
        with st.container(border=True):
            st.subheader(":material/quiz: Les 39 fiches FAQ BERTopic + RAG Gemini")
            c_q, c_int, c_rg = st.columns([1.8, 1.1, 1.1])
            with c_q:
                search_q = st.text_input("Filtrer par mot-clé", placeholder="Ex : refund, invoice, order...", key="bt_exp_q")
            with c_int:
                intents = ["Toutes"] + sorted(faq_df["intent_dominant"].dropna().astype(str).unique().tolist())
                sel_intent = st.selectbox("Intention dominante", intents, key="bt_exp_intent")
            with c_rg:
                rgpd_opts = ["Toutes", "Propre", "Balises {{...}} brutes", "Numéro brut à masquer"]
                sel_rgpd = st.selectbox("Audit texte / RGPD", rgpd_opts, key="bt_exp_rgpd")

            filtered = faq_df.copy()
            if sel_intent != "Toutes":
                filtered = filtered[filtered["intent_dominant"] == sel_intent]
            if sel_rgpd != "Toutes":
                filtered = filtered[filtered["rgpd_status"] == sel_rgpd]
            if search_q.strip():
                q_low = search_q.strip().lower()
                mask = (
                    filtered["question"].astype(str).str.lower().str.contains(q_low, na=False)
                    | filtered["answer"].astype(str).str.lower().str.contains(q_low, na=False)
                    | filtered["label"].astype(str).str.lower().str.contains(q_low, na=False)
                )
                filtered = filtered[mask]

            st.caption(f"{len(filtered)} / {len(faq_df)} fiches affichées")
            display_cols = [
                "topic",
                "intent_dominant",
                "size",
                "question",
                "fidélité_max_cos",
                "answer_words",
                "rgpd_status",
            ]
            st.dataframe(
                filtered[[c for c in display_cols if c in filtered.columns]],
                hide_index=True,
                width="stretch",
                column_config={
                    "topic": st.column_config.NumberColumn("Topic", format="%d"),
                    "intent_dominant": st.column_config.TextColumn("Intention"),
                    "size": st.column_config.NumberColumn("Tickets", format="%d"),
                    "question": st.column_config.TextColumn("Question canonique", width="large"),
                    "fidélité_max_cos": st.column_config.ProgressColumn("Fidélité RAG", min_value=0.0, max_value=1.0, format="%.3f"),
                    "answer_words": st.column_config.NumberColumn("Mots", format="%d"),
                    "rgpd_status": st.column_config.TextColumn("Audit RGPD"),
                },
            )

        if not filtered.empty:
            with st.container(border=True):
                st.subheader(":material/article: Fiche FAQ détaillée (alternatives + réponse RAG)")
                topic_ids = filtered["topic"].astype(int).tolist()
                lbl_map = {
                    int(r["topic"]): f"Topic {int(r['topic'])} — {r['intent_dominant']} — {str(r['question'])[:64]}"
                    for _, r in filtered.iterrows()
                }
                sel_topic = st.selectbox("Inspecter une fiche", topic_ids, format_func=lambda x: lbl_map[x], key="bt_detail_sel")
                r = filtered[filtered["topic"].astype(int) == sel_topic].iloc[0]

                c_d1, c_d2 = st.columns([1.0, 1.4], gap="medium")
                with c_d1.container(border=True, height="stretch"):
                    st.markdown(f"**Topic {int(r['topic'])}** · :green-badge[{r['intent_dominant']}]")
                    st.markdown(f"**Question canonique :** {r['question']}")
                    alts = r.get("alternatives_list", [])
                    if alts:
                        st.markdown("**Questions alternatives (cluster) :**")
                        for alt_q in alts:
                            st.caption(f"• {alt_q}")
                    st.markdown(f"**Mots-clés c-TF-IDF :** `{r.get('label', '')}`")
                    st.caption(
                        f"Volume : `{int(r['size']) if pd.notna(r.get('size')) else 'N/A'}` tickets · "
                        f"Fidélité cosinus : `{float(r.get('fidélité_max_cos', 0.0)):.3f}` · "
                        f"Audit : `{r['rgpd_status']}`"
                    )
                with c_d2.container(border=True, height="stretch"):
                    st.markdown("**Réponse synthétisée (`RAG Gemini`)**")
                    st.write(r["answer"])
                    rule_issues = check_rules(str(r["answer"]), [str(r["answer"])])
                    st.caption(f"Longueur : `{int(r['answer_words'])}` mots · Contrôle structurel : `{'Validée' if not rule_issues else rule_issues}`")

    else:
        if umap_img is not None:
            with st.container(border=True):
                st.subheader(":material/scatter_plot: Projection UMAP 2D — Topics BERTopic vs 27 Intents Bitext")
                st.image(umap_img, width="stretch")
                st.caption("Alignement visuel fort entre les clusters découverts non supervisés (à gauche) et les 27 intentions réelles (à droite).")

        c_a1, c_a2 = st.columns([1.2, 1], gap="medium")
        with c_a1.container(border=True, height="stretch"):
            st.subheader(":material/fact_check: Échantillon de relecture des topics (`relecture_topics.csv`)")
            if not relecture_df.empty:
                st.dataframe(relecture_df, hide_index=True, width="stretch")
        with c_a2.container(border=True, height="stretch"):
            st.subheader(":material/security: Audit RGPD & placeholders sur `faq.csv`")
            flagged = faq_df[faq_df["rgpd_status"] != "Propre"][
                ["topic", "intent_dominant", "rgpd_status", "raw_num_count", "brace_ph_count"]
            ]
            st.metric(
                "Fiches nécessitant normalisation éditoriale",
                f"{len(flagged)} / {len(faq_df)}",
                delta=f"{int((faq_df['raw_num_count'] > 0).sum())} numéros bruts (#37777)",
                delta_color="off",
                delta_arrow="off",
                border=True,
            )
            st.dataframe(flagged, hide_index=True, width="stretch")
            st.caption("Justifie l'enchaînement du pipeline RGPD de `branche-DAVID` en amont de BERTopic + RAG.")
