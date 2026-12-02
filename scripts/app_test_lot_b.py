"""Application Streamlit — Test interactif et visualisation des résultats (Lot B : BERTopic + RAG Gemini).

Lancement :
    streamlit run scripts/app_test_lot_b.py
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bertopic_views import match_query_to_bertopic_faq  # noqa: E402
from src.preprocessing_p2 import clean_text, embed_text  # noqa: E402
from src.rag import generate_answer, load_api_env  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FAQ_PATH = PROCESSED_DIR / "faq.csv"
FAQ_SEED_PATH = PROCESSED_DIR / "faq_seed.csv"
COVERAGE_PATH = PROCESSED_DIR / "coverage_test.csv"
COMPARISON_PATH = PROCESSED_DIR / "comparison_methods.csv"
GRID_PATH = PROCESSED_DIR / "grid_hdbscan.csv"
UMAP_IMG_PATH = PROCESSED_DIR / "umap_topics_vs_intents.png"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

QUICK_EXAMPLES = {
    "Annulation de commande": "I need to cancel my order #984512 immediately",
    "Remboursement en attente": "Where is my refund of 45 dollars from last week?",
    "Adresse de livraison": "How do I update my shipping address before delivery?",
    "Mot de passe oublié": "I forgot my account password and cannot log in",
    "Moyens de paiement": "Which payment methods do you accept on your website?",
    "Hors sujet (météo)": "What is the weather forecast for tomorrow in Paris?",
}


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings (all-mpnet-base-v2)...")
def get_embedder():
    try:
        from src.embedding import load_embedding_model

        return load_embedding_model(MODEL_NAME)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_faq_data() -> pd.DataFrame:
    faq = pd.read_csv(FAQ_PATH)
    if FAQ_SEED_PATH.exists():
        seed = pd.read_csv(FAQ_SEED_PATH)[["topic", "size", "alternatives"]]
        faq = faq.merge(seed, on="topic", how="left")
    else:
        faq["size"] = np.nan
        faq["alternatives"] = "[]"
    return faq


@st.cache_data(show_spinner=False)
def compute_faq_vectors(_faq_df: pd.DataFrame) -> np.ndarray:
    """Calcule le centroïde normalisé (question + alternatives) pour chaque entrée FAQ."""
    model = get_embedder()
    vectors = []
    for _, row in _faq_df.iterrows():
        texts = [embed_text(clean_text(row["question"]))]
        alts_raw = row.get("alternatives", "[]")
        if isinstance(alts_raw, str) and alts_raw.strip().startswith("["):
            try:
                alts = ast.literal_eval(alts_raw)
                texts.extend(embed_text(clean_text(a)) for a in alts if a)
            except (ValueError, SyntaxError):
                pass
        embs = model.encode(texts, normalize_embeddings=True)
        centroid = embs.mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        vectors.append(centroid)
    return np.vstack(vectors)


@st.cache_data(show_spinner=False)
def load_optional_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def main() -> None:
    st.set_page_config(
        page_title="FAQ NLP — BERTopic & RAG Gemini",
        page_icon="💬",
        layout="wide",
    )
    load_api_env(PROJECT_ROOT / ".env")

    st.title("FAQ Intelligente — BERTopic + RAG Gemini")
    st.caption(
        "Interface interactive de test sémantique et tableau de bord des résultats "
        "(corpus Bitext Customer Support, embeddings `all-mpnet-base-v2`)."
    )

    if not FAQ_PATH.exists():
        st.error(
            f"Fichier introuvable : `{FAQ_PATH}`. "
            "Exécute d'abord `notebooks/03_faq_pipeline.ipynb`."
        )
        return

    faq_df = load_faq_data()
    cov_df = load_optional_csv(COVERAGE_PATH)
    comp_df = load_optional_csv(COMPARISON_PATH)
    grid_df = load_optional_csv(GRID_PATH)

    with st.sidebar:
        st.header("Paramètres de recherche")
        threshold = st.slider(
            "Seuil de similarité cosinus",
            min_value=0.20,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="En dessous de ce seuil, la question est considérée hors périmètre FAQ.",
        )
        top_k = st.slider("Nombre de suggestions (Top-K)", min_value=1, max_value=5, value=3)
        st.divider()
        has_gemini_key = bool(os.environ.get("GEMINI_API_KEY"))
        st.markdown(
            f"**Clé `GEMINI_API_KEY` :** {'Détectée ✅' if has_gemini_key else 'Absente ⚠️'}"
        )
        st.markdown(f"**Entrées FAQ chargées :** {len(faq_df)}")
        if "fidélité_max_cos" in faq_df.columns:
            st.markdown(
                f"**Fidélité cosinus moyenne :** {faq_df['fidélité_max_cos'].mean():.3f}"
            )

    tab_test, tab_results, tab_explorer = st.tabs(
        ["🔎 Tester une question", "📊 Résultats & Évaluation", "📚 Explorateur FAQ"]
    )

    # ------------------------------------------------------------------
    # Onglet 1 : Test interactif
    # ------------------------------------------------------------------
    with tab_test:
        st.subheader("Poser une question client")
        if "user_question" not in st.session_state:
            st.session_state["user_question"] = QUICK_EXAMPLES["Annulation de commande"]

        cols = st.columns(len(QUICK_EXAMPLES))
        for col, (label, example) in zip(cols, QUICK_EXAMPLES.items()):
            if col.button(label, width="stretch"):
                st.session_state["user_question"] = example

        question_input = st.text_area(
            "Question utilisateur :",
            key="user_question",
            height=80,
            placeholder="Ex : How can I get a refund for my damaged item?",
        )

        if question_input.strip():
            cleaned = clean_text(question_input)
            embedded_str = embed_text(cleaned)

            with st.expander("Prétraitement appliqué (`src.preprocessing_p2`)"):
                st.write("**`clean_instruction` :**", f"`{cleaned}`")
                st.write("**`embed_text` :**", f"`{embedded_str}`")

            model = get_embedder()
            if model is not None:
                faq_vecs = compute_faq_vectors(faq_df)
                q_vec = model.encode([embedded_str], normalize_embeddings=True)[0]
                sims = faq_vecs @ q_vec
            else:
                st.caption("Mode hors-ligne sans `sentence-transformers` : appariement TF-IDF hybride sur les fiches BERTopic.")
                bt_res, _, _ = match_query_to_bertopic_faq(question_input, faq_df, top_k=len(faq_df))
                score_by_topic = dict(zip(bt_res["topic"], bt_res["similarite_bertopic"]))
                sims = np.array([float(score_by_topic.get(t, 0.0)) for t in faq_df["topic"]])
            top_indices = np.argsort(-sims)[:top_k]

            best_idx = int(top_indices[0])
            best_score = float(sims[best_idx])
            best_row = faq_df.iloc[best_idx]

            if best_score >= threshold:
                st.success(
                    f"Correspondance trouvée — **Intent :** `{best_row['intent_dominant']}` "
                    f"| **Topic :** {best_row['topic']} | **Similarité :** `{best_score:.3f}`"
                )
            else:
                st.warning(
                    f"Confiance insuffisante (`{best_score:.3f}` < seuil `{threshold:.2f}`). "
                    "Question probablement hors périmètre FAQ — meilleure correspondance indicative ci-dessous :"
                )

            st.markdown(f"**Question FAQ associée :** {best_row['question']}")
            st.markdown(f"**Mots-clés du topic :** `{best_row['label']}`")
            st.info(best_row["answer"])

            if has_gemini_key:
                if st.button("✨ Adapter la réponse en direct avec Gemini", type="secondary"):
                    with st.spinner("Synthèse Gemini en cours..."):
                        top_answers = [faq_df.iloc[int(i)]["answer"] for i in top_indices]
                        ans, method, probs = generate_answer(
                            question_input.strip(), top_answers, backend="gemini"
                        )
                    st.markdown(f"**Réponse adaptée (`{method}`) :**")
                    st.write(ans)
                    if probs:
                        st.caption(f"Avertissements règles : {probs}")

            st.markdown("#### Top-K entrées les plus proches")
            top_table = pd.DataFrame(
                [
                    {
                        "rang": rank + 1,
                        "topic": int(faq_df.iloc[int(i)]["topic"]),
                        "intent_dominant": faq_df.iloc[int(i)]["intent_dominant"],
                        "similarité": round(float(sims[int(i)]), 3),
                        "question_faq": faq_df.iloc[int(i)]["question"],
                        "mots_cles": faq_df.iloc[int(i)]["label"],
                    }
                    for rank, i in enumerate(top_indices)
                ]
            )
            st.dataframe(top_table, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # Onglet 2 : Résultats & Évaluation
    # ------------------------------------------------------------------
    with tab_results:
        st.subheader("Synthèse des performances (Lot B — BERTopic + RAG Gemini)")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Entrées FAQ", len(faq_df), "objectif ≥ 30")
        c2.metric("Intents couverts", f"{faq_df['intent_dominant'].nunique()} / 27")
        if "fidélité_max_cos" in faq_df.columns:
            c3.metric("Fidélité cosinus moy.", f"{faq_df['fidélité_max_cos'].mean():.3f}")
        if cov_df is not None:
            row_05 = cov_df[cov_df["seuil"] == 0.5]
            if not row_05.empty:
                c4.metric(
                    "Couverture test @ 0.5",
                    f"{row_05['couverture_%'].iloc[0]} %",
                    f"précision {row_05['précision_%'].iloc[0]} %",
                )

        if cov_df is not None:
            st.markdown("### Couverture et précision sur le jeu de test (4 820 questions)")
            col_left, col_right = st.columns([1.4, 1])
            with col_left:
                chart_df = cov_df.set_index("seuil")[
                    ["couverture_%", "précision_%", "bien_servies_%"]
                ]
                st.line_chart(chart_df)
            with col_right:
                st.dataframe(cov_df, width="stretch", hide_index=True)

        if comp_df is not None:
            st.markdown("### Comparaison clustering : Baseline TF-IDF + SVD + KMeans vs BERTopic")
            st.dataframe(comp_df, width="stretch", hide_index=True)
            st.bar_chart(comp_df.set_index("méthode")[["NMI", "ARI", "silhouette"]])

        if grid_df is not None:
            with st.expander("Grille HDBSCAN complète"):
                st.dataframe(grid_df, width="stretch", hide_index=True)

        if UMAP_IMG_PATH.exists():
            with st.expander("Visualisation UMAP 2D : Topics BERTopic vs Intents réels"):
                st.image(str(UMAP_IMG_PATH), width="stretch")

    # ------------------------------------------------------------------
    # Onglet 3 : Explorateur FAQ
    # ------------------------------------------------------------------
    with tab_explorer:
        st.subheader(f"Base FAQ générée ({len(faq_df)} entrées)")
        f_col1, f_col2 = st.columns([2, 1])
        search = f_col1.text_input("Filtrer par mot-clé (question, réponse, label) :")
        intents = ["Tous"] + sorted(faq_df["intent_dominant"].unique().tolist())
        selected_intent = f_col2.selectbox("Filtrer par intent dominant :", intents)

        filtered = faq_df.copy()
        if selected_intent != "Tous":
            filtered = filtered[filtered["intent_dominant"] == selected_intent]
        if search.strip():
            q = search.strip().lower()
            mask = (
                filtered["question"].str.lower().str.contains(q, na=False)
                | filtered["answer"].str.lower().str.contains(q, na=False)
                | filtered["label"].str.lower().str.contains(q, na=False)
            )
            filtered = filtered[mask]

        st.caption(f"{len(filtered)} entrée(s) affichée(s)")
        for _, row in filtered.iterrows():
            fid = (
                f" | fidélité `{row['fidélité_max_cos']:.3f}`"
                if "fidélité_max_cos" in row and pd.notna(row["fidélité_max_cos"])
                else ""
            )
            with st.expander(
                f"Topic {row['topic']} — {row['question']} ({row['intent_dominant']})"
            ):
                st.markdown(f"**Mots-clés :** `{row['label']}` | **Méthode :** `{row['method']}`{fid}")
                st.write(row["answer"])


if __name__ == "__main__":
    main()
