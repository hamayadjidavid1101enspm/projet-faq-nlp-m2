"""Plateforme interactive unifiée — RGPD, Clustering Classique (LDA) & Moderne (BERTopic + RAG).

Réunit sur une interface cohérente (modes Clair et Sombre) :
1. Test en direct sur email/question (EN ou FR) : audit RGPD (`branche-DAVID`),
   double prétraitement et correspondance côte à côte LDA (`32` FAQ) vs BERTopic + RAG (`39` FAQ).
2. Résultats complets LDA (`branche-DAVID` : `K*=28`, TF-IDF vs BoW, 32 FAQ et figures).
3. Résultats complets BERTopic + RAG (`branche-KENZO` : `K=39`, grille HDBSCAN, UMAP 2D, 39 fiches).
4. Comparaison unifiée `LDA vs BERTopic` intégrant vos `32` évaluations humaines en aveugle.
5. Banc interactif de notation humaine (`71` paires complètes).
6. Labo d'entraînement en direct sur mini-corpus français (24 tickets) ou fichier CSV importé.

Lancement :
    streamlit run scripts/app_test_lot_a.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
from pathlib import Path

import altair as alt
import nbformat
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bertopic_views import (  # noqa: E402
    build_human_eval_summary_chart,
    get_bertopic_backend_label,
    load_bertopic_artifacts,
    render_bertopic_single_match_panel,
    render_tab_bertopic,
)
from src.config import SEED  # noqa: E402
from src.data_loader import assign_train_test_split  # noqa: E402
from src.evaluation import compute_faq_coverage  # noqa: E402
from src.lda_pipeline import LDAClusterPipeline  # noqa: E402
from src.preprocessing import (  # noqa: E402
    EmailTicketPreprocessor,
    FRENCH_STOP_WORDS,
    audit_residual_pii,
    detect_text_language,
)
from src.preprocessing_p2 import clean_text as bt_clean_text, embed_text as bt_embed_text  # noqa: E402
from src.rag import load_api_env  # noqa: E402

NB01_PATH = PROJECT_ROOT / "notebooks" / "01_personne1_preprocessing_eda.ipynb"
NB02_PATH = PROJECT_ROOT / "notebooks" / "02_personne1_lda_clustering.ipynb"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
HUMAN_EVAL_PATH = PROCESSED_DIR / "human_evaluation_lda_vs_bertopic.csv"
SCORE_COLUMNS = ("pertinence_1_5", "fidelite_source_1_5", "clarte_1_5", "completude_1_5")


def get_chart_palette() -> dict[str, str]:
    """Retourne une palette graphique sobre adaptée au mode clair ou sombre actif."""
    if getattr(st.context.theme, "type", "light") == "dark":
        return {"primary": "#60A5FA", "secondary": "#34D399", "highlight": "#FBBF24", "neutral": "#94A3B8"}
    return {"primary": "#1E3A5F", "secondary": "#0F766E", "highlight": "#B45309", "neutral": "#64748B"}

QUICK_EXAMPLES: dict[str, tuple[str, str]] = {
    "Email bruité (EN)": (
        "Anglais (EN)",
        (
            "From: alice.martin@example.com\n"
            "Subject: Refund & Order #ORD-784512\n\n"
            "Hello John,\n"
            "I ordered item #ORD-784512 on 2026-11-15 and still haven't received my refund.\n"
            "You can call me at +1 415 890 3321 or check my IBAN FR76 3000 6000 0112 3456 7890 189.\n\n"
            "Best regards,\n"
            "Alice Martin\n"
            "-----Original Message-----\n"
            "> Previous thread"
        ),
    ),
    "Question support (EN)": (
        "Anglais (EN)",
        "How can I download my monthly invoice and update my shipping address?",
    ),
    "Annulation commande (EN)": (
        "Anglais (EN)",
        "I need to cancel my order #984512 immediately and check my refund policy.",
    ),
    "Email support client (FR)": (
        "Français (FR)",
        (
            "De : claire.bernard@exemple.fr\n"
            "Objet : Facture impayée dossier #INV-2026-991\n\n"
            "Bonjour Marc,\n"
            "Comment puis-je télécharger ma facture du mois dernier et changer mon adresse de livraison ?\n"
            "Merci de me rappeler au 0612345678 ou sur claire.bernard@exemple.fr.\n\n"
            "Cordialement,\n"
            "Claire Bernard"
        ),
    ),
}


def get_french_support_dataset() -> pd.DataFrame:
    """Jeu de 24 tickets/emails support clients réalistes en français pour tester le pipeline."""
    rows = [
        ("FACTURATION", "telecharger_facture", "Bonjour Paul,\nComment puis-je télécharger ma facture du mois dernier ?\nCordialement,\nPaul Martin", "Vous pouvez télécharger vos factures PDF depuis l'espace Mon Compte > Facturation."),
        ("FACTURATION", "telecharger_facture", "Où trouver mon justificatif de paiement pour la facture #INV-2026-10 ?", "Votre justificatif est disponible dans l'historique de facturation."),
        ("FACTURATION", "telecharger_facture", "Je n'arrive pas à ouvrir ma facture mensuelle en PDF, merci au 0612345678.", "Essayez depuis un navigateur à jour ou téléchargez la facture depuis vos paramètres."),
        ("FACTURATION", "telecharger_facture", "Comment obtenir une facture avec mon adresse de société modifiée ?", "Mettez à jour votre adresse de facturation puis régénérez la facture."),
        ("FACTURATION", "telecharger_facture", "Bonjour, je cherche le reçu fiscal de ma dernière facture client.", "Le reçu fiscal est joint automatiquement dans votre rubrique Factures."),
        ("FACTURATION", "telecharger_facture", "Pouvez-vous renvoyer la facture de commande CMD-9921 à marie@exemple.fr ?", "La facture vient d'être rééditée sur votre portail client."),

        ("LIVRAISON", "suivi_livraison", "Bonjour, comment suivre l'avancement de ma livraison Chronopost #ORD-4512 ?", "Renseignez votre numéro de suivi dans l'onglet Mes Commandes."),
        ("LIVRAISON", "suivi_livraison", "Quel est le délai de livraison standard pour un colis en France ?", "La livraison standard prend généralement 2 à 4 jours ouvrés."),
        ("LIVRAISON", "suivi_livraison", "Mon colis Colissimo n'est toujours pas arrivé depuis mardi, où en est-il ?", "Vérifiez le suivi transporteur ou contactez le support si le retard dépasse 48h."),
        ("LIVRAISON", "suivi_livraison", "Comment modifier l'adresse de livraison avant l'expédition du colis ?", "Vous pouvez modifier l'adresse tant que la commande est en préparation."),
        ("LIVRAISON", "suivi_livraison", "Où voir si ma commande a bien été expédiée aujourd'hui ?", "Un email de confirmation d'expédition vous est envoyé dès remise au transporteur."),
        ("LIVRAISON", "suivi_livraison", "Puis-je changer le point relais choisi pour la réception de ma livraison ?", "Le changement de point relais reste possible avant l'édition de l'étiquette."),

        ("REMBOURSEMENT", "demande_remboursement", "Bonjour, comment demander le remboursement d'un article endommagé ?", "Ouvrez une réclamation depuis Mes Commandes en joignant une photo du produit."),
        ("REMBOURSEMENT", "demande_remboursement", "Sous combien de jours vais-je recevoir mon remboursement sur mon compte bancaire ?", "Les remboursements sont crédités sous 5 à 7 jours ouvrés après validation."),
        ("REMBOURSEMENT", "demande_remboursement", "J'ai annulé ma commande, mon IBAN FR76 3000 6000 0112 3456 7890 189 est-il bien remboursé ?", "Le remboursement s'effectue automatiquement sur le moyen de paiement d'origine."),
        ("REMBOURSEMENT", "demande_remboursement", "Où vérifier le statut de mon dossier de remboursement en cours ?", "Suivez l'état du dossier dans l'onglet Retours & Remboursements."),
        ("REMBOURSEMENT", "demande_remboursement", "Quelles sont les conditions d'éligibilité pour obtenir un remboursement complet ?", "Tout produit non utilisé retourné sous 14 jours est intégralement remboursé."),
        ("REMBOURSEMENT", "demande_remboursement", "Je n'ai reçu qu'un remboursement partiel pour ma commande retournée.", "Contactez un conseiller avec votre numéro de retour pour régulariser le solde."),

        ("COMPTE", "gestion_compte", "Bonjour Lucas,\nJ'ai oublié mon mot de passe, comment réinitialiser mon accès ?", "Cliquez sur 'Mot de passe oublié' sur la page de connexion pour recevoir un lien."),
        ("COMPTE", "gestion_compte", "Mon compte est bloqué après plusieurs tentatives de connexion erronées.", "Attendez 15 minutes ou réinitialisez votre mot de passe par email."),
        ("COMPTE", "gestion_compte", "Comment supprimer définitivement mon profil utilisateur et mes données ?", "Rendez-vous dans Paramètres > Confidentialité > Supprimer mon compte."),
        ("COMPTE", "gestion_compte", "Je souhaite passer d'un abonnement standard à un compte premium.", "Modifiez votre formule directement dans l'onglet Abonnement de votre profil."),
        ("COMPTE", "gestion_compte", "Comment modifier l'adresse email liée à mon profil client ?", "Changez votre adresse email dans Paramètres > Sécurité puis validez le lien reçu."),
        ("COMPTE", "gestion_compte", "Où activer la double authentification pour sécuriser mon compte ?", "Activez la vérification en deux étapes depuis la section Sécurité."),
    ]
    return pd.DataFrame(
        [
            {
                "ticket_id": f"FR_{i + 1:03d}",
                "raw_question": q,
                "raw_response": r,
                "category": cat,
                "intent": intent,
            }
            for i, (cat, intent, q, r) in enumerate(rows)
        ]
    )


@st.cache_data(max_entries=2)
def load_real_lot_a_artifacts() -> dict:
    """Extrait tableaux, métriques, FAQ et graphiques PNG directement des notebooks 01 et 02."""
    data: dict = {
        "sweep_df": pd.DataFrame(),
        "topic_summary_df": pd.DataFrame(),
        "faq_df": pd.DataFrame(),
        "metrics": {},
        "images": {},
    }

    if NB01_PATH.exists():
        nb1 = nbformat.reads(NB01_PATH.read_text(encoding="utf-8"), as_version=4)
        for o in nb1.cells[7].get("outputs", []):
            img_b64 = o.get("data", {}).get("image/png")
            if img_b64:
                b64_str = "".join(img_b64) if isinstance(img_b64, list) else img_b64
                data["images"]["EDA corpus Bitext (Notebook 01)"] = base64.b64decode(b64_str)

    if NB02_PATH.exists():
        nb2 = nbformat.reads(NB02_PATH.read_text(encoding="utf-8"), as_version=4)

        img_idx_c5 = 0
        c5_titles = [
            "Optimisation de K (NPMI / Silhouette / Perplexité)",
            "Comparaison TF-IDF vs Bag-of-Words",
        ]
        for o in nb2.cells[5].get("outputs", []):
            html = o.get("data", {}).get("text/html")
            if html and "<table" in "".join(html) and data["sweep_df"].empty:
                df_sweep = pd.read_html(io.StringIO("".join(html)))[0]
                if "Unnamed: 0" in df_sweep.columns:
                    df_sweep = df_sweep.drop(columns=["Unnamed: 0"])
                data["sweep_df"] = df_sweep
            img_b64 = o.get("data", {}).get("image/png")
            if img_b64 and img_idx_c5 < len(c5_titles):
                b64_str = "".join(img_b64) if isinstance(img_b64, list) else img_b64
                data["images"][c5_titles[img_idx_c5]] = base64.b64decode(b64_str)
                img_idx_c5 += 1

        for o in nb2.cells[7].get("outputs", []):
            if o.get("output_type") == "stream":
                try:
                    data["metrics"] = json.loads("".join(o.get("text", "")))
                except json.JSONDecodeError:
                    pass

        img_idx_c9 = 0
        c9_titles = ["Top mots-clés par thème LDA", "Heatmap clusters vs catégories"]
        for o in nb2.cells[9].get("outputs", []):
            html = o.get("data", {}).get("text/html")
            if html and "<table" in "".join(html) and data["topic_summary_df"].empty:
                df_topics = pd.read_html(io.StringIO("".join(html)))[0]
                if "Unnamed: 0" in df_topics.columns:
                    df_topics = df_topics.drop(columns=["Unnamed: 0"])
                data["topic_summary_df"] = df_topics
            img_b64 = o.get("data", {}).get("image/png")
            if img_b64 and img_idx_c9 < len(c9_titles):
                b64_str = "".join(img_b64) if isinstance(img_b64, list) else img_b64
                data["images"][c9_titles[img_idx_c9]] = base64.b64decode(b64_str)
                img_idx_c9 += 1

        faq_rows = []
        pattern = re.compile(r"^\s*-\s*\[(LDA_FAQ_\d+)\s*\|\s*Cluster\s*(\d+)\s*\|\s*p=([0-9.]+)\]\s*(.+)$")
        for o in nb2.cells[13].get("outputs", []):
            if o.get("output_type") == "stream":
                for line in "".join(o.get("text", "")).splitlines():
                    m = pattern.match(line)
                    if m:
                        faq_rows.append(
                            {
                                "faq_id": m.group(1),
                                "cluster_id": int(m.group(2)),
                                "topic_prob": float(m.group(3)),
                                "representative_question": m.group(4).strip(),
                            }
                        )
        faq_df = pd.DataFrame(faq_rows)
        if not faq_df.empty and not data["topic_summary_df"].empty:
            meta_cols = [
                c
                for c in ("cluster_id", "dominant_category", "dominant_intent", "top_keywords")
                if c in data["topic_summary_df"].columns
            ]
            faq_df = faq_df.merge(data["topic_summary_df"][meta_cols], on="cluster_id", how="left")
        data["faq_df"] = faq_df

    return data


def match_user_query_to_faq(
    query_text: str,
    faq_df: pd.DataFrame,
    language: str,
    top_k: int = 3,
) -> pd.DataFrame:
    """Compare une question utilisateur contre les questions FAQ extraites par cosinus TF-IDF."""
    if faq_df.empty or not query_text.strip():
        return pd.DataFrame()
    placeholder_re = re.compile(r"\[[A-Z_]+\]")
    clean_faq = [placeholder_re.sub(" ", str(q)) for q in faq_df["representative_question"]]
    clean_query = placeholder_re.sub(" ", query_text)
    if not clean_query.strip():
        return pd.DataFrame()
    sw = sorted(FRENCH_STOP_WORDS) if language == "fr" else "english"
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, stop_words=sw)
    corpus = clean_faq + [clean_query]
    mat = vec.fit_transform(corpus)
    sims = cosine_similarity(mat[-1:], mat[:-1]).ravel()
    out = faq_df.copy()
    out["similarite_cosinus"] = np.round(sims, 4)
    return out.sort_values("similarite_cosinus", ascending=False).head(top_k).reset_index(drop=True)


def build_sweep_altair_chart(sweep_df: pd.DataFrame, optimal_k: int = 28) -> alt.Chart:
    """Construit un graphique Altair épuré pour le choix de K* (score composite et silhouette)."""
    palette = get_chart_palette()
    melted = sweep_df.melt(
        id_vars=["k"],
        value_vars=["composite_score", "silhouette_tfidf_cosine"],
        var_name="metric",
        value_name="value",
    )
    label_map = {
        "composite_score": "Score composite",
        "silhouette_tfidf_cosine": "Silhouette TF-IDF",
    }
    melted["Indicateur"] = melted["metric"].map(label_map)

    lines = (
        alt.Chart(melted)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=65), strokeWidth=2.4)
        .encode(
            x=alt.X("k:Q", title="Nombre de thèmes (K)", axis=alt.Axis(values=sweep_df["k"].tolist())),
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(zero=True), axis=alt.Axis(labelPadding=6)),
            color=alt.Color(
                "Indicateur:N",
                scale=alt.Scale(range=[palette["primary"], palette["secondary"]]),
                legend=alt.Legend(orient="top", title=None, labelLimit=240),
            ),
            tooltip=[
                alt.Tooltip("k:Q", title="K"),
                alt.Tooltip("Indicateur:N", title="Métrique"),
                alt.Tooltip("value:Q", title="Valeur", format=".4f"),
            ],
        )
    )

    opt_df = sweep_df[sweep_df["k"] == optimal_k].copy()
    if opt_df.empty:
        return lines.properties(height=280)

    opt_df["tag"] = f"K* = {optimal_k}"
    highlight_pt = (
        alt.Chart(opt_df)
        .mark_point(filled=True, size=150, shape="diamond", color=palette["highlight"])
        .encode(
            x="k:Q",
            y="composite_score:Q",
            tooltip=[
                alt.Tooltip("k:Q", title="K optimal"),
                alt.Tooltip("composite_score:Q", title="Score composite", format=".4f"),
            ],
        )
    )
    highlight_lbl = (
        alt.Chart(opt_df)
        .mark_text(align="left", dx=8, dy=-8, fontWeight="bold", color=palette["highlight"])
        .encode(x="k:Q", y="composite_score:Q", text="tag:N")
    )
    return (lines + highlight_pt + highlight_lbl).properties(
        height=280,
        padding={"left": 12, "right": 10, "top": 6, "bottom": 6},
    )


def build_topic_bar_chart(topics_df: pd.DataFrame, max_rows: int = 12) -> alt.Chart:
    """Construit un diagramme en barres horizontales des thèmes dominants."""
    palette = get_chart_palette()
    plot_df = topics_df.copy().sort_values("doc_count", ascending=False).head(max_rows)
    plot_df["cluster_label"] = "C" + plot_df["cluster_id"].astype(str)
    if "dominant_intent" in plot_df.columns:
        plot_df["cluster_label"] = plot_df["cluster_label"] + " · " + plot_df["dominant_intent"].astype(str)

    tooltips = [
        alt.Tooltip("cluster_id:Q", title="Cluster"),
        alt.Tooltip("doc_count:Q", title="Documents"),
    ]
    for col, label, fmt in (
        ("share_pct", "Part (%)", ".2f"),
        ("topic_npmi", "NPMI", ".4f"),
        ("top_keywords", "Mots-clés", None),
    ):
        if col in plot_df.columns:
            tooltips.append(alt.Tooltip(f"{col}:{'Q' if fmt else 'N'}", title=label, **({"format": fmt} if fmt else {})))

    return (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=palette["primary"])
        .encode(
            x=alt.X("doc_count:Q", title="Nombre de tickets"),
            y=alt.Y("cluster_label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
            tooltip=tooltips,
        )
        .properties(height=max(220, len(plot_df) * 24))
    )


def render_sidebar(
    metrics: dict,
    faq_count: int,
    bt_faq_count: int,
    has_gemini_key: bool,
) -> tuple[float, float, int]:
    """Affiche la barre latérale avec nos paramètres d'évaluation et le rappel du binôme."""
    with st.sidebar:
        st.markdown("### :material/tune: Paramètres")
        st.caption("Binôme David & Kenzo · Corpus Bitext (`SEED = 42`).")

        faq_threshold = st.slider(
            "Seuil TF-IDF (LDA)",
            min_value=0.10,
            max_value=0.60,
            value=0.30,
            step=0.05,
            help="Seuil de similarité cosinus TF-IDF minimal pour nos 32 FAQ LDA.",
        )
        bt_backend_lbl, is_dense_bt = get_bertopic_backend_label()
        bt_threshold = st.slider(
            "Seuil BERTopic",
            min_value=0.15,
            max_value=0.85,
            value=0.50 if is_dense_bt else 0.25,
            step=0.05,
            help="Seuil de similarité appliqué à nos 39 fiches BERTopic.",
        )
        top_k_faq = st.slider(
            "Suggestions affichées (Top-K)",
            min_value=1,
            max_value=5,
            value=3,
        )

        with st.container(border=True):
            st.markdown("**:material/account_tree: Nos deux approches**")
            st.caption(f"• **David (`branche-DAVID`)** : nettoyage RGPD + LDA (K*={metrics.get('n_topics', 28)}, {faq_count} FAQ)")
            st.caption(f"• **Kenzo (`branche-KENZO`)** : BERTopic + synthèse Gemini (K=39, {bt_faq_count} FAQ)")
            st.caption(f"• Recherche locale : `{bt_backend_lbl}`")
            st.caption(
                f"• API Gemini : `{'connectée (.env)' if has_gemini_key else 'mode local (fiches issues de notre notebook)'}`"
            )

        return float(faq_threshold), float(bt_threshold), int(top_k_faq)


def render_kpi_strip(metrics: dict, faq_count: int, bt_arts: dict) -> None:
    """Affiche nos 5 indicateurs clés sans troncature dès l'ouverture de la page."""
    nmi_lda = metrics.get("external_metrics", {}).get("nmi", 0.7018)
    bt_faq_df = bt_arts.get("faq_df", pd.DataFrame())
    cov_df = bt_arts.get("cov_df", pd.DataFrame())
    human_sum = bt_arts.get("human_summary_df", pd.DataFrame())

    bt_count = len(bt_faq_df) if not bt_faq_df.empty else 39
    mean_fid = float(bt_faq_df["fidélité_max_cos"].mean()) if not bt_faq_df.empty and "fidélité_max_cos" in bt_faq_df.columns else 0.894
    cov_05 = cov_df[cov_df["seuil"] == 0.5] if not cov_df.empty else pd.DataFrame()
    cov_05_txt = f"{cov_05['couverture_%'].iloc[0]} %" if not cov_05.empty else "94.0 %"

    hum_val = "0 / 71"
    hum_delta = "À noter"
    if not human_sum.empty and "Moyenne globale (/5)" in human_sum.columns:
        lda_r = human_sum[human_sum["Méthode"].str.contains("LDA", na=False)]
        bt_r = human_sum[human_sum["Méthode"].str.contains("BERTopic", na=False)]
        if not lda_r.empty and not bt_r.empty:
            n_tot = int(human_sum["Fiches notées"].sum())
            bt_g = float(bt_r["Moyenne globale (/5)"].iloc[0])
            lda_g = float(lda_r["Moyenne globale (/5)"].iloc[0])
            hum_val = f"{bt_g:.2f} / 5"
            hum_delta = f"LDA {lda_g:.2f} (n={n_tot})"

    cols = st.columns(5, gap="small")

    cols[0].metric(
        "Corpus Bitext",
        "26 872",
        delta="27 intentions",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[1].metric(
        "LDA (David)",
        f"{faq_count} FAQ",
        delta=f"K=28 · NMI {nmi_lda:.2f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[2].metric(
        "BERTopic (Kenzo)",
        f"{bt_count} FAQ",
        delta="K=39 · NMI 0.89",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[3].metric(
        "Couverture test",
        cov_05_txt,
        delta=f"Fidélité {mean_fid:.3f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[4].metric(
        "Note humaine",
        hum_val,
        delta=hum_delta,
        delta_color="off",
        delta_arrow="off",
        border=True,
    )


def render_pii_breakdown(metrics_dict: dict) -> None:
    """Affiche un tableau synthétique des entités PII détectées si au moins une occurrence existe."""
    rows = []
    for source, mapping in (("Regex", metrics_dict.get("regex_counts", {})), ("NER", metrics_dict.get("ner_counts", {}))):
        for label, count in mapping.items():
            if count > 0:
                rows.append({"Détecteur": source, "Type PII": label, "Occurrences": int(count)})
    if rows:
        with st.expander("Détail des données personnelles masquées", icon=":material/list_alt:"):
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                width="stretch",
                column_config={"Occurrences": st.column_config.NumberColumn(format="%d")},
            )


def render_tab_single(
    faq_df: pd.DataFrame,
    faq_threshold: float,
    bt_threshold: float,
    top_k_faq: int,
    comp_arts: dict,
    bt_arts: dict,
    has_gemini_key: bool,
) -> None:
    """Onglet 1 : Test simultané sur email/question (RGPD · LDA · BERTopic)."""
    st.markdown(
        "Testez un **email ou une question support (EN/FR)** pour observer notre prétraitement RGPD "
        "et comparer les réponses proposées par nos deux méthodes (**LDA** de David et **BERTopic** de Kenzo)."
    )

    with st.container(border=True):
        col_ex, col_lg = st.columns([2.2, 1], vertical_alignment="bottom")
        with col_ex:
            preset_choice = st.pills(
                "Exemples rapides",
                list(QUICK_EXAMPLES.keys()),
                selection_mode="single",
            )
            if preset_choice and preset_choice != st.session_state.get("last_preset"):
                _, preset_txt = QUICK_EXAMPLES[preset_choice]
                st.session_state["last_preset"] = preset_choice
                st.session_state["single_text"] = preset_txt

            if "single_text" not in st.session_state:
                st.session_state["single_lang"] = "Auto"
                st.session_state["single_text"] = QUICK_EXAMPLES["Email bruité (EN)"][1]

        with col_lg:
            lang_label = (
                st.segmented_control(
                    "Langue du prétraitement",
                    ["Auto", "EN", "FR"],
                    key="single_lang",
                )
                or "Auto"
            )

        with st.form("single_test_form", border=False):
            user_text = st.text_area(
                "Email ou question support à analyser",
                key="single_text",
                height=135,
                placeholder="Collez ici un email avec en-têtes, téléphone, IBAN, signature ou une question support...",
            )
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                strict_rgpd = st.toggle(
                    "Mode strict RGPD (masquer organisations et lieux)",
                    value=True,
                )
                run_single = st.form_submit_button(
                    "Analyser (RGPD + LDA + BERTopic)",
                    type="primary",
                    icon=":material/play_arrow:",
                )

    with st.expander("Guide rapide : fonctionnement des modèles, langue et seuils", icon=":material/help:"):
        st.markdown(
            "- **Même pipeline pour email long ou question courte :** notre module `EmailTicketPreprocessor` retire d'abord "
            "les en-têtes, citations, signatures et PII pour extraire le cœur de la demande ; ensuite **LDA** et **BERTopic** "
            "cherchent la meilleure fiche FAQ.\n"
            "- **Langue (`Auto` recommandé) :** détecte automatiquement EN/FR pour appliquer les bons stopwords. Attention : "
            "nos FAQ Bitext (`32` LDA et `39` BERTopic) étant entraînées en anglais, un texte français aura une bonne anonymisation RGPD "
            "mais un faible score sur la FAQ anglaise (utilisez **`Entraînement FR/CSV`** pour entraîner un modèle en français).\n"
            "- **Réglage des seuils :** baisser un seuil accepte plus de réponses (plus de couverture, moins strict) ; "
            "le monter renvoie plus de cas douteux vers un conseiller (`0.30` LDA et `0.25` BERTopic local / `0.50` sous Colab `mpnet`)."
        )

    if not (user_text.strip() and (run_single or "last_single_tested" not in st.session_state)):
        return

    if lang_label == "FR":
        lang_code = "fr"
    elif lang_label == "EN":
        lang_code = "en"
    else:
        lang_code = detect_text_language(user_text)

    st.session_state["last_single_tested"] = True
    prep = EmailTicketPreprocessor(
        spacy_model="fr_core_news_sm" if lang_code == "fr" else "en_core_web_sm",
        anonymize_org=strict_rgpd,
        anonymize_loc=strict_rgpd,
        language=lang_code,
    )
    input_df = pd.DataFrame([{"ticket_id": "USER_TEST", "raw_question": user_text, "raw_response": ""}])
    clean_df, clean_metrics = prep.transform_dataframe(input_df)
    residual = audit_residual_pii(clean_df, text_columns=("question",))
    m_dict = clean_metrics.to_dict()
    q_clean_for_match = str(clean_df.loc[0, "question"])
    q_lda_tokens = str(clean_df.loc[0, "question_lda"])

    # Bloc 1 : Audit RGPD + double prétraitement (David vs Kenzo)
    with st.container(border=True):
        st.subheader(":material/enhanced_encryption: Notre chaîne de nettoyage & audit RGPD")
        c_rg_left, c_rg_right = st.columns([1.2, 1], gap="medium")
        with c_rg_left:
            with st.container(horizontal=True):
                if residual["total_residual_pii_hits"] == 0:
                    st.badge("0 fuite PII (notre pipeline RGPD)", icon=":material/check_circle:", color="green")
                else:
                    st.badge(f"Fuite résiduelle : {residual['by_column']}", icon=":material/warning:", color="red")
                lang_badge = f"Langue : {'FR' if lang_code == 'fr' else 'EN'} ({'auto' if lang_label == 'Auto' else 'manuelle'})"
                st.badge(lang_badge, icon=":material/translate:", color="blue")

            with st.container(horizontal=True):
                st.metric(
                    "Bruit retiré",
                    f"{m_dict['headers_removed'] + m_dict['quoted_blocks_removed'] + m_dict['signatures_removed']}",
                    delta=f"{m_dict['headers_removed']} entêtes · {m_dict['signatures_removed']} sig.",
                    delta_color="off",
                    delta_arrow="off",
                    border=True,
                )
                st.metric("PII Regex", str(sum(m_dict["regex_counts"].values())), border=True)
                st.metric("PII NER", str(sum(m_dict["ner_counts"].values())), border=True)

            st.text_area(
                "Texte anonymisé conservé (`question`)",
                value=q_clean_for_match,
                height=95,
                disabled=True,
            )
            render_pii_breakdown(m_dict)

        with c_rg_right:
            st.markdown("**Tokens lexicaux LDA (`question_lda`, `branche-DAVID`)**")
            st.code(q_lda_tokens or "<vide après filtrage>", language=None)
            bt_c_txt = bt_clean_text(user_text)
            bt_e_txt = " ".join(bt_embed_text(q_clean_for_match).lower().split())
            st.markdown("**Représentation naturelle (`embed_text`, `branche-KENZO` sur texte RGPD)**")
            st.code(bt_e_txt or "<vide>", language=None)
            with st.expander("Comparer avec le prétraitement `preprocessing_p2` seul"):
                st.caption(f"`clean_instruction` (Regex seule) : `{bt_c_txt}`")
                st.caption(
                    f"Langue utilisée : `{'Français (FR)' if lang_code == 'fr' else 'Anglais (EN)'}` "
                    f"({'auto-détectée' if lang_label == 'Auto' else 'forcée'}) · "
                    f"Backend NER : `{clean_metrics.ner_backend}`."
                )

    # Bloc 2 : Réponses FAQ côte à côte en direct (LDA vs BERTopic + RAG)
    col_lda, col_bt = st.columns(2, gap="medium")

    with col_lda.container(border=True, height="stretch"):
        st.subheader(":material/bar_chart: Réponses LDA (approche David)")
        lda_ref_df = comp_arts.get("lda_ref_df", pd.DataFrame())
        lda_source = lda_ref_df if not lda_ref_df.empty else faq_df
        top_matches = match_user_query_to_faq(q_clean_for_match, lda_source, language=lang_code, top_k=top_k_faq)

        if top_matches.empty:
            st.warning("Impossible de charger nos 32 FAQ depuis le Notebook 02.")
        else:
            st.badge("Nos 32 FAQ extractives (cosinus TF-IDF)", icon=":material/memory:", color="blue")
            best_score = float(top_matches.loc[0, "similarite_cosinus"])
            if best_score >= faq_threshold:
                st.success(
                    f"Intention : `{top_matches.loc[0].get('dominant_intent', '-')}` · Cluster {int(top_matches.loc[0, 'cluster_id'])} "
                    f"(similarité {best_score:.4f} >= {faq_threshold:.2f}).",
                    icon=":material/check_circle:",
                )
            elif best_score >= 0.15:
                st.warning(
                    f"Correspondance partielle ({best_score:.4f} < {faq_threshold:.2f}) — reformulation ou synonymes.",
                    icon=":material/help:",
                )
            else:
                st.error(
                    f"Hors périmètre FAQ ({best_score:.4f} < 0.15) : ticket à escalader vers un conseiller.",
                    icon=":material/support_agent:",
                )

            if lang_code == "fr":
                st.caption(
                    "Nos FAQ Bitext sont en anglais ; pour entraîner un modèle directement en français, utilisez l'onglet « Entraînement FR/CSV »."
                )

            for rank, (_, row) in enumerate(top_matches.iterrows(), start=1):
                score = float(row["similarite_cosinus"])
                with st.container(border=True):
                    st.markdown(
                        f"**Top {rank} · {row['faq_id']}** · :blue-badge[Cluster {int(row['cluster_id'])}] "
                        f":gray-badge[{row.get('dominant_intent', '-')}]"
                    )
                    st.markdown(f"**Question FAQ :** {row['representative_question']}")
                    st.progress(
                        float(min(max(score, 0.0), 1.0)),
                        text=f"Similarité cosinus TF-IDF : {score:.4f}",
                    )
                    hist_resp = str(row.get("historical_response", "")).strip()
                    if hist_resp:
                        if rank == 1:
                            st.markdown("**Réponse historique Bitext associée :**")
                            st.write(hist_resp)
                        else:
                            with st.expander("Voir la réponse historique Bitext"):
                                st.write(hist_resp)
                    if pd.notna(row.get("top_keywords")):
                        st.caption(f"Mots-clés LDA : `{row['top_keywords']}`")

    with col_bt.container(border=True, height="stretch"):
        st.subheader(":material/hub: Réponses BERTopic (approche Kenzo)")
        if lang_code == "fr":
            st.caption(
                "Note : les 39 fiches BERTopic + RAG sont formulées en anglais (corpus Bitext). "
                "L'appariement optimal sur reformulations anglaises repose sur `all-mpnet-base-v2`."
            )
        render_bertopic_single_match_panel(
            q_clean_for_match,
            bt_arts.get("faq_df", pd.DataFrame()),
            bt_threshold,
            top_k_faq,
            has_gemini_key,
        )


def render_tab_corpus() -> None:
    """Onglet 2 : Entraînement interactif complet du pipeline sur corpus FR ou CSV importé."""
    st.markdown(
        "Exécutez le pipeline complet (`EmailTicketPreprocessor` puis `LDAClusterPipeline`) "
        "sur le **mini-corpus français (24 tickets)** ou sur **votre propre fichier CSV**."
    )

    with st.container(border=True):
        source_mode = (
            st.segmented_control(
                "Source des tickets",
                ["Mini-corpus support français (24 tickets)", "Importer un fichier CSV"],
                default="Mini-corpus support français (24 tickets)",
            )
            or "Mini-corpus support français (24 tickets)"
        )

        raw_corpus_df: pd.DataFrame | None = None
        corpus_lang = "fr"
        if source_mode == "Mini-corpus support français (24 tickets)":
            raw_corpus_df = get_french_support_dataset()
            with st.expander("Aperçu des 24 tickets français (4 catégories)", icon=":material/table_view:"):
                st.dataframe(
                    raw_corpus_df[["ticket_id", "category", "intent", "raw_question"]],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "ticket_id": st.column_config.TextColumn("ID"),
                        "category": st.column_config.TextColumn("Catégorie"),
                        "intent": st.column_config.TextColumn("Intention"),
                        "raw_question": st.column_config.TextColumn("Ticket brut", width="large"),
                    },
                )
        else:
            col_up, col_lg = st.columns([2, 1], vertical_alignment="bottom")
            with col_up:
                uploaded = st.file_uploader("Chargez un fichier CSV contenant vos questions ou emails", type=["csv"])
            with col_lg:
                corpus_lang = st.segmented_control("Langue du CSV", ["fr", "en"], default="fr") or "fr"
            if uploaded is not None:
                df_up = pd.read_csv(uploaded)
                c_q, c_r = st.columns(2)
                with c_q:
                    q_col = st.selectbox("Colonne questions / emails", list(df_up.columns))
                with c_r:
                    r_col_opt = st.selectbox("Colonne réponses (optionnelle)", ["<aucune>"] + list(df_up.columns))
                raw_corpus_df = pd.DataFrame(
                    {
                        "ticket_id": [f"CSV_{i + 1:04d}" for i in range(len(df_up))],
                        "raw_question": df_up[q_col].fillna("").astype(str),
                        "raw_response": df_up[r_col_opt].fillna("").astype(str) if r_col_opt != "<aucune>" else "",
                    }
                )

        c_k, c_vec, c_btn = st.columns([2, 1, 1], vertical_alignment="bottom")
        with c_k:
            k_val = st.slider("Nombre de thèmes K", min_value=2, max_value=10, value=4)
        with c_vec:
            vec_choice = st.segmented_control("Vectorisation", ["tfidf", "bow"], default="tfidf") or "tfidf"
        with c_btn:
            launch_fr = st.button(
                "Lancer le pipeline",
                type="primary",
                icon=":material/rocket_launch:",
                width="stretch",
            )

    if launch_fr and raw_corpus_df is not None and not raw_corpus_df.empty:
        if len(raw_corpus_df) < 4:
            st.warning("Le fichier doit contenir au moins 4 questions pour exécuter le découpage Train/Test et LDA.")
        else:
            with st.spinner("Nettoyage RGPD, vectorisation et entraînement LDA en cours..."):
                prep_c = EmailTicketPreprocessor(
                    spacy_model="fr_core_news_sm" if corpus_lang == "fr" else "en_core_web_sm",
                    language=corpus_lang,
                )
                split_df = assign_train_test_split(
                    raw_corpus_df,
                    test_size=0.25,
                    seed=SEED,
                    stratify_col="intent" if "intent" in raw_corpus_df.columns else None,
                )
                clean_c, _ = prep_c.transform_dataframe(split_df)
                clean_c = clean_c[clean_c["question_lda"].str.strip() != ""].reset_index(drop=True)
                c_residual = audit_residual_pii(clean_c)

                train_c = clean_c[clean_c["split"] == "train"].reset_index(drop=True)
                test_c = clean_c[clean_c["split"] == "test"].reset_index(drop=True)
                if train_c.empty:
                    train_c = clean_c.copy()

                train_texts_c = train_c["question_lda"].tolist()
                tok_c = [t.split() for t in train_texts_c if t.strip()]
                eff_k = min(k_val, max(2, len(train_texts_c)))
                pipe_c = LDAClusterPipeline(
                    n_topics=eff_k,
                    vectorizer_type=vec_choice,
                    min_df=1,
                    max_df=0.95,
                    max_iter=25,
                    seed=SEED,
                ).fit(train_texts_c)

                ref_c = train_c["intent"].tolist() if "intent" in train_c.columns else None
                eval_c = pipe_c.evaluate(tok_c, reference_labels=ref_c, silhouette_sample_size=None)
                sum_c = pipe_c.build_topic_summary(train_c, tok_c, top_n=6)
                faq_c = pipe_c.extract_representative_questions(
                    train_c,
                    min_total_questions=min(len(train_c), max(eff_k, 8)),
                    max_per_cluster=3,
                )
                cov_c = (
                    compute_faq_coverage(
                        test_c["question"].tolist(),
                        faq_c["representative_question"].tolist(),
                        stop_words=sorted(FRENCH_STOP_WORDS) if corpus_lang == "fr" else "english",
                    )
                    if not test_c.empty and not faq_c.empty
                    else None
                )
                st.session_state["custom_run"] = {
                    "lang": corpus_lang,
                    "preprocessor": prep_c,
                    "pipe": pipe_c,
                    "clean_df": clean_c,
                    "residual": c_residual,
                    "eval": eval_c,
                    "summary": sum_c,
                    "faq": faq_c,
                    "coverage": cov_c,
                }
            st.toast("Modèle LDA entraîné et FAQ extraite.", icon=":material/check_circle:")

    if "custom_run" not in st.session_state:
        st.caption("Cliquez sur « Lancer le pipeline » pour entraîner un modèle LDA local et tester vos questions en direct.")
        return

    run_res = st.session_state["custom_run"]
    ev = run_res["eval"]
    sil_val = ev["silhouette_tfidf_cosine"]
    cov = run_res.get("coverage")

    k_cols = st.columns(5, gap="small")
    k_cols[0].metric("Documents", str(len(run_res["clean_df"])), border=True)
    k_cols[1].metric("Fuites PII", str(run_res["residual"]["total_residual_pii_hits"]), border=True)
    k_cols[2].metric("NPMI@10", f"{ev['mean_npmi']:.4f}", border=True)
    k_cols[3].metric("Silhouette TF-IDF", f"{sil_val:.4f}" if sil_val is not None else "N/A", border=True)
    k_cols[4].metric(
        "FAQ extraites",
        str(len(run_res["faq"])),
        delta=(f"Couverture @0.30 : {cov.get('coverage_at_0.30', 0):.1%}" if isinstance(cov, dict) else None),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

    with st.container(border=True):
        st.subheader(":material/bar_chart: Répartition des thèmes découverts")
        st.altair_chart(build_topic_bar_chart(run_res["summary"], max_rows=10), width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1.container(border=True, height="stretch"):
        st.subheader("Résumé des clusters")
        st.dataframe(
            run_res["summary"],
            hide_index=True,
            width="stretch",
            column_config={
                "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
                "doc_count": st.column_config.NumberColumn("Docs", format="%d"),
                "share_pct": st.column_config.ProgressColumn("Part (%)", min_value=0, max_value=100, format="%.1f%%"),
                "topic_npmi": st.column_config.NumberColumn("NPMI", format="%.4f"),
            },
        )
    with c2.container(border=True, height="stretch"):
        st.subheader("Questions FAQ extraites")
        st.dataframe(
            run_res["faq"][["faq_id", "cluster_id", "representative_question", "topic_prob"]],
            hide_index=True,
            width="stretch",
            column_config={
                "faq_id": st.column_config.TextColumn("ID"),
                "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
                "representative_question": st.column_config.TextColumn("Question représentative", width="large"),
                "topic_prob": st.column_config.ProgressColumn("Prob. thème", min_value=0.0, max_value=1.0, format="%.3f"),
            },
        )

    with st.container(border=True):
        st.subheader(":material/psychology: Prédire le thème d'une nouvelle question")
        with st.form("custom_predict_form", border=False):
            c_in, c_sub = st.columns([3, 1], vertical_alignment="bottom")
            with c_in:
                new_q = st.text_input(
                    "Votre question de test",
                    value="Je veux télécharger ma facture et suivre mon colis" if run_res["lang"] == "fr" else "How do I download my invoice?",
                )
            with c_sub:
                pred_btn = st.form_submit_button("Prédire le thème", type="primary", icon=":material/search:", width="stretch")
        if pred_btn and new_q.strip():
            prep_live = run_res["preprocessor"]
            df_q, _ = prep_live.transform_dataframe(pd.DataFrame([{"ticket_id": "Q", "raw_question": new_q, "raw_response": ""}]))
            q_norm = str(df_q.loc[0, "question_lda"])
            _, theta, pred_lbl = run_res["pipe"].transform([q_norm])
            cid = int(pred_lbl[0])
            prob = float(theta[0, cid])
            kw_row = run_res["summary"][run_res["summary"]["cluster_id"] == cid]
            kw = kw_row["top_keywords"].iloc[0] if not kw_row.empty else ""
            st.success(f"Thème prédit : **Cluster {cid}** · Mots-clés : `{kw}`")
            st.progress(float(min(max(prob, 0.0), 1.0)), text=f"Probabilité d'appartenance au cluster : {prob:.3f}")
            st.caption(f"Requête normalisée : `{q_norm}`")


def render_tab_results(artifacts: dict) -> None:
    """Onglet 3 : Tableau de bord analytique des résultats complets des Notebooks 01 et 02."""
    sweep_df = artifacts.get("sweep_df", pd.DataFrame())
    topics_df = artifacts.get("topic_summary_df", pd.DataFrame())
    faq_df = artifacts.get("faq_df", pd.DataFrame())
    metrics = artifacts.get("metrics", {})
    imgs = artifacts.get("images", {})

    subview = (
        st.segmented_control(
            "Vue analytique",
            ["Synthèse interactive", "Explorateur FAQ & thèmes", "Figures des notebooks (01 & 02)"],
            default="Synthèse interactive",
            label_visibility="collapsed",
        )
        or "Synthèse interactive"
    )

    if subview == "Synthèse interactive":
        col_left, col_right = st.columns(2, gap="medium")
        with col_left.container(border=True, height="stretch"):
            st.subheader(":material/tune: Sélection du nombre de thèmes K*")
            if not sweep_df.empty:
                st.altair_chart(build_sweep_altair_chart(sweep_df, optimal_k=int(metrics.get("n_topics", 28))), width="stretch")
                st.caption("Le losange met en évidence K* = 28 (score composite maximal = 0,9105).")

        with col_right.container(border=True, height="stretch"):
            st.subheader(":material/bar_chart: Principaux clusters LDA (Top 12)")
            if not topics_df.empty:
                st.altair_chart(build_topic_bar_chart(topics_df, max_rows=12), width="stretch")

        bow = metrics.get("bow_comparison_same_k", {})
        if bow:
            with st.container(border=True):
                st.subheader(":material/compare_arrows: Comparaison TF-IDF vs Bag-of-Words à K = 28")
                comp_df = pd.DataFrame(
                    [
                        {
                            "Représentation": "TF-IDF (modèle retenu)",
                            "NPMI@10": metrics.get("mean_npmi"),
                            "NPMI@5": metrics.get("mean_npmi_top5"),
                            "Silhouette TF-IDF": metrics.get("silhouette_tfidf_cosine"),
                            "Perplexité": metrics.get("perplexity"),
                        },
                        {
                            "Représentation": "Bag-of-Words (comptages bruts)",
                            "NPMI@10": bow.get("mean_npmi"),
                            "NPMI@5": bow.get("mean_npmi_top5"),
                            "Silhouette TF-IDF": bow.get("silhouette_tfidf_cosine"),
                            "Perplexité": bow.get("perplexity"),
                        },
                    ]
                )
                st.dataframe(
                    comp_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "NPMI@10": st.column_config.NumberColumn(format="%.4f"),
                        "NPMI@5": st.column_config.NumberColumn(format="%.4f"),
                        "Silhouette TF-IDF": st.column_config.NumberColumn(format="%.4f"),
                        "Perplexité": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

        if not sweep_df.empty:
            with st.container(border=True):
                st.subheader("Tableau complet de recherche de K (K = 8 à 40)")
                st.dataframe(
                    sweep_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "k": st.column_config.NumberColumn("K", format="%d"),
                        "mean_npmi": st.column_config.NumberColumn("NPMI@10", format="%.4f"),
                        "mean_npmi_top5": st.column_config.NumberColumn("NPMI@5", format="%.4f"),
                        "silhouette_tfidf_cosine": st.column_config.NumberColumn("Silh. TF-IDF", format="%.4f"),
                        "silhouette_topic_cosine": st.column_config.NumberColumn("Silh. Thèmes", format="%.4f"),
                        "perplexity": st.column_config.NumberColumn("Perplexité", format="%.2f"),
                        "log_likelihood": None,
                        "n_active_clusters": st.column_config.NumberColumn("Actifs", format="%d"),
                        "composite_score": st.column_config.ProgressColumn("Score composite", min_value=0.0, max_value=1.0, format="%.4f"),
                    },
                )

    elif subview == "Explorateur FAQ & thèmes":
        lda_ref_df = load_comparison_artifacts().get("lda_ref_df", pd.DataFrame())
        faq_source = lda_ref_df if not lda_ref_df.empty else faq_df
        if not faq_source.empty:
            with st.container(border=True):
                st.subheader(":material/quiz: Les 32 questions FAQ représentatives")
                c_search, c_cat = st.columns([2, 1])
                with c_search:
                    search_q = st.text_input("Filtrer par mot-clé", placeholder="Ex : refund, invoice, delivery...")
                with c_cat:
                    cats = ["Toutes"] + sorted(faq_source["dominant_category"].dropna().astype(str).unique().tolist())
                    sel_cat = st.selectbox("Catégorie", cats)

                filtered_faq = faq_source.copy()
                if sel_cat != "Toutes":
                    filtered_faq = filtered_faq[filtered_faq["dominant_category"] == sel_cat]
                if search_q.strip():
                    mask = (
                        filtered_faq["representative_question"].str.contains(search_q, case=False, na=False)
                        | filtered_faq["top_keywords"].astype(str).str.contains(search_q, case=False, na=False)
                    )
                    filtered_faq = filtered_faq[mask]

                st.caption(f"{len(filtered_faq)} / {len(faq_source)} questions affichées")
                st.dataframe(
                    filtered_faq,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "faq_id": st.column_config.TextColumn("ID"),
                        "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
                        "topic_prob": st.column_config.ProgressColumn("Prob. thème", min_value=0.0, max_value=1.0, format="%.3f"),
                        "representative_question": st.column_config.TextColumn("Question FAQ représentative", width="large"),
                        "dominant_category": st.column_config.TextColumn("Catégorie"),
                        "dominant_intent": st.column_config.TextColumn("Intention"),
                        "top_keywords": st.column_config.TextColumn("Mots-clés"),
                        "historical_response": st.column_config.TextColumn("Réponse historique Bitext", width="large"),
                    },
                )
                if not filtered_faq.empty and "historical_response" in filtered_faq.columns:
                    sel_lda_id = st.selectbox(
                        "Inspecter une fiche LDA complète",
                        filtered_faq["faq_id"].tolist(),
                        format_func=lambda x: f"{x} — {filtered_faq.loc[filtered_faq['faq_id'] == x, 'representative_question'].iloc[0][:68]}",
                        key="lda_detail_sel",
                    )
                    r_lda = filtered_faq[filtered_faq["faq_id"] == sel_lda_id].iloc[0]
                    with st.container(border=True):
                        st.markdown(f"**{r_lda['faq_id']}** · Cluster `{int(r_lda['cluster_id'])}` · :blue-badge[{r_lda.get('dominant_intent', '-')}]")
                        st.markdown(f"**Question :** {r_lda['representative_question']}")
                        st.markdown("**Réponse historique Bitext associée :**")
                        st.write(r_lda["historical_response"])

        if not topics_df.empty:
            with st.container(border=True):
                st.subheader(":material/hub: Résumé complet des 28 clusters LDA")
                st.dataframe(
                    topics_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
                        "doc_count": st.column_config.NumberColumn("Tickets", format="%d"),
                        "share_pct": st.column_config.ProgressColumn("Part (%)", min_value=0.0, max_value=15.0, format="%.2f%%"),
                        "topic_npmi": st.column_config.NumberColumn("NPMI", format="%.4f"),
                        "category_purity": st.column_config.ProgressColumn("Pureté cat.", min_value=0.0, max_value=1.0, format="%.2f"),
                        "intent_purity": st.column_config.ProgressColumn("Pureté int.", min_value=0.0, max_value=1.0, format="%.2f"),
                    },
                )

    else:
        if not imgs:
            st.info("Aucune figure PNG extraite des notebooks.")
            return
        fig_options = ["Grille complète (2 colonnes)"] + list(imgs.keys())
        fig_mode = st.pills("Affichage des figures", fig_options, default="Grille complète (2 colonnes)")
        if fig_mode and fig_mode != "Grille complète (2 colonnes)":
            with st.container(border=True):
                st.subheader(fig_mode)
                st.image(imgs[fig_mode], width="stretch")
        else:
            items = list(imgs.items())
            for i in range(0, len(items), 2):
                cols = st.columns(2, gap="medium")
                for col, (title, img_bytes) in zip(cols, items[i : i + 2]):
                    with col.container(border=True, height="stretch"):
                        st.markdown(f"**{title}**")
                        st.image(img_bytes, width="stretch")


@st.cache_data(max_entries=2)
def load_comparison_artifacts() -> dict:
    """Charge les résultats unifiés LDA vs BERTopic + RAG produits sur la branche main."""
    data: dict = {
        "summary_df": pd.DataFrame(),
        "cov_p2_df": pd.DataFrame(),
        "comp_p2_df": pd.DataFrame(),
        "faq_p2_df": pd.DataFrame(),
        "lda_ref_df": pd.DataFrame(),
        "lex_cov_df": pd.DataFrame(),
        "umap_img": None,
        "comp_img": None,
    }
    csv_targets = {
        "summary_df": PROCESSED_DIR / "lda_vs_bertopic_summary.csv",
        "cov_p2_df": PROCESSED_DIR / "coverage_test.csv",
        "comp_p2_df": PROCESSED_DIR / "comparison_methods.csv",
        "faq_p2_df": PROCESSED_DIR / "faq.csv",
        "lda_ref_df": PROCESSED_DIR / "lda_faq_reference.csv",
        "lex_cov_df": PROCESSED_DIR / "lexical_coverage_comparison.csv",
    }
    for key, path in csv_targets.items():
        if path.exists():
            data[key] = pd.read_csv(path)
    umap_path = PROCESSED_DIR / "umap_topics_vs_intents.png"
    comp_path = PROCESSED_DIR / "comparison_lda_vs_bertopic.png"
    if umap_path.exists():
        data["umap_img"] = umap_path.read_bytes()
    if comp_path.exists():
        data["comp_img"] = comp_path.read_bytes()
    return data


def build_alignment_comparison_chart(lda_metrics: dict) -> alt.Chart:
    """Compare NMI, ARI, homogénéité et complétude entre LDA, KMeans SVD et BERTopic."""
    palette = get_chart_palette()
    ext = lda_metrics.get("external_metrics", {})
    records = []
    method_rows = [
        (
            "LDA (K*=28)",
            ext.get("nmi", 0.7018),
            ext.get("ari", 0.4871),
            ext.get("homogeneity", 0.6954),
            ext.get("completeness", 0.7084),
        ),
        ("SVD + KMeans", 0.740, 0.555, 0.736, 0.743),
        ("BERTopic (K=39)", 0.889, 0.723, 0.929, 0.852),
    ]
    for method, nmi, ari, hom, comp in method_rows:
        for metric_name, val in (("NMI", nmi), ("ARI", ari), ("Homogénéité", hom), ("Complétude", comp)):
            records.append({"Métrique": metric_name, "Méthode": method, "Score": float(val)})

    df_plot = pd.DataFrame(records)
    return (
        alt.Chart(df_plot)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Métrique:N", sort=["NMI", "ARI", "Homogénéité", "Complétude"], title=None),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05]), title="Score [0 - 1]", axis=alt.Axis(labelPadding=6)),
            xOffset="Méthode:N",
            color=alt.Color(
                "Méthode:N",
                scale=alt.Scale(
                    domain=["LDA (K*=28)", "SVD + KMeans", "BERTopic (K=39)"],
                    range=[palette["primary"], palette["neutral"], palette["secondary"]],
                ),
                legend=alt.Legend(orient="top", title=None, columns=3, labelLimit=140),
            ),
            tooltip=[
                alt.Tooltip("Méthode:N"),
                alt.Tooltip("Métrique:N"),
                alt.Tooltip("Score:Q", format=".4f"),
            ],
        )
        .properties(height=280, padding={"left": 12, "right": 10, "top": 6, "bottom": 6})
    )


def build_coverage_comparison_chart(
    cov_p2_df: pd.DataFrame,
    lex_cov_df: pd.DataFrame | None = None,
) -> alt.Chart:
    """Compare la couverture test sémantique (BERTopic) vs lexicale (LDA et BERTopic en TF-IDF)."""
    palette = get_chart_palette()
    rows = []
    if lex_cov_df is not None and not lex_cov_df.empty:
        for _, r in lex_cov_df.iterrows():
            t = float(r["seuil"])
            rows.append({"Seuil": t, "Série": "LDA (TF-IDF)", "Couverture (%)": float(r["lda_tfidf_%"])})
            rows.append({"Seuil": t, "Série": "BERTopic (TF-IDF)", "Couverture (%)": float(r["bertopic_tfidf_%"])})
    else:
        for t, val in ((0.3, 24.08), (0.4, 12.78), (0.5, 6.22), (0.6, 3.48)):
            rows.append({"Seuil": t, "Série": "LDA (TF-IDF)", "Couverture (%)": val})

    if not cov_p2_df.empty:
        sub = cov_p2_df[cov_p2_df["seuil"].isin([0.3, 0.4, 0.5, 0.6])]
        for _, r in sub.iterrows():
            rows.append({"Seuil": float(r["seuil"]), "Série": "BERTopic (mpnet)", "Couverture (%)": float(r["couverture_%"])})
            rows.append({"Seuil": float(r["seuil"]), "Série": "Bien servies (%)", "Couverture (%)": float(r["bien_servies_%"])})

    domain = ["BERTopic (mpnet)", "Bien servies (%)", "LDA (TF-IDF)", "BERTopic (TF-IDF)"]
    colors = [palette["secondary"], palette["highlight"], palette["primary"], palette["neutral"]]
    df_plot = pd.DataFrame(rows)
    return (
        alt.Chart(df_plot)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=65), strokeWidth=2.3)
        .encode(
            x=alt.X("Seuil:Q", title="Seuil de similarité cosinus", axis=alt.Axis(values=[0.3, 0.4, 0.5, 0.6])),
            y=alt.Y("Couverture (%):Q", scale=alt.Scale(domain=[0, 108]), title="Couverture (%)", axis=alt.Axis(labelPadding=6)),
            color=alt.Color(
                "Série:N",
                scale=alt.Scale(domain=domain, range=colors),
                legend=alt.Legend(orient="top", title=None, columns=2, labelLimit=160),
            ),
            tooltip=[
                alt.Tooltip("Série:N"),
                alt.Tooltip("Seuil:Q", format=".2f"),
                alt.Tooltip("Couverture (%):Q", format=".2f"),
            ],
        )
        .properties(height=280, padding={"left": 12, "right": 10, "top": 6, "bottom": 6})
    )


def render_tab_comparison(lda_metrics: dict, lda_faq_df: pd.DataFrame, bt_arts: dict) -> None:
    """Onglet 4 : Comparaison quantitative, humaine et qualitative LDA vs BERTopic + RAG."""
    comp_arts = load_comparison_artifacts()
    summary_df = comp_arts["summary_df"]
    cov_p2_df = comp_arts["cov_p2_df"]
    faq_p2_df = comp_arts["faq_p2_df"]
    human_sum_df = bt_arts.get("human_summary_df", pd.DataFrame())

    if summary_df.empty and faq_p2_df.empty:
        st.info(
            "Les résultats combinés (`data/processed/lda_vs_bertopic_summary.csv` et `faq.csv`) ne sont pas présents "
            "sur cette branche. Basculez sur `main` ou exécutez le Notebook 04 pour activer cette vue."
        )
        return

    st.markdown(
        "Comparaison de nos deux approches sur **Bitext Customer Support** (`27` intentions, `SEED = 42`) : "
        "**LDA (`branche-DAVID`)** et **BERTopic + synthèse RAG (`branche-KENZO`)**."
    )

    ext = lda_metrics.get("external_metrics", {})
    nmi_lda = ext.get("nmi", 0.7018)
    ari_lda = ext.get("ari", 0.4871)

    hum_metric_val = "En attente"
    hum_metric_delta = "Onglet 5"
    if not human_sum_df.empty and "Moyenne globale (/5)" in human_sum_df.columns:
        lda_r = human_sum_df[human_sum_df["Méthode"].str.contains("LDA", na=False)]
        bt_r = human_sum_df[human_sum_df["Méthode"].str.contains("BERTopic", na=False)]
        if not lda_r.empty and not bt_r.empty:
            bt_g = float(bt_r["Moyenne globale (/5)"].iloc[0])
            lda_g = float(lda_r["Moyenne globale (/5)"].iloc[0])
            hum_metric_val = f"{bt_g:.2f} / 5"
            hum_metric_delta = f"LDA {lda_g:.2f} (n={int(human_sum_df['Fiches notées'].sum())})"

    k_cols = st.columns(4, gap="small")
    k_cols[0].metric("NMI (BERTopic)", "0.889", delta=f"+{0.889 - nmi_lda:.3f} vs LDA", delta_color="off", delta_arrow="off", border=True)
    k_cols[1].metric("ARI (BERTopic)", "0.723", delta=f"+{0.723 - ari_lda:.3f} vs LDA", delta_color="off", delta_arrow="off", border=True)
    k_cols[2].metric("Intentions", "26 / 27", delta="vs 22 / 27 LDA", delta_color="off", delta_arrow="off", border=True)
    k_cols[3].metric("Note humaine", hum_metric_val, delta=hum_metric_delta, delta_color="off", delta_arrow="off", border=True)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left.container(border=True, height="stretch"):
        st.subheader(":material/equalizer: Alignement sur les 27 intentions")
        st.altair_chart(build_alignment_comparison_chart(lda_metrics), width="stretch")
        st.caption("UMAP + HDBSCAN + all-mpnet-base-v2 surpasse LDA et TF-IDF+SVD+KMeans sur NMI, ARI et homogénéité.")

    with c_right.container(border=True, height="stretch"):
        st.subheader(":material/stacked_line_chart: Couverture sur jeu de test")
        st.altair_chart(build_coverage_comparison_chart(cov_p2_df, comp_arts.get("lex_cov_df")), width="stretch")
        st.caption("En TF-IDF lexical, LDA (24,6 %) et BERTopic (23,9 %) sont équivalents ; all-mpnet-base-v2 élève la couverture à 99,7 %.")

    if not human_sum_df.empty:
        with st.container(border=True):
            st.subheader(":material/reviews: Évaluation humaine en aveugle (32 fiches)")
            ch1, ch2 = st.columns([1.15, 1], gap="medium")
            with ch1:
                hum_chart = build_human_eval_summary_chart(human_sum_df, get_chart_palette())
                if hum_chart is not None:
                    st.altair_chart(hum_chart, width="stretch")
            with ch2:
                st.dataframe(
                    human_sum_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Fiches notées": st.column_config.NumberColumn("n", format="%d"),
                        "Pertinence (/5)": st.column_config.NumberColumn("Pert.", format="%.2f"),
                        "Fidélité sources (/5)": st.column_config.NumberColumn("Fid.", format="%.2f"),
                        "Clarté (/5)": st.column_config.NumberColumn("Clarté", format="%.2f"),
                        "Complétude (/5)": st.column_config.NumberColumn("Compl.", format="%.2f"),
                        "Moyenne globale (/5)": st.column_config.NumberColumn("Moy.", format="%.2f"),
                        "Hallucinations (%)": st.column_config.NumberColumn("Halluc.", format="%.1f%%"),
                    },
                )
                st.caption(
                    "BERTopic + RAG domine en Pertinence (`4.81` vs `4.56`), Clarté (`4.00` vs `3.88`) et Complétude (`4.06` vs `3.81`). "
                    "LDA reste légèrement devant en Fidélité (`4.69` vs `4.62`) grâce au masquage RGPD `[ORDER_ID]` / `[PHONE]`."
                )

    if not summary_df.empty:
        with st.container(border=True):
            st.subheader(":material/table_chart: Tableau récapitulatif complet")
            st.dataframe(
                summary_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Méthode": st.column_config.TextColumn("Méthode", pinned=True),
                    "Clusters": st.column_config.NumberColumn("K", format="%d"),
                    "Bruit (%)": st.column_config.NumberColumn("Bruit", format="%.1f%%"),
                    "NPMI (c_npmi)": st.column_config.NumberColumn("NPMI", format="%.4f"),
                    "Silhouette": st.column_config.NumberColumn("Silh.", format="%.4f"),
                    "Espace Silhouette": st.column_config.TextColumn("Espace"),
                    "NMI": st.column_config.NumberColumn(format="%.4f"),
                    "ARI": st.column_config.NumberColumn(format="%.4f"),
                    "Homogénéité": st.column_config.NumberColumn("Homog.", format="%.4f"),
                    "Complétude": st.column_config.NumberColumn("Compl.", format="%.4f"),
                    "Intents couverts (/27)": st.column_config.NumberColumn("Intents", format="%d"),
                    "FAQ générées": st.column_config.NumberColumn("FAQ", format="%d"),
                },
            )

    if not lda_faq_df.empty and not faq_p2_df.empty:
        common_intents = sorted(
            set(lda_faq_df["dominant_intent"].dropna().astype(str))
            & set(faq_p2_df["intent_dominant"].dropna().astype(str))
        )
        if common_intents:
            with st.container(border=True):
                st.subheader(":material/compare_arrows: Comparateur concret de fiches FAQ par intention")
                sel_intent = st.selectbox("Intention métier à comparer", common_intents)
                lda_ref_df = comp_arts.get("lda_ref_df", pd.DataFrame())
                lda_source = lda_ref_df if not lda_ref_df.empty else lda_faq_df
                lda_sub = lda_source[lda_source["dominant_intent"] == sel_intent]
                bt_sub = faq_p2_df[faq_p2_df["intent_dominant"] == sel_intent]
                col_a, col_b = st.columns(2, gap="medium")
                with col_a.container(border=True, height="stretch"):
                    st.badge("LDA · branche-DAVID (extractif)", color="blue")
                    for _, r in lda_sub.iterrows():
                        st.markdown(f"**{r['faq_id']}** · Cluster `{r['cluster_id']}` · Prob. `{r['topic_prob']:.3f}`")
                        st.write(r["representative_question"])
                        hist = str(r.get("historical_response", "")).strip()
                        if hist:
                            st.markdown("**Réponse historique associée :**")
                            st.write(hist)
                    if "historical_response" not in lda_sub.columns:
                        st.caption("Réponse : ticket historique associé sans génération LLM (0 hallucination).")
                with col_b.container(border=True, height="stretch"):
                    st.badge("BERTopic + RAG Gemini · branche-KENZO", color="green")
                    r_bt = bt_sub.iloc[0]
                    st.markdown(
                        f"**Topic {int(r_bt['topic'])}** · Méthode `{r_bt['method']}` · Fidélité `{r_bt['fidélité_max_cos']:.3f}`"
                    )
                    st.write(r_bt["question"])
                    st.markdown("**Réponse synthétisée :**")
                    st.write(r_bt["answer"])

    if comp_arts["comp_img"] is not None or comp_arts["umap_img"] is not None:
        with st.expander("Figures statiques : Notebook 04 & Projection UMAP 2D", icon=":material/image:"):
            c_i1, c_i2 = st.columns(2, gap="medium")
            if comp_arts["comp_img"] is not None:
                with c_i1.container(border=True):
                    st.markdown("**Synthèse multi-panneaux (Notebook 04)**")
                    st.image(comp_arts["comp_img"], width="stretch")
            if comp_arts["umap_img"] is not None:
                with c_i2.container(border=True):
                    st.markdown("**Projection UMAP 2D : Topics BERTopic vs Intents réels**")
                    st.image(comp_arts["umap_img"], width="stretch")


def _parse_int_score(val: object, valid_values: tuple[int, ...]) -> int | None:
    """Convertit une cellule CSV éventuelle (NaN, str, float) en entier valide ou None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        num = int(float(s))
    except ValueError:
        return None
    return num if num in valid_values else None


def load_human_eval_df() -> pd.DataFrame:
    """Lit la grille CSV unifiée d'évaluation humaine en typant proprement les colonnes."""
    if not HUMAN_EVAL_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(HUMAN_EVAL_PATH, dtype={"commentaire_evaluateur": "string"})
    for col in SCORE_COLUMNS + ("hallucination_0_1",):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    if "commentaire_evaluateur" in df.columns:
        df["commentaire_evaluateur"] = df["commentaire_evaluateur"].fillna("").astype(str)
    return df


def save_human_eval_df(df: pd.DataFrame) -> None:
    """Sauvegarde les notes humaines sur disque."""
    HUMAN_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(HUMAN_EVAL_PATH, index=False, encoding="utf-8")


def build_human_eval_chart(human_df: pd.DataFrame) -> alt.Chart | None:
    """Construit un graphique comparant les scores humains moyens LDA vs BERTopic RAG."""
    rated = human_df.dropna(subset=list(SCORE_COLUMNS), how="all").copy()
    if rated.empty:
        return None
    palette = get_chart_palette()
    label_map = {
        "pertinence_1_5": "Pertinence",
        "fidelite_source_1_5": "Fidélité",
        "clarte_1_5": "Clarté",
        "completude_1_5": "Complétude",
    }
    records = []
    for method, grp in rated.groupby("source_method"):
        for col, lbl in label_map.items():
            mean_val = grp[col].dropna().mean()
            if pd.notna(mean_val):
                records.append({"Méthode": str(method), "Critère": lbl, "Moyenne": float(mean_val)})
    if not records:
        return None
    return (
        alt.Chart(pd.DataFrame(records))
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Critère:N", sort=list(label_map.values()), title=None),
            y=alt.Y("Moyenne:Q", scale=alt.Scale(domain=[0, 5.2]), title="Note moyenne / 5", axis=alt.Axis(labelPadding=6)),
            xOffset="Méthode:N",
            color=alt.Color(
                "Méthode:N",
                scale=alt.Scale(range=[palette["secondary"], palette["primary"]]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Méthode:N"),
                alt.Tooltip("Critère:N"),
                alt.Tooltip("Moyenne:Q", format=".2f"),
            ],
        )
        .properties(height=240, padding={"left": 12, "right": 10, "top": 6, "bottom": 6})
    )


def render_tab_human_eval() -> None:
    """Onglet 5 : Banc interactif de notation humaine (LDA vs BERTopic + RAG)."""
    human_df = load_human_eval_df()
    if human_df.empty:
        st.info(
            "Grille `data/processed/human_evaluation_lda_vs_bertopic.csv` introuvable. "
            "Exécutez le Notebook 04 pour la générer via `src/evaluation.py`."
        )
        return

    st.markdown(
        "Évaluez en conditions réelles (ou **mode aveugle**) les fiches FAQ issues de **LDA** et de **BERTopic + RAG Gemini**. "
        "Chaque note enregistrée met automatiquement à jour le fichier CSV et les moyennes ci-dessous."
    )

    rated_mask = human_df[list(SCORE_COLUMNS)].notna().all(axis=1)
    n_rated = int(rated_mask.sum())
    n_total = len(human_df)
    n_lda_rated = int((rated_mask & (human_df["source_method"] == "LDA")).sum())
    n_bt_rated = int((rated_mask & (human_df["source_method"] != "LDA")).sum())
    n_halluc = int((human_df["hallucination_0_1"] == 1).sum())

    m_cols = st.columns(4, gap="small")
    m_cols[0].metric("Fiches évaluées", f"{n_rated} / {n_total}", delta="Objectif min. : 30", delta_color="off", delta_arrow="off", border=True)
    m_cols[1].metric("LDA notées", f"{n_lda_rated} / {int((human_df['source_method'] == 'LDA').sum())}", delta="Extractif", delta_color="off", delta_arrow="off", border=True)
    m_cols[2].metric("BERTopic + RAG", f"{n_bt_rated} / {int((human_df['source_method'] != 'LDA').sum())}", delta="Synthèse Gemini", delta_color="off", delta_arrow="off", border=True)
    m_cols[3].metric("Hallucinations", str(n_halluc), delta=f"{(n_halluc / n_rated * 100):.1f}% notées" if n_rated else "0 % signalée", delta_color="off", delta_arrow="off", border=True)

    st.progress(float(min(n_rated / 30.0, 1.0)), text=f"Avancement vers le seuil minimal du sujet (30 fiches) : {n_rated} / 30")

    if n_rated > 0:
        with st.container(border=True):
            st.subheader(":material/leaderboard: Synthèse en direct des notes humaines")
            summary_rows = []
            for method, grp in human_df[rated_mask].groupby("source_method"):
                summary_rows.append(
                    {
                        "Méthode": method,
                        "Fiches notées": len(grp),
                        "Pertinence (/5)": round(float(grp["pertinence_1_5"].mean()), 2),
                        "Fidélité (/5)": round(float(grp["fidelite_source_1_5"].mean()), 2),
                        "Clarté (/5)": round(float(grp["clarte_1_5"].mean()), 2),
                        "Complétude (/5)": round(float(grp["completude_1_5"].mean()), 2),
                        "Hallucinations (%)": round(float((grp["hallucination_0_1"] == 1).mean() * 100), 1),
                    }
                )
            c_tbl, c_fig = st.columns([1.2, 1], gap="medium")
            with c_tbl:
                st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
            with c_fig:
                chart_h = build_human_eval_chart(human_df)
                if chart_h is not None:
                    st.altair_chart(chart_h, width="stretch")

    mode_saisie = (
        st.segmented_control(
            "Mode de saisie",
            ["Fiche par fiche (recommandé)", "Tableau éditable complet"],
            default="Fiche par fiche (recommandé)",
        )
        or "Fiche par fiche (recommandé)"
    )

    if mode_saisie == "Fiche par fiche (recommandé)":
        with st.container(border=True):
            c_f1, c_f2, c_f3 = st.columns([1.8, 1.0, 1.2], vertical_alignment="center")
            with c_f1:
                method_filter = (
                    st.segmented_control("Filtrer par approche", ["Toutes", "LDA", "BERTopic + RAG"], default="Toutes")
                    or "Toutes"
                )
            with c_f2:
                only_unrated = st.toggle("Non notées uniquement", value=False)
            with c_f3:
                blind_mode = st.toggle("Mode aveugle (masquer la méthode)", value=True)

            view_df = human_df.copy()
            if method_filter == "LDA":
                view_df = view_df[view_df["source_method"] == "LDA"]
            elif method_filter == "BERTopic + RAG":
                view_df = view_df[view_df["source_method"] == "BERTopic_RAG_Gemini"]
            if only_unrated:
                view_df = view_df[~rated_mask.loc[view_df.index]]

            if view_df.empty:
                st.success("Toutes les fiches correspondant au filtre ont déjà été évaluées.", icon=":material/check_circle:")
                return

            options = view_df["faq_id"].tolist()
            label_lookup = {
                r["faq_id"]: f"{'✓' if bool(rated_mask.loc[idx]) else '○'} {r['faq_id']} — {str(r['faq_question'])[:62]}"
                for idx, r in view_df.iterrows()
            }
            if "_human_eval_pending_id" in st.session_state:
                pending_id = st.session_state.pop("_human_eval_pending_id")
                if pending_id in options:
                    st.session_state["human_eval_selected_id"] = pending_id
                    st.session_state["human_eval_nav_box"] = pending_id

            cur_id = st.session_state.get("human_eval_selected_id")
            if cur_id not in options:
                cur_id = options[0]
                st.session_state["human_eval_selected_id"] = cur_id
            if st.session_state.get("human_eval_nav_box") not in options:
                st.session_state["human_eval_nav_box"] = cur_id

            nav_c1, nav_c2, nav_c3 = st.columns([0.8, 3.4, 0.8], vertical_alignment="bottom")
            cur_pos = options.index(cur_id)
            with nav_c1:
                if st.button("Précédente", icon=":material/chevron_left:", disabled=cur_pos == 0, width="stretch"):
                    st.session_state["_human_eval_pending_id"] = options[cur_pos - 1]
                    st.rerun()
            with nav_c2:
                selected_id = st.selectbox(
                    "Fiche à évaluer",
                    options,
                    format_func=lambda x: label_lookup[x],
                    key="human_eval_nav_box",
                )
                st.session_state["human_eval_selected_id"] = selected_id
                cur_pos = options.index(selected_id)
            with nav_c3:
                if st.button("Suivante", icon=":material/chevron_right:", disabled=cur_pos >= len(options) - 1, width="stretch"):
                    st.session_state["_human_eval_pending_id"] = options[cur_pos + 1]
                    st.rerun()

        row_idx = human_df.index[human_df["faq_id"] == selected_id][0]
        row = human_df.loc[row_idx]

        col_q, col_form = st.columns(2, gap="medium")
        with col_q.container(border=True, height="stretch"):
            st.subheader(":material/article: Question & réponse à évaluer")
            if blind_mode:
                st.badge("Mode aveugle actif · Source masquée", icon=":material/visibility_off:", color="gray")
            else:
                color = "blue" if row["source_method"] == "LDA" else "green"
                st.badge(f"{row['faq_id']} · {row['source_method']} (Cluster {row['cluster_id']})", color=color)

            st.markdown("**Question FAQ**")
            st.info(str(row["faq_question"]))
            st.markdown("**Réponse associée**")
            resp_txt = str(row["generated_response"])
            if resp_txt.startswith("Réponse historique Bitext") or resp_txt.startswith("[À associer"):
                st.info(resp_txt, icon=":material/history:")
                st.caption("Évaluez la pertinence et la clarté de la question, ou complétez la réponse complète dans le mode Tableau.")
            else:
                st.write(resp_txt)

        with col_form.container(border=True, height="stretch"):
            st.subheader(":material/grade: Grille de notation (1 à 5)")
            with st.form(key=f"human_eval_form_{selected_id}", border=False):
                s_pert = st.segmented_control(
                    "Pertinence (1 = hors sujet, 5 = très pertinente)",
                    [1, 2, 3, 4, 5],
                    default=_parse_int_score(row["pertinence_1_5"], (1, 2, 3, 4, 5)),
                    key=f"pert_{selected_id}",
                )
                s_fid = st.segmented_control(
                    "Fidélité aux sources (1 = invention, 5 = 100 % ancrée)",
                    [1, 2, 3, 4, 5],
                    default=_parse_int_score(row["fidelite_source_1_5"], (1, 2, 3, 4, 5)),
                    key=f"fid_{selected_id}",
                )
                s_clar = st.segmented_control(
                    "Clarté de formulation (1 = confuse, 5 = limpide)",
                    [1, 2, 3, 4, 5],
                    default=_parse_int_score(row["clarte_1_5"], (1, 2, 3, 4, 5)),
                    key=f"clar_{selected_id}",
                )
                s_comp = st.segmented_control(
                    "Complétude (1 = incomplète, 5 = actionnable)",
                    [1, 2, 3, 4, 5],
                    default=_parse_int_score(row["completude_1_5"], (1, 2, 3, 4, 5)),
                    key=f"comp_{selected_id}",
                )
                hal_cur = _parse_int_score(row["hallucination_0_1"], (0, 1))
                s_hal_lbl = st.segmented_control(
                    "Hallucination détectée",
                    ["0 — Aucune", "1 — Oui"],
                    default="1 — Oui" if hal_cur == 1 else ("0 — Aucune" if hal_cur == 0 else "0 — Aucune"),
                    key=f"hal_{selected_id}",
                )
                s_comm = st.text_input(
                    "Commentaire évaluateur",
                    value=str(row.get("commentaire_evaluateur", "") or ""),
                    key=f"comm_{selected_id}",
                )
                save_btn = st.form_submit_button(
                    "Enregistrer cette note",
                    type="primary",
                    icon=":material/save:",
                    width="stretch",
                )

            if save_btn:
                human_df.at[row_idx, "pertinence_1_5"] = s_pert if s_pert is not None else pd.NA
                human_df.at[row_idx, "fidelite_source_1_5"] = s_fid if s_fid is not None else pd.NA
                human_df.at[row_idx, "clarte_1_5"] = s_clar if s_clar is not None else pd.NA
                human_df.at[row_idx, "completude_1_5"] = s_comp if s_comp is not None else pd.NA
                human_df.at[row_idx, "hallucination_0_1"] = 1 if (s_hal_lbl or "").startswith("1") else 0
                human_df.at[row_idx, "commentaire_evaluateur"] = s_comm.strip()
                save_human_eval_df(human_df)
                if cur_pos < len(options) - 1:
                    st.session_state["_human_eval_pending_id"] = options[cur_pos + 1]
                st.toast(f"Note enregistrée pour {selected_id}.", icon=":material/check_circle:")
                st.rerun()

    else:
        with st.container(border=True):
            st.caption("Modifiez directement les notes dans le tableau puis cliquez sur « Sauvegarder le tableau ».")
            edited_df = st.data_editor(
                human_df,
                key="human_eval_table_editor",
                hide_index=True,
                width="stretch",
                disabled=["faq_id", "source_method", "cluster_id", "faq_question"],
                column_config={
                    "faq_id": st.column_config.TextColumn("ID"),
                    "source_method": st.column_config.TextColumn("Méthode"),
                    "cluster_id": st.column_config.NumberColumn("Cluster", format="%d"),
                    "faq_question": st.column_config.TextColumn("Question FAQ", width="medium"),
                    "generated_response": st.column_config.TextColumn("Réponse", width="large"),
                    "pertinence_1_5": st.column_config.SelectboxColumn("Pertinence", options=[1, 2, 3, 4, 5]),
                    "fidelite_source_1_5": st.column_config.SelectboxColumn("Fidélité", options=[1, 2, 3, 4, 5]),
                    "clarte_1_5": st.column_config.SelectboxColumn("Clarté", options=[1, 2, 3, 4, 5]),
                    "completude_1_5": st.column_config.SelectboxColumn("Complétude", options=[1, 2, 3, 4, 5]),
                    "hallucination_0_1": st.column_config.SelectboxColumn("Halluc.", options=[0, 1]),
                    "commentaire_evaluateur": st.column_config.TextColumn("Commentaire"),
                },
            )
            c_sv, c_dl = st.columns(2, gap="medium")
            with c_sv:
                if st.button("Sauvegarder le tableau", type="primary", icon=":material/save:", width="stretch"):
                    save_human_eval_df(edited_df)
                    st.toast("Grille CSV sauvegardée sur disque.", icon=":material/check_circle:")
                    st.rerun()
            with c_dl:
                st.download_button(
                    "Télécharger la grille CSV",
                    data=edited_df.to_csv(index=False).encode("utf-8"),
                    file_name="human_evaluation_lda_vs_bertopic.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )


def main() -> None:
    st.set_page_config(
        page_title="Plateforme FAQ NLP · LDA & BERTopic + RAG",
        page_icon=":material/hub:",
        layout="wide",
        initial_sidebar_state="auto",
    )
    load_api_env(PROJECT_ROOT / ".env")
    has_gemini_key = bool(os.environ.get("GEMINI_API_KEY"))

    artifacts = load_real_lot_a_artifacts()
    comp_arts = load_comparison_artifacts()
    bt_arts = load_bertopic_artifacts()
    metrics = artifacts.get("metrics", {})
    faq_df = artifacts.get("faq_df", pd.DataFrame())
    faq_count = len(faq_df) if not faq_df.empty else 32
    bt_faq_count = len(bt_arts.get("faq_df", pd.DataFrame())) or 39

    faq_threshold, bt_threshold, top_k_faq = render_sidebar(
        metrics,
        faq_count,
        bt_faq_count,
        has_gemini_key,
    )

    st.title("Génération automatique de FAQ — LDA vs BERTopic")
    st.caption(
        "Master 2 DSC 5 · Binôme : **David** (prétraitement RGPD & LDA) et **Kenzo** (BERTopic & génération RAG) · "
        "Corpus Bitext (`26 872` tickets, `SEED = 42`)."
    )

    render_kpi_strip(metrics, faq_count, bt_arts)
    st.space("small")

    tab_single, tab_lda, tab_bt, tab_comp, tab_human, tab_corpus = st.tabs(
        [
            ":material/quiz: Test en direct",
            ":material/bar_chart: Résultats LDA",
            ":material/hub: Résultats BERTopic",
            ":material/compare: Comparaison",
            ":material/rate_review: Notation humaine",
            ":material/model_training: Entraînement FR/CSV",
        ],
        on_change="rerun",
    )

    if tab_single.open:
        with tab_single:
            render_tab_single(
                faq_df,
                faq_threshold,
                bt_threshold,
                top_k_faq,
                comp_arts,
                bt_arts,
                has_gemini_key,
            )

    if tab_lda.open:
        with tab_lda:
            render_tab_results(artifacts)

    if tab_bt.open:
        with tab_bt:
            render_tab_bertopic(bt_arts, get_chart_palette())

    if tab_comp.open:
        with tab_comp:
            render_tab_comparison(metrics, faq_df, bt_arts)

    if tab_human.open:
        with tab_human:
            render_tab_human_eval()

    if tab_corpus.open:
        with tab_corpus:
            render_tab_corpus()


if __name__ == "__main__":
    main()
