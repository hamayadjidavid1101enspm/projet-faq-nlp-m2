"""Interface interactive locale (0 Mo réseau) — Anonymisation RGPD & Clustering LDA.

Permet de tester interactivement :
1. Le nettoyage et l'anonymisation RGPD sur un email ou une question (EN ou FR),
   ainsi que la correspondance avec les 32 FAQ réelles extraites du Notebook 02.
2. L'entraînement complet du pipeline (EmailTicketPreprocessor -> LDAClusterPipeline -> FAQ)
   sur un mini-corpus français de 24 tickets ou un fichier CSV personnalisé.
3. Les résultats complets et graphiques interactifs issus des Notebooks 01 et 02.

Lancement :
    streamlit run scripts/app_test_lot_a.py
"""

from __future__ import annotations

import base64
import io
import json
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SEED  # noqa: E402
from src.data_loader import assign_train_test_split  # noqa: E402
from src.evaluation import compute_faq_coverage  # noqa: E402
from src.lda_pipeline import LDAClusterPipeline  # noqa: E402
from src.preprocessing import (  # noqa: E402
    EmailTicketPreprocessor,
    FRENCH_STOP_WORDS,
    audit_residual_pii,
)

NB01_PATH = PROJECT_ROOT / "notebooks" / "01_personne1_preprocessing_eda.ipynb"
NB02_PATH = PROJECT_ROOT / "notebooks" / "02_personne1_lda_clustering.ipynb"

def get_chart_palette() -> dict[str, str]:
    """Retourne une palette graphique sobre adaptée au mode clair ou sombre actif."""
    if getattr(st.context.theme, "type", "light") == "dark":
        return {"primary": "#60A5FA", "secondary": "#34D399", "highlight": "#FBBF24"}
    return {"primary": "#1E3A5F", "secondary": "#0F766E", "highlight": "#B45309"}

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


def render_sidebar(metrics: dict, faq_count: int) -> tuple[float, int]:
    """Affiche la barre latérale avec paramètres globaux et synthèse pipeline."""
    with st.sidebar:
        st.markdown("### :material/tune: Paramètres & contexte")
        st.caption("Pipeline RGPD & Clustering LDA (`SEED = 42`).")

        faq_threshold = st.slider(
            "Seuil de couverture FAQ",
            min_value=0.10,
            max_value=0.60,
            value=0.30,
            step=0.05,
            help="Seuil de similarité cosinus TF-IDF minimal pour considérer une requête couverte.",
        )
        top_k_faq = st.slider(
            "Suggestions FAQ affichées",
            min_value=1,
            max_value=5,
            value=3,
        )

        with st.container(border=True):
            st.markdown("**:material/account_tree: Chaîne de traitement**")
            st.caption("1. Nettoyage structurel emails & anonymisation PII")
            st.caption("2. Normalisation lexicale (`question_lda`)")
            st.caption(f"3. LDA (`K* = {metrics.get('n_topics', 28)}`) & extraction de {faq_count} FAQ")

        st.badge("Hors-ligne · 0 Mo réseau", icon=":material/verified_user:", color="green")
        st.caption("Branche : `personne-1` · Modèles chargés depuis les notebooks exécutés.")
        return float(faq_threshold), int(top_k_faq)


def render_kpi_strip(metrics: dict, faq_count: int) -> None:
    """Affiche les 5 KPI principaux alignés sur une seule rangée homogène."""
    purity = metrics.get("external_metrics", {}).get("purity", 0.6060)
    nmi = metrics.get("external_metrics", {}).get("nmi", 0.7018)
    cols = st.columns(5, gap="small")

    cols[0].metric(
        "Corpus train",
        f"{metrics.get('n_documents', 21266):,}".replace(",", " "),
        delta="5 320 test (20 %)",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[1].metric(
        "Thèmes optimaux K*",
        str(metrics.get("n_topics", 28)),
        delta=f"{metrics.get('n_active_clusters', 28)}/{metrics.get('n_topics', 28)} actifs",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[2].metric(
        "NPMI@10 (TF-IDF)",
        f"{metrics.get('mean_npmi', -0.0957):.4f}",
        delta=f"BoW : {metrics.get('bow_comparison_same_k', {}).get('mean_npmi_top5', 0.1015):.4f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[3].metric(
        "Pureté clusters",
        f"{purity:.4f}",
        delta=f"NMI : {nmi:.4f}",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    cols[4].metric(
        "FAQ extraites",
        str(faq_count),
        delta="24,08 % @0.30",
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


def render_tab_single(faq_df: pd.DataFrame, faq_threshold: float, top_k_faq: int) -> None:
    """Onglet 1 : Audit RGPD unitaire et correspondance contre les 32 FAQ du Notebook 02."""
    st.markdown(
        "Testez un **email brut ou une question support** pour observer le masquage RGPD "
        "et identifier les questions FAQ les plus proches."
    )

    with st.container(border=True):
        col_ex, col_lg = st.columns([2, 1], vertical_alignment="bottom")
        with col_ex:
            preset_choice = st.pills(
                "Exemples rapides",
                list(QUICK_EXAMPLES.keys()),
                selection_mode="single",
            )
            if preset_choice and preset_choice != st.session_state.get("last_preset"):
                preset_lang, preset_txt = QUICK_EXAMPLES[preset_choice]
                st.session_state["last_preset"] = preset_choice
                st.session_state["single_lang"] = preset_lang
                st.session_state["single_text"] = preset_txt

            if "single_text" not in st.session_state:
                st.session_state["single_lang"] = "Anglais (EN)"
                st.session_state["single_text"] = QUICK_EXAMPLES["Email bruité (EN)"][1]

        with col_lg:
            lang_label = (
                st.segmented_control(
                    "Langue d'analyse",
                    ["Anglais (EN)", "Français (FR)"],
                    key="single_lang",
                )
                or "Anglais (EN)"
            )
        lang_code = "fr" if lang_label == "Français (FR)" else "en"

        with st.form("single_test_form", border=False):
            user_text = st.text_area(
                "Email ou question support à analyser",
                key="single_text",
                height=150,
                placeholder="Collez ici un email avec en-têtes, téléphone, IBAN, signature ou une question support...",
            )
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                strict_rgpd = st.toggle(
                    "Mode strict RGPD (masquer organisations et lieux)",
                    value=True,
                )
                run_single = st.form_submit_button(
                    "Analyser le texte",
                    type="primary",
                    icon=":material/play_arrow:",
                )

    if not (user_text.strip() and (run_single or "last_single_tested" not in st.session_state)):
        return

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

    col_rgpd, col_faq = st.columns(2, gap="medium")

    with col_rgpd.container(border=True, height="stretch"):
        st.subheader(":material/enhanced_encryption: Nettoyage & anonymisation")
        if residual["total_residual_pii_hits"] == 0:
            st.badge("0 fuite PII détectée", icon=":material/check_circle:", color="green")
        else:
            st.badge(f"Fuite résiduelle : {residual['by_column']}", icon=":material/warning:", color="red")

        with st.container(horizontal=True):
            st.metric(
                "Bruit retiré",
                f"{m_dict['headers_removed'] + m_dict['quoted_blocks_removed'] + m_dict['signatures_removed']}",
                delta=f"{m_dict['headers_removed']} entêtes · {m_dict['quoted_blocks_removed']} cit. · {m_dict['signatures_removed']} sig.",
                delta_color="off",
                delta_arrow="off",
                border=True,
            )
            st.metric("PII Regex", str(sum(m_dict["regex_counts"].values())), border=True)
            st.metric("PII NER", str(sum(m_dict["ner_counts"].values())), border=True)

        st.text_area(
            "Texte anonymisé conservé (`question`)",
            value=str(clean_df.loc[0, "question"]),
            height=130,
            disabled=True,
        )
        st.markdown("**Tokens normalisés pour LDA (`question_lda`)**")
        st.code(str(clean_df.loc[0, "question_lda"]) or "<vide après filtrage>", language=None)
        render_pii_breakdown(m_dict)

        st.caption(
            f"Backend NER actif : `{clean_metrics.ner_backend}` · Stopwords : `{lang_code.upper()}`. "
            + (
                "Mode local sans `spaCy` : les noms après salutations (`Mr.`, `Bonjour...`) sont masqués ; "
                "l'environnement Colab active en plus `spaCy` pour les entités isolées."
                if clean_metrics.ner_backend == "regex_salutation_fallback"
                else ""
            )
        )

    with col_faq.container(border=True, height="stretch"):
        st.subheader(":material/quiz: Correspondance FAQ réelle")
        q_clean_for_match = str(clean_df.loc[0, "question"])
        top_matches = match_user_query_to_faq(q_clean_for_match, faq_df, language=lang_code, top_k=top_k_faq)

        if top_matches.empty:
            st.warning("Impossible de charger les 32 FAQ depuis le Notebook 02.")
            return

        best_score = float(top_matches.loc[0, "similarite_cosinus"])
        if best_score >= faq_threshold:
            st.success(
                f"Requête couverte par la FAQ (similarité {best_score:.4f} >= {faq_threshold:.2f}).",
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
                "Note : le modèle du Notebook 02 est entraîné sur Bitext (anglais). Pour entraîner LDA directement en français, utilisez l'onglet « Pipeline FR / CSV »."
            )

        for _, row in top_matches.iterrows():
            score = float(row["similarite_cosinus"])
            with st.container(border=True):
                st.markdown(
                    f"**{row['faq_id']}** · :blue-badge[Cluster {row['cluster_id']}] "
                    f":gray-badge[{row.get('dominant_category', '-')}]"
                )
                st.write(row["representative_question"])
                st.progress(
                    float(min(max(score, 0.0), 1.0)),
                    text=f"Similarité cosinus TF-IDF : {score:.4f}",
                )
                if pd.notna(row.get("top_keywords")):
                    st.caption(f"Mots-clés du thème : `{row['top_keywords']}`")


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
        if not faq_df.empty:
            with st.container(border=True):
                st.subheader(":material/quiz: Les 32 questions FAQ représentatives")
                c_search, c_cat = st.columns([2, 1])
                with c_search:
                    search_q = st.text_input("Filtrer par mot-clé", placeholder="Ex : refund, invoice, delivery...")
                with c_cat:
                    cats = ["Toutes"] + sorted(faq_df["dominant_category"].dropna().astype(str).unique().tolist())
                    sel_cat = st.selectbox("Catégorie", cats)

                filtered_faq = faq_df.copy()
                if sel_cat != "Toutes":
                    filtered_faq = filtered_faq[filtered_faq["dominant_category"] == sel_cat]
                if search_q.strip():
                    mask = (
                        filtered_faq["representative_question"].str.contains(search_q, case=False, na=False)
                        | filtered_faq["top_keywords"].astype(str).str.contains(search_q, case=False, na=False)
                    )
                    filtered_faq = filtered_faq[mask]

                st.caption(f"{len(filtered_faq)} / {len(faq_df)} questions affichées")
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
                    },
                )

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


def main() -> None:
    st.set_page_config(
        page_title="RGPD & LDA · Banc interactif",
        page_icon=":material/shield_lock:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    artifacts = load_real_lot_a_artifacts()
    metrics = artifacts.get("metrics", {})
    faq_df = artifacts.get("faq_df", pd.DataFrame())
    sweep_df = artifacts.get("sweep_df", pd.DataFrame())
    faq_count = len(faq_df) if not faq_df.empty else 32

    faq_threshold, top_k_faq = render_sidebar(metrics, faq_count)

    st.title(":material/shield_lock: Anonymisation RGPD & clustering LDA")
    st.caption(
        "Interface locale hors-ligne (0 Mo réseau) · Modules vérifiés `src/preprocessing.py` & `src/lda_pipeline.py`."
    )

    render_kpi_strip(metrics, faq_count)
    st.space("small")

    tab_single, tab_corpus, tab_results = st.tabs(
        [
            ":material/mark_email_read: Audit RGPD & FAQ",
            ":material/model_training: Pipeline FR / CSV",
            ":material/monitoring: Résultats (Notebook 02)",
        ],
        on_change="rerun",
    )

    if tab_single.open:
        with tab_single:
            render_tab_single(faq_df, faq_threshold, top_k_faq)

    if tab_corpus.open:
        with tab_corpus:
            render_tab_corpus()

    if tab_results.open:
        with tab_results:
            render_tab_results(artifacts)


if __name__ == "__main__":
    main()
