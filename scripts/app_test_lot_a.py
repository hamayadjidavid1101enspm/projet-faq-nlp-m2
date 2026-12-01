"""Banc de test interactif local (0 Mo réseau) — Lot A (Personne 1 : RGPD & LDA).

Permet à l'utilisateur de tester lui-même :
1. Le nettoyage et l'anonymisation RGPD sur n'importe quel email ou question (anglais ou français).
2. Le matching contre les 32 FAQ et 28 clusters réels extraits du Notebook 02.
3. L'entraînement et la prédiction LDA complets sur un corpus français ou un fichier CSV personnel.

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
                data["images"]["EDA Corpus Bitext (Notebook 01)"] = base64.b64decode(b64_str)

    if NB02_PATH.exists():
        nb2 = nbformat.reads(NB02_PATH.read_text(encoding="utf-8"), as_version=4)

        # Sweep K + 2 graphiques (Cellule 5)
        img_idx_c5 = 0
        c5_titles = ["Optimisation de K (NPMI / Silhouette / Perplexité)", "Comparaison TF-IDF vs Bag-of-Words"]
        for o in nb2.cells[5].get("outputs", []):
            html = o.get("data", {}).get("text/html")
            if html and "<table" in "".join(html):
                data["sweep_df"] = pd.read_html(io.StringIO("".join(html)))[0]
            img_b64 = o.get("data", {}).get("image/png")
            if img_b64 and img_idx_c5 < len(c5_titles):
                b64_str = "".join(img_b64) if isinstance(img_b64, list) else img_b64
                data["images"][c5_titles[img_idx_c5]] = base64.b64decode(b64_str)
                img_idx_c5 += 1

        # Métriques JSON (Cellule 7)
        for o in nb2.cells[7].get("outputs", []):
            if o.get("output_type") == "stream":
                try:
                    data["metrics"] = json.loads("".join(o.get("text", "")))
                except json.JSONDecodeError:
                    pass

        # Tableau des 28 thèmes + 2 graphiques (Cellule 9)
        img_idx_c9 = 0
        c9_titles = ["Top mots-clés par thème LDA", "Heatmap Clusters LDA vs Catégories"]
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

        # 32 questions FAQ (Cellule 13 stdout)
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
            meta_cols = [c for c in ("cluster_id", "dominant_category", "dominant_intent", "top_keywords") if c in data["topic_summary_df"].columns]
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


def main() -> None:
    st.set_page_config(
        page_title="Test Interactif Lot A — RGPD & LDA",
        page_icon="🧪",
        layout="wide",
    )

    artifacts = load_real_lot_a_artifacts()
    metrics = artifacts.get("metrics", {})
    faq_df = artifacts.get("faq_df", pd.DataFrame())
    topics_df = artifacts.get("topic_summary_df", pd.DataFrame())

    st.title("🧪 Banc de Test Interactif — Lot A (Personne 1 : RGPD & LDA)")
    st.caption(
        "Exécution 100 % locale hors-ligne (0 Mo réseau) · Basée sur vos modules `src/preprocessing.py` & `src/lda_pipeline.py`."
    )

    with st.container(horizontal=True):
        st.metric("Corpus train Bitext", f"{metrics.get('n_documents', 21266):,}".replace(",", " "), border=True)
        st.metric("Thèmes optimaux K*", str(metrics.get("n_topics", 28)), border=True)
        st.metric("NPMI@10 (TF-IDF)", f"{metrics.get('mean_npmi', -0.0957):.4f}", border=True)
        st.metric("Pureté clusters", f"{metrics.get('external_metrics', {}).get('purity', 0.6060):.4f}", border=True)
        st.metric("FAQ extraites", str(len(faq_df) if not faq_df.empty else 32), border=True)

    st.space("small")

    tab_single, tab_corpus, tab_results = st.tabs(
        [
            "✉️ Tester un email / une question (EN ou FR)",
            "🇫🇷 Tester le pipeline complet en Français ou sur CSV",
            "📊 Vos résultats réels Lot A (Notebook 02)",
        ],
        on_change="rerun",
    )

    # --- ONGLET 1 : TEST UNITAIRE PAR L'UTILISATEUR ---
    if tab_single.open:
        with tab_single:
            st.markdown("Saisissez **votre propre email ou question client** ci-dessous pour vérifier le nettoyage RGPD et le matching FAQ.")

            preset_choice = st.pills(
                "Exemples rapides à charger",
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

            lang_label = st.segmented_control(
                "Langue du texte saisi",
                ["Anglais (EN)", "Français (FR)"],
                key="single_lang",
            ) or "Anglais (EN)"
            lang_code = "fr" if lang_label == "Français (FR)" else "en"

            with st.form("single_test_form", border=True):
                user_text = st.text_area(
                    "Email brut ou question support à tester",
                    key="single_text",
                    height=160,
                    placeholder="Collez ici un email (avec en-têtes, téléphone, IBAN, signature...) ou posez une question...",
                )
                with st.container(horizontal=True, vertical_alignment="center"):
                    strict_rgpd = st.toggle(
                        "Masquer aussi organisations et lieux (mode strict RGPD type Enron)",
                        value=True,
                    )
                    run_single = st.form_submit_button(
                        "Analyser et tester mon texte",
                        type="primary",
                        icon=":material/play_arrow:",
                    )

            if user_text.strip() and (run_single or "last_single_tested" not in st.session_state):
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

                col_rgpd, col_faq = st.columns(2)
                with col_rgpd.container(border=True, height="stretch"):
                    st.subheader("1. Nettoyage & Anonymisation RGPD")
                    st.caption(f"Backend NER actif : `{clean_metrics.ner_backend}` · Langue stopwords : `{lang_code.upper()}`")
                    st.text_area(
                        "Texte nettoyé et anonymisé (`question`)",
                        value=str(clean_df.loc[0, "question"]),
                        height=140,
                        disabled=True,
                    )
                    st.markdown("**Représentation normalisée pour LDA (`question_lda`) :**")
                    st.code(str(clean_df.loc[0, "question_lda"]) or "<vide après filtrage>", language=None)

                    m_dict = clean_metrics.to_dict()
                    with st.container(horizontal=True):
                        st.metric("En-têtes / Citations / Sig.", f"{m_dict['headers_removed']}/{m_dict['quoted_blocks_removed']}/{m_dict['signatures_removed']}", border=True)
                        st.metric("Regex masqués", str(sum(m_dict["regex_counts"].values())), border=True)
                        st.metric("NER masqués", str(sum(m_dict["ner_counts"].values())), border=True)

                    if residual["total_residual_pii_hits"] == 0:
                        st.success("Audit PII structuré : 0 fuite détectée (emails, téléphones, IBAN, IP).")
                    else:
                        st.warning(f"Fuites résiduelles détectées : {residual['by_column']}")

                    if clean_metrics.ner_backend == "regex_salutation_fallback":
                        st.info(
                            "ℹ️ Mode local léger sans `spaCy` : les noms propres après salutations/civilités (`Mr.`, `Dr.`, `Bonjour ...`) "
                            "sont masqués, mais des noms ou organisations isolés au milieu du texte nécessitent `spaCy` (actif sur Colab) ou une revue humaine."
                        )

                with col_faq.container(border=True, height="stretch"):
                    st.subheader("2. Correspondance FAQ réelle (Notebook 02)")
                    if lang_code == "fr":
                        st.info(
                            "Le modèle du Notebook 02 a été entraîné sur Bitext (anglais) : "
                            "l'anonymisation et la normalisation ci-contre fonctionnent bien en français, "
                            "et pour entraîner/tester le clustering LDA sur du français utilisez l'onglet 🇫🇷 ci-dessus."
                        )
                    q_clean_for_match = str(clean_df.loc[0, "question"])
                    top_matches = match_user_query_to_faq(q_clean_for_match, faq_df, language=lang_code, top_k=3)
                    if top_matches.empty:
                        st.warning("Impossible de charger les 32 FAQ depuis le Notebook 02.")
                    else:
                        best_score = float(top_matches.loc[0, "similarite_cosinus"])
                        if best_score >= 0.30:
                            st.success(f"Couvert par la FAQ LDA (similarité max = {best_score:.4f} >= 0.30)")
                        elif best_score >= 0.15:
                            st.warning(f"Score lexical faible ({best_score:.4f} < 0.30) — formulation éloignée ou synonymes.")
                        else:
                            st.error(
                                f"Hors périmètre FAQ support ({best_score:.4f} < 0.15) : "
                                "ce texte ne correspond pas aux thèmes Bitext (factures, commandes, comptes, livraison) "
                                "et serait escaladé vers un humain."
                            )
                        for _, row in top_matches.iterrows():
                            with st.container(border=True):
                                st.markdown(
                                    f"**{row['faq_id']}** (Cluster `{row['cluster_id']}` · "
                                    f"Catégorie `{row.get('dominant_category', '-')}` · "
                                    f"Similarité `{row['similarite_cosinus']:.4f}`)"
                                )
                                st.write(row["representative_question"])

    # --- ONGLET 2 : TEST COMPLET EN FRANCAIS OU CSV ---
    if tab_corpus.open:
        with tab_corpus:
            st.markdown(
                "Entraînez **en direct** le pipeline complet (`EmailTicketPreprocessor` $\\rightarrow$ `LDAClusterPipeline` $\\rightarrow$ FAQ) "
                "sur un **corpus support français** de 24 tickets réalistes ou sur **votre propre fichier CSV**."
            )

            source_mode = st.segmented_control(
                "Jeu de test à utiliser",
                ["Mini-corpus Support Français (24 tickets)", "Importer mon fichier CSV"],
                default="Mini-corpus Support Français (24 tickets)",
            ) or "Mini-corpus Support Français (24 tickets)"

            raw_corpus_df: pd.DataFrame | None = None
            corpus_lang = "fr"
            if source_mode == "Mini-corpus Support Français (24 tickets)":
                raw_corpus_df = get_french_support_dataset()
                with st.expander("Voir les 24 tickets français de test", expanded=False):
                    st.dataframe(raw_corpus_df[["ticket_id", "category", "intent", "raw_question"]], width="stretch")
            else:
                uploaded = st.file_uploader("Chargez un CSV contenant vos questions/emails", type=["csv"])
                col_lang_csv = st.segmented_control("Langue du CSV", ["fr", "en"], default="fr") or "fr"
                corpus_lang = col_lang_csv
                if uploaded is not None:
                    df_up = pd.read_csv(uploaded)
                    q_col = st.selectbox("Colonne contenant les questions/emails", list(df_up.columns))
                    r_col_opt = st.selectbox("Colonne réponses (optionnelle)", ["<aucune>"] + list(df_up.columns))
                    raw_corpus_df = pd.DataFrame(
                        {
                            "ticket_id": [f"CSV_{i+1:04d}" for i in range(len(df_up))],
                            "raw_question": df_up[q_col].fillna("").astype(str),
                            "raw_response": df_up[r_col_opt].fillna("").astype(str) if r_col_opt != "<aucune>" else "",
                        }
                    )

            with st.container(horizontal=True, vertical_alignment="bottom"):
                k_val = st.slider("Nombre de thèmes K", min_value=2, max_value=10, value=4)
                vec_choice = st.segmented_control("Vectorisation", ["tfidf", "bow"], default="tfidf") or "tfidf"
                launch_fr = st.button("Lancer Nettoyage + LDA + FAQ", type="primary", icon=":material/rocket_launch:")

            if launch_fr and raw_corpus_df is not None and not raw_corpus_df.empty:
                if len(raw_corpus_df) < 4:
                    st.warning("Le fichier doit contenir au moins 4 questions pour lancer le découpage Train/Test et LDA.")
                else:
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
                    clean_c, c_metrics = prep_c.transform_dataframe(split_df)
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

            if "custom_run" in st.session_state:
                run_res = st.session_state["custom_run"]
                ev = run_res["eval"]
                with st.container(horizontal=True):
                    st.metric("Documents traités", str(len(run_res["clean_df"])), border=True)
                    st.metric("Fuites PII résiduelles", str(run_res["residual"]["total_residual_pii_hits"]), border=True)
                    st.metric("NPMI@10", f"{ev['mean_npmi']:.4f}", border=True)
                    st.metric("Silhouette TF-IDF", f"{ev['silhouette_tfidf_cosine']:.4f}" if ev["silhouette_tfidf_cosine"] is not None else "N/A", border=True)
                    st.metric("Questions FAQ extraites", str(len(run_res["faq"])), border=True)

                st.subheader("Thèmes découverts & FAQ extraite")
                c1, c2 = st.columns(2)
                with c1:
                    st.dataframe(run_res["summary"], width="stretch")
                with c2:
                    st.dataframe(run_res["faq"][["faq_id", "cluster_id", "representative_question", "topic_prob"]], width="stretch")

                st.subheader("Tester une nouvelle question sur ce modèle que vous venez d'entraîner")
                with st.form("custom_predict_form", border=False):
                    with st.container(horizontal=True, vertical_alignment="bottom"):
                        new_q = st.text_input(
                            "Votre question de test",
                            value="Je veux télécharger ma facture et suivre mon colis" if run_res["lang"] == "fr" else "How do I download my invoice?",
                        )
                        pred_btn = st.form_submit_button("Prédire le thème", type="primary")
                if pred_btn and new_q.strip():
                    prep_live = run_res["preprocessor"]
                    df_q, _ = prep_live.transform_dataframe(pd.DataFrame([{"ticket_id": "Q", "raw_question": new_q, "raw_response": ""}]))
                    q_norm = str(df_q.loc[0, "question_lda"])
                    _, theta, pred_lbl = run_res["pipe"].transform([q_norm])
                    cid = int(pred_lbl[0])
                    prob = float(theta[0, cid])
                    kw_row = run_res["summary"][run_res["summary"]["cluster_id"] == cid]
                    kw = kw_row["top_keywords"].iloc[0] if not kw_row.empty else ""
                    st.success(f"Thème prédit : **Cluster {cid}** (probabilité `{prob:.3f}`) · Mots-clés : `{kw}` · Normalisé : `{q_norm}`")

    # --- ONGLET 3 : RESULTATS REELS NOTEBOOK 02 ---
    if tab_results.open:
        with tab_results:
            st.subheader("Courbes et visuels extraits directement de vos Notebooks 01 & 02")
            imgs = artifacts.get("images", {})
            if imgs:
                for title, img_bytes in imgs.items():
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        st.image(img_bytes, width="stretch")
            if not artifacts["sweep_df"].empty:
                st.subheader("Recherche du K optimal (sweep TF-IDF)")
                st.dataframe(artifacts["sweep_df"], width="stretch")
            if not topics_df.empty:
                st.subheader("Résumé des 28 clusters LDA (Notebook 02)")
                st.dataframe(topics_df, width="stretch")
            if not faq_df.empty:
                st.subheader("Les 32 questions FAQ extraites")
                st.dataframe(faq_df, width="stretch")


if __name__ == "__main__":
    main()
