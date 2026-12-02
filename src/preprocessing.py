"""Lot A (Personne 1) — Tâche 1 : Nettoyage structurel, suppression des signatures,
anonymisation Regex + NER (avant mise en minuscules) et normalisation pour LDA.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import COMMON_CORPUS_COLUMNS

# Mots de politesse/bruit conversationnel fréquents dans les tickets qui n'aident pas les thèmes LDA
SUPPORT_FILLER_STOPWORDS: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "dear",
        "sir",
        "madam",
        "mr",
        "mrs",
        "ms",
        "dr",
        "mme",
        "mlle",
        "please",
        "pls",
        "thank",
        "thanks",
        "regards",
        "kind",
        "best",
        "sincerely",
        "bonjour",
        "bonsoir",
        "salut",
        "merci",
        "cordialement",
        "cdlt",
        "help",
        "assist",
        "assistance",
        "need",
        "want",
        "know",
        "tell",
        "question",
        "ask",
        "asking",
        "understand",
        "understood",
        "im",
        "ive",
        "dont",
        "cant",
    }
)

ALL_LDA_STOPWORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS) | SUPPORT_FILLER_STOPWORDS

# Stopwords français légers pour permettre de tester le pipeline sur un corpus FR
FRENCH_STOP_WORDS: frozenset[str] = frozenset(
    {
        "alors", "au", "aucuns", "aussi", "autre", "avant", "avec", "avoir", "bon",
        "car", "ce", "cela", "ces", "ceux", "chaque", "ci", "comme", "comment",
        "dans", "de", "des", "du", "dedans", "dehors", "depuis", "deux", "devrait",
        "doit", "donc", "dos", "droite", "début", "elle", "elles", "en", "encore",
        "essai", "est", "et", "eu", "fait", "faites", "fois", "font", "force",
        "haut", "hors", "ici", "il", "ils", "je", "juste", "la", "le", "les",
        "leur", "là", "ma", "maintenant", "mais", "mes", "mine", "moins", "mon",
        "mot", "même", "ni", "nommés", "notre", "nous", "nouveaux", "ou", "où",
        "par", "parce", "parole", "pas", "personnes", "peut", "peu", "pièce",
        "plupart", "pour", "pourquoi", "quand", "que", "quel", "quelle", "quelles",
        "quels", "qui", "sa", "sans", "ses", "seulement", "si", "sien", "son",
        "sont", "sous", "soyez", "sujet", "sur", "ta", "tandis", "tellement",
        "tels", "tes", "ton", "tous", "tout", "trop", "très", "tu", "un", "une",
        "valeur", "voie", "voient", "vont", "votre", "vous", "vu", "ça", "étaient",
        "état", "étions", "été", "être", "svp", "sil", "vous", "plaît", "plait",
        "pouvez", "puis", "veux", "voudrais", "besoin", "aide", "aider",
    }
)

# Organisations/prestataires légitimes dans une FAQ support qu'il ne faut pas masquer par erreur
DEFAULT_ORG_ALLOWLIST: frozenset[str] = frozenset(
    {
        "visa",
        "mastercard",
        "paypal",
        "stripe",
        "amex",
        "dhl",
        "fedex",
        "ups",
        "usps",
        "chronopost",
        "colissimo",
        "apple",
        "google",
        "microsoft",
        "amazon",
        "android",
        "ios",
    }
)

# Mapping des placeholders synthétiques Bitext vers des balises canoniques cohérentes
BITEXT_TAG_MAP: dict[str, str] = {
    "person name": "[PERSON]",
    "customer name": "[PERSON]",
    "agent name": "[PERSON]",
    "first name": "[PERSON]",
    "last name": "[PERSON]",
    "client name": "[PERSON]",
    "user name": "[PERSON]",
    "recipient name": "[PERSON]",
    "sender name": "[PERSON]",
    "email": "[EMAIL]",
    "email address": "[EMAIL]",
    "customer support email": "[EMAIL]",
    "phone number": "[PHONE]",
    "telephone number": "[PHONE]",
    "customer support phone number": "[PHONE]",
    "order number": "[ORDER_ID]",
    "invoice number": "[INVOICE_ID]",
    "tracking number": "[TRACKING_ID]",
    "account number": "[ACCOUNT_ID]",
    "account id": "[ACCOUNT_ID]",
    "ticket number": "[ID_NUMBER]",
    "reference number": "[ID_NUMBER]",
    "website url": "[URL]",
    "delivery city": "[LOC]",
    "delivery country": "[LOC]",
    "store location": "[LOC]",
    "refund amount": "[AMOUNT]",
    "money amount": "[AMOUNT]",
}

PII_PLACEHOLDER_TO_LDA_TOKEN: dict[str, str] = {
    "[ORDER_ID]": "order",
    "[INVOICE_ID]": "invoice",
    "[TRACKING_ID]": "tracking",
    "[ACCOUNT_ID]": "account",
    "[PERSON]": "",
    "[EMAIL]": "",
    "[PHONE]": "",
    "[URL]": "",
    "[IP_ADDRESS]": "",
    "[IBAN]": "",
    "[CARD_NUMBER]": "",
    "[SSN]": "",
    "[ID_NUMBER]": "",
    "[ORG]": "",
    "[LOC]": "",
    "[AMOUNT]": "",
    "[USER_HANDLE]": "",
}

FRENCH_PII_PLACEHOLDER_TO_LDA_TOKEN: dict[str, str] = {
    **PII_PLACEHOLDER_TO_LDA_TOKEN,
    "[ORDER_ID]": "commande",
    "[INVOICE_ID]": "facture",
    "[TRACKING_ID]": "suivi",
    "[ACCOUNT_ID]": "compte",
}

# --- Expressions régulières structurelles ---
HTML_TAG_RE = re.compile(r"<[^>]+>")
EMAIL_HEADER_LINE_RE = re.compile(
    r"^(?:From|Sent|To|Cc|Bcc|Date|Subject|Reply-To|Message-ID|MIME-Version|Content-Type|X-[A-Za-z0-9-]+)\s*:.*$",
    re.IGNORECASE,
)
QUOTED_BLOCK_START_RE = re.compile(
    r"(?im)^(?:-{3,}\s*Original Message\s*-{3,}|-{3,}\s*Forwarded by\b.*|On\s+.{5,80}\s+wrote\s*:|Le\s+.{5,80}\s+a\s+écrit\s*:).*$"
)
QUOTED_LINE_RE = re.compile(r"^\s*>+.*$")
LEGAL_DISCLAIMER_RE = re.compile(
    r"(?is)\b(?:confidentiality notice|this e-?mail\s+(?:and any attachments\s+)?is\s+(?:confidential|intended solely|the property of)|ce message et toutes les pièces jointes sont confidentiels)\b.*"
)
SIG_DELIMITER_RE = re.compile(r"^(?:--\s*|___+|---+|===+)\s*$")
SIG_CLOSING_RE = re.compile(
    r"^(?:best regards|kind regards|warm regards|warmest regards|regards|sincerely|"
    r"yours truly|yours faithfully|yours sincerely|faithfully yours|sincerely yours|"
    r"respectfully|respectfully yours|cheers|thank you|thanks|many thanks|"
    r"cordialement|bien cordialement|cdlt|salutations distinguées|veuillez agréer|"
    r"sent from my (?:iphone|ipad|android|mobile)|envoyé depuis mon (?:iphone|android))[\s,!.]*$",
    re.IGNORECASE,
)

# --- Expressions régulières PII ---
BITEXT_BRACE_RE = re.compile(r"\{\{([^}]+)\}\}")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}\b")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"{}|\\^`\[\]]+", re.IGNORECASE)
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{4}){2,7}(?:[\s-]?[A-Z0-9]{1,4})?\b")
CARD_RE = re.compile(r"\b(?:\d{4}[\s-]?){3}\d{1,4}\b")
IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Identifiants préfixés (ex: #ORD-784512, INV-2026-991, ACC-44902, order #12345)
PREFIXED_CODE_RE = re.compile(
    r"(?:(?<!\w)#|\b)(ORD|INV|ACC|TKT|REF|TRK)(?=[A-Z0-9-]*\d)-?[A-Z0-9-]{3,}\b",
    re.IGNORECASE,
)
DOMAIN_ID_RE = re.compile(
    r"\b(order|ticket|invoice|account|tracking|reference|ref|case|dossier|commande|facture)\s*"
    r"(?:#|n°|no\.?|id|number)?\s*[:#-]?\s*(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}\b",
    re.IGNORECASE,
)
PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])?\d{2,4}(?:[\s.-]\d{2,4}){1,4}(?!\w)"
    r"|(?<!\w)(?:\+|00)\d{8,14}(?!\w)"
    r"|\b0[1-9]\d{8}\b"
)
ISO_DATE_RE = re.compile(r"^\d{4}[-/]\d{2}[-/]\d{2}$")

# Fallback NER léger (uniquement si spaCy n'est pas installé dans l'environnement local)
SALUTATION_NAME_RE = re.compile(
    r"\b(Hi|Hello|Dear|Bonjour|Salut|My name is|I am|Je m'appelle)\s+"
    r"([A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ'-]+(?:\s+[A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ'-]+){0,2})\b"
)
HONORIFIC_NAME_RE = re.compile(
    r"\b(Mr\.?|Mrs\.?|Ms\.?|Miss|Dr\.?|Prof\.?|M\.|Mme\.?|Mlle\.?|Monsieur|Madame|Pr\.?)\s+"
    r"([A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ'-]{1,}(?:\s+[A-ZÀ-ÖØ-Ý][a-zà-öø-ÿ'-]{1,}){0,1})\b"
)


@dataclass
class CleaningMetrics:
    """Compteurs agrégés pour l'audit avant/après anonymisation (exigence RGPD)."""

    documents_processed: int = 0
    headers_removed: int = 0
    quoted_blocks_removed: int = 0
    signatures_removed: int = 0
    disclaimers_removed: int = 0
    regex_counts: Counter = field(default_factory=Counter)
    ner_counts: Counter = field(default_factory=Counter)
    ner_backend: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents_processed": self.documents_processed,
            "headers_removed": self.headers_removed,
            "quoted_blocks_removed": self.quoted_blocks_removed,
            "signatures_removed": self.signatures_removed,
            "disclaimers_removed": self.disclaimers_removed,
            "regex_counts": dict(self.regex_counts),
            "ner_counts": dict(self.ner_counts),
            "ner_backend": self.ner_backend,
        }


def clean_email_structure(text: str) -> tuple[str, dict[str, int]]:
    """Supprime HTML, en-têtes SMTP, fils cités, mentions légales et signatures d'emails."""
    stats = {"headers": 0, "quoted_blocks": 0, "signatures": 0, "disclaimers": 0}
    if not text:
        return "", stats

    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = html.unescape(cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"(?i)<br\s*/?>|</p>|</div>", "\n", cleaned)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)

    # 1. Suppression des blocs de réponse / transfert historiques
    quoted_match = QUOTED_BLOCK_START_RE.search(cleaned)
    if quoted_match and quoted_match.start() > 0:
        cleaned = cleaned[: quoted_match.start()]
        stats["quoted_blocks"] += 1
    elif quoted_match and quoted_match.start() == 0:
        # Cas rare : l'email entier commence par un séparateur
        lines = cleaned.splitlines()[1:]
        cleaned = "\n".join(lines)
        stats["quoted_blocks"] += 1

    # 2. Suppression des mentions légales en pied de mail
    if LEGAL_DISCLAIMER_RE.search(cleaned):
        cleaned = LEGAL_DISCLAIMER_RE.sub("", cleaned)
        stats["disclaimers"] += 1

    # 3. Filtrage ligne par ligne des en-têtes initiaux et citations '> ...'
    filtered_lines: list[str] = []
    in_leading_headers = True
    for line in cleaned.splitlines():
        stripped = line.strip()
        if in_leading_headers and EMAIL_HEADER_LINE_RE.match(stripped):
            stats["headers"] += 1
            continue
        if in_leading_headers and stripped == "":
            continue
        in_leading_headers = False

        if QUOTED_LINE_RE.match(line):
            stats["quoted_blocks"] += 1
            continue
        if EMAIL_HEADER_LINE_RE.match(stripped):
            stats["headers"] += 1
            continue
        filtered_lines.append(line.rstrip())

    # 4. Suppression de la signature en fin de message
    sig_cut_idx: Optional[int] = None
    n_lines = len(filtered_lines)
    for idx, line in enumerate(filtered_lines):
        stripped = line.strip()
        if SIG_DELIMITER_RE.match(stripped) and idx >= max(1, n_lines - 8):
            sig_cut_idx = idx
            break
        if idx >= 1 and SIG_CLOSING_RE.match(stripped) and (n_lines - idx) <= 8:
            tail_lines = [l.strip() for l in filtered_lines[idx + 1 :] if l.strip()]
            if not tail_lines or all(len(tl) <= 90 for tl in tail_lines):
                sig_cut_idx = idx
                break

    if sig_cut_idx is not None:
        filtered_lines = filtered_lines[:sig_cut_idx]
        stats["signatures"] += 1

    result = "\n".join(filtered_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = re.sub(r"[ \t]{2,}", " ", result).strip()
    return result, stats


def anonymize_with_regex(text: str) -> tuple[str, Counter]:
    """Anonymise les données personnelles structurées via des expressions régulières ordonnées."""
    counts: Counter = Counter()
    if not text:
        return "", counts

    out = text

    # 1. Normalisation des placeholders Bitext {{...}}
    def _replace_bitext(match: re.Match[str]) -> str:
        raw_tag = match.group(1).strip()
        canonical = BITEXT_TAG_MAP.get(raw_tag.lower())
        counts["bitext_placeholder"] += 1
        return canonical if canonical is not None else raw_tag

    out = BITEXT_BRACE_RE.sub(_replace_bitext, out)

    # 2. Emails, URLs, IP, IBAN, Cartes, SSN (avant téléphone pour éviter les faux matchs)
    out, n_email = EMAIL_RE.subn("[EMAIL]", out)
    counts["email"] += n_email

    out, n_mention = MENTION_RE.subn("[USER_HANDLE]", out)
    counts["user_handle"] += n_mention

    out, n_url = URL_RE.subn("[URL]", out)
    counts["url"] += n_url

    out, n_iban = IBAN_RE.subn("[IBAN]", out)
    counts["iban"] += n_iban

    out, n_card = CARD_RE.subn("[CARD_NUMBER]", out)
    counts["card_number"] += n_card

    out, n_ip = IPV4_RE.subn("[IP_ADDRESS]", out)
    counts["ip_address"] += n_ip

    out, n_ssn = SSN_RE.subn("[SSN]", out)
    counts["ssn"] += n_ssn

    # 3. Identifiants métier préfixés (conservent le mot-clé métier pour le clustering)
    def _replace_prefixed(match: re.Match[str]) -> str:
        prefix = match.group(1).upper()
        counts["id_number"] += 1
        mapping = {
            "ORD": "[ORDER_ID]",
            "INV": "[INVOICE_ID]",
            "ACC": "[ACCOUNT_ID]",
            "TRK": "[TRACKING_ID]",
        }
        return mapping.get(prefix, "[ID_NUMBER]")

    out = PREFIXED_CODE_RE.sub(_replace_prefixed, out)

    def _replace_domain_id(match: re.Match[str]) -> str:
        keyword = match.group(1).lower()
        counts["id_number"] += 1
        return f"{keyword} [ID_NUMBER]"

    out = DOMAIN_ID_RE.sub(_replace_domain_id, out)

    # 4. Numéros de téléphone (>= 8 chiffres, exclut les dates ISO)
    def _replace_phone(match: re.Match[str]) -> str:
        candidate = match.group(0).strip()
        if ISO_DATE_RE.match(candidate):
            return match.group(0)
        digit_count = sum(ch.isdigit() for ch in candidate)
        if digit_count < 8 or digit_count > 15:
            return match.group(0)
        counts["phone"] += 1
        return "[PHONE]"

    out = PHONE_CANDIDATE_RE.sub(_replace_phone, out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out, counts


class NERAnonymizer:
    """Anonymiseur NER s'appuyant sur spaCy (casse conservée), avec fallback explicite."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        anonymize_org: bool = False,
        anonymize_loc: bool = False,
        org_allowlist: frozenset[str] = DEFAULT_ORG_ALLOWLIST,
        prefer_spacy: bool = True,
    ) -> None:
        self.spacy_model = spacy_model
        self.anonymize_org = anonymize_org
        self.anonymize_loc = anonymize_loc
        self.org_allowlist = org_allowlist
        self.nlp = None
        self.backend_name = "regex_salutation_fallback"

        if prefer_spacy:
            try:
                import spacy

                self.nlp = spacy.load(spacy_model, disable=["parser", "lemmatizer", "attribute_ruler"])
                self.backend_name = f"spacy:{spacy_model}"
            except Exception:
                self.nlp = None

        self.target_labels: dict[str, str] = {"PERSON": "[PERSON]", "PER": "[PERSON]"}
        if anonymize_org:
            self.target_labels["ORG"] = "[ORG]"
        if anonymize_loc:
            self.target_labels.update({"GPE": "[LOC]", "LOC": "[LOC]"})

    def anonymize_batch(self, texts: Iterable[str], batch_size: int = 256) -> tuple[list[str], Counter]:
        """Anonymise une liste de textes en préservant la casse pendant le passage NER."""
        text_list = [str(t or "") for t in texts]
        counts: Counter = Counter()

        if self.nlp is not None:
            anonymized_texts: list[str] = []
            for doc in self.nlp.pipe(text_list, batch_size=batch_size):
                anonymized_texts.append(self._mask_spacy_doc(doc, counts))
            return anonymized_texts, counts

        return [self._fallback_salutation_mask(t, counts) for t in text_list], counts

    def _mask_spacy_doc(self, doc: Any, counts: Counter) -> str:
        spans = []
        for ent in doc.ents:
            if ent.label_ not in self.target_labels:
                continue
            # Évite de remasquer une balise déjà anonymisée ou une organisation autorisée
            if "[" in ent.text or "]" in ent.text:
                continue
            if ent.label_ == "ORG" and ent.text.strip().lower() in self.org_allowlist:
                continue
            spans.append((ent.start_char, ent.end_char, self.target_labels[ent.label_], ent.label_))

        if not spans:
            return doc.text

        pieces: list[str] = []
        cursor = 0
        for start, end, tag, label in sorted(spans, key=lambda item: item[0]):
            if start < cursor:
                continue
            pieces.append(doc.text[cursor:start])
            pieces.append(tag)
            cursor = end
            counts[label] += 1
        pieces.append(doc.text[cursor:])
        return "".join(pieces)

    @staticmethod
    def _fallback_salutation_mask(text: str, counts: Counter) -> str:
        ignored = {
            "support",
            "customer",
            "team",
            "madam",
            "madame",
            "monsieur",
            "sir",
            "all",
            "director",
            "president",
            "manager",
        }

        def _repl_salutation(match: re.Match[str]) -> str:
            intro = match.group(1)
            candidate_name = match.group(2)
            if candidate_name.lower() in ignored:
                return match.group(0)
            counts["PERSON_FALLBACK"] += 1
            return f"{intro} [PERSON]"

        def _repl_honorific(match: re.Match[str]) -> str:
            title = match.group(1)
            candidate_name = match.group(2)
            if candidate_name.lower() in ignored:
                return match.group(0)
            counts["PERSON_FALLBACK"] += 1
            return f"{title} [PERSON]"

        masked = SALUTATION_NAME_RE.sub(_repl_salutation, text)
        return HONORIFIC_NAME_RE.sub(_repl_honorific, masked)


class TextNormalizerForLDA:
    """Normalisation dédiée à TF-IDF + LDA (minuscules, stopwords, lemmatisation)."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        use_spacy_lemma: bool = True,
        language: str = "en",
    ) -> None:
        if language not in {"en", "fr"}:
            raise ValueError("language doit être 'en' ou 'fr'")
        self.language = language
        self.stopwords = ALL_LDA_STOPWORDS | FRENCH_STOP_WORDS if language == "fr" else ALL_LDA_STOPWORDS
        self.placeholder_map = (
            FRENCH_PII_PLACEHOLDER_TO_LDA_TOKEN if language == "fr" else PII_PLACEHOLDER_TO_LDA_TOKEN
        )
        self.nlp = None
        self.wordnet_lemmatizer = None

        if use_spacy_lemma:
            try:
                import spacy

                self.nlp = spacy.load(spacy_model, disable=["ner", "parser"])
            except Exception:
                self.nlp = None

        if self.nlp is None and language == "en":
            try:
                from nltk.stem import WordNetLemmatizer

                lemmatizer = WordNetLemmatizer()
                lemmatizer.lemmatize("orders")
                self.wordnet_lemmatizer = lemmatizer
            except Exception:
                self.wordnet_lemmatizer = None

    def normalize_batch(self, texts: Iterable[str], batch_size: int = 256) -> list[str]:
        """Normalise un lot de textes anonymisés pour TF-IDF/LDA sans modifier la colonne source."""
        pre_cleaned = [self._prepare_raw_for_lda(str(t or ""), self.placeholder_map) for t in texts]

        if self.nlp is not None:
            results: list[str] = []
            for doc in self.nlp.pipe(pre_cleaned, batch_size=batch_size):
                tokens = [
                    tok.lemma_.lower()
                    for tok in doc
                    if tok.is_alpha
                    and len(tok.lemma_) >= 2
                    and tok.lemma_.lower() not in self.stopwords
                    and tok.text.lower() not in self.stopwords
                ]
                results.append(" ".join(tokens))
            return results

        return [self._normalize_light(text) for text in pre_cleaned]

    @staticmethod
    def _prepare_raw_for_lda(
        text: str,
        placeholder_map: Optional[dict[str, str]] = None,
    ) -> str:
        mapping = placeholder_map or PII_PLACEHOLDER_TO_LDA_TOKEN
        out = text
        for tag, replacement in mapping.items():
            out = out.replace(tag, f" {replacement} " if replacement else " ")
        out = out.lower()
        out = re.sub(r"[^a-zà-öø-ÿ\s]", " ", out)
        out = re.sub(r"\s+", " ", out).strip()
        return out

    def _normalize_light(self, prepared_text: str) -> str:
        tokens: list[str] = []
        for tok in prepared_text.split():
            if len(tok) < 2 or tok in self.stopwords:
                continue
            if self.wordnet_lemmatizer is not None:
                tok = self.wordnet_lemmatizer.lemmatize(tok)
                if tok in self.stopwords or len(tok) < 2:
                    continue
            tokens.append(tok)
        return " ".join(tokens)


class EmailTicketPreprocessor:
    """Pipeline complet de préparation et d'anonymisation (Tâche 1 — Personne 1)."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        anonymize_org: bool = False,
        anonymize_loc: bool = False,
        prefer_spacy: bool = True,
        language: str = "en",
    ) -> None:
        self.language = language
        self.ner_anonymizer = NERAnonymizer(
            spacy_model=spacy_model,
            anonymize_org=anonymize_org,
            anonymize_loc=anonymize_loc,
            prefer_spacy=prefer_spacy,
        )
        self.lda_normalizer = TextNormalizerForLDA(
            spacy_model=spacy_model,
            use_spacy_lemma=prefer_spacy,
            language=language,
        )

    def transform_dataframe(
        self,
        df: pd.DataFrame,
        question_col: str = "raw_question",
        response_col: Optional[str] = "raw_response",
        include_lda_column: bool = True,
    ) -> tuple[pd.DataFrame, CleaningMetrics]:
        """Nettoie, anonymise et normalise le corpus en respectant l'ordre strict Regex -> NER -> minuscules."""
        metrics = CleaningMetrics(
            documents_processed=len(df),
            ner_backend=self.ner_anonymizer.backend_name,
        )

        # Étape 1 & 2 : Nettoyage structurel + Regex (sur texte avec casse préservée)
        q_regex, q_struct_stats, q_regex_counts = self._clean_and_regex_series(
            df[question_col].fillna("").astype(str)
        )
        metrics.headers_removed += q_struct_stats["headers"]
        metrics.quoted_blocks_removed += q_struct_stats["quoted_blocks"]
        metrics.signatures_removed += q_struct_stats["signatures"]
        metrics.disclaimers_removed += q_struct_stats["disclaimers"]
        metrics.regex_counts.update(q_regex_counts)

        # Étape 3 : NER sur texte avec casse conservée (CRITIQUE : avant lowercasing)
        q_anon, q_ner_counts = self.ner_anonymizer.anonymize_batch(q_regex)
        metrics.ner_counts.update(q_ner_counts)

        if response_col and response_col in df.columns:
            r_regex, r_struct_stats, r_regex_counts = self._clean_and_regex_series(
                df[response_col].fillna("").astype(str)
            )
            metrics.headers_removed += r_struct_stats["headers"]
            metrics.quoted_blocks_removed += r_struct_stats["quoted_blocks"]
            metrics.signatures_removed += r_struct_stats["signatures"]
            metrics.disclaimers_removed += r_struct_stats["disclaimers"]
            metrics.regex_counts.update(r_regex_counts)

            r_anon, r_ner_counts = self.ner_anonymizer.anonymize_batch(r_regex)
            metrics.ner_counts.update(r_ner_counts)
        else:
            r_anon = [""] * len(df)

        out = pd.DataFrame(
            {
                "ticket_id": df["ticket_id"].astype(str).values,
                "question": q_anon,
                "response": r_anon,
            }
        )

        # Étape 4 : Normalisation agressive uniquement pour TF-IDF + LDA
        if include_lda_column:
            out["question_lda"] = self.lda_normalizer.normalize_batch(out["question"])
        else:
            out["question_lda"] = out["question"]

        for optional_col in ("category", "intent", "split"):
            if optional_col in df.columns:
                out[optional_col] = df[optional_col].values

        # Garantit l'ordre canonique des colonnes lorsqu'elles sont toutes présentes
        ordered_cols = [c for c in COMMON_CORPUS_COLUMNS if c in out.columns]
        extra_cols = [c for c in out.columns if c not in ordered_cols]
        return out[ordered_cols + extra_cols], metrics

    @staticmethod
    def _clean_and_regex_series(texts: Iterable[str]) -> tuple[list[str], Counter, Counter]:
        cleaned_list: list[str] = []
        struct_totals: Counter = Counter()
        regex_totals: Counter = Counter()
        for raw_text in texts:
            struct_text, s_stats = clean_email_structure(raw_text)
            anon_text, r_counts = anonymize_with_regex(struct_text)
            cleaned_list.append(anon_text)
            struct_totals.update(s_stats)
            regex_totals.update(r_counts)
        return cleaned_list, struct_totals, regex_totals


def audit_residual_pii(df: pd.DataFrame, text_columns: tuple[str, ...] = ("question", "response")) -> dict[str, Any]:
    """Vérifie qu'aucune PII évidente (email, téléphone, IBAN, IP) ne subsiste après anonymisation."""
    leaks: dict[str, dict[str, int]] = {}
    total_leaks = 0
    for col in text_columns:
        if col not in df.columns:
            continue
        series = df[col].fillna("").astype(str)
        email_hits = int(series.apply(lambda t: len(EMAIL_RE.findall(t))).sum())
        iban_hits = int(series.apply(lambda t: len(IBAN_RE.findall(t))).sum())
        ip_hits = int(series.apply(lambda t: len(IPV4_RE.findall(t))).sum())

        def _count_phones(text: str) -> int:
            hits = 0
            for m in PHONE_CANDIDATE_RE.finditer(text):
                cand = m.group(0).strip()
                if not ISO_DATE_RE.match(cand) and 8 <= sum(c.isdigit() for c in cand) <= 15:
                    hits += 1
            return hits

        phone_hits = int(series.apply(_count_phones).sum())
        col_leaks = {
            "residual_emails": email_hits,
            "residual_phones": phone_hits,
            "residual_ibans": iban_hits,
            "residual_ips": ip_hits,
        }
        leaks[col] = col_leaks
        total_leaks += sum(col_leaks.values())

    return {
        "n_rows_audited": int(len(df)),
        "total_residual_pii_hits": total_leaks,
        "by_column": leaks,
    }


def detect_text_language(text: str) -> str:
    """Détecte si un email ou une question est rédigé en français (`'fr'`) ou en anglais (`'en'`)."""
    low = str(text or "").lower()
    if not low.strip():
        return "en"
    accent_hits = sum(ch in "éèêëàâäîïôöùûüç" for ch in low)
    tokens = set(re.findall(r"[a-zà-öø-ÿ]+", low))
    fr_markers = tokens & (
        FRENCH_STOP_WORDS
        | {
            "bonjour", "bonsoir", "merci", "cordialement", "facture", "commande",
            "livraison", "remboursement", "adresse", "colis", "compte", "paiement",
        }
    )
    en_markers = tokens & {
        "the", "and", "to", "my", "your", "can", "you", "how", "what", "is", "are",
        "order", "invoice", "refund", "delivery", "shipping", "hello", "regards", "please",
    }
    fr_score = len(fr_markers) + (2 if accent_hits >= 1 else 0)
    en_score = len(en_markers)
    return "fr" if fr_score > en_score else "en"
