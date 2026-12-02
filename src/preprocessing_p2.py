import re
import pandas as pd


# ---------------------------------------------------------------------------
# Anonymisation
# ---------------------------------------------------------------------------
EMAIL_RE  = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL_RE    = re.compile(r"https?://\S+|www\.\S+")
PHONE_RE  = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
NUMBER_RE = re.compile(r"\b\d{5,}\b")          # numéros longs (commande, compte…)


def anonymize(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = URL_RE.sub("[URL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = NUMBER_RE.sub("[NUMBER]", text)
    return text


# ---------------------------------------------------------------------------
# Nettoyage
# ---------------------------------------------------------------------------
PLACEHOLDER_RE = re.compile(r"\{\{\s*(.*?)\s*\}\}")


def clean_text(text: str) -> str:
    """
    Nettoyage lisible : minuscules, anonymisation, placeholders Bitext
    {{ order number }} -> [ORDER_NUMBER].
    Résultat stocké dans la colonne `clean_instruction`.
    """
    text = anonymize(str(text)).lower()
    text = PLACEHOLDER_RE.sub(
        lambda m: "[" + re.sub(r"\s+", "_", m.group(1).strip().upper()) + "]",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


def embed_text(text: str) -> str:
    """
    Version destinée au modèle d'embeddings.
    Les tokens entre crochets ([ORDER_NUMBER]) sont découpés en sous-mots
    bruités par le tokenizer et dominent la similarité cosinus.
    On les convertit en mots naturels : [ORDER_NUMBER] -> 'order number'.
    Résultat stocké dans la colonne `embed_text`.
    """
    text = re.sub(
        r"\[([A-Z0-9_]+)\]",
        lambda m: m.group(1).lower().replace("_", " "),
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def prepare_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ajoute deux colonnes au DataFrame :
    - clean_instruction : texte nettoyé et anonymisé (lisible par un humain)
    - embed_text        : version optimisée pour SentenceTransformer
    """
    data = df.copy()
    data["clean_instruction"] = data["instruction"].apply(clean_text)
    data["embed_text"]        = data["clean_instruction"].apply(embed_text)
    return data
