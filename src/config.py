"""Configuration centrale, gestion de la reproductibilité et contrat de données commun."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

# Graine globale imposée pour garantir la reproductibilité (exigence du sujet)
SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Retourne le répertoire racine des données (surchargeable via FAQ_DATA_DIR sur Colab/Drive)."""
    override = os.environ.get("FAQ_DATA_DIR")
    if override:
        return Path(override)
    return PROJECT_ROOT / "data"


@dataclass(frozen=True)
class ProjectPaths:
    """Regroupe les répertoires de travail du pipeline."""

    root: Path
    raw: Path
    processed: Path
    outputs: Path
    lda_outputs: Path
    bertopic_outputs: Path
    comparison_outputs: Path

    @classmethod
    def from_env(cls) -> "ProjectPaths":
        data_dir = get_data_dir()
        outputs_dir = data_dir / "outputs"
        return cls(
            root=PROJECT_ROOT,
            raw=data_dir / "raw",
            processed=data_dir / "processed",
            outputs=outputs_dir,
            lda_outputs=outputs_dir / "lda",
            bertopic_outputs=outputs_dir / "bertopic",
            comparison_outputs=outputs_dir / "comparison",
        )

    def ensure_dirs(self) -> None:
        """Crée l'arborescence de dossiers si elle n'existe pas."""
        for folder in (
            self.raw,
            self.processed,
            self.outputs,
            self.lda_outputs,
            self.bertopic_outputs,
            self.comparison_outputs,
        ):
            folder.mkdir(parents=True, exist_ok=True)


# Contrat de schéma commun entre branche-DAVID (LDA) et branche-KENZO (BERTopic + RAG)
COMMON_CORPUS_COLUMNS: Tuple[str, ...] = (
    "ticket_id",
    "question",       # Texte anonymisé lisible (casse/ponctuation conservées pour BERTopic & RAG)
    "response",       # Réponse historique anonymisée (base documentaire RAG)
    "question_lda",   # Texte normalisé/lemmatisé (sans stopwords ni tags PII) pour TF-IDF + LDA
    "category",       # Métadonnée optionnelle (évaluation externe / analyse d'erreurs uniquement)
    "intent",         # Métadonnée optionnelle (évaluation externe / analyse d'erreurs uniquement)
    "split",          # 'train' (clustering + construction FAQ) ou 'test' (couverture FAQ)
)

# Noms standardisés des fichiers partagés
CORPUS_PARQUET_NAME = "corpus_anonymized.parquet"
CORPUS_CSV_NAME = "corpus_anonymized.csv"
ENRON_AUDIT_CSV_NAME = "enron_cleaning_audit_sample.csv"
AUDIT_REPORT_JSON_NAME = "anonymization_audit_report.json"

# Identifiants HuggingFace des datasets publics du Projet 1
BITEXT_HF_DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
ENRON_HF_DATASET = "corbt/enron-emails"
ENRON_FALLBACK_HF_DATASET = "Yale-LILY/aeslc"


def set_global_seed(seed: int = SEED) -> int:
    """Fixe toutes les graines aléatoires Python/NumPy pour garantir la reproductibilité."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed
