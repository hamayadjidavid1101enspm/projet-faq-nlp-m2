"""Chargement du modèle SentenceTransformer et calcul/cache des embeddings."""

from pathlib import Path
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedding_model(
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
) -> SentenceTransformer:
    """Charge un modèle SentenceTransformer depuis Hugging Face ou le cache local."""
    return SentenceTransformer(model_name)


def get_or_compute_embeddings(
    texts: Sequence[str],
    model: SentenceTransformer,
    cache_path: Path | str | None = None,
    batch_size: int = 64,
    normalize: bool = True,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """
    Encode `texts` en embeddings (et réutilise `cache_path` s'il correspond
    au nombre de documents attendu).
    """
    texts_list = list(texts)
    path = Path(cache_path) if cache_path is not None else None

    if path is not None and path.exists():
        emb = np.load(path)
        if emb.shape[0] == len(texts_list):
            return emb

    emb = model.encode(
        texts_list,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=normalize,
    )
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
    return emb
