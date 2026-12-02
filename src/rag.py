"""Pipeline RAG (retrieval, génération LLM Gemini avec repli et règles de refinement)."""

import os
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
PH_RE = re.compile(r"\{\{\s*(.*?)\s*\}\}")
FORBIDDEN_PHRASES = (
    "as an ai",
    "language model",
    "i cannot browse",
    "i'm just an",
    "i am just an",
)

DEFAULT_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
)


def load_api_env(env_path: Path | str | None = None) -> None:
    """Charge les variables d'environnement depuis un fichier `.env` si présent."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    if env_path is not None:
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(override=False)


def check_rules(
    answer: str,
    sources: Sequence[str],
    min_words: int = 15,
    max_words: int = 150,
) -> list[str]:
    """
    Vérifie les règles de qualité/anti-hallucination d'une réponse FAQ.
    Retourne la liste des violations détectées (liste vide = réponse acceptée).
    """
    problems: list[str] = []
    if not answer or not answer.strip():
        return ["réponse vide"]

    src = " ".join(sources).lower()
    ans = answer.lower()
    n_words = len(answer.split())
    if n_words < min_words:
        problems.append(f"trop courte ({n_words} mots)")
    if n_words > max_words:
        problems.append(f"trop longue ({n_words} mots)")

    for label, rx in (("URL", URL_RE), ("email", EMAIL_RE), ("téléphone", PHONE_RE)):
        extra = [m for m in rx.findall(answer) if m.lower() not in src]
        if extra:
            problems.append(f"{label} absent des sources : {extra[:2]}")

    src_ph = {p.strip().lower() for p in PH_RE.findall(src)}
    extra_ph = {p.strip().lower() for p in PH_RE.findall(ans)} - src_ph
    if extra_ph:
        problems.append(f"placeholders inconnus : {sorted(extra_ph)}")

    for phrase in FORBIDDEN_PHRASES:
        if phrase in ans:
            problems.append(f"phrase interdite : '{phrase}'")

    return problems


def build_prompt(
    question: str,
    sources: Sequence[str],
    feedback: str = "",
    max_words: int = 150,
) -> str:
    """Construit le prompt RAG strictement ancré sur les réponses historiques."""
    ctx = "\n\n".join(f"[Source {i + 1}] {s}" for i, s in enumerate(sources))
    prompt = (
        "You write one concise, helpful FAQ answer for a customer-support knowledge base.\n"
        "Use ONLY facts present in the sources below. Do NOT invent links, phone numbers, "
        "emails, prices, fees, or deadlines. Keep any {{Placeholder}} exactly as written in the sources. "
        f"Write a generic, direct FAQ answer in {max_words} words or fewer, polite and clear, "
        "with no greeting, no filler empathy (e.g. avoid 'I hear you loud and clear'), and no signature.\n\n"
        f"FAQ question: {question}\n\n{ctx}\n\n"
    )
    if feedback:
        prompt += f"Your previous attempt was rejected because: {feedback}. Fix this.\n\n"
    return prompt + "FAQ answer:"


def retrieve_sources(
    df_train: pd.DataFrame,
    emb_train: np.ndarray,
    topic: int,
    question_id: int,
    k: int = 5,
) -> list[str]:
    """Récupère les k réponses historiques du même topic les plus proches de la question."""
    idx = np.where(df_train["topic"].values == topic)[0]
    sims = emb_train[idx] @ emb_train[question_id]
    best = idx[np.argsort(-sims)[:k]]
    responses = df_train.loc[best, "response"].tolist()
    return list(dict.fromkeys(responses))


def llm_gemini(
    prompt: str,
    model: str = DEFAULT_GEMINI_MODELS[0],
    fallback_models: Sequence[str] = DEFAULT_GEMINI_MODELS,
    retries: int = 2,
    timeout_ms: int = 25000,
    pause_seconds: float = 0.5,
) -> str:
    """
    Appelle l'API Gemini via `google-genai` avec bascule automatique sur des modèles
    de secours en cas de surcharge (503) ou de dépassement de délai.
    """
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY introuvable. Définis la variable d'environnement ou crée un fichier .env."
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )

    candidates = [model] + [m for m in fallback_models if m != model]
    for m in candidates:
        for attempt in range(retries):
            try:
                response = client.models.generate_content(model=m, contents=prompt)
                text = (response.text or "").strip()
                if text:
                    if pause_seconds > 0:
                        time.sleep(pause_seconds)
                    return text
            except Exception as exc:
                print(
                    f"Gemini ({m}) tentative {attempt + 1}/{retries} échouée "
                    f"({type(exc).__name__}: {str(exc)[:120]})"
                )
                time.sleep(2 * (attempt + 1))
    return ""


def generate_answer(
    question: str,
    sources: Sequence[str],
    backend: str = "gemini",
    model: str = DEFAULT_GEMINI_MODELS[0],
    retries: int = 2,
    min_words: int = 15,
    max_words: int = 150,
) -> tuple[str, str, list[str]]:
    """
    Génère une réponse FAQ puis applique les règles de refinement.
    En cas d'échec persistant, replie sur la source historique la plus proche.
    Retourne `(réponse, méthode, problèmes_restants)`.
    """
    if backend == "extractive":
        return sources[0], "extractive", []
    if backend != "gemini":
        raise ValueError(f"Backend inconnu : {backend!r}. Valeurs supportées : 'gemini', 'extractive'.")

    feedback = ""
    problems: list[str] = []
    for _ in range(retries + 1):
        ans = llm_gemini(build_prompt(question, sources, feedback, max_words=max_words), model=model)
        problems = check_rules(ans, sources, min_words=min_words, max_words=max_words)
        if not problems:
            return ans, backend, []
        feedback = "; ".join(problems)

    return sources[0], "repli_extractive", problems
