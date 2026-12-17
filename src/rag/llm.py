"""Accès au LLM Gemini (langchain-google-genai) avec robustesse.

- Le modèle principal est lu dans .env (LLM_MODEL).
- Si ce modèle ne répond pas (délai dépassé, modèle indisponible), on bascule
  une fois pour toutes sur un modèle de secours (LLM_FALLBACK_MODEL,
  par défaut gemini-3.5-flash-lite).
- Les erreurs de quota (429) et les erreurs serveur temporaires sont
  réessayées avec un backoff exponentiel (5 s, 10 s, 20 s, ...).
La clé API n'est jamais affichée.
"""
from __future__ import annotations

import os
import time

from langchain_google_genai import ChatGoogleGenerativeAI

from src import config  # noqa: F401  (charge .env)

PRIMARY_TIMEOUT_S = 45
MAX_RETRIES = 6
_RETRYABLE = ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "INTERNAL")
_SWITCH = ("504", "DEADLINE", "timed out", "Timeout", "404", "NOT_FOUND")

_state: dict = {"model": None}


def candidate_models() -> list[str]:
    """Modèle principal puis modèle de secours (sans doublon)."""
    primary = os.getenv("LLM_MODEL", "").strip()
    fallback = os.getenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    return [m for m in dict.fromkeys([primary, fallback]) if m]


def active_model() -> str:
    """Nom du modèle actuellement utilisé (après une éventuelle bascule)."""
    return _state["model"] or candidate_models()[0]


def build_llm(model: str, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Construit le client LangChain ; les retries sont gérés par nous-mêmes."""
    return ChatGoogleGenerativeAI(model=model, temperature=temperature,
                                  timeout=PRIMARY_TIMEOUT_S, max_retries=0)


def message_text(msg) -> str:
    """Extrait le texte d'une réponse (le contenu peut être une liste de blocs)."""
    text = getattr(msg, "text", None)
    text = text() if callable(text) else text
    if isinstance(text, str) and text:
        return text
    content = msg.content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def invoke(prompt, temperature: float = 0.0) -> str:
    """Appelle le LLM et retourne le texte ; gère quota, erreurs et bascule de modèle."""
    models = candidate_models()
    idx = models.index(active_model()) if active_model() in models else 0
    attempt = 0
    while True:
        model = models[idx]
        try:
            text = message_text(build_llm(model, temperature).invoke(prompt))
            _state["model"] = model
            return text
        except Exception as exc:  # erreurs réseau/API hétérogènes selon les versions
            err = f"{type(exc).__name__}: {exc}"
            if any(s in err for s in _SWITCH) and idx + 1 < len(models):
                print(f"[llm] modèle principal indisponible ({type(exc).__name__}), "
                      f"bascule vers le modèle de secours '{models[idx + 1]}'")
                idx += 1
                continue
            if any(s in err for s in _RETRYABLE + _SWITCH) and attempt < MAX_RETRIES:
                wait = 5 * 2 ** attempt
                print(f"[llm] erreur temporaire ({type(exc).__name__}), nouvel essai dans {wait} s")
                time.sleep(wait)
                attempt += 1
                continue
            raise


def get_chat_model(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Modèle de chat LangChain (pour l'agent MCP) basé sur le modèle actif validé."""
    invoke("ping")  # valide le modèle (et déclenche la bascule si nécessaire)
    return ChatGoogleGenerativeAI(model=active_model(), temperature=temperature,
                                  timeout=120, max_retries=3)
