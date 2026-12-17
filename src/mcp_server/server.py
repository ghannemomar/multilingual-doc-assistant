"""Serveur MCP (Model Context Protocol) exposant l'assistant documentaire.

Transport stdio : le client lance ce script comme sous-processus et dialogue
en JSON-RPC sur stdin/stdout. IMPORTANT : rien d'autre ne doit être écrit sur
stdout, sinon le protocole est corrompu ; nos logs sont donc redirigés vers stderr.

Outils exposés :
- detect_language        : langue d'un texte (ar/fr/en) ;
- ingest_document        : ajoute/met à jour un fichier .txt ou .pdf dans l'index ;
- search_by_language     : recherche sémantique avec filtre optionnel de langue ;
- answer_with_citations  : réponse RAG citée dans la langue de la question ;
- list_documents         : documents présents dans l'index.

Lancement : .venv\\Scripts\\python.exe -m src.mcp_server.server
"""
from __future__ import annotations

import contextlib
import logging
import sys
from collections import Counter

from mcp.server.fastmcp import FastMCP

from src.config import DEFAULT_CONFIG
from src.ingestion.loader import load_file
from src.ingestion.pipeline import ingest_document as ingest
from src.rag.graph import answer_question, detect_query_language
from src.retrieval import vectorstore as vs
from src.retrieval.search import search

# Logs réduits au minimum (ils partent sur stderr, mais restent bruyants).
for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "google_genai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

mcp = FastMCP("multilingual-doc-assistant", log_level="WARNING")
VALID_LANGS = {"ar", "fr", "en"}


def clean_lang(lang: str | None) -> str | None:
    """Accepte '', 'any', None... et ne garde que ar/fr/en."""
    lang = (lang or "").strip().lower()
    return lang if lang in VALID_LANGS else None


@mcp.tool()
def detect_language(text: str) -> dict:
    """Detect the language of a text. Returns {"lang": "ar" | "fr" | "en"}."""
    return {"lang": detect_query_language(text)}


@mcp.tool()
def ingest_document(path: str, lang: str = "", title: str = "", source_url: str = "") -> dict:
    """Ingest (or update) a local .txt or .pdf file into the document index.

    The language is auto-detected when `lang` is empty. Re-ingesting an unchanged
    file does nothing; a modified file replaces its previous chunks (content hash).
    Returns the doc_id, the status (new / updated / unchanged) and the number of chunks.
    """
    with contextlib.redirect_stdout(sys.stderr):
        doc = load_file(path, clean_lang(lang), title or None, source_url or None)
        result = ingest(doc, DEFAULT_CONFIG)
    return {**result, "lang": doc["lang"], "title": doc["title"]}


@mcp.tool()
def search_by_language(query: str, lang: str = "", k: int = 5) -> list[dict]:
    """Semantic search over the AR/FR/EN corpus. The query may be in any language.

    `lang` restricts results to documents in that language ("ar", "fr", "en");
    leave empty to search all languages. Returns ranked passages with title, language,
    source URL, score and text.
    """
    with contextlib.redirect_stdout(sys.stderr):
        hits = search(query, DEFAULT_CONFIG, max(1, min(k, 20)), clean_lang(lang))
    return [{"rank": i, "title": h["title"], "lang": h["lang"], "source_url": h["source_url"],
             "doc_id": h["doc_id"], "score": round(h["score"], 4), "text": h["text"]}
            for i, h in enumerate(hits, 1)]


@mcp.tool()
def answer_with_citations(question: str, doc_lang: str = "", k: int = 5) -> dict:
    """Answer a question with numbered citations [n], in the language of the question.

    `doc_lang` optionally restricts the source documents to one language
    ("ar", "fr", "en"), e.g. an Arabic question answered from French documents.
    Returns the answer, the detected question language and the cited sources.
    """
    with contextlib.redirect_stdout(sys.stderr):
        state = answer_question(question, clean_lang(doc_lang), max(1, min(k, 10)))
    return {"answer": state["answer"], "query_lang": state["query_lang"],
            "citations": state["citations"]}


@mcp.tool()
def list_documents() -> list[dict]:
    """List the indexed documents (doc_id, title, language, URL, number of chunks)."""
    chunks = vs.all_chunks(DEFAULT_CONFIG)
    counts = Counter(c["doc_id"] for c in chunks)
    seen = {}
    for c in chunks:
        seen.setdefault(c["doc_id"], {"doc_id": c["doc_id"], "title": c["title"], "lang": c["lang"],
                                      "source_url": c["source_url"], "n_chunks": counts[c["doc_id"]]})
    return sorted(seen.values(), key=lambda d: d["doc_id"])


if __name__ == "__main__":
    mcp.run(transport="stdio")
