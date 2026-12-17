"""Recherche de passages : dense (e5 + Qdrant) et hybride (dense + BM25, fusion RRF).

La requête subit la même normalisation que le texte indexé (selon la
configuration), puis elle est encodée avec le préfixe "query: ".
Un filtre optionnel restreint la recherche aux documents d'une langue.

Usage :
    .venv\\Scripts\\python.exe -m src.retrieval.search "ما هو الكسكس؟" --lang fr
"""
from __future__ import annotations

import argparse
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from src.config import CONFIGS, DEFAULT_CONFIG
from src.ingestion.normalize import normalize_text
from src.retrieval import vectorstore as vs
from src.retrieval.embedder import embed_query

RRF_K = 60          # constante classique de la fusion Reciprocal Rank Fusion
POOL_SIZE = 50      # nombre de candidats récupérés par chaque méthode avant fusion
_TOKEN = re.compile(r"\w+", re.UNICODE)


def prepare_query(query: str, config: str) -> str:
    """Normalise la requête comme les documents de la configuration."""
    return normalize_text(query, None, arabic=CONFIGS[config]["normalize"])


def dense(query: str, config: str = DEFAULT_CONFIG, k: int = 5, lang: str | None = None) -> list[dict]:
    """Recherche sémantique pure."""
    vector = embed_query(prepare_query(query, config), CONFIGS[config]["model"])
    return vs.dense_search(config, vector, k, lang)


def tokenize(text: str) -> list[str]:
    """Tokenisation simple pour BM25 (mots en minuscules)."""
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=4)
def bm25_index(config: str) -> tuple[BM25Okapi, list[dict]]:
    """Construit (une fois) l'index BM25 sur tous les chunks de la collection."""
    chunks = vs.all_chunks(config)
    return BM25Okapi([tokenize(c["text_norm"]) for c in chunks]), chunks


def lexical(query: str, config: str = DEFAULT_CONFIG, k: int = 5, lang: str | None = None) -> list[dict]:
    """Recherche lexicale BM25 (utile pour les noms propres, peu pour le cross-lingue)."""
    index, chunks = bm25_index(config)
    scores = index.get_scores(tokenize(prepare_query(query, config)))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    hits = [{**chunks[i], "score": float(scores[i])} for i in order
            if not lang or chunks[i]["lang"] == lang]
    return hits[:k]


def rrf_fuse(rankings: list[list[dict]], k: int) -> list[dict]:
    """Fusion RRF : score(d) = somme des 1 / (RRF_K + rang) sur chaque classement."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit["chunk_id"]] = scores.get(hit["chunk_id"], 0.0) + 1 / (RRF_K + rank)
            items.setdefault(hit["chunk_id"], hit)
    best = sorted(scores, key=lambda cid: -scores[cid])[:k]
    return [{**items[cid], "score": scores[cid]} for cid in best]


def hybrid(query: str, config: str = DEFAULT_CONFIG, k: int = 5, lang: str | None = None) -> list[dict]:
    """Recherche hybride : dense + BM25 fusionnés par RRF."""
    return rrf_fuse([dense(query, config, POOL_SIZE, lang),
                     lexical(query, config, POOL_SIZE, lang)], k)


def search(query: str, config: str = DEFAULT_CONFIG, k: int = 5, lang: str | None = None,
           mode: str = "dense") -> list[dict]:
    """Point d'entrée unique : mode 'dense' (par défaut) ou 'hybrid'."""
    return (hybrid if mode == "hybrid" else dense)(query, config, k, lang)


def main() -> None:
    """Petite interface en ligne de commande pour tester la recherche."""
    parser = argparse.ArgumentParser(description="Recherche multilingue")
    parser.add_argument("query")
    parser.add_argument("--config", default=DEFAULT_CONFIG, choices=list(CONFIGS))
    parser.add_argument("--lang", choices=["ar", "fr", "en"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", default="dense", choices=["dense", "hybrid"])
    args = parser.parse_args()
    for i, hit in enumerate(search(args.query, args.config, args.k, args.lang, args.mode), 1):
        print(f"{i}. [{hit['lang']}] {hit['title']} (pos {hit['position']}, score {hit['score']:.3f})")
        print(f"   {hit['text'][:160].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
