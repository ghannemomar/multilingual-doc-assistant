"""Accès à la base vectorielle Qdrant (mode local, sans Docker).

- Une collection par configuration testée (ex. docs_e5base_norm).
- Index de payload sur lang, topic_id et doc_id (filtres rapides).
- Le client local verrouille le dossier qdrant_storage : un seul processus
  à la fois peut l'ouvrir (Streamlit OU serveur MCP OU évaluation).
"""
from __future__ import annotations

import atexit
from functools import lru_cache

from qdrant_client import QdrantClient, models

from src.config import QDRANT_PATH, QDRANT_URL, collection_name

@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """Client Qdrant unique pour tout le processus (fermé proprement à la sortie)."""
    client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path=QDRANT_PATH)
    atexit.register(client.close)
    return client


def ensure_collection(config: str, dim: int) -> str:
    """Crée la collection (et ses index de payload) si elle n'existe pas encore."""
    client = get_client()
    name = collection_name(config)
    if not client.collection_exists(name):
        client.create_collection(
            name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        for field in ("lang", "topic_id", "doc_id"):
            client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    return name


def match(field: str, value: str) -> models.FieldCondition:
    """Condition d'égalité sur un champ du payload."""
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def stored_hash(config: str, doc_id: str) -> str | None:
    """Hash du contenu actuellement indexé pour ce document (None s'il est absent)."""
    points, _ = get_client().scroll(
        collection_name(config), scroll_filter=models.Filter(must=[match("doc_id", doc_id)]),
        limit=1, with_payload=["content_hash"])
    return points[0].payload["content_hash"] if points else None


def delete_document(config: str, doc_id: str) -> None:
    """Supprime tous les chunks d'un document (avant ré-ingestion d'une nouvelle version)."""
    get_client().delete(collection_name(config), points_selector=models.FilterSelector(
        filter=models.Filter(must=[match("doc_id", doc_id)])))


def upsert_chunks(config: str, chunks: list[dict], vectors: list[list[float]]) -> None:
    """Insère (ou remplace) des chunks avec leurs vecteurs ; l'id du point = chunk_id."""
    points = [models.PointStruct(id=c["chunk_id"], vector=v, payload=c)
              for c, v in zip(chunks, vectors)]
    get_client().upsert(collection_name(config), points=points)


def lang_filter(lang: str | None) -> models.Filter | None:
    """Filtre Qdrant sur la langue du document (None = toutes les langues)."""
    return models.Filter(must=[match("lang", lang)]) if lang else None


def dense_search(config: str, vector: list[float], k: int, lang: str | None = None) -> list[dict]:
    """Recherche des k plus proches voisins ; retourne payload + score."""
    res = get_client().query_points(collection_name(config), query=vector, limit=k,
                                    query_filter=lang_filter(lang), with_payload=True)
    return [{**p.payload, "score": p.score} for p in res.points]


def all_chunks(config: str) -> list[dict]:
    """Charge tous les payloads d'une collection (utilisé pour BM25 et les statistiques)."""
    client, name, out, offset = get_client(), collection_name(config), [], None
    while True:
        points, offset = client.scroll(name, limit=512, offset=offset, with_payload=True)
        out.extend(p.payload for p in points)
        if offset is None:
            return out


def count(config: str) -> int:
    """Nombre de chunks dans la collection."""
    return get_client().count(collection_name(config)).count
