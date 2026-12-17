"""Embeddings multilingues avec les modèles e5 (intfloat/multilingual-e5-*).

Les modèles e5 ont été entraînés avec des préfixes :
- "query: "   pour les questions ;
- "passage: " pour les documents.
Les omettre dégrade nettement la qualité. On normalise les vecteurs
(norme 1) pour que le produit scalaire soit égal au cosinus.
"""
from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=4)
def get_model(model_name: str) -> SentenceTransformer:
    """Charge (une seule fois par processus) un modèle d'embeddings sur CPU."""
    return SentenceTransformer(model_name, device="cpu")


def embed_passages(texts: list[str], model_name: str, batch_size: int = 32) -> list[list[float]]:
    """Encode des passages (préfixe 'passage: ')."""
    model = get_model(model_name)
    vectors = model.encode([f"passage: {t}" for t in texts], batch_size=batch_size,
                           normalize_embeddings=True, show_progress_bar=len(texts) > 100)
    return vectors.tolist()


def embed_query(text: str, model_name: str) -> list[float]:
    """Encode une question (préfixe 'query: ')."""
    model = get_model(model_name)
    return model.encode(f"query: {text}", normalize_embeddings=True).tolist()


def embedding_dim(model_name: str) -> int:
    """Dimension des vecteurs produits par le modèle (768 pour base, 384 pour small)."""
    return get_model(model_name).get_embedding_dimension()
