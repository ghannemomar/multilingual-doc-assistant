"""Métriques de retrieval : Recall@k et MRR@k.

Chaque question a un ensemble de chunks pertinents (tous les chunks du bon
sujet, ou du bon sujet ET de la bonne langue en variante stricte). On
mesure donc la position du PREMIER résultat pertinent :
- Recall@k (ici « hit rate ») = 1 si au moins un résultat pertinent est
  dans les k premiers, sinon 0 ; moyenné sur les questions ;
- MRR@k = 1 / rang du premier pertinent (0 s'il n'apparaît pas dans le top k).
"""
from __future__ import annotations


def first_relevant_rank(relevance: list[bool]) -> int | None:
    """Rang (à partir de 1) du premier résultat pertinent, ou None."""
    for rank, rel in enumerate(relevance, start=1):
        if rel:
            return rank
    return None


def recall_at_k(relevance: list[bool], k: int) -> float:
    """1.0 si un pertinent figure dans les k premiers résultats, sinon 0.0."""
    return 1.0 if any(relevance[:k]) else 0.0


def mrr_at_k(relevance: list[bool], k: int = 10) -> float:
    """Inverse du rang du premier pertinent dans le top k (0 sinon)."""
    rank = first_relevant_rank(relevance[:k])
    return 1.0 / rank if rank else 0.0


def aggregate(relevances: list[list[bool]], ks=(1, 3, 5, 10), mrr_k: int = 10) -> dict:
    """Moyenne des métriques sur un ensemble de questions."""
    n = len(relevances)
    if n == 0:
        return {**{f"recall@{k}": 0.0 for k in ks}, f"mrr@{mrr_k}": 0.0, "n": 0}
    out = {f"recall@{k}": sum(recall_at_k(r, k) for r in relevances) / n for k in ks}
    out[f"mrr@{mrr_k}"] = sum(mrr_at_k(r, mrr_k) for r in relevances) / n
    out["n"] = n
    return out
