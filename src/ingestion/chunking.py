"""Découpage des documents en chunks (~800 caractères, chevauchement ~150).

Stratégie (respect de la structure) :
1. on découpe en paragraphes (lignes vides) ;
2. un paragraphe trop long est découpé en phrases ;
3. une phrase encore trop longue est coupée brutalement (cas rare) ;
4. on regroupe ces unités en chunks d'au plus `size` caractères ;
5. chaque nouveau chunk reprend la fin du précédent (≈ `overlap` caractères,
   en phrases entières) pour ne pas perdre le contexte aux frontières.
"""
from __future__ import annotations

import re

from src.config import CHUNK_OVERLAP, CHUNK_SIZE

# Fin de phrase : . ! ? (latins) et ؟ ۔ (arabes), suivis d'un espace.
_SENTENCE_END = re.compile(r"(?<=[.!?؟۔])\s+")
# Titres de section Wikipédia (« == Histoire == ») : on garde le texte du titre.
_HEADING = re.compile(r"^=+\s*(.*?)\s*=+$", re.MULTILINE)


def split_paragraphs(text: str) -> list[str]:
    """Sépare le texte en paragraphes non vides."""
    text = _HEADING.sub(r"\1", text)
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_sentences(paragraph: str) -> list[str]:
    """Sépare un paragraphe en phrases (heuristique par ponctuation)."""
    return [s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip()]


def hard_split(unit: str, size: int) -> list[str]:
    """Coupe une unité trop longue en morceaux de `size` caractères, sur un espace si possible."""
    pieces = []
    while len(unit) > size:
        cut = unit.rfind(" ", 0, size)
        cut = cut if cut > size // 2 else size
        pieces.append(unit[:cut].strip())
        unit = unit[cut:].strip()
    if unit:
        pieces.append(unit)
    return pieces


def to_units(text: str, size: int) -> list[str]:
    """Transforme le texte en unités (paragraphes ou phrases) de taille <= size."""
    units: list[str] = []
    for para in split_paragraphs(text):
        if len(para) <= size:
            units.append(para)
            continue
        for sent in split_sentences(para):
            units.extend(hard_split(sent, size) if len(sent) > size else [sent])
    return units


def overlap_tail(units: list[str], overlap: int) -> list[str]:
    """Retourne les dernières unités dont la longueur cumulée reste <= overlap."""
    tail: list[str] = []
    total = 0
    for unit in reversed(units):
        if total + len(unit) > overlap:
            break
        tail.insert(0, unit)
        total += len(unit) + 1
    return tail


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Découpe `text` en chunks d'au plus `size` caractères avec chevauchement.

    Si aucune phrase entière ne tient dans le chevauchement, on reprend
    les `overlap` derniers caractères du chunk précédent.
    """
    chunks: list[str] = []
    current: list[str] = []
    for unit in to_units(text, size):
        candidate_len = sum(len(u) + 1 for u in current) + len(unit)
        if current and candidate_len > size:
            chunks.append("\n".join(current))
            tail = overlap_tail(current, overlap)
            if not tail:  # aucune phrase ne tient : chevauchement en caractères
                prev = chunks[-1]
                tail = [prev[-overlap:].split(" ", 1)[-1]] if len(prev) > overlap else []
            current = tail if sum(len(u) + 1 for u in tail) + len(unit) <= size else []
        current.append(unit)
    if current:
        chunks.append("\n".join(current))
    return chunks
