"""Chargement de documents (.txt, .pdf) et construction des chunks avec métadonnées.

Un « document » est un dictionnaire :
    {doc_id, topic_id, lang, title, source_url, text, content_hash}

Un « chunk » est un dictionnaire :
    {chunk_id, doc_id, topic_id, lang, title, source_url, position,
     content_hash, text (original), text_norm (normalisé pour l'index)}
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

import pymupdf  # PyMuPDF (lecture des PDF)
from langdetect import DetectorFactory, detect

from src.config import LANGS, MANIFEST_PATH, ROOT
from src.ingestion.chunking import chunk_text
from src.ingestion.normalize import normalize_text

DetectorFactory.seed = 0  # rend langdetect déterministe
_UUID_NS = uuid.UUID("6f1c2b8e-3d4a-4f5b-9c7d-1e2f3a4b5c6d")


def content_hash(text: str) -> str:
    """Empreinte SHA-256 du contenu : sert à détecter les documents modifiés."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_language(text: str) -> str:
    """Détecte la langue (ar/fr/en) ; renvoie 'en' par défaut si incertain."""
    try:
        lang = detect(text[:2000])
    except Exception:  # texte vide ou non linguistique
        return "en"
    return lang if lang in LANGS else "en"


def read_text_file(path: Path) -> str:
    """Lit un fichier .txt (UTF-8) ou extrait le texte d'un PDF avec PyMuPDF."""
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as pdf:
            return "\n\n".join(page.get_text() for page in pdf)
    return path.read_text(encoding="utf-8")


def slug(text: str) -> str:
    """Identifiant ASCII simple à partir d'un nom de fichier."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "doc"


def make_document(text: str, lang: str | None = None, title: str | None = None,
                  source_url: str | None = None, topic_id: str | None = None,
                  doc_id: str | None = None) -> dict:
    """Construit un document normalisé (métadonnées complétées automatiquement)."""
    lang = lang or detect_language(text)
    topic_id = topic_id or slug(title or "document")
    return {
        "doc_id": doc_id or f"{lang}_{topic_id}",
        "topic_id": topic_id,
        "lang": lang,
        "title": title or topic_id,
        "source_url": source_url or "",
        "text": text,
        "content_hash": content_hash(text),
    }


def load_file(path: str | Path, lang: str | None = None, title: str | None = None,
              source_url: str | None = None, topic_id: str | None = None) -> dict:
    """Charge un fichier .txt ou .pdf arbitraire (utilisé par l'outil MCP ingest_document)."""
    path = Path(path)
    text = read_text_file(path).strip()
    title = title or path.stem
    return make_document(text, lang, title, source_url or path.resolve().as_uri(),
                         topic_id or slug(path.stem))


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> list[dict]:
    """Charge tous les documents du corpus décrits dans manifest.jsonl."""
    docs = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        meta = json.loads(line)
        text = (ROOT / meta["path"]).read_text(encoding="utf-8")
        docs.append(make_document(text, meta["lang"], meta["title"], meta["source_url"],
                                  meta["topic_id"], meta["doc_id"]))
    return docs


def chunk_id(doc_id: str, position: int) -> str:
    """Identifiant déterministe (UUID5) : le même chunk garde le même id d'une ingestion à l'autre."""
    return str(uuid.uuid5(_UUID_NS, f"{doc_id}#{position}"))


def make_chunks(doc: dict, normalize_ar: bool = True) -> list[dict]:
    """Découpe un document et attache les métadonnées à chaque chunk."""
    meta = {k: doc[k] for k in ("doc_id", "topic_id", "lang", "title", "source_url", "content_hash")}
    return [
        {
            **meta,
            "chunk_id": chunk_id(doc["doc_id"], i),
            "position": i,
            "text": piece,
            "text_norm": normalize_text(piece, doc["lang"], arabic=normalize_ar),
        }
        for i, piece in enumerate(chunk_text(doc["text"]))
    ]
