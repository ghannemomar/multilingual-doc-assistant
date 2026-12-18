"""Configuration centrale du projet (chemins, constantes, chargement de .env).

Toutes les valeurs partagées entre les modules sont définies ici pour éviter
les « nombres magiques » dispersés dans le code.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Racine du dépôt (src/config.py -> parent.parent)
ROOT = Path(__file__).resolve().parent.parent

# Chargement des variables d'environnement (GOOGLE_API_KEY, LLM_MODEL).
# On ne les affiche jamais.
load_dotenv(ROOT / ".env")

# --- Données -----------------------------------------------------------------
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MANIFEST_PATH = DATA_RAW / "manifest.jsonl"
LANGS = ("ar", "fr", "en")

# --- Chunking ----------------------------------------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# --- Qdrant ------------------------------------------------------------------
QDRANT_PATH = str(ROOT / "qdrant_storage")
QDRANT_URL = os.getenv("QDRANT_URL", "")
# Registre des documents ingérés (doc_id -> content_hash) pour les mises à jour.
REGISTRY_PATH = DATA_PROCESSED / "registry.json"

# --- Embeddings --------------------------------------------------------------
E5_BASE = "intfloat/multilingual-e5-base"
E5_SMALL = "intfloat/multilingual-e5-small"

# Configurations comparées dans le benchmark.
# nom -> (modèle, normalisation arabe activée ?)
CONFIGS: dict[str, dict] = {
    "e5base_norm": {"model": E5_BASE, "normalize": True},
    "e5base_nonorm": {"model": E5_BASE, "normalize": False},
    "e5small_norm": {"model": E5_SMALL, "normalize": True},
}
DEFAULT_CONFIG = "e5base_norm"

# --- LLM ---------------------------------------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "")


def collection_name(config: str) -> str:
    """Nom de la collection Qdrant associée à une configuration."""
    return f"docs_{config}"
