"""Pipeline d'ingestion incrémentale : document -> chunks -> embeddings -> Qdrant.

Gestion des mises à jour (sans doublons) grâce au hash du contenu :
- document absent de l'index           -> « new » : on l'indexe ;
- présent avec le même content_hash    -> « unchanged » : on ne fait rien ;
- présent avec un hash différent       -> « updated » : on supprime ses
  anciens chunks puis on indexe la nouvelle version.
Les chunk_id sont déterministes (UUID5 de doc_id + position).

Usage :
    .venv\\Scripts\\python.exe -m src.ingestion.pipeline                 # config par défaut
    .venv\\Scripts\\python.exe -m src.ingestion.pipeline --all           # toutes les configs
    .venv\\Scripts\\python.exe -m src.ingestion.pipeline --file doc.pdf --lang fr
"""
from __future__ import annotations

import argparse
import time

from src.config import CONFIGS, DEFAULT_CONFIG
from src.ingestion.loader import load_file, load_manifest, make_chunks
from src.retrieval import vectorstore as vs
from src.retrieval.embedder import embed_passages, embedding_dim


def ingest_document(doc: dict, config: str = DEFAULT_CONFIG) -> dict:
    """Ingère un document dans la collection d'une configuration ; retourne un statut."""
    cfg = CONFIGS[config]
    vs.ensure_collection(config, embedding_dim(cfg["model"]))
    old_hash = vs.stored_hash(config, doc["doc_id"])
    if old_hash == doc["content_hash"]:
        return {"doc_id": doc["doc_id"], "status": "unchanged", "n_chunks": 0}
    if old_hash is not None:
        vs.delete_document(config, doc["doc_id"])
    chunks = make_chunks(doc, normalize_ar=cfg["normalize"])
    vectors = embed_passages([c["text_norm"] for c in chunks], cfg["model"])
    vs.upsert_chunks(config, chunks, vectors)
    status = "updated" if old_hash else "new"
    return {"doc_id": doc["doc_id"], "status": status, "n_chunks": len(chunks)}


def ingest_corpus(config: str = DEFAULT_CONFIG) -> list[dict]:
    """Ingère tous les documents du manifeste pour une configuration."""
    results = []
    start = time.time()
    for doc in load_manifest():
        res = ingest_document(doc, config)
        results.append(res)
        print(f"  [{config}] {res['doc_id']:<35} {res['status']:<9} {res['n_chunks']} chunks")
    stats = {s: sum(r["status"] == s for r in results) for s in ("new", "updated", "unchanged")}
    print(f"[{config}] {stats} | {vs.count(config)} chunks indexés | {time.time() - start:.0f} s")
    return results


def main() -> None:
    """Interface en ligne de commande."""
    parser = argparse.ArgumentParser(description="Ingestion dans Qdrant")
    parser.add_argument("--config", default=DEFAULT_CONFIG, choices=list(CONFIGS))
    parser.add_argument("--all", action="store_true", help="ingérer pour toutes les configurations")
    parser.add_argument("--file", help="ingérer un fichier .txt/.pdf supplémentaire")
    parser.add_argument("--lang", help="langue du fichier (détectée si absente)")
    parser.add_argument("--title", help="titre du fichier")
    args = parser.parse_args()

    if args.file:
        print(ingest_document(load_file(args.file, args.lang, args.title), args.config))
        return
    for config in (CONFIGS if args.all else [args.config]):
        ingest_corpus(config)


if __name__ == "__main__":
    main()
