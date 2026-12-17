"""Téléchargement du corpus comparable AR/FR/EN depuis Wikipédia.

Pour chaque sujet (titre français) :
1. on lit l'article français et ses liens interlangues (prop=langlinks)
   pour trouver les titres équivalents en arabe et en anglais ;
2. on récupère le texte brut de chaque version (prop=extracts&explaintext=1) ;
3. on tronque à 30 000 caractères et on sauvegarde data/raw/{lang}/{topic_id}.txt ;
4. on écrit data/raw/manifest.jsonl (une ligne JSON par document).

Le topic_id (slug ASCII du titre français) sert de vérité terrain pour
l'évaluation cross-lingue : les trois versions d'un même sujet partagent
le même topic_id.

Usage : .venv\\Scripts\\python.exe -m src.ingestion.download_corpus
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from urllib.parse import quote

import requests

from src.config import DATA_RAW, MANIFEST_PATH

USER_AGENT = "MultilingualDocAssistant/0.1 (TEK-UP student project; github.com/ghannemomar)"
PAUSE_S = 0.3
MAX_CHARS = 30_000

TOPICS_FR = [
    "Carthage",
    "Kairouan",
    "Djerba",
    "Médina de Tunis",
    "Musée national du Bardo",
    "Amphithéâtre d'El Jem",
    "Sidi Bou Saïd",
    "Mosquée Zitouna",
    "Huile d'olive",
    "Couscous",
    "Datte",
    "Sahara",
]

# Certains titres français mènent à une page d'homonymie : on précise l'article visé.
# Le topic_id reste calculé à partir du titre de la liste ci-dessus.
PAGE_OVERRIDES = {
    "Musée national du Bardo": "Musée national du Bardo (Tunisie)",
}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT})


def slugify(title: str) -> str:
    """Transforme un titre en identifiant ASCII (ex. « Médina de Tunis » -> medina_de_tunis)."""
    ascii_txt = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_txt.lower()).strip("_")


def api_get(lang: str, params: dict, max_retries: int = 6) -> dict:
    """Appelle l'API MediaWiki d'une langue donnée, avec pause de politesse.

    En cas d'erreur 429 (trop de requêtes) ou 5xx, on réessaie avec un
    backoff exponentiel (en respectant l'en-tête Retry-After s'il existe).
    """
    url = f"https://{lang}.wikipedia.org/w/api.php"
    base = {"action": "query", "format": "json", "formatversion": 2, "redirects": 1}
    for attempt in range(max_retries):
        resp = SESSION.get(url, params={**base, **params}, timeout=30)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = float(resp.headers.get("Retry-After", 0) or 0) or 2 ** (attempt + 1)
            print(f"  ... HTTP {resp.status_code}, nouvelle tentative dans {wait:.0f} s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        time.sleep(PAUSE_S)
        return resp.json()
    resp.raise_for_status()
    return {}


def get_langlinks(title_fr: str) -> dict[str, str]:
    """Retourne {lang: titre} pour l'article français et ses équivalents ar/en."""
    data = api_get("fr", {"prop": "langlinks", "titles": title_fr, "lllimit": "max"})
    page = data["query"]["pages"][0]
    titles = {"fr": page["title"]}
    for link in page.get("langlinks", []):
        if link["lang"] in ("ar", "en"):
            titles[link["lang"]] = link["title"]
    return titles


def get_extract(lang: str, title: str) -> str:
    """Récupère le texte brut (sans wikicode) d'un article."""
    data = api_get(lang, {"prop": "extracts", "explaintext": 1, "titles": title})
    return data["query"]["pages"][0].get("extract", "") or ""


def clean_text(text: str) -> str:
    """Nettoyage léger : supprime les titres de section vides et les lignes blanches multiples."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate(text: str, max_chars: int = MAX_CHARS) -> str:
    """Tronque à max_chars en coupant de préférence à la fin d'un paragraphe."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    return text[: cut if cut > max_chars * 0.8 else max_chars].strip()


def page_url(lang: str, title: str) -> str:
    """URL publique d'un article Wikipédia."""
    return f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def download_topic(title_fr: str) -> list[dict]:
    """Télécharge les 3 versions d'un sujet et retourne les entrées du manifeste."""
    topic_id = slugify(title_fr)
    entries = []
    page_fr = PAGE_OVERRIDES.get(title_fr, title_fr)
    for lang, title in get_langlinks(page_fr).items():
        text = truncate(clean_text(get_extract(lang, title)))
        if not text:
            print(f"  ! texte vide pour {lang}:{title}")
            continue
        path = DATA_RAW / lang / f"{topic_id}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        entries.append({
            "doc_id": f"{lang}_{topic_id}",
            "topic_id": topic_id,
            "lang": lang,
            "title": title,
            "source_url": page_url(lang, title),
            "path": path.relative_to(DATA_RAW.parent.parent).as_posix(),
            "n_chars": len(text),
        })
        print(f"  {lang}: {title} ({len(text)} car.)")
    return entries


def main() -> None:
    """Point d'entrée : télécharge tous les sujets et écrit le manifeste."""
    manifest = []
    for title_fr in TOPICS_FR:
        print(f"Sujet : {title_fr}")
        manifest.extend(download_topic(title_fr))
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        for entry in manifest:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"{len(manifest)} documents écrits dans {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
