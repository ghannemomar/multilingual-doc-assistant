"""Génération du jeu d'évaluation (questions cross-lingues) avec Gemini.

Principe :
1. pour chaque langue de question (ar, fr, en) on planifie des « emplacements »
   (sujet, langue du document visé), majoritairement cross-lingues ;
2. pour chaque emplacement on tire un chunk du document visé et on demande
   au LLM une question factuelle dans la langue de question, une réponse
   courte et un passage de preuve COPIÉ MOT POUR MOT du chunk ;
3. vérification automatique : la preuve (normalisée) doit exister dans le
   document visé, et la question doit être dans la bonne langue ;
4. on garde 20 questions vérifiées par langue de question ; les rejets sont
   journalisés dans eval/questions_rejected.jsonl.

Usage : .venv\\Scripts\\python.exe -m src.evaluation.generate_questions
"""
from __future__ import annotations

import json
import random
import re
import time

from src.config import LANGS, ROOT
from src.ingestion.chunking import chunk_text
from src.ingestion.loader import detect_language, load_manifest
from src.ingestion.normalize import contains_arabic, normalize_text
from src.rag.llm import invoke

OUT = ROOT / "eval" / "questions.jsonl"
REJECTED = ROOT / "eval" / "questions_rejected.jsonl"
PER_LANG = 20
# Répartition visée par langue de question : 6 monolingues + 7 + 7 cross-lingues.
TARGET_MIX = {"same": 6, "cross": 7}
SURPLUS = 1.35          # on génère ~35 % de plus pour compenser les rejets
PAUSE_S = 4.0           # reste sous ~15 requêtes/minute (quota gratuit)
LANG_NAMES = {"ar": "Arabic", "fr": "French", "en": "English"}

PROMPT = """You create evaluation data for a multilingual (Arabic/French/English) retrieval system.

Passage (language: {doc_lang_name}) from the Wikipedia article "{title}":
\"\"\"
{passage}
\"\"\"

Write ONE factual question answerable ONLY from this passage.
Rules:
- The question MUST be written in {q_lang_name}.
- It must be self-contained: explicitly name the subject ({title}, translated into {q_lang_name}) so it is understandable without the passage.
- Ask about a specific fact (date, number, name, place, property). No yes/no question.
- reference_answer: short answer in {q_lang_name} (max 15 words).
- evidence: ONE sentence copied EXACTLY, character for character, from the passage (in {doc_lang_name}), that contains the answer.

Return ONLY a JSON object: {{"question": "...", "reference_answer": "...", "evidence": "..."}}"""


def squash(text: str) -> str:
    """Forme canonique pour comparer des chaînes (normalisée, minuscules, sans ponctuation)."""
    text = normalize_text(text, None, arabic=True).lower()
    return re.sub(r"[\W_]+", " ", text).strip()


def plan_slots(seed: int = 42) -> list[dict]:
    """Planifie les emplacements (langue question, langue doc, sujet)."""
    rng = random.Random(seed)
    topics = sorted({d["topic_id"] for d in load_manifest()})
    slots = []
    for q_lang in LANGS:
        mix = [q_lang] * round(TARGET_MIX["same"] * SURPLUS)
        for other in (lang for lang in LANGS if lang != q_lang):
            mix += [other] * round(TARGET_MIX["cross"] * SURPLUS)
        order = topics * 3
        rng.shuffle(order)
        slots += [{"query_lang": q_lang, "target_doc_lang": d, "topic_id": t}
                  for d, t in zip(mix, order)]
    return slots


def pick_chunk(doc: dict, used: set, rng: random.Random) -> str:
    """Choisit un chunk suffisamment long et pas encore utilisé dans le document."""
    chunks = [c for c in chunk_text(doc["text"]) if len(c) >= 350 and c not in used]
    chunk = rng.choice(chunks or chunk_text(doc["text"]))
    used.add(chunk)
    return chunk


def parse_json(raw: str) -> dict | None:
    """Extrait le premier objet JSON de la réponse du LLM."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None


def question_lang_ok(question: str, q_lang: str) -> bool:
    """Vérifie que la question est bien rédigée dans la langue demandée."""
    if q_lang == "ar":
        return contains_arabic(question)
    return not contains_arabic(question) and detect_language(question) == q_lang


def verify(item: dict | None, doc: dict, q_lang: str) -> str | None:
    """Retourne None si l'item est valide, sinon la raison du rejet."""
    if not item or not all(item.get(k) for k in ("question", "reference_answer", "evidence")):
        return "json_invalide"
    if len(item["evidence"]) < 20:
        return "preuve_trop_courte"
    if squash(item["evidence"]) not in squash(doc["text"]):
        return "preuve_introuvable"
    if not question_lang_ok(item["question"], q_lang):
        return "mauvaise_langue"
    return None


def generate_item(slot: dict, doc: dict, used: set, rng: random.Random) -> tuple[dict | None, str | None]:
    """Génère et vérifie une question pour un emplacement."""
    passage = pick_chunk(doc, used, rng)
    prompt = PROMPT.format(doc_lang_name=LANG_NAMES[doc["lang"]], title=doc["title"],
                           passage=passage, q_lang_name=LANG_NAMES[slot["query_lang"]])
    item = parse_json(invoke(prompt, temperature=0.7))
    reason = verify(item, doc, slot["query_lang"])
    return ({**slot, **item} if item else dict(slot)), reason


def select_balanced(valid: list[dict]) -> list[dict]:
    """Garde 20 questions par langue en respectant au mieux la répartition 6/7/7."""
    selected = []
    for q_lang in LANGS:
        pool = [v for v in valid if v["query_lang"] == q_lang]
        quota = {d: TARGET_MIX["same"] if d == q_lang else TARGET_MIX["cross"] for d in LANGS}
        chosen = []
        for d in LANGS:
            chosen += [v for v in pool if v["target_doc_lang"] == d][:quota[d]]
        rest = [v for v in pool if v not in chosen]
        selected += (chosen + rest)[:PER_LANG]
    return selected


def main() -> None:
    """Génère, vérifie, sélectionne et sauvegarde le jeu de questions."""
    docs = {(d["topic_id"], d["lang"]): d for d in load_manifest()}
    rng, used, valid, rejected = random.Random(7), set(), [], []
    slots = plan_slots()
    for i, slot in enumerate(slots, 1):
        doc = docs[(slot["topic_id"], slot["target_doc_lang"])]
        item, reason = generate_item(slot, doc, used, rng)
        (rejected if reason else valid).append({**item, "reject_reason": reason} if reason else item)
        print(f"[{i}/{len(slots)}] {slot['query_lang']}->{slot['target_doc_lang']} "
              f"{slot['topic_id']}: {'OK' if not reason else 'REJET ' + reason}")
        time.sleep(PAUSE_S)

    final = select_balanced(valid)
    counters = {lang: 0 for lang in LANGS}
    with OUT.open("w", encoding="utf-8") as f:
        for q in final:
            counters[q["query_lang"]] += 1
            q = {"id": f"q_{q['query_lang']}_{counters[q['query_lang']]:02d}", **q}
            keys = ("id", "question", "query_lang", "topic_id", "target_doc_lang",
                    "reference_answer", "evidence")
            f.write(json.dumps({k: q[k] for k in keys}, ensure_ascii=False) + "\n")
    with REJECTED.open("w", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(valid)} valides, {len(rejected)} rejetées -> {len(final)} écrites dans {OUT}")


if __name__ == "__main__":
    main()
