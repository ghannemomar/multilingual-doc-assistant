"""Évaluation de la génération (RAG complet) sur le jeu de questions.

Pour chaque question, on exécute le graphe RAG avec le filtre sur la langue
du document visé (le contexte est donc souvent dans une AUTRE langue que la
question : c'est le cas cross-lingue qu'on veut mesurer). Puis on mesure :

- faithfulness (LLM-as-judge) : part des affirmations de la réponse
  soutenues par les passages fournis (0 à 1) ;
- answer relevance (LLM-as-judge) : la réponse traite-t-elle la question ? (1-5 -> 0-1) ;
- correctness (LLM-as-judge) : accord avec la réponse de référence (0/1) ;
- citations : présence, validité des numéros, précision (source citée du
  bon sujet), et « evidence hit » (un passage cité contient la preuve) ;
- respect de la langue : la réponse est-elle dans la langue de la question ?
- taux d'abstention (« je ne sais pas »).

Usage :
    .venv\\Scripts\\python.exe -m src.evaluation.evaluate_generation            # 60 questions
    .venv\\Scripts\\python.exe -m src.evaluation.evaluate_generation --n 30     # sous-ensemble équilibré
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import LANGS, ROOT
from src.evaluation.generate_questions import parse_json, squash
from src.rag import llm
from src.rag.graph import DONT_KNOW, answer_question, detect_query_language, format_context

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"
PAUSE_S = 4.0
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2 = "#191919", "#666666"

JUDGE_PROMPT = """You are a strict evaluator of a retrieval-augmented question answering system.
The sources may be in a different language than the question and the answer; judge meaning, not language.

Question: {question}
Reference answer: {reference}

Sources given to the system:
{context}

System answer:
{answer}

Evaluate:
- faithfulness: fraction (0.0 to 1.0) of the factual claims in the system answer that are supported by the sources. If the answer only says it does not know, use 1.0.
- relevance: integer 1-5, how directly the answer addresses the question (1 = off-topic or refusal, 5 = fully answers).
- correct: 1 if the system answer is consistent with the reference answer, else 0.

Return ONLY JSON: {{"faithfulness": <float>, "relevance": <int>, "correct": <0 or 1>, "reason": "<short>"}}"""


def load_questions(n: int) -> list[dict]:
    """Charge les questions ; si n > 0, prend un sous-ensemble équilibré (langue question x langue doc)."""
    qs = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if n <= 0 or n >= len(qs):
        return qs
    cells = {}
    for q in qs:
        cells.setdefault((q["query_lang"], q["target_doc_lang"]), []).append(q)
    picked, i = [], 0
    while len(picked) < n:  # tirage tourniquet entre les 9 cellules
        for cell in cells.values():
            if i < len(cell) and len(picked) < n:
                picked.append(cell[i])
        i += 1
    return picked


def is_abstention(answer: str) -> bool:
    """Vrai si la réponse est un « je ne sais pas »."""
    a = answer.strip().lower()
    return any(dk.lower().rstrip(".") in a for dk in DONT_KNOW.values()) and len(a) < 60


def answer_language_ok(answer: str, query_lang: str) -> float:
    """La réponse est-elle dans la langue de la question ?

    Pour une abstention, langdetect est peu fiable sur une phrase aussi courte
    (« Je ne sais pas. » est souvent classé 'en') : on vérifie alors que la
    formule utilisée est celle de la langue de la question.
    """
    if is_abstention(answer):
        return float(DONT_KNOW[query_lang].lower().rstrip(".") in answer.lower())
    return float(detect_query_language(answer) == query_lang)


def citation_metrics(state: dict, q: dict) -> dict:
    """Métriques de citation calculées sans LLM."""
    import re
    raw = [int(n) for n in re.findall(r"\[(\d+)\]", state["answer"])]
    cits = state["citations"]
    passages = {i: p for i, p in enumerate(state["passages"], 1)}
    ev = squash(q["evidence"])
    return {
        "has_citation": float(bool(raw)),
        "citation_validity": (sum(1 for n in raw if n in passages) / len(raw)) if raw else np.nan,
        "citation_precision": (sum(c["topic_id"] == q["topic_id"] for c in cits) / len(cits)) if cits else np.nan,
        "evidence_hit": float(any(ev in squash(passages[c["n"]]["text"]) for c in cits)) if cits else 0.0,
        "evidence_retrieved": float(any(ev in squash(p["text"]) for p in state["passages"])),
    }


def judge(q: dict, state: dict) -> dict:
    """Appelle le LLM juge ; renvoie faithfulness, relevance (0-1) et correct."""
    raw = llm.invoke(JUDGE_PROMPT.format(question=q["question"], reference=q["reference_answer"],
                                         context=format_context(state["passages"]),
                                         answer=state["answer"]))
    data = parse_json(raw) or {}
    rel = data.get("relevance")
    return {
        "faithfulness": float(data["faithfulness"]) if "faithfulness" in data else np.nan,
        "relevance": (float(rel) - 1) / 4 if rel is not None else np.nan,
        "correct": float(data["correct"]) if "correct" in data else np.nan,
        "judge_reason": data.get("reason", ""),
    }


def evaluate_one(q: dict) -> dict:
    """RAG + jugement pour une question."""
    state = answer_question(q["question"], lang_filter=q["target_doc_lang"], k=5)
    time.sleep(PAUSE_S)
    answer_lang = detect_query_language(state["answer"])
    row = {
        "id": q["id"], "query_lang": q["query_lang"], "target_doc_lang": q["target_doc_lang"],
        "question": q["question"], "answer": state["answer"], "model": state.get("model", ""),
        "answer_lang": answer_lang, "language_ok": answer_language_ok(state["answer"], q["query_lang"]),
        "abstained": float(is_abstention(state["answer"])),
        "cited_sources": "; ".join(f"[{c['n']}] {c['doc_id']}#{c['position']}" for c in state["citations"]),
        **citation_metrics(state, q),
    }
    row.update(judge(q, state))
    time.sleep(PAUSE_S)
    return row


METRICS = ["faithfulness", "relevance", "correct", "has_citation", "cited_if_answered",
           "citation_validity", "citation_precision", "evidence_hit", "evidence_retrieved",
           "language_ok", "abstained"]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Moyennes globales et par langue de question / type (mono vs cross)."""
    df = df.assign(cited_if_answered=np.where(df.abstained > 0, np.nan, df.has_citation))
    df = df.assign(pair=np.where(df.query_lang == df.target_doc_lang, "monolingue", "cross-lingue"))
    parts = [df[METRICS].mean().to_frame("all").T]
    parts += [df[df.query_lang == l][METRICS].mean().to_frame(f"question_{l}").T for l in LANGS]
    parts += [df[df.pair == p][METRICS].mean().to_frame(p).T for p in ("monolingue", "cross-lingue")]
    out = pd.concat(parts)
    out["n"] = [len(df)] + [int((df.query_lang == l).sum()) for l in LANGS] + \
               [int((df.pair == p).sum()) for p in ("monolingue", "cross-lingue")]
    return out


def plot(summary: pd.DataFrame, path) -> None:
    """Barres groupées des principales métriques par langue de question."""
    metrics = ["faithfulness", "relevance", "correct", "evidence_hit", "language_ok"]
    groups = [f"question_{l}" for l in LANGS]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, g in enumerate(groups):
        bars = ax.bar(x + (i - 1) * width, summary.loc[g, metrics].values, width - 0.02,
                      color=SERIES_COLORS[i], label=f"questions {LANGS[i]} (n={summary.loc[g, 'n']})")
        ax.bar_label(bars, fmt="%.2f", fontsize=7, color=TEXT, padding=2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score moyen", color=TEXT_2)
    ax.set_title("Évaluation de la génération par langue de question", fontsize=10, color=TEXT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Évalue les questions, sauvegarde CSV/JSON/PNG."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=0, help="taille du sous-ensemble équilibré (0 = tout)")
    parser.add_argument("--rescore", action="store_true",
                        help="recalcule les métriques sans LLM à partir du CSV existant (pas de nouvel appel)")
    args = parser.parse_args()
    if args.rescore:
        rescore()
        return
    questions = load_questions(args.n)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, q in enumerate(questions, 1):
        try:
            rows.append(evaluate_one(q))
        except Exception as exc:  # quota épuisé : on garde ce qui a été évalué
            print(f"Arrêt à la question {i} ({type(exc).__name__}) : résultats partiels sauvegardés.")
            break
        r = rows[-1]
        print(f"[{i}/{len(questions)}] {q['id']} faith={r['faithfulness']} rel={r['relevance']} "
              f"lang_ok={r['language_ok']} ev_hit={r['evidence_hit']}")
    save(pd.DataFrame(rows), len(questions))


def rescore() -> None:
    """Recalcule les métriques déterministes (langue) à partir des réponses déjà générées."""
    df = pd.read_csv(RESULTS / "generation_per_question.csv")
    df["language_ok"] = [answer_language_ok(a, ql) for a, ql in zip(df.answer, df.query_lang)]
    meta = json.loads((RESULTS / "generation_summary.json").read_text(encoding="utf-8"))
    save(df, meta["n_requested"])


def save(df: pd.DataFrame, n_requested: int) -> None:
    """Sauvegarde CSV, JSON et figure."""
    df.to_csv(RESULTS / "generation_per_question.csv", index=False, encoding="utf-8")
    summary = summarize(df)
    summary.to_csv(RESULTS / "generation_summary.csv", float_format="%.4f")
    (RESULTS / "generation_summary.json").write_text(json.dumps({
        "n_evaluated": len(df), "n_requested": n_requested, "retrieval_k": 5,
        "setting": "filtre sur la langue du document visé, config e5base_norm (dense)",
        "models_used": sorted(df["model"].unique().tolist()),
        "summary": summary.round(4).to_dict(orient="index"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(summary, RESULTS / "generation_metrics.png")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
