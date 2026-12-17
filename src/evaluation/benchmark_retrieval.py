"""Benchmark du retrieval sur eval/questions.jsonl.

Systèmes comparés :
  (a) e5base_norm   : e5-base + normalisation arabe (configuration par défaut)
  (b) e5base_nonorm : e5-base sans normalisation arabe
  (c) e5small_norm  : e5-small + normalisation arabe
  (d) hybrid        : (a) + BM25, fusion RRF

Deux scénarios de recherche :
  - « open »     : aucune restriction de langue (on cherche dans tout le corpus) ;
  - « filtered » : filtre sur la langue du document visé (l'utilisateur choisit
                   la langue des documents, comme dans l'interface).
Trois définitions de pertinence :
  - « topic »    : le chunk appartient au bon sujet (topic_id) ;
  - « strict »   : bon sujet ET langue du document visé ;
  - « evidence » : le chunk contient le passage de preuve (niveau passage, le plus exigeant).

Sorties (eval/results/) : retrieval_summary.{json,csv}, retrieval_matrix.csv,
retrieval_per_question.csv, retrieval_heatmap*.png, retrieval_configs.png.

Usage : .venv\\Scripts\\python.exe -m src.evaluation.benchmark_retrieval
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")  # rendu sans écran
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import LANGS, ROOT
from src.evaluation.generate_questions import squash
from src.evaluation.metrics import aggregate
from src.retrieval.search import search

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"
K_MAX = 10
SYSTEMS = {  # nom affiché -> (configuration Qdrant, mode)
    "e5base_norm": ("e5base_norm", "dense"),
    "e5base_nonorm": ("e5base_nonorm", "dense"),
    "e5small_norm": ("e5small_norm", "dense"),
    "hybrid_e5base_norm_bm25": ("e5base_norm", "hybrid"),
}
DEFAULT_SYSTEM = "e5base_norm"
# Palette catégorielle de référence (ordre fixe) et texte.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT_2 = "#191919", "#666666"


def load_questions() -> list[dict]:
    """Charge les questions d'évaluation."""
    return [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]


def run_system(questions: list[dict], system: str) -> list[dict]:
    """Exécute toutes les questions pour un système et calcule la pertinence de chaque rang."""
    config, mode = SYSTEMS[system]
    rows = []
    for q in questions:
        evidence = squash(q["evidence"])
        for scenario, lang in (("open", None), ("filtered", q["target_doc_lang"])):
            hits = search(q["question"], config, K_MAX, lang, mode)
            rows.append({
                "system": system, "scenario": scenario, "id": q["id"],
                "query_lang": q["query_lang"], "target_doc_lang": q["target_doc_lang"],
                "rel_topic": [h["topic_id"] == q["topic_id"] for h in hits],
                "rel_strict": [h["topic_id"] == q["topic_id"] and h["lang"] == q["target_doc_lang"]
                               for h in hits],
                "rel_evidence": [evidence in squash(h["text"]) for h in hits],
                "top_doc_ids": [h["doc_id"] for h in hits],
            })
        print(f"  {system}: {q['id']} ok", end="\r")
    print()
    return rows


def summarize(rows: list[dict]) -> pd.DataFrame:
    """Tableau : système x scénario x pertinence -> Recall@k, MRR@10."""
    records = []
    for (system, scenario), group in pd.DataFrame(rows).groupby(["system", "scenario"], sort=False):
        for rel in ("topic", "strict", "evidence"):
            m = aggregate(list(group[f"rel_{rel}"]))
            records.append({"system": system, "scenario": scenario, "relevance": rel, **m})
    return pd.DataFrame(records)


def language_matrix(rows: list[dict], system: str, scenario: str, rel: str, metric: str) -> pd.DataFrame:
    """Matrice 3x3 (langue question x langue doc visé) pour une métrique."""
    df = pd.DataFrame([r for r in rows if r["system"] == system and r["scenario"] == scenario])
    mat = pd.DataFrame(index=list(LANGS), columns=list(LANGS), dtype=float)
    for ql in LANGS:
        for dl in LANGS:
            cell = df[(df.query_lang == ql) & (df.target_doc_lang == dl)]
            mat.loc[ql, dl] = aggregate(list(cell[f"rel_{rel}"]))[metric] if len(cell) else np.nan
    return mat


def counts_matrix(questions: list[dict]) -> pd.DataFrame:
    """Nombre de questions par cellule de la matrice."""
    mat = pd.DataFrame(0, index=list(LANGS), columns=list(LANGS))
    for q in questions:
        mat.loc[q["query_lang"], q["target_doc_lang"]] += 1
    return mat


def plot_heatmap(mat: pd.DataFrame, counts: pd.DataFrame, title: str, path) -> None:
    """Heatmap séquentielle (une teinte, clair -> foncé), valeur annotée dans chaque case."""
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(mat.values.astype(float), cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.2f}\n(n={counts.values[i, j]})", ha="center", va="center",
                    fontsize=10, color="white" if v > 0.6 else TEXT)
    ax.set_xticks(range(3), [f"doc {l}" for l in LANGS])
    ax.set_yticks(range(3), [f"question {l}" for l in LANGS])
    ax.set_xlabel("Langue du document visé", color=TEXT_2)
    ax.set_ylabel("Langue de la question", color=TEXT_2)
    ax.set_title(title, fontsize=11, color=TEXT)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_configs(summary: pd.DataFrame, path) -> None:
    """Barres groupées par système (scénario filtré) : niveau document (strict) et niveau passage (preuve)."""
    sub = summary[summary.scenario == "filtered"].set_index(["system", "relevance"])
    metrics = [("strict", "recall@1", "R@1 doc"), ("strict", "mrr@10", "MRR@10 doc"),
               ("evidence", "recall@1", "R@1 passage"), ("evidence", "recall@5", "R@5 passage"),
               ("evidence", "mrr@10", "MRR@10 passage")]
    systems = list(SYSTEMS)
    x = np.arange(len(metrics))
    width = 0.8 / len(systems)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, system in enumerate(systems):
        vals = [sub.loc[(system, rel), m] for rel, m, _ in metrics]
        bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width - 0.02,
                      color=SERIES_COLORS[i], label=system)
        ax.bar_label(bars, fmt="%.2f", fontsize=6.5, color=TEXT, padding=2)
    ax.set_xticks(x, [label for _, _, label in metrics])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", color=TEXT_2)
    ax.set_title("Comparaison des configurations (60 questions, filtre langue cible)", fontsize=10, color=TEXT)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_outputs(rows: list[dict], summary: pd.DataFrame, questions: list[dict]) -> None:
    """Écrit les fichiers JSON/CSV et les figures."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS / "retrieval_summary.csv", index=False, float_format="%.4f")
    counts = counts_matrix(questions)
    matrices = {}
    for system in SYSTEMS:
        for scenario, rel in (("filtered", "strict"), ("filtered", "evidence"),
                              ("open", "strict"), ("open", "topic")):
            for metric in ("recall@5", "mrr@10"):
                key = f"{system}|{scenario}|{rel}|{metric}"
                matrices[key] = language_matrix(rows, system, scenario, rel, metric).round(4).to_dict()
    flat = [{"key": k, "query_lang": ql, "doc_lang": dl, "value": v}
            for k, m in matrices.items() for dl, col in m.items() for ql, v in col.items()]
    pd.DataFrame(flat).to_csv(RESULTS / "retrieval_matrix.csv", index=False)
    per_q = pd.DataFrame(rows)
    per_q["first_rank_strict"] = per_q.rel_strict.apply(lambda r: r.index(True) + 1 if True in r else None)
    per_q["first_rank_topic"] = per_q.rel_topic.apply(lambda r: r.index(True) + 1 if True in r else None)
    per_q["first_rank_evidence"] = per_q.rel_evidence.apply(lambda r: r.index(True) + 1 if True in r else None)
    per_q.drop(columns=["rel_topic", "rel_strict", "rel_evidence"]).to_csv(RESULTS / "retrieval_per_question.csv", index=False)
    (RESULTS / "retrieval_summary.json").write_text(json.dumps({
        "n_questions": len(questions), "k_max": K_MAX, "systems": SYSTEMS,
        "summary": summary.to_dict(orient="records"), "matrices": matrices,
        "question_counts": counts.to_dict(),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_heatmap(language_matrix(rows, DEFAULT_SYSTEM, "filtered", "strict", "mrr@10"), counts,
                 "MRR@10 – e5-base + norm., filtre langue cible", RESULTS / "retrieval_heatmap_filtered_mrr.png")
    plot_heatmap(language_matrix(rows, DEFAULT_SYSTEM, "filtered", "evidence", "mrr@10"), counts,
                 "MRR@10 passage (preuve) – e5-base + norm., filtre", RESULTS / "retrieval_heatmap_filtered_evidence_mrr.png")
    plot_heatmap(language_matrix(rows, DEFAULT_SYSTEM, "open", "strict", "recall@5"), counts,
                 "Recall@5 strict – e5-base + norm., sans filtre", RESULTS / "retrieval_heatmap_open_strict_r5.png")
    plot_heatmap(language_matrix(rows, DEFAULT_SYSTEM, "open", "topic", "recall@1"), counts,
                 "Recall@1 (sujet) – e5-base + norm., sans filtre", RESULTS / "retrieval_heatmap_open_topic_r1.png")
    plot_configs(summary, RESULTS / "retrieval_configs.png")


def main() -> None:
    """Lance le benchmark complet et affiche le résumé."""
    questions = load_questions()
    print(f"{len(questions)} questions")
    rows = [r for system in SYSTEMS for r in run_system(questions, system)]
    summary = summarize(rows)
    save_outputs(rows, summary, questions)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
