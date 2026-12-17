r"""Pipeline RAG sous forme de graphe LangGraph.

    START -> detect_language -> retrieve --(passages ?)--> generate -> END
                                         \--(aucun)----> no_context -> END

- detect_language : langue de la question (ar/fr/en) = langue de la réponse ;
- retrieve        : recherche e5 + Qdrant, filtre optionnel sur la langue des documents ;
- generate        : Gemini répond UNIQUEMENT à partir des passages numérotés,
                    cite chaque affirmation avec [n], ou dit « je ne sais pas » ;
- no_context      : réponse « je ne sais pas » sans appeler le LLM.

Usage : .venv\\Scripts\\python.exe -m src.rag.graph "Quand Carthage a-t-elle été fondée ?" --lang ar
"""
from __future__ import annotations

import argparse
import re
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from src.config import DEFAULT_CONFIG
from src.ingestion.loader import detect_language
from src.ingestion.normalize import contains_arabic
from src.rag import llm
from src.retrieval.search import search

LANG_NAMES = {"ar": "Arabic", "fr": "French", "en": "English"}
DONT_KNOW = {"ar": "لا أعرف.", "fr": "Je ne sais pas.", "en": "I don't know."}

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a multilingual document assistant (Arabic, French, English).\n"
     "Answer the user's question using ONLY the numbered sources below. Sources may be in "
     "a different language than the question: translate the facts faithfully.\n"
     "Rules:\n"
     "1. Write the whole answer in {answer_lang}.\n"
     "2. Every sentence that states a fact must end with the citation(s) of the supporting "
     "source(s), e.g. [1] or [2][3]. Never cite a source that does not support the sentence.\n"
     "3. Be concise (1 to 4 sentences).\n"
     "4. If the sources do not contain the answer, reply exactly: \"{dont_know}\" and nothing else."),
    ("human", "Sources:\n{context}\n\nQuestion: {question}"),
])


class RAGState(TypedDict, total=False):
    """État partagé entre les nœuds du graphe."""
    question: str
    lang_filter: str | None     # langue des documents (None = toutes)
    k: int
    config: str
    mode: str                   # 'dense' ou 'hybrid'
    query_lang: str
    passages: list[dict]
    answer: str
    citations: list[dict]
    model: str


def detect_query_language(text: str) -> str:
    """Langue de la question (l'arabe est détecté par son alphabet, plus fiable)."""
    return "ar" if contains_arabic(text) else detect_language(text)


def node_detect_language(state: RAGState) -> RAGState:
    """Nœud 1 : détection de la langue de la question."""
    return {"query_lang": detect_query_language(state["question"])}


def node_retrieve(state: RAGState) -> RAGState:
    """Nœud 2 : recherche des passages (avec filtre de langue optionnel)."""
    passages = search(state["question"], state.get("config", DEFAULT_CONFIG), state.get("k", 5),
                      state.get("lang_filter"), state.get("mode", "dense"))
    return {"passages": passages}


def format_context(passages: list[dict]) -> str:
    """Numérote les passages : [n] (titre, langue, URL) + texte original."""
    return "\n\n".join(
        f"[{i}] ({p['title']} | {p['lang']} | {p['source_url']})\n{p['text']}"
        for i, p in enumerate(passages, 1))


def extract_citations(answer: str, passages: list[dict]) -> list[dict]:
    """Liste des sources effectivement citées dans la réponse (numéros valides uniquement)."""
    numbers = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    return [{"n": n, "title": passages[n - 1]["title"], "lang": passages[n - 1]["lang"],
             "source_url": passages[n - 1]["source_url"], "doc_id": passages[n - 1]["doc_id"],
             "topic_id": passages[n - 1]["topic_id"], "position": passages[n - 1]["position"]}
            for n in numbers if 1 <= n <= len(passages)]


def node_generate(state: RAGState) -> RAGState:
    """Nœud 3 : génération de la réponse citée dans la langue de la question."""
    lang = state["query_lang"]
    messages = PROMPT.format_messages(answer_lang=LANG_NAMES[lang], dont_know=DONT_KNOW[lang],
                                      context=format_context(state["passages"]),
                                      question=state["question"])
    answer = llm.invoke(messages).strip()
    return {"answer": answer, "citations": extract_citations(answer, state["passages"]),
            "model": llm.active_model()}


def node_no_context(state: RAGState) -> RAGState:
    """Nœud alternatif : aucun passage trouvé -> « je ne sais pas »."""
    return {"answer": DONT_KNOW[state["query_lang"]], "citations": [], "model": "none"}


def route_after_retrieve(state: RAGState) -> str:
    """Arête conditionnelle : génère seulement s'il y a des passages."""
    return "generate" if state.get("passages") else "no_context"


def build_graph():
    """Construit et compile le graphe LangGraph."""
    graph = StateGraph(RAGState)
    graph.add_node("detect_language", node_detect_language)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("generate", node_generate)
    graph.add_node("no_context", node_no_context)
    graph.add_edge(START, "detect_language")
    graph.add_edge("detect_language", "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve, ["generate", "no_context"])
    graph.add_edge("generate", END)
    graph.add_edge("no_context", END)
    return graph.compile()


_GRAPH = None


def answer_question(question: str, lang_filter: str | None = None, k: int = 5,
                    config: str = DEFAULT_CONFIG, mode: str = "dense") -> RAGState:
    """API simple : exécute le graphe et retourne l'état final."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    return _GRAPH.invoke({"question": question, "lang_filter": lang_filter, "k": k,
                          "config": config, "mode": mode})


def main() -> None:
    """Interface en ligne de commande."""
    parser = argparse.ArgumentParser(description="Question -> réponse citée")
    parser.add_argument("question")
    parser.add_argument("--lang", choices=["ar", "fr", "en"], help="langue des documents")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    state = answer_question(args.question, args.lang, args.k)
    print(f"Langue de la question : {state['query_lang']}\n\n{state['answer']}\n\nSources :")
    for c in state["citations"]:
        print(f"  [{c['n']}] {c['title']} ({c['lang']}) - {c['source_url']}")


if __name__ == "__main__":
    main()
