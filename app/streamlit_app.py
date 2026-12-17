"""Interface web Streamlit de l'assistant documentaire AR / FR / EN.

Onglets :
- Question / réponse : RAG avec citations cliquables (graphe LangGraph) ;
- Recherche          : recherche sémantique seule, filtre par langue ;
- Ajouter un document: ingestion d'un .txt / .pdf (mise à jour sans doublons) ;
- Benchmark          : résultats de l'évaluation (eval/results).
Le texte arabe est affiché de droite à gauche (dir="rtl").

Lancement : .venv\\Scripts\\streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # permet « import src... » quand Streamlit lance ce fichier

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import CONFIGS, DEFAULT_CONFIG  # noqa: E402
from src.ingestion.loader import load_file  # noqa: E402
from src.ingestion.normalize import contains_arabic  # noqa: E402
from src.ingestion.pipeline import ingest_document  # noqa: E402
from src.rag.graph import answer_question  # noqa: E402
from src.retrieval import vectorstore as vs  # noqa: E402
from src.retrieval.embedder import get_model  # noqa: E402
from src.retrieval.search import search  # noqa: E402

RESULTS = ROOT / "eval" / "results"
LANG_LABELS = {"Toutes": None, "العربية (ar)": "ar", "Français (fr)": "fr", "English (en)": "en"}
FLAGS = {"ar": "AR", "fr": "FR", "en": "EN"}
EXAMPLES = [
    "متى تأسست مدينة القيروان؟",
    "Quelle est la capacité de l'amphithéâtre d'El Jem ?",
    "What is the main ingredient of couscous?",
]

st.set_page_config(page_title="Assistant documentaire AR/FR/EN", layout="wide")
st.markdown("""
<style>
.rtl {direction: rtl; text-align: right; font-size: 1.1rem; line-height: 1.9;
      font-family: "Noto Naskh Arabic", "Amiri", "Segoe UI", Tahoma, sans-serif;}
.ltr {direction: ltr; text-align: left;}
.passage {border-left: 3px solid #257de0; padding: 0.4rem 0.8rem; margin: 0.3rem 0;
          background: rgba(37,125,224,0.05); border-radius: 4px;}
.passage.rtl {border-left: none; border-right: 3px solid #257de0;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def warm_up(config: str):
    """Charge une seule fois le modèle d'embeddings (et ouvre Qdrant)."""
    get_model(CONFIGS[config]["model"])
    return vs.count(config)


def direction(text: str) -> str:
    """Classe CSS selon le sens d'écriture du texte."""
    return "rtl" if contains_arabic(text) and sum("\u0600" <= c <= "\u06FF" for c in text) > len(text) * 0.3 else "ltr"


def render_text(text: str, extra_class: str = "") -> None:
    """Affiche un texte (échappé) avec le bon sens d'écriture."""
    body = html.escape(text).replace("\n", "<br>")
    st.markdown(f'<div class="{direction(text)} {extra_class}">{body}</div>', unsafe_allow_html=True)


def link_citations(answer: str, passages: list[dict]) -> str:
    """Transforme les [n] de la réponse en liens HTML vers la source."""
    def repl(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= len(passages):
            url = html.escape(passages[n - 1]["source_url"])
            return f'<a href="{url}" target="_blank"><sup>[{n}]</sup></a>'
        return m.group(0)
    return re.sub(r"\[(\d+)\]", repl, html.escape(answer))


def render_passage(i: int, p: dict) -> None:
    """Affiche un passage récupéré avec ses métadonnées."""
    st.markdown(f"**[{i}] {p['title']}** · `{FLAGS.get(p['lang'], p['lang'])}` · "
                f"score {p['score']:.3f} · chunk {p['position']} · [source]({p['source_url']})")
    render_text(p["text"], "passage" + (" rtl" if direction(p["text"]) == "rtl" else ""))


def sidebar() -> dict:
    """Paramètres communs dans la barre latérale."""
    st.sidebar.header("Paramètres")
    lang_label = st.sidebar.selectbox("Langue des documents", list(LANG_LABELS))
    k = st.sidebar.slider("Nombre de passages (k)", 1, 10, 5)
    mode = st.sidebar.radio("Recherche", ["dense", "hybrid"],
                            help="hybrid = e5 + BM25 fusionnés (RRF)")
    st.sidebar.caption(f"Index : {warm_up(DEFAULT_CONFIG)} chunks · modèle {CONFIGS[DEFAULT_CONFIG]['model']}")
    return {"lang": LANG_LABELS[lang_label], "k": k, "mode": mode}


def tab_qa(params: dict) -> None:
    """Onglet question / réponse avec citations."""
    st.caption("Posez une question en arabe, français ou anglais ; la réponse est donnée dans la "
               "langue de la question, avec citations vers les documents (éventuellement dans une autre langue).")
    example = st.selectbox("Exemples", [""] + EXAMPLES)
    question = st.text_area("Question", value=example, height=80)
    if question.strip():
        render_text(question)  # aperçu dans le bon sens d'écriture (RTL pour l'arabe)
    if st.button("Répondre", type="primary") and question.strip():
        with st.spinner("Recherche et génération..."):
            state = answer_question(question, params["lang"], params["k"], DEFAULT_CONFIG, params["mode"])
        st.subheader("Réponse")
        cls = direction(state["answer"])
        st.markdown(f'<div class="{cls}">{link_citations(state["answer"], state["passages"])}</div>',
                    unsafe_allow_html=True)
        st.caption(f"Langue détectée : {state['query_lang']} · filtre documents : {params['lang'] or 'aucun'}")
        if state["citations"]:
            st.subheader("Sources citées")
            for c in state["citations"]:
                st.markdown(f"- **[{c['n']}]** [{c['title']}]({c['source_url']}) "
                            f"· `{FLAGS.get(c['lang'], c['lang'])}` · chunk {c['position']}")
        with st.expander(f"Passages récupérés ({len(state['passages'])})"):
            for i, p in enumerate(state["passages"], 1):
                render_passage(i, p)


def tab_search(params: dict) -> None:
    """Onglet recherche seule."""
    query = st.text_input("Requête (n'importe quelle langue)", "مدرج الجم")
    if query.strip():
        for i, hit in enumerate(search(query, DEFAULT_CONFIG, params["k"], params["lang"], params["mode"]), 1):
            render_passage(i, hit)


def tab_ingest() -> None:
    """Onglet d'ajout / mise à jour d'un document."""
    st.caption("Ré-ingérer un document identique ne fait rien ; un document modifié remplace "
               "ses anciens chunks (détection par hash du contenu).")
    up = st.file_uploader("Fichier .txt ou .pdf", type=["txt", "pdf"])
    title = st.text_input("Titre (optionnel)")
    lang = st.selectbox("Langue (auto si vide)", ["", "ar", "fr", "en"])
    url = st.text_input("URL source (optionnel)")
    if up and st.button("Ingérer"):
        suffix = Path(up.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix=Path(up.name).stem + "_") as tmp:
            tmp.write(up.getvalue())
        doc = load_file(tmp.name, lang or None, title or Path(up.name).stem, url or None,
                        topic_id=re.sub(r"[^a-z0-9]+", "_", Path(up.name).stem.lower()))
        with st.spinner("Ingestion..."):
            res = ingest_document(doc, DEFAULT_CONFIG)
        st.success(f"{res['doc_id']} : {res['status']} ({res['n_chunks']} chunks, langue {doc['lang']})")
    with st.expander("Documents indexés"):
        chunks = vs.all_chunks(DEFAULT_CONFIG)
        df = pd.DataFrame(chunks)[["doc_id", "title", "lang", "source_url"]]
        st.dataframe(df.value_counts().reset_index(name="chunks"), width="stretch")


def tab_benchmark() -> None:
    """Onglet résultats de l'évaluation."""
    summary = RESULTS / "retrieval_summary.csv"
    if not summary.exists():
        st.info("Lancez d'abord : python -m src.evaluation.benchmark_retrieval")
        return
    st.subheader("Retrieval")
    st.dataframe(pd.read_csv(summary).round(3), width="stretch")
    cols = st.columns(2)
    for col, img in zip(cols * 2, sorted(RESULTS.glob("retrieval_*.png"))):
        col.image(str(img), caption=img.name)
    gen = RESULTS / "generation_summary.csv"
    if gen.exists():
        st.subheader("Génération")
        meta = json.loads((RESULTS / "generation_summary.json").read_text(encoding="utf-8"))
        st.caption(f"{meta['n_evaluated']} questions évaluées · {meta['setting']}")
        st.dataframe(pd.read_csv(gen, index_col=0).round(3), width="stretch")
        st.image(str(RESULTS / "generation_metrics.png"))


def main() -> None:
    """Mise en page principale."""
    st.title("Assistant documentaire multilingue · عربي · Français · English")
    params = sidebar()
    qa, srch, ing, bench = st.tabs(["Question / réponse", "Recherche", "Ajouter un document", "Benchmark"])
    with qa:
        tab_qa(params)
    with srch:
        tab_search(params)
    with ing:
        tab_ingest()
    with bench:
        tab_benchmark()


main()
