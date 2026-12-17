# Arabic–French–English Document Assistant

Assistant documentaire **multilingue** (arabe, français, anglais) : on cherche des documents dans une langue et on pose des questions dans une autre. Par exemple, une question en arabe reçoit une réponse **en arabe**, construite à partir d'articles **français**, avec des **citations** cliquables vers les sources.

Projet de fin de module *AI Engineering* (TEK-UP, ING-5-J-SDIAF-b) par Omar Ghannem, Oumaima Ghannem et Wala Mhatli.

| Fonctionnalité | Implémentation |
|---|---|
| Gestion documentaire | ingestion `.txt`/`.pdf` avec métadonnées, mises à jour sans doublons (hash SHA-256), chunking ~800/150 |
| Retrieval | embeddings `multilingual-e5-base` (préfixes `query:`/`passage:`), Qdrant local, filtre de langue, hybride BM25 + RRF |
| RAG | graphe **LangGraph** : détection de langue → recherche → génération Gemini avec citations `[n]` |
| Tool calling / MCP | serveur **FastMCP** (stdio) à 5 outils + client agent LangGraph (`langchain-mcp-adapters`) |
| Benchmark | Recall@1/3/5/10, MRR@10, matrice 3×3 des langues, 4 configurations ; faithfulness, pertinence, citations et langue (LLM-as-judge) |
| Interface | **Streamlit** avec affichage RTL pour l'arabe, filtre de langue et sources cliquables |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        W[API Wikipédia<br/>langlinks + extracts] --> R[data/raw/ar,fr,en<br/>manifest.jsonl]
        U[Fichier .txt / .pdf] --> L
        R --> L[loader<br/>langdetect + métadonnées]
        L --> N[normalisation<br/>arabe / latine]
        N --> C[chunking<br/>800 / 150]
        C --> H{hash du contenu<br/>new / updated / unchanged}
        H --> E[e5 'passage: '] --> Q[(Qdrant local<br/>1 collection / config)]
    end
    subgraph RAG [Graphe LangGraph]
        D[detect_language] --> S[retrieve<br/>e5 'query: ' + filtre langue]
        S -->|passages| G[generate<br/>Gemini + citations]
        S -->|aucun| X[no_context<br/>« je ne sais pas »]
    end
    Q --> S
    UI[Streamlit<br/>RTL, filtre langue] --> D
    MCP[Serveur MCP stdio<br/>5 outils] --> D
    MCP --> H
    AG[Agent LangGraph<br/>client_demo.py] -->|tool calls| MCP
```

## Installation

Prérequis : Windows/Linux/macOS, Python 3.11+, pas de GPU nécessaire.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # puis renseigner GOOGLE_API_KEY et LLM_MODEL
```

Variables de `.env` :
- `GOOGLE_API_KEY` : clé Gemini (Google AI Studio) ;
- `LLM_MODEL` : modèle Gemini principal ;
- `LLM_FALLBACK_MODEL` (optionnel, `gemini-3.5-flash-lite` par défaut) : utilisé automatiquement si le modèle principal ne répond pas.

## Commandes, étape par étape

Toutes les commandes se lancent depuis la racine du dépôt.

```powershell
# 1. Corpus : 12 sujets x 3 langues depuis Wikipédia (déjà versionné dans data/raw)
.venv\Scripts\python.exe -m src.ingestion.download_corpus

# 2-3. Ingestion incrémentale dans Qdrant (config par défaut, ou --all pour les 3 configs)
.venv\Scripts\python.exe -m src.ingestion.pipeline --all
#      ajouter / mettre à jour un fichier
.venv\Scripts\python.exe -m src.ingestion.pipeline --file data\demo\ribat_monastir_fr.txt

#      tester la recherche (question arabe, documents français)
.venv\Scripts\python.exe -m src.retrieval.search "متى تأسست مدينة القيروان؟" --lang fr

# 4. Jeu d'évaluation (60 questions vérifiées, déjà versionné dans eval/)
.venv\Scripts\python.exe -m src.evaluation.generate_questions

# 5. Benchmark du retrieval -> eval/results/retrieval_*
.venv\Scripts\python.exe -m src.evaluation.benchmark_retrieval

# 6. Question -> réponse citée (graphe LangGraph)
.venv\Scripts\python.exe -m src.rag.graph "Quand Kairouan a-t-elle été fondée ?" --lang ar

# 7. Évaluation de la génération -> eval/results/generation_*
.venv\Scripts\python.exe -m src.evaluation.evaluate_generation          # --n 30 pour un sous-ensemble

# 8. Serveur MCP (stdio) et client de démonstration (agent LangGraph)
.venv\Scripts\python.exe -m src.mcp_server.server
.venv\Scripts\python.exe -m src.mcp_server.client_demo

# 9. Interface web
.venv\Scripts\streamlit.exe run app/streamlit_app.py

# 10. Tests
.venv\Scripts\python.exe -m pytest -q
```

> **Attention :** Qdrant en mode local verrouille le dossier `qdrant_storage/`, donc un seul processus peut l'ouvrir à la fois. Fermez Streamlit avant de lancer le client MCP ou un benchmark, et inversement.

### Utiliser le serveur MCP depuis un autre client (ex. Claude Desktop)

```json
{
  "mcpServers": {
    "doc-assistant": {
      "command": "C:\\chemin\\vers\\multilingual-doc-assistant\\.venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server.server"],
      "cwd": "C:\\chemin\\vers\\multilingual-doc-assistant"
    }
  }
}
```

Outils exposés : `detect_language`, `ingest_document`, `search_by_language`, `answer_with_citations` et `list_documents`.

## Résultats principaux

Corpus : 36 articles, 1 147 chunks. Évaluation : 60 questions (20 AR, 20 FR, 20 EN ; 42 cross-lingues). Tous les chiffres viennent de `eval/results/`.

**Retrieval** (scénario « filtre sur la langue du document visé ») :

| Configuration | R@1 doc | MRR@10 doc | R@1 passage | R@5 passage | MRR@10 passage |
|---|---|---|---|---|---|
| (a) e5-base + normalisation | 0.867 | 0.906 | **0.567** | 0.783 | **0.679** |
| (b) e5-base sans normalisation | **0.900** | **0.936** | 0.550 | **0.867** | 0.674 |
| (c) e5-small + normalisation | 0.883 | 0.924 | 0.517 | 0.783 | 0.618 |
| (d) hybride (a) + BM25 (RRF) | 0.817 | 0.852 | 0.483 | 0.650 | 0.552 |

*doc* = bon sujet dans la langue visée ; *passage* = le chunk contient la preuve.

Sans filtre de langue, le bon **sujet** est trouvé en premier dans 96,7 % des cas (R@1), mais le document dans la langue *visée* ne l'est que dans 33 % des cas : **92 %** des premiers résultats sont dans la langue de la question (biais de langue des embeddings). D'où l'intérêt du filtre de langue.

![Comparaison des configurations](eval/results/retrieval_configs.png)
![Matrice 3x3](eval/results/retrieval_heatmap_filtered_evidence_mrr.png)

**Génération** : 60 questions (toutes), filtre sur la langue du document visé, k = 5. Le générateur et le juge sont `gemini-3.5-flash-lite`.

| Métrique | Global | Monolingue (18) | Cross-lingue (42) |
|---|---|---|---|
| Faithfulness (juge LLM) | 1.000 | 1.000 | 1.000 |
| Pertinence de la réponse | 0.838 | 0.944 | 0.792 |
| Exactitude vs référence | 0.833 | 0.944 | 0.786 |
| Réponses citées (hors abstentions) | 0.882 | 1.000 | 0.824 |
| Validité des numéros de citation | 1.000 | 1.000 | 1.000 |
| Précision des citations (bon sujet) | 0.989 | 0.971 | 1.000 |
| Evidence hit (un passage cité contient la preuve) | 0.700 | 0.889 | 0.619 |
| Respect de la langue de réponse | 0.983 | 1.000 | 0.976 |
| Abstentions (« je ne sais pas ») | 0.150 | 0.056 | 0.190 |

Les 9 abstentions correspondent toutes à des cas où le passage de preuve n'avait pas été récupéré : le système dit « je ne sais pas » au lieu d'halluciner. Une faithfulness de 1,0 reflète aussi l'indulgence d'un juge LLM (voir limites dans le rapport).

![Génération](eval/results/generation_metrics.png)

## Structure du dépôt

```
app/streamlit_app.py          interface web
data/raw/{ar,fr,en}/          corpus Wikipédia + manifest.jsonl
data/demo/                    document de démonstration pour l'ingestion
src/config.py                 configuration centrale
src/ingestion/                téléchargement, normalisation, chunking, loader, pipeline
src/retrieval/                embeddings e5, Qdrant, recherche dense/hybride
src/rag/                      wrapper Gemini, graphe LangGraph
src/mcp_server/               serveur MCP + client de démonstration
src/evaluation/               questions, métriques, benchmarks
eval/                         questions.jsonl + results/ (JSON, CSV, PNG)
tests/                        tests pytest
docs/                         explications, rapport technique, scénario de démo
```

## Documentation

- [docs/explications.md](docs/explications.md) : explication de chaque bloc et questions probables du jury ;
- [docs/rapport_technique.md](docs/rapport_technique.md) : rapport technique complet ;
- [docs/demo.md](docs/demo.md) : scénario de démonstration (5 à 7 minutes).
