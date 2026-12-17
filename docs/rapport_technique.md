<div align="center">

# TEK-UP

### Module : AI Engineering
### Classe : ING-5-J-SDIAF-b

---

# Rapport technique

## Arabic–French–English Document Assistant
### Recherche documentaire et questions-réponses cross-lingues avec RAG, LangGraph et MCP

---

**Membres du groupe**
Omar Ghannem · Oumaima Ghannem · Wala Mhatli

Année universitaire 2026–2027

Dépôt : https://github.com/ghannemomar/multilingual-doc-assistant

</div>

---

## Table des matières

1. Introduction
2. Objectifs
3. Données
4. Architecture
5. Ingestion et métadonnées
6. Retrieval
7. Génération et citations
8. Serveur MCP et tool calling
9. Interface web
10. Méthodologie d'évaluation
11. Résultats
12. Analyse
13. Limites
14. Perspectives
15. Conclusion
- Annexe : reproduction des résultats

---

## 1. Introduction

En Tunisie et au Maghreb, l'information circule en trois langues : l'arabe, le français et l'anglais. Un même sujet (un monument, un plat, une ville) est documenté différemment dans chaque langue, et un utilisateur qui ne maîtrise pas l'une d'elles n'a pas accès à une partie de l'information. Les moteurs de recherche classiques, fondés sur la correspondance de mots, échouent lorsque la question et le document ne sont pas dans la même langue.

Ce projet réalise un **assistant documentaire cross-lingue** : l'utilisateur pose une question dans une langue (par exemple en arabe), le système retrouve les passages pertinents dans des documents d'une autre langue (par exemple en français) et génère une réponse **dans la langue de la question**, en **citant** précisément ses sources. Il combine des embeddings multilingues, une base vectorielle, un LLM (Gemini), un pipeline orchestré par **LangGraph**, un serveur **MCP** pour l'interopérabilité avec des agents, et une interface **Streamlit**. Un benchmark complet mesure la qualité de la recherche et de la génération.

## 2. Objectifs

| Exigence | Réalisation |
|---|---|
| Gestion documentaire : ingestion, métadonnées, mises à jour, RAG, citations | pipeline `.txt`/`.pdf`, 8 champs de métadonnées par chunk, mises à jour par hash SHA-256 sans doublons, citations `[n]` → (titre, langue, URL) |
| Tool calling / MCP | serveur FastMCP (stdio) à 5 outils, client agent LangGraph (`langchain-mcp-adapters`) |
| Frameworks LangChain et LangGraph | graphe d'états LangGraph, prompt LangChain, agent `create_agent` |
| Benchmarking | Recall@1/3/5/10, MRR@10, matrice 3×3, 4 configurations ; faithfulness, pertinence, citations, langue ; 60 questions |
| Interface web | Streamlit, affichage RTL, filtre de langue, sources cliquables |

Objectifs scientifiques secondaires : mesurer (1) la performance cross-lingue pour chaque couple de langues, (2) l'effet de la normalisation orthographique de l'arabe, (3) l'écart entre e5-base et e5-small, (4) l'apport d'une recherche hybride dense + BM25.

## 3. Données

### 3.1 Corpus comparable Wikipédia

Douze sujets liés à la Tunisie ont été retenus : Carthage, Kairouan, Djerba, Médina de Tunis, Musée national du Bardo, Amphithéâtre d'El Jem, Sidi Bou Saïd, Mosquée Zitouna, Huile d'olive, Couscous, Datte et Sahara. Pour chaque sujet, le script `src/ingestion/download_corpus.py` :
1. interroge l'API Wikipédia française avec `prop=langlinks` pour obtenir les titres équivalents en arabe et en anglais ;
2. récupère le texte brut de chaque version avec `prop=extracts&explaintext=1` (User-Agent identifié, pause de 0,3 s, retry sur les erreurs 429) ;
3. tronque chaque article à 30 000 caractères et enregistre `data/raw/{lang}/{topic_id}.txt` ainsi qu'une ligne dans `data/raw/manifest.jsonl` (`doc_id, topic_id, lang, title, source_url, path, n_chars`).

Le **`topic_id`** (slug ASCII du titre français, par ex. `medina_de_tunis`) est commun aux trois versions et constitue la **vérité terrain** de l'évaluation cross-lingue. « Musée national du Bardo » renvoyait à une page d'homonymie (Alger / Tunis) : une table de correspondance cible l'article tunisien.

| Langue | Documents | Caractères | Chunks |
|---|---|---|---|
| Français | 12 | 283 713 | 496 |
| Arabe | 12 | 179 424 | 308 |
| Anglais | 12 | 199 340 | 343 |
| **Total** | **36** | **662 477** | **1 147** |

Les articles arabes sont nettement plus courts (Bardo : 2 185 caractères en arabe contre 29 823 en français). Il s'agit d'un corpus **comparable** et non parallèle : les contenus diffèrent d'une langue à l'autre, ce qui rend la tâche réaliste.

### 3.2 Jeu d'évaluation

`eval/questions.jsonl` contient **60 questions factuelles** : 20 en arabe, 20 en français et 20 en anglais. Chacune comporte `id, question, query_lang, topic_id, target_doc_lang, reference_answer, evidence`. Pour chaque langue de question, 6 questions visent un document de la même langue et 7 + 7 un document de chacune des deux autres langues : **42 questions sur 60 (70 %) sont cross-lingues**, et chaque case de la matrice 3×3 compte 6 ou 7 questions. Les 12 sujets sont couverts.

Génération (`src/evaluation/generate_questions.py`) : pour chaque emplacement planifié (langue de la question, langue du document, sujet), un chunk du document visé est tiré au hasard et Gemini produit une question autonome, une réponse courte et un passage de preuve copié mot pour mot. **Vérification automatique** : la preuve, normalisée, doit figurer dans le document visé, et la question doit être dans la langue demandée. Sur 78 questions générées, 77 ont été validées et 1 rejetée (mauvaise langue) ; les rejets sont journalisés dans `eval/questions_rejected.jsonl`.

## 4. Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        W[API Wikipédia] --> R[data/raw + manifest]
        U[.txt / .pdf] --> L
        R --> L[loader + langdetect]
        L --> N[normalisation] --> C[chunking 800/150]
        C --> H{hash: new / updated / unchanged}
        H --> E["e5 « passage: »"] --> Q[(Qdrant local)]
    end
    subgraph LangGraph
        D[detect_language] --> S["retrieve (e5 « query: » + filtre langue)"]
        S -->|passages| G[generate : Gemini + citations]
        S -->|aucun| X[no_context]
    end
    Q --> S
    UI[Streamlit] --> D
    MCP[Serveur MCP] --> D & H
    AG[Agent LangGraph] -->|tool calls| MCP
```

| Couche | Technologie | Fichiers |
|---|---|---|
| Configuration | python-dotenv | `src/config.py` |
| Ingestion | requests, PyMuPDF, langdetect | `src/ingestion/*.py` |
| Embeddings | sentence-transformers, `intfloat/multilingual-e5-base` / `-small` | `src/retrieval/embedder.py` |
| Base vectorielle | Qdrant (mode local, `path="qdrant_storage"`) | `src/retrieval/vectorstore.py` |
| Recherche | dense, BM25 (`rank-bm25`), fusion RRF | `src/retrieval/search.py` |
| LLM | Gemini via `langchain-google-genai` | `src/rag/llm.py` |
| Orchestration | LangGraph `StateGraph`, LangChain `ChatPromptTemplate` | `src/rag/graph.py` |
| Interopérabilité | MCP (FastMCP, stdio), `langchain-mcp-adapters` | `src/mcp_server/*.py` |
| Interface | Streamlit | `app/streamlit_app.py` |
| Évaluation | pandas, matplotlib | `src/evaluation/*.py` |

## 5. Ingestion et métadonnées

**Chargement.** `loader.py` lit les fichiers `.txt` (UTF-8) et `.pdf` (PyMuPDF). La langue est fournie ou détectée par `langdetect` (rendu déterministe avec `seed=0`).

**Normalisation** (`normalize.py`, testée par 10 tests unitaires).
- Arabe : normalisation Unicode **NFKC** (formes de présentation, ligatures) ; suppression du **tashkeel** (U+064B–U+065F, U+0670, marques coraniques) et du **tatweel** (U+0640) ; unification des **alef** أ إ آ ٱ → ا ; **ى → ي** ; **ة → ه** (paramétrable).
- Français et anglais : NFKC et compactage des espaces (accents et casse conservés).
- La normalisation s'applique au texte indexé **et** aux requêtes. Le texte **original** est conservé dans le payload (`text`) pour l'affichage et les citations ; le texte normalisé (`text_norm`) sert à l'encodage et à BM25.

**Chunking** (`chunking.py`). Le texte est découpé en paragraphes ; les paragraphes trop longs sont découpés en phrases (ponctuation latine et arabe `؟ ۔`), puis les unités sont regroupées jusqu'à **800 caractères**. Chaque nouveau chunk reprend les dernières phrases du précédent, dans la limite de **150 caractères**. Taille moyenne obtenue : 680 caractères, maximum 800.

**Métadonnées par chunk** : `chunk_id` (UUID5 déterministe de `doc_id#position`), `doc_id`, `topic_id`, `lang`, `title`, `source_url`, `position` et `content_hash`, plus `text` et `text_norm`.

**Mises à jour sans doublons** (`pipeline.py`). Le hash SHA-256 du contenu est comparé à celui stocké dans Qdrant pour le même `doc_id` :

| Situation | Statut | Action |
|---|---|---|
| `doc_id` absent | `new` | chunking, embeddings, insertion |
| même hash | `unchanged` | aucune (pas de recalcul) |
| hash différent | `updated` | suppression de tous les points du `doc_id`, puis réinsertion |

Ce comportement a été vérifié expérimentalement (`new` → `unchanged` → `updated`, un seul chunk présent après la mise à jour). Une ré-exécution de l'ingestion complète sur le corpus inchangé prend 11 s (36 × `unchanged`), contre 216 à 474 s pour une indexation initiale sur CPU.

## 6. Retrieval

**Modèle.** `intfloat/multilingual-e5-base` (278 M paramètres, 768 dimensions) a été entraîné par apprentissage contrastif sur des paires multilingues. Les préfixes **`query: `** et **`passage: `** sont obligatoires (recherche asymétrique), et les vecteurs sont normalisés (`normalize_embeddings=True`) : le produit scalaire équivaut au cosinus. Le modèle de comparaison est `multilingual-e5-small` (118 M, 384 dimensions).

**Qdrant local.** Une collection par configuration (distance cosinus), avec des index de payload `KEYWORD` sur `lang`, `topic_id` et `doc_id`. Le **filtre de langue** est appliqué pendant la recherche (`query_filter`), ce qui garantit k résultats dans la langue demandée.

**Hybride.** BM25 (tokenisation `\w+` sur le texte normalisé) et dense récupèrent chacun 50 candidats, fusionnés par **Reciprocal Rank Fusion** : `score(d) = Σ 1/(60 + rang)`.

**Configurations comparées.**

| Id | Configuration | Collection |
|---|---|---|
| (a) | e5-base + normalisation arabe (défaut) | `docs_e5base_norm` |
| (b) | e5-base sans normalisation | `docs_e5base_nonorm` |
| (c) | e5-small + normalisation | `docs_e5small_norm` |
| (d) | hybride (a) + BM25, RRF | `docs_e5base_norm` |

## 7. Génération et citations

Le pipeline RAG est un **graphe LangGraph** (`src/rag/graph.py`) dont l'état (`TypedDict`) contient la question, le filtre, la langue détectée, les passages, la réponse et les citations :

```
START → detect_language → retrieve ─(passages ?)→ generate → END
                                    └─(aucun)──→ no_context → END
```

- `detect_language` : l'arabe est reconnu par son alphabet, sinon `langdetect` est utilisé. Cette langue devient la langue de la réponse.
- `retrieve` : recherche top-k (k = 5 par défaut) avec filtre optionnel de langue des documents.
- `generate` : un `ChatPromptTemplate` LangChain fournit les passages numérotés `[n] (titre | langue | URL)` et impose de répondre dans la langue de la question, de terminer chaque phrase factuelle par sa ou ses citations `[n]`, de ne jamais citer une source qui ne soutient pas la phrase, et de répondre exactement « لا أعرف. » / « Je ne sais pas. » / « I don't know. » si les sources sont insuffisantes.
- Les numéros cités sont extraits et validés (un numéro hors bornes est ignoré). Chaque citation renvoie à (titre, langue, URL, position du chunk).
- Une arête conditionnelle évite d'appeler le LLM quand aucun passage n'est trouvé.

**Robustesse du LLM** (`src/rag/llm.py`) : retry avec **backoff exponentiel** (5, 10, 20... s) sur les erreurs 429/5xx (quota gratuit), pause de 4 s entre les appels pendant l'évaluation, et **bascule automatique** vers un modèle de secours (`LLM_FALLBACK_MODEL`, par défaut `gemini-3.5-flash-lite`) si le modèle principal dépasse le délai. Ce mécanisme s'est avéré nécessaire : le modèle principal configuré dépassait systématiquement le délai pendant le projet. Les évaluations ont donc été réalisées avec `gemini-3.5-flash-lite`, imposé par variable d'environnement pour garantir un modèle unique.

## 8. Serveur MCP et tool calling

Le **Model Context Protocol** standardise la façon dont une application expose des outils à un LLM (découverte, schéma JSON des paramètres, appel en JSON-RPC). `src/mcp_server/server.py` utilise **FastMCP** avec le transport **stdio** et expose :

| Outil | Rôle |
|---|---|
| `detect_language(text)` | langue ar/fr/en |
| `ingest_document(path, lang?, title?, source_url?)` | ingestion ou mise à jour d'un `.txt`/`.pdf` ; renvoie `new` / `updated` / `unchanged` |
| `search_by_language(query, lang?, k)` | recherche sémantique avec filtre de langue |
| `answer_with_citations(question, doc_lang?, k)` | réponse RAG citée (graphe LangGraph) |
| `list_documents()` | inventaire de l'index |

En stdio, stdout est réservé au protocole : toutes les sorties internes sont redirigées vers stderr et les logs sont réduits au niveau WARNING.

**Client de démonstration** (`client_demo.py`) : `langchain-mcp-adapters` lance le serveur comme sous-processus et convertit ses outils en outils LangChain. Le client appelle d'abord des outils directement, puis un **agent LangGraph** (`langchain.agents.create_agent`, boucle ReAct) piloté par Gemini choisit seul ses outils. Trace observée :
1. « Ingest the document ... » → appel `ingest_document` → statut et nombre de chunks ;
2. question anglaise sur le Ribat de Monastir, « use only French documents » → appel `answer_with_citations(doc_lang="fr")` → « The construction ... began in 796 under the Abbasid governor Harthama ibn A'yan [1] » ;
3. question arabe sur les plats de couscous, documents français → réponse en arabe citant l'article français.

## 9. Interface web

`app/streamlit_app.py` propose quatre onglets : **Question / réponse** (réponse avec `[n]` cliquables vers Wikipédia, liste des sources, passages récupérés), **Recherche**, **Ajouter un document** (upload, statut de mise à jour, inventaire) et **Benchmark** (tableaux et figures de `eval/results`). La barre latérale contient le filtre de langue des documents, k et le mode dense/hybride. Le texte arabe est rendu dans des blocs `direction: rtl; text-align: right` avec une police adaptée ; tout le contenu dynamique est échappé (`html.escape`). Le modèle d'embeddings est mis en cache (`st.cache_resource`). L'interface a été testée automatiquement avec `streamlit.testing.AppTest` (aucune exception, réponse arabe en RTL avec citations).

## 10. Méthodologie d'évaluation

### 10.1 Retrieval (`src/evaluation/benchmark_retrieval.py`)

- **Scénarios** : *open* (tout le corpus) et *filtered* (filtre sur la langue du document visé).
- **Pertinence** : *topic* (bon `topic_id`), *strict* (bon `topic_id` **et** langue visée), *evidence* (le chunk contient la preuve : niveau passage, le plus exigeant).
- **Métriques** : Recall@k pour k ∈ {1, 3, 5, 10}, défini comme la proportion des questions ayant au moins un résultat pertinent dans le top k (*hit rate*, puisque plusieurs chunks peuvent être pertinents), et **MRR@10** = moyenne de 1/rang du premier pertinent.
- **Matrice 3×3** : métrique par (langue de la question × langue du document visé), 6 ou 7 questions par case.

### 10.2 Génération (`src/evaluation/evaluate_generation.py`)

Les **60 questions** sont toutes évaluées (le quota a suffi ; aucun sous-ensemble n'a été nécessaire). Paramètres : filtre sur la langue du document visé, k = 5, configuration (a).
- **Faithfulness** (LLM-as-judge) : part des affirmations soutenues par les passages fournis (0–1) ;
- **Pertinence** (juge) : note de 1 à 5, ramenée entre 0 et 1 ;
- **Exactitude** (juge) : cohérence avec la réponse de référence (0/1) ;
- **Citations** (sans LLM) : présence, validité des numéros, précision (source citée du bon sujet), *evidence hit* (un passage cité contient la preuve) ;
- **Langue** : langue de la réponse = langue de la question (pour une abstention, on vérifie la formule attendue, car `langdetect` classait « Je ne sais pas. » en anglais ; correction appliquée par `--rescore` sans nouvel appel LLM) ;
- **Abstention** : réponse « je ne sais pas ».

Le juge et le générateur sont le même modèle (`gemini-3.5-flash-lite`), à température 0.

## 11. Résultats

Tous les chiffres proviennent de `eval/results/`.

### 11.1 Retrieval : vue d'ensemble (configuration (a))

| Scénario | Pertinence | R@1 | R@3 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|---|
| open | topic | 0.967 | 1.000 | 1.000 | 1.000 | 0.978 |
| open | strict | 0.333 | 0.433 | 0.433 | 0.550 | 0.392 |
| open | evidence | 0.267 | 0.367 | 0.383 | 0.467 | 0.327 |
| filtered | strict | 0.867 | 0.950 | 0.967 | 1.000 | 0.906 |
| filtered | evidence | 0.567 | 0.767 | 0.783 | 0.883 | 0.679 |

(En scénario *filtered*, *topic* et *strict* sont identiques puisque le filtre impose la langue.)

### 11.2 Retrieval : comparaison des configurations (scénario *filtered*)

| Configuration | R@1 doc | R@5 doc | MRR@10 doc | R@1 passage | R@5 passage | R@10 passage | MRR@10 passage |
|---|---|---|---|---|---|---|---|
| (a) e5-base + norm. | 0.867 | 0.967 | 0.906 | **0.567** | 0.783 | 0.883 | **0.679** |
| (b) e5-base sans norm. | **0.900** | **0.983** | **0.936** | 0.550 | **0.867** | **0.900** | 0.674 |
| (c) e5-small + norm. | 0.883 | **0.983** | 0.924 | 0.517 | 0.783 | **0.900** | 0.618 |
| (d) hybride + BM25 | 0.817 | 0.900 | 0.852 | 0.483 | 0.650 | 0.783 | 0.552 |

![Comparaison des configurations](../eval/results/retrieval_configs.png)

### 11.3 Matrices 3×3 (configuration (a), MRR@10, scénario *filtered*)

Niveau document (pertinence stricte) :

| Question \ Document | ar | fr | en |
|---|---|---|---|
| **ar** | 1.00 | 0.90 | 1.00 |
| **fr** | 0.48 | 0.89 | 1.00 |
| **en** | 0.90 | 1.00 | 1.00 |

Niveau passage (preuve) :

| Question \ Document | ar | fr | en |
|---|---|---|---|
| **ar** | 1.00 | 0.54 | 0.86 |
| **fr** | 0.21 | 0.67 | 0.79 |
| **en** | 0.71 | 0.64 | 0.75 |

![Matrice passage](../eval/results/retrieval_heatmap_filtered_evidence_mrr.png)

Scénario *open*, Recall@5 strict (le document est-il trouvé dans la langue visée sans filtre ?) :

| Question \ Document | ar | fr | en |
|---|---|---|---|
| **ar** | 1.00 | 0.00 | 0.00 |
| **fr** | 0.00 | 1.00 | 0.43 |
| **en** | 0.29 | 0.43 | 1.00 |

![Biais de langue](../eval/results/retrieval_heatmap_open_strict_r5.png)

### 11.4 Génération (60 questions)

| Métrique | Global | Questions ar | Questions fr | Questions en | Monolingue (18) | Cross-lingue (42) |
|---|---|---|---|---|---|---|
| Faithfulness | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Pertinence | 0.838 | 0.862 | 0.800 | 0.850 | 0.944 | 0.792 |
| Exactitude | 0.833 | 0.850 | 0.800 | 0.850 | 0.944 | 0.786 |
| Réponses avec citation | 0.750 | 0.750 | 0.750 | 0.750 | 0.944 | 0.667 |
| Citées (hors abstentions) | 0.882 | 0.833 | 0.938 | 0.882 | 1.000 | 0.824 |
| Validité des citations | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Précision des citations | 0.989 | 1.000 | 1.000 | 0.967 | 0.971 | 1.000 |
| Evidence hit | 0.700 | 0.700 | 0.700 | 0.700 | 0.889 | 0.619 |
| Preuve récupérée (top 5) | 0.783 | 0.800 | 0.750 | 0.800 | 0.944 | 0.714 |
| Respect de la langue | 0.983 | 1.000 | 1.000 | 0.950 | 1.000 | 0.976 |
| Abstentions | 0.150 | 0.100 | 0.200 | 0.150 | 0.056 | 0.190 |

![Génération](../eval/results/generation_metrics.png)

## 12. Analyse

### 12.1 Performances cross-lingues

- **Alignement des sujets.** Quelle que soit la langue de la question, e5-base place le bon sujet en tête dans 96,7 % des cas (R@5 = 1,00 dans toutes les cases de la matrice *open/topic*). L'espace multilingue aligne donc très bien les **sujets** entre l'arabe, le français et l'anglais.
- **Biais de langue.** Sans filtre, 92 % des premiers résultats sont dans la langue de la question. Le Recall@5 strict hors diagonale est faible (0 pour AR→FR et AR→EN) : les passages de même langue sont systématiquement plus proches. C'est un phénomène connu des embeddings multilingues (une composante « langue » subsiste dans l'espace). **Conséquence pratique** : le filtre de langue est indispensable pour « chercher dans une langue et demander dans une autre ». Avec le filtre, la MRR@10 niveau document passe de 0,392 à 0,906.
- **Asymétries.** Au niveau passage, la case la plus faible est **FR → AR** (0,21), suivie de AR → FR (0,54). Les articles arabes, plus courts (en moyenne 15 000 caractères contre 23 600 en français), contiennent moins de détails et de reformulations, et certains incluent des fragments de bibliographie en français qui brouillent la recherche. À l'inverse, l'anglais est une cible facile (colonne en : 0,75 à 0,86), cohérent avec la prédominance de l'anglais dans les données d'entraînement de e5.
- **Génération cross-lingue.** Par rapport au monolingue, l'exactitude baisse de 0,944 à 0,786 et l'evidence hit de 0,889 à 0,619. Cette baisse suit celle du retrieval (preuve récupérée : 0,944 contre 0,714) : **les erreurs proviennent du retrieval, pas de la génération**. Les 9 abstentions correspondent toutes à des cas où la preuve n'était pas dans le top 5. La langue de réponse est respectée à 98,3 % même lorsque les sources sont dans une autre langue.

### 12.2 Effet de la normalisation arabe

Résultat **négatif** mais net : la normalisation n'améliore pas e5-base. Au niveau passage, les MRR sont quasi identiques (0,679 contre 0,674) ; au niveau document, la normalisation est légèrement défavorable (0,906 contre 0,936), principalement sur FR → AR (0,48 contre 0,71). Explication : e5 a appris la distribution de l'arabe tel qu'il est écrit (ة, ى et hamza présents). Les transformations ة → ه et ى → ي produisent des formes orthographiquement « fautives », découpées différemment par le tokenizer SentencePiece, ce qui éloigne les vecteurs des documents de ceux des autres langues. Les questions arabes vers les documents arabes ne sont pas affectées (1,00 dans les deux cas), puisque requête et document sont normalisés de la même façon. La normalisation reste précieuse pour les méthodes lexicales (BM25) et pour la comparaison de chaînes (vérification des preuves). Recommandation : pour un modèle dense, se limiter au tashkeel et au tatweel, ou ne pas normaliser.

### 12.3 e5-base vs e5-small

Au niveau document, les deux modèles sont proches (MRR 0,906 contre 0,924) : retrouver le bon sujet parmi 12 est facile. Au niveau **passage**, e5-base est nettement meilleur (MRR 0,679 contre 0,618 ; R@3 0,767 contre 0,650), en particulier pour AR → AR (1,00 contre 0,79) et FR → FR (0,67 contre 0,44). e5-small reste une option crédible pour des machines modestes (deux fois moins de dimensions et une indexation plus rapide), mais il est moins précis pour localiser la réponse.

### 12.4 Recherche hybride

L'hybride dense + BM25 **dégrade** les résultats (MRR passage 0,552 contre 0,679). BM25 ne trouve rien de pertinent quand la question et le document sont dans des langues différentes (FR → AR : 0,03), et la fusion RRF injecte ce bruit. Il n'apporte un gain qu'en monolingue (FR → FR : 0,88 contre 0,67), grâce aux noms propres et aux chiffres. Une fusion **conditionnelle** (BM25 seulement si la langue de la question est celle du filtre) serait plus pertinente.

## 13. Limites

- **Taille de l'évaluation** : 60 questions (6 ou 7 par case de la matrice), d'où des intervalles de confiance larges ; une case peut varier de ±0,15 avec une seule question.
- **Questions générées par LLM** : elles peuvent reprendre le vocabulaire du passage source (biais favorable en monolingue). Ce biais est atténué par 70 % de questions cross-lingues et par la vérification automatique des preuves, mais aucune validation humaine n'a été faite.
- **LLM-as-judge indulgent** : une faithfulness de 1,00 sur toutes les questions est trop optimiste. Le juge est le même modèle que le générateur (biais d'auto-évaluation) et un modèle « lite ». Les métriques sans LLM (evidence hit, citations, langue) sont plus fiables.
- **Modèle LLM** : le modèle principal prévu ne répondait pas dans les délais ; l'évaluation repose sur `gemini-3.5-flash-lite`. De plus, 6 réponses sur 51 non abstenues ne contiennent pas de citation malgré la consigne.
- **Corpus restreint** : 12 sujets seulement, ce qui sature la pertinence par sujet ; les articles arabes sont plus courts et contiennent parfois du texte français (bibliographies).
- **Qdrant local** : un seul processus peut ouvrir l'index (Streamlit, MCP et benchmark ne peuvent pas fonctionner simultanément).
- **PDF** : seule l'extraction du texte natif est prise en charge ; les PDF scannés (notamment arabes) nécessitent un OCR.
- **Mise à jour au niveau document** : une petite modification entraîne la réindexation complète du document.

## 14. Perspectives

1. **Fine-tuning des embeddings** (facultatif dans ce module) : apprentissage contrastif sur des paires question/passage cross-lingues (les 77 questions validées et des paires extraites des liens interlangues), avec pour objectif de réduire le biais de langue et de renforcer FR ↔ AR.
2. **Reranker multilingue** (cross-encoder, par ex. `bge-reranker-v2-m3`) appliqué aux 20 à 50 premiers candidats pour améliorer le niveau passage (R@1 passage actuellement de 0,567).
3. **Recherche multi-langue équilibrée** : interroger chaque langue séparément puis fusionner, pour neutraliser le biais de langue sans imposer de filtre.
4. **Normalisation adaptée aux modèles denses** : tashkeel et tatweel seulement, sans ة → ه ni ى → ي, à mesurer.
5. **OCR arabe des PDF** (Tesseract `ara`, ou un modèle de vision) pour les documents scannés.
6. **Évaluation plus robuste** : juge LLM différent et plus puissant, annotation humaine d'un échantillon, plus de questions et intervalles de confiance par bootstrap.
7. **Industrialisation** : serveur Qdrant (Docker) pour l'accès concurrent, mise à jour au niveau chunk (hash par chunk), transport MCP HTTP streamable pour des clients distants.

## 15. Conclusion

Le système répond aux exigences du module : pipeline documentaire complet avec métadonnées et mises à jour sans doublons, RAG cross-lingue cité orchestré par LangGraph, serveur MCP utilisable par un agent, interface Streamlit adaptée à l'arabe, et benchmark reproductible. Les mesures montrent que les embeddings multilingues e5 alignent remarquablement bien les sujets entre l'arabe, le français et l'anglais, mais qu'un **biais de langue** impose un filtre explicite. Elles montrent aussi que la **normalisation arabe**, utile en recherche lexicale, n'apporte rien à un modèle dense, et que la qualité finale des réponses est limitée surtout par le **retrieval au niveau passage**, en particulier vers l'arabe. Un reranker et un fine-tuning cross-lingue sont les prochaines étapes naturelles.

---

## Annexe : reproduction des résultats

```powershell
.venv\Scripts\python.exe -m src.ingestion.download_corpus        # corpus (déjà versionné)
.venv\Scripts\python.exe -m src.ingestion.pipeline --all         # 3 collections Qdrant
.venv\Scripts\python.exe -m src.evaluation.generate_questions    # questions (déjà versionnées)
.venv\Scripts\python.exe -m src.evaluation.benchmark_retrieval   # eval/results/retrieval_*
.venv\Scripts\python.exe -m src.evaluation.evaluate_generation   # eval/results/generation_*
.venv\Scripts\python.exe -m pytest -q                            # 24 tests
```

Fichiers de résultats : `retrieval_summary.{json,csv}`, `retrieval_matrix.csv`, `retrieval_per_question.csv`, `generation_summary.{json,csv}`, `generation_per_question.csv` et les figures `*.png`.
