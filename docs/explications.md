# Explications du projet, bloc par bloc

Ce document sert à réviser et à préparer la soutenance. Chaque bloc explique **ce qui a été fait**, **pourquoi**, les **concepts clés**, les **fichiers concernés** et des **questions probables du prof** avec leurs réponses.

Les chiffres cités proviennent tous de `eval/results/` (voir aussi `docs/rapport_technique.md`).

---

## Bloc 1 : Corpus Wikipédia comparable AR/FR/EN

**Ce qui a été fait.** Le script `src/ingestion/download_corpus.py` télécharge 12 sujets tunisiens/maghrébins (Carthage, Kairouan, Djerba, Médina de Tunis, Musée du Bardo, Amphithéâtre d'El Jem, Sidi Bou Saïd, Mosquée Zitouna, Huile d'olive, Couscous, Datte, Sahara) en arabe, français et anglais, soit **36 documents**.
1. On lit l'article français et ses **liens interlangues** (`prop=langlinks`) pour connaître le titre exact en arabe et en anglais.
2. On récupère le **texte brut** (`prop=extracts&explaintext=1`), sans balises wiki.
3. On tronque à 30 000 caractères, on sauvegarde `data/raw/{lang}/{topic_id}.txt`, et on écrit `data/raw/manifest.jsonl`.

**Pourquoi.** Un corpus *comparable* (le même sujet dans trois langues, mais des textes rédigés indépendamment, pas des traductions) est idéal pour tester la recherche cross-lingue : on sait que les trois documents parlent du même sujet, donc on a une **vérité terrain gratuite** (`topic_id`).

**Détails techniques.**
- User-Agent obligatoire et pause de 0,3 s : c'est la politique de l'API Wikimedia.
- Gestion des erreurs **429** (trop de requêtes) : nouvel essai avec attente (en-tête `Retry-After` ou backoff exponentiel).
- « Musée national du Bardo » est une **page d'homonymie** (Alger / Tunis) : une table `PAGE_OVERRIDES` pointe vers l'article tunisien, sans changer le `topic_id`.
- Les articles arabes sont souvent plus courts (par ex. Bardo : 2 185 caractères), ce qui crée un **déséquilibre** dont il faut tenir compte dans l'analyse.

**Fichiers.** `src/ingestion/download_corpus.py`, `src/config.py`, `data/raw/`.

**Questions probables.**
- *Pourquoi Wikipédia ?* Licence libre, API stable, liens interlangues fiables et sujets disponibles dans les trois langues.
- *Pourquoi ne pas utiliser des traductions ?* Des traductions rendraient la tâche artificiellement facile. Des articles comparables, rédigés indépendamment, sont plus réalistes car le contenu diffère d'une langue à l'autre.
- *Qu'est-ce que le topic_id ?* Le slug ASCII du titre français (`medina_de_tunis`), partagé par les trois versions du même sujet. Il sert à juger si un résultat de recherche est pertinent.
- *Pourquoi tronquer à 30 000 caractères ?* Pour limiter la taille du corpus et le temps d'indexation sur CPU, et pour équilibrer un peu les longueurs.

---

## Bloc 2 : Normalisation, chunking, ingestion et mises à jour

**Ce qui a été fait.**
- `normalize.py` : la **normalisation arabe** supprime les diacritiques (tashkeel) et le tatweel (ـ), unifie les alef (أ إ آ ٱ → ا), remplace ى → ي et ة → ه (en option), et applique la normalisation Unicode **NFKC**. Pour le français et l'anglais, la normalisation est légère (NFKC et espaces).
- `chunking.py` : découpage en **chunks d'environ 800 caractères avec un chevauchement d'environ 150**, qui respecte les paragraphes puis les phrases (y compris la ponctuation arabe ؟).
- `loader.py` : lecture des `.txt` et `.pdf` (PyMuPDF), détection de langue (`langdetect`) et métadonnées de chaque chunk : `chunk_id, doc_id, topic_id, lang, title, source_url, position, content_hash`, avec le texte **original** (`text`) et le texte **normalisé** (`text_norm`).
- `pipeline.py` : **ingestion incrémentale** dans Qdrant.

**Gestion des mises à jour (sans doublons).** On calcule un **hash SHA-256** du contenu du document :
- document absent : `new`, on l'indexe ;
- même hash : `unchanged`, on ne fait rien (pas de recalcul d'embeddings) ;
- hash différent : `updated`, on supprime les anciens chunks du `doc_id` puis on indexe la nouvelle version.

Les `chunk_id` sont des **UUID5 déterministes** (`doc_id#position`). Ce comportement a été testé : `new` → `unchanged` → `updated`, toujours un seul chunk dans l'index.

**Concepts clés.**
- *Tashkeel* : voyelles courtes optionnelles (ـَ ـُ ـِ ـّ ...). La plupart des textes ne les ont pas, mais certains si : sans normalisation, « مَدْرَسَة » et « مدرسة » sont deux chaînes différentes.
- *Chunking* : un LLM et un modèle d'embeddings ont une fenêtre limitée, et un vecteur pour un article entier serait trop « flou ». Des passages courts donnent des vecteurs précis et des citations ciblées.
- *Chevauchement* : il évite qu'une information coupée entre deux chunks soit perdue.
- *Texte normalisé vs texte original* : on indexe le texte normalisé, mais on affiche et on cite l'original (lisible, avec ses voyelles).

**Fichiers.** `src/ingestion/{normalize,chunking,loader,pipeline}.py`, `tests/test_normalize.py`, `tests/test_chunking.py`.

**Questions probables.**
- *Pourquoi ة → ه est-il optionnel ?* C'est une confusion orthographique fréquente, mais la fusion peut créer des ambiguïtés. On l'active par défaut pour la recherche, et le paramètre `ta_marbuta` permet de la désactiver.
- *Pourquoi 800 caractères ?* C'est un compromis : assez de contexte pour répondre, assez court pour un vecteur précis. Le modèle e5 accepte 512 tokens, donc 800 caractères tiennent largement.
- *Comment évitez-vous les doublons quand un document change ?* Grâce au hash du contenu : on compare le hash stocké dans Qdrant à celui du nouveau fichier, et en cas de changement on supprime tous les points du `doc_id` avant de réinsérer.
- *Et si seul un paragraphe change ?* On réindexe tout le document. C'est simple et sûr ; une optimisation possible serait de comparer le hash de chaque chunk.
- *Comment la langue est-elle détectée ?* Avec `langdetect` (rendu déterministe avec `seed=0`). Pour les requêtes, l'arabe est détecté par son alphabet, ce qui est plus fiable sur des textes courts.

---

## Bloc 3 : Indexation Qdrant et recherche

**Ce qui a été fait.**
- Embeddings avec **intfloat/multilingual-e5-base** (768 dimensions), comparé à **multilingual-e5-small** (384 dimensions).
- **Qdrant en mode local** (`QdrantClient(path="qdrant_storage")`), sans Docker. Il y a une collection par configuration (`docs_e5base_norm`, `docs_e5base_nonorm`, `docs_e5small_norm`), avec des index de payload sur `lang`, `topic_id` et `doc_id`.
- La recherche (`search.py`) normalise la requête comme les documents, l'encode avec le préfixe `query: ` et applique un **filtre optionnel sur la langue des documents**.
- Mode **hybride** : dense et BM25, fusionnés par **RRF** (Reciprocal Rank Fusion).

**Concepts clés.**
- *Embedding multilingue* : un modèle qui place des phrases de langues différentes ayant le même sens **près les unes des autres** dans le même espace vectoriel. Une question arabe peut donc retrouver un passage français.
- *Préfixes e5* : e5 a été entraîné avec `query: ` pour les questions et `passage: ` pour les documents. Les oublier dégrade les résultats, car le modèle distingue ces deux rôles (recherche asymétrique).
- *normalize_embeddings=True* : les vecteurs ont une norme de 1, donc le produit scalaire est égal au cosinus.
- *Filtre de payload* : Qdrant filtre sur les métadonnées (`lang = "fr"`) pendant la recherche, pas après.
- *BM25* : score lexical classique (fréquence des mots, pondérée par leur rareté). Il est utile pour les noms propres, mais il ne « traduit » pas.
- *RRF* : `score = Σ 1/(60 + rang)` ; la fusion se fait sur les rangs, ce qui évite de comparer des scores d'échelles différentes.

**Fichiers.** `src/retrieval/{embedder,vectorstore,search}.py`.

**Questions probables.**
- *Pourquoi Qdrant ?* Il est léger, il a un mode local sans serveur, des filtres de payload efficaces, et la même API qu'en production (Docker ou cloud).
- *Limite du mode local ?* Un seul processus peut ouvrir le dossier à la fois (verrou). Il ne faut donc pas lancer Streamlit et le serveur MCP en même temps ; en production on utiliserait le serveur Qdrant.
- *Pourquoi le cosinus ?* C'est la mesure pour laquelle e5 est entraîné ; avec des vecteurs normalisés, elle équivaut au produit scalaire.
- *Pourquoi une collection par configuration ?* Pour comparer les configurations de façon indépendante et reproductible, car les vecteurs n'ont ni la même dimension ni le même texte d'entrée.

---

## Bloc 4 : Jeu de questions d'évaluation

**Ce qui a été fait.** `generate_questions.py` produit `eval/questions.jsonl` : **60 questions** (20 en arabe, 20 en français, 20 en anglais), dont la majorité sont **cross-lingues**. Pour chaque langue de question : 6 questions visent un document de la même langue et 7 + 7 visent les deux autres langues.
1. On planifie des emplacements (langue de la question, langue du document visé, sujet).
2. On tire un chunk du document visé, puis Gemini écrit une question dans la langue demandée, une réponse courte et un **passage de preuve copié mot pour mot**.
3. **Vérification automatique** : la preuve, normalisée, doit exister dans le document visé, et la question doit être dans la bonne langue. Sinon la question est rejetée (journal dans `eval/questions_rejected.jsonl`).

**Pourquoi.** Des questions générées *à partir des textes* sont réellement répondables. La vérification automatique élimine les hallucinations du générateur.

**Questions probables.**
- *Le LLM ne biaise-t-il pas l'évaluation ?* C'est possible : les questions peuvent reprendre le vocabulaire du passage. C'est pourquoi la majorité des questions sont cross-lingues (le vocabulaire ne peut pas être copié d'une langue à l'autre), et la preuve est vérifiée. C'est une limite documentée.
- *Pourquoi le champ target_doc_lang ?* Pour mesurer chaque case de la matrice 3×3 (langue de la question × langue du document).
- *Comment vérifiez-vous la preuve ?* Les deux textes sont normalisés (arabe, minuscules, sans ponctuation), puis on teste l'inclusion de la preuve dans le document complet.

---

## Bloc 5 : Benchmark du retrieval

**Métriques.**
- **Recall@k** (ici au sens « hit rate ») : proportion des questions pour lesquelles au moins un résultat pertinent figure dans les k premiers. Nous rapportons k = 1, 3, 5 et 10.
- **MRR@10** (Mean Reciprocal Rank) : moyenne de 1/rang du premier résultat pertinent (0 s'il est absent du top 10). Cette métrique récompense le fait d'être *premier*.
- Deux **pertinences** : *topic* (bon sujet, quelle que soit la langue) et *strict* (bon sujet **et** langue du document visé).
- Deux **scénarios** : *open* (tout le corpus) et *filtered* (filtre sur la langue du document visé, comme lorsque l'utilisateur choisit la langue dans l'interface).
- **Matrice 3×3** : la métrique par (langue de la question, langue du document).

**Configurations comparées.** (a) e5-base + normalisation, (b) e5-base sans normalisation, (c) e5-small + normalisation, (d) hybride (a) + BM25.

**Résultats obtenus** (`eval/results/retrieval_summary.csv`, 60 questions).
- Sans filtre, le bon sujet arrive en tête dans **96,7 %** des cas (R@1 *topic*, e5-base + normalisation), mais le document dans la langue *visée* seulement dans **33,3 %** des cas : **92 %** des premiers résultats sont dans la langue de la question (biais de langue).
- Avec le filtre de langue (pertinence stricte) : MRR@10 de **0,906** (a), **0,936** (b, sans normalisation), **0,924** (c, e5-small) et **0,852** (d, hybride).
- Au niveau passage (le chunk contient la preuve) : MRR@10 de **0,679** (a), 0,674 (b), 0,618 (c) et 0,552 (d). e5-base est donc meilleur que e5-small, surtout pour le passage exact.
- **La normalisation arabe n'améliore pas e5** : l'écart est négligeable au niveau passage, et elle dégrade le cas FR→AR au niveau document (MRR 0,48 contre 0,71). Explication probable : e5 a été pré-entraîné sur de l'arabe en orthographe standard ; ة→ه et ى→ي créent des formes « fautives » que son tokenizer découpe moins bien. La normalisation reste utile pour BM25 et la comparaison de chaînes (vérification des preuves).
- **BM25 dégrade le cross-lingue** (MRR passage FR→AR : 0,03) : les mots ne se recouvrent pas entre langues, donc BM25 ajoute du bruit dans la fusion. Il n'aide que dans le cas monolingue (FR→FR : 0,88 contre 0,67).
- La case la plus faible de la matrice est **question FR → document AR** (MRR passage 0,21), en partie parce que les articles arabes sont plus courts et moins détaillés.

**Questions probables.**
- *Pourquoi la normalisation ne marche-t-elle pas ?* Les modèles neuronaux ont appris la distribution du texte « naturel ». La normalisation est un héritage de la recherche lexicale, où elle est très utile ; pour un modèle dense, elle peut éloigner le texte de ce qu'il a vu à l'entraînement. Ce résultat négatif est mesuré, donc il est publiable dans le rapport.
- *Différence entre Recall@k et MRR ?* Recall@k répond à « est-ce dans le top k ? » (oui/non) ; MRR tient compte de la position exacte.
- *Pourquoi le scénario « open strict » est-il plus dur ?* Sans filtre, pour une question arabe qui vise le document français, le document arabe du même sujet est naturellement plus proche (même langue) et passe devant. C'est le **biais de langue** des embeddings multilingues.
- *Pourquoi le Recall@k « topic » est-il élevé ?* Trois documents (un par langue) sont pertinents, et e5 aligne bien les sujets entre les langues.

---

## Bloc 6 : Graphe RAG LangGraph et citations

**Ce qui a été fait.** `src/rag/graph.py` définit un `StateGraph` :

```
START → detect_language → retrieve ─(passages ?)→ generate → END
                                    └─(aucun)──→ no_context → END
```
- Le **state** (TypedDict) circule entre les nœuds : question, filtre, langue détectée, passages, réponse, citations.
- Le **prompt** (ChatPromptTemplate LangChain) impose : répondre **dans la langue de la question**, **citer chaque phrase** avec `[n]`, et répondre exactement « je ne sais pas » / « لا أعرف » / « I don't know » si le contexte ne suffit pas.
- Les passages sont numérotés `[n] (titre | langue | URL)`, et les numéros cités sont extraits pour construire la liste des sources (avec leur lien).
- Le LLM est Gemini via `langchain-google-genai`, avec **retry et backoff exponentiel** sur les erreurs 429/5xx, et **bascule automatique** vers un modèle de secours si le modèle principal ne répond pas (`src/rag/llm.py`).

**Concepts clés.**
- *RAG* : on récupère des passages, puis le LLM répond **à partir** de ces passages. Cela réduit les hallucinations et permet de citer les sources.
- *LangGraph* : il modélise une application LLM comme un **graphe d'états** (nœuds = étapes, arêtes = transitions, y compris conditionnelles). C'est plus lisible et extensible qu'une chaîne linéaire (on peut ajouter un reranker, une boucle de correction, etc.).

**Questions probables.**
- *Pourquoi un graphe plutôt qu'une simple fonction ?* Pour les branchements (pas de contexte → pas d'appel LLM), l'observabilité de l'état et la facilité d'ajouter des nœuds.
- *Comment garantir la langue de la réponse ?* Elle est détectée en amont et imposée dans le prompt ; elle est ensuite **mesurée** dans l'évaluation (`language_ok`).
- *Que se passe-t-il si le LLM cite [7] alors qu'il n'y a que 5 sources ?* Les numéros invalides sont ignorés dans la liste des sources et comptés dans la métrique `citation_validity`.

---

## Bloc 7 : Évaluation de la génération

**Métriques.**
- **Faithfulness** (fidélité, *LLM-as-judge*) : part des affirmations de la réponse **soutenues par les passages fournis**. Elle mesure l'absence d'hallucination, pas la vérité absolue.
- **Answer relevance** : la réponse traite-t-elle la question (note de 1 à 5 ramenée entre 0 et 1) ?
- **Correctness** : accord avec la réponse de référence (0/1).
- **Citations** : présence, validité des numéros, précision (la source citée est du bon sujet) et *evidence hit* (un passage cité contient la preuve).
- **Respect de la langue** : la langue de la réponse est-elle celle de la question ?
- **Taux d'abstention** (« je ne sais pas »).

**Résultats obtenus** (`eval/results/generation_summary.csv`, les 60 questions, juge = générateur = `gemini-3.5-flash-lite`).
- Faithfulness **1,00** ; pertinence **0,84** ; exactitude **0,83** (0,94 en monolingue, 0,79 en cross-lingue).
- Réponses citées (hors abstentions) : **88 %** ; numéros de citation tous valides ; précision des citations **0,99** ; *evidence hit* **0,70**.
- Respect de la langue : **98,3 %** (un seul échec : une réponse anglaise contenant un long titre de livre français, mal classée par langdetect).
- Abstentions : **15 %**, et dans **100 %** des cas la preuve n'avait pas été récupérée. Les erreurs viennent donc du retrieval, pas de la génération.
- Correction de mesure documentée : « Je ne sais pas. » était classé « en » par langdetect ; pour une abstention, on vérifie désormais la formule attendue (`--rescore`, sans nouvel appel LLM).

**Questions probables.**
- *Une faithfulness de 1,0, c'est crédible ?* Pas totalement : un juge LLM est indulgent, surtout s'il s'agit du même modèle que le générateur. Il faudrait un juge plus fort ou différent, et une vérification humaine d'un échantillon. Les autres métriques (exactitude 0,83, evidence hit 0,70) sont plus discriminantes.
- *Qu'est-ce que LLM-as-judge ?* On utilise un LLM avec une grille stricte pour noter les réponses. C'est rapide et corrélé au jugement humain, mais biaisé (indulgence, préférence pour son propre style). Ici le juge est le même modèle que le générateur : c'est une limite.
- *Différence entre faithfulness et correctness ?* Une réponse peut être fidèle aux passages mais fausse (si les passages sont hors sujet) ; elle peut aussi être juste sans être fidèle (si le LLM utilise ses propres connaissances).

---

## Bloc 8 : Serveur MCP et client de démonstration

**Ce qui a été fait.** `src/mcp_server/server.py` (FastMCP, transport **stdio**) expose 5 outils : `detect_language`, `ingest_document`, `search_by_language`, `answer_with_citations` et `list_documents`. `client_demo.py` lance le serveur via **langchain-mcp-adapters**, appelle des outils directement, puis un **agent LangGraph** (`create_agent`, boucle ReAct) piloté par Gemini choisit lui-même les outils pour ingérer un nouveau document et répondre à des questions cross-lingues.

**Concepts clés.**
- *Tool calling* : le LLM ne fait pas l'action lui-même ; il produit un appel structuré (nom de l'outil et arguments JSON) que l'application exécute, puis le résultat lui est renvoyé.
- *MCP (Model Context Protocol)* : un protocole standard (JSON-RPC) pour exposer des outils, des ressources et des prompts à n'importe quel client LLM (Claude Desktop, IDE, agents...). Le serveur est écrit une fois et utilisable par tous les clients.
- *stdio* : le client lance le serveur comme sous-processus et communique par stdin/stdout. C'est pourquoi **aucun print ne doit aller sur stdout** (nos logs sont redirigés vers stderr).

**Questions probables.**
- *Différence entre MCP et une API REST ?* MCP est conçu pour les LLM : il fournit la découverte automatique des outils, leurs schémas JSON et leurs descriptions destinées au modèle, et il est standardisé entre clients.
- *Comment le LLM sait-il quel outil appeler ?* Grâce au nom, à la docstring (description) et au schéma des paramètres de chaque outil, qui sont générés par FastMCP à partir des annotations Python.

---

## Bloc 9 : Interface Streamlit

**Ce qui a été fait.** `app/streamlit_app.py` comporte 4 onglets : *Question / réponse* (citations cliquables `[n]` vers la source et passages récupérés), *Recherche*, *Ajouter un document* (upload `.txt`/`.pdf`, mise à jour sans doublons) et *Benchmark* (tableaux et figures). La barre latérale propose le **filtre de langue des documents**, k et le mode dense/hybride. Le texte arabe est affiché en **RTL** (`dir="rtl"`, alignement à droite, police adaptée).

**Questions probables.**
- *Comment gérez-vous l'affichage de l'arabe ?* Le sens d'écriture est détecté (proportion de caractères arabes) et le bloc est encapsulé dans un `div` avec `direction: rtl`. Le texte est échappé (`html.escape`) pour éviter les injections HTML.
- *Pourquoi st.cache_resource ?* Pour ne charger le modèle d'embeddings qu'une seule fois, car Streamlit ré-exécute le script à chaque interaction.

---

## Bloc 10 : Tests

`tests/` contient 24 tests pytest : normalisation arabe (tashkeel, tatweel, alef, ى, ة, NFKC), chunking (taille max, chevauchement, aucune perte de texte, phrases arabes, métadonnées, identifiants déterministes, hash) et métriques (Recall@k, MRR, agrégation).

Commande : `.venv\Scripts\python.exe -m pytest -q`
