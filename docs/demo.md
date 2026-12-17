# Scénario de démonstration (5 à 7 minutes)

## Préparation (avant la soutenance)

```powershell
cd C:\Users\omarg\multilingual-doc-assistant
.venv\Scripts\python.exe -m pytest -q                       # 24 tests verts
.venv\Scripts\python.exe -m src.ingestion.pipeline --all    # index à jour (affiche « unchanged »)
```
- Vérifier que `.env` est rempli (sans jamais l'ouvrir à l'écran).
- Ouvrir deux terminaux et un onglet avec `eval/results/` (images).
- **Un seul processus à la fois sur Qdrant** : lancer Streamlit pour les étapes 1 à 4, le fermer (Ctrl+C) avant l'étape 5.

---

## 0. Introduction (30 s)

« Notre assistant permet de chercher dans des documents arabes, français et anglais et de poser la question dans n'importe laquelle de ces langues. La réponse est donnée dans la langue de la question, avec des citations vers les sources. Le corpus comprend 36 articles Wikipédia sur 12 sujets tunisiens, en 3 langues. »

Montrer rapidement le schéma mermaid du README (architecture).

## 1. Interface : question monolingue (45 s)

```powershell
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
- Onglet **Question / réponse**, langue des documents : **Toutes**.
- Question : `Quelle est la capacité de l'amphithéâtre d'El Jem ?`
- Montrer : la réponse en français, les numéros `[n]` cliquables (ils ouvrent Wikipédia), la liste des **sources citées** (titre, langue, URL) et l'expander « Passages récupérés ».

## 2. Cross-lingue AR → FR (1 min)

- Langue des documents : **Français (fr)**.
- Question : `متى تأسست مدينة القيروان ومن أسسها؟`
- Montrer : la question et la réponse sont affichées **de droite à gauche** ; la réponse est **en arabe** alors que les sources sont **françaises** (Oqba Ibn Nafi, vers 670).
- Point à souligner : « Le modèle e5 multilingue place la question arabe et le passage français dans le même espace vectoriel. »

## 3. Cross-lingue FR → EN et EN → AR (1 min)

- Langue des documents : **English (en)** ; question : `Combien de personnes ont été tuées lors de l'attaque du musée du Bardo en 2015 ?` La réponse en français cite l'article anglais (24 morts).
- Langue des documents : **العربية (ar)** ; question : `When was the Bardo National Museum attacked?` La réponse en anglais cite l'article arabe (18 mars 2015).
- Question hors corpus : `Quel est le prix d'un billet de train Tunis-Paris ?` → « Je ne sais pas. » (pas d'hallucination).

## 4. Gestion documentaire (45 s)

- Onglet **Ajouter un document** : uploader `data/demo/ribat_monastir_fr.txt`, puis cliquer sur **Ingérer** → statut `new` (ou `unchanged` s'il a déjà été ingéré, par exemple par le client MCP ; pour montrer `updated`, ajouter une phrase au fichier puis le ré-uploader).
- Cliquer à nouveau sur **Ingérer** → `unchanged` (même hash, aucun doublon).
- Expliquer : si le fichier est modifié, le statut est `updated` : les anciens chunks sont supprimés puis remplacés.
- Onglet **Recherche** : `مدرج الجم` avec le filtre **en** montre une recherche sans génération.

**Fermer Streamlit (Ctrl+C).**

## 5. MCP : tool calling par un agent (1 min 30)

```powershell
.venv\Scripts\python.exe -m src.mcp_server.client_demo
```
Commenter la sortie :
1. **Outils découverts** automatiquement : `answer_with_citations, detect_language, ingest_document, list_documents, search_by_language`.
2. Appels directs : `detect_language` → `ar` ; `search_by_language` avec une question arabe sur des documents anglais.
3. **Agent LangGraph + Gemini** : il décide seul d'appeler `ingest_document`, puis `answer_with_citations` (avec `doc_lang="fr"`) pour une question anglaise sur le Ribat de Monastir, puis pour une question arabe sur le couscous.
- Point à souligner : « Le même serveur MCP peut être branché sur Claude Desktop ou un IDE sans changer une ligne (config JSON dans le README). »

## 6. Résultats du benchmark (1 min 30)

Ouvrir `eval/results/` (ou l'onglet **Benchmark** de Streamlit) :
- `retrieval_configs.png` : comparaison des 4 configurations (e5-base ± normalisation, e5-small, hybride).
- `retrieval_heatmap_filtered_evidence_mrr.png` : matrice 3×3 (langue de la question × langue du document).
- `retrieval_heatmap_open_strict_r5.png` : biais de langue sans filtre (la diagonale domine).
- `generation_metrics.png` : faithfulness, pertinence, exactitude, citations, langue.

Messages clés (chiffres dans le README et le rapport) :
1. Le bon sujet est presque toujours retrouvé, quelle que soit la langue.
2. Sans filtre, les embeddings favorisent la langue de la question, d'où le **filtre de langue** dans l'interface.
3. La normalisation arabe **n'améliore pas** e5 (qui a appris l'orthographe standard) ; e5-base est meilleur que e5-small au niveau passage ; BM25 dégrade le cross-lingue.
4. Les réponses sont fidèles aux sources, citées et dans la bonne langue.

## 7. Conclusion (15 s)

Limites et perspectives : fine-tuning des embeddings, reranker multilingue, OCR des PDF arabes et passage au serveur Qdrant pour le multi-processus.
