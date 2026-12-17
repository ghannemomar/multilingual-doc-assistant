"""Client de démonstration du serveur MCP.

1. Lance le serveur MCP (stdio) via langchain-mcp-adapters et liste ses outils ;
2. appelle directement deux outils (detect_language, search_by_language) ;
3. un agent LangGraph (boucle « raisonner -> appeler un outil -> observer »)
   piloté par Gemini choisit lui-même les outils pour :
   a) ingérer un nouveau document (data/demo/ribat_monastir_fr.txt) ;
   b) répondre en anglais à partir de ce document français ;
   c) répondre à une question arabe à partir des documents français.

Usage : .venv\\Scripts\\python.exe -m src.mcp_server.client_demo
(Le dossier qdrant_storage ne doit pas être ouvert par un autre processus, ex. Streamlit.)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from src.config import ROOT
from src.rag.llm import get_chat_model

DEMO_FILE = ROOT / "data" / "demo" / "ribat_monastir_fr.txt"
SYSTEM = ("You are a multilingual document assistant. Use the MCP tools to manage and query the "
          "document index. To answer factual questions, call answer_with_citations and return its "
          "answer with the citations and source URLs. Pass the user's question to the tools exactly as written "
          "(never translate it). Always reply in the same language as the "
          "user's message (English task -> English answer, Arabic -> Arabic).")

TASKS = [
    f"Ingest the document located at {DEMO_FILE.as_posix()} (title: 'Ribat de Monastir'), "
    "then tell me its status and number of chunks.",
    "In which year did the construction of the Ribat of Monastir begin, and under whom? "
    "Use only French documents.",
    "ما هي الأطباق المحضرة بالكسكس؟ استخدم الوثائق الفرنسية فقط.",
]


def server_config() -> dict:
    """Configuration de connexion : le serveur est lancé comme sous-processus Python."""
    return {"doc_assistant": {
        "command": sys.executable,
        "args": ["-m", "src.mcp_server.server"],
        "transport": "stdio",
        "cwd": str(ROOT),
        # on transmet l'environnement courant (+ UTF-8) au serveur
        "env": {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
    }}


def content_text(content) -> str:
    """Texte d'un message (chaîne ou liste de blocs)."""
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def show(title: str, payload) -> None:
    """Affichage lisible d'un résultat."""
    print(f"\n=== {title} ===")
    print(payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=2)[:1500])


def decode_blocks(result):
    """Les résultats d'outils MCP arrivent en blocs de texte JSON : on les décode."""
    if isinstance(result, list):
        out = []
        for block in result:
            text = block.get("text", "") if isinstance(block, dict) else str(block)
            try:
                out.append(json.loads(text))
            except json.JSONDecodeError:
                out.append(text)
        return out[0] if len(out) == 1 else out
    return result


async def call_tool(tools: dict, name: str, **kwargs):
    """Appelle un outil MCP directement (sans agent)."""
    return decode_blocks(await tools[name].ainvoke(kwargs))


async def run_agent(agent, task: str) -> None:
    """Exécute une tâche avec l'agent et affiche les appels d'outils et la réponse."""
    show("Tâche", task)
    result = await agent.ainvoke({"messages": [("user", task)]})
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", None) or []:
            print(f"  -> appel d'outil : {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
    show("Réponse de l'agent", content_text(result["messages"][-1].content))


async def main() -> None:
    """Scénario complet de démonstration."""
    client = MultiServerMCPClient(server_config())
    async with client.session("doc_assistant") as session:
        from langchain_mcp_adapters.tools import load_mcp_tools
        tool_list = await load_mcp_tools(session)
        tools = {t.name: t for t in tool_list}
        show("Outils exposés par le serveur MCP", sorted(tools))

        show("detect_language('ما هو الكسكس؟')",
             await call_tool(tools, "detect_language", text="ما هو الكسكس؟"))
        hits = await call_tool(tools, "search_by_language", query="مدرج الجم الروماني", lang="en", k=3)
        show("search_by_language (question AR, documents EN)",
             [{k: h[k] for k in ("rank", "title", "lang", "score")} | {"text": h["text"][:150]} for h in hits])

        agent = create_agent(get_chat_model(), tool_list, system_prompt=SYSTEM)
        for task in TASKS:
            await run_agent(agent, task)


if __name__ == "__main__":
    asyncio.run(main())
