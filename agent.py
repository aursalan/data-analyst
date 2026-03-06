"""
Agentic Backend — Cyber Ireland 2022 Report
===========================================
Architecture : LangGraph ReAct Agent
Observability: LangSmith (via environment variables)
Retrieval    : Hybrid BM25 + Dense vector (Reciprocal Rank Fusion)
LLM          : Qwen-122B (via NVIDIA NIM Cloud API)
Math Tool    : Python REPL (Self-healing code execution)
"""

import os
import sys
import math
import pickle
import traceback
import subprocess
import tempfile
import textwrap
import re
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langchain_community.retrievers import BM25Retriever
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

load_dotenv()

PERSIST_DIR = "./chroma_db"
BM25_PATH   = "./bm25_index.pkl"

# ─────────────────────────────────────────────────────────────────────────────
# 1. HYBRID RETRIEVER
# ─────────────────────────────────────────────────────────────────────────────
print("Loading ChromaDB ...")
_embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)
_vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=_embeddings)
_dense = _vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 15}, 
)

print("Loading BM25 index ...")
with open(BM25_PATH, "rb") as f:
    _bm25: BM25Retriever = pickle.load(f)
_bm25.k = 6 

class HybridRetriever:
    """Manual Reciprocal Rank Fusion (RRF) over dense MMR + BM25."""
    def __init__(self, dense, bm25, dense_weight=0.6, bm25_weight=0.4, k=6):
        self.dense        = dense
        self.bm25         = bm25
        self.dense_weight = dense_weight
        self.bm25_weight  = bm25_weight
        self.k            = k

    def invoke(self, query: str):
        dense_docs = self.dense.invoke(query)
        bm25_docs  = self.bm25.invoke(query)

        scores: dict[str, float] = {}
        doc_map: dict[str, object] = {}

        def _id(doc):
            return f"{doc.metadata.get('page_number','?')}::{doc.page_content[:80]}"

        for rank, doc in enumerate(dense_docs):
            did = _id(doc)
            scores[did]  = scores.get(did, 0) + self.dense_weight / (rank + 60)
            doc_map[did] = doc

        for rank, doc in enumerate(bm25_docs):
            did = _id(doc)
            scores[did]  = scores.get(did, 0) + self.bm25_weight / (rank + 60)
            doc_map[did] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[did] for did, _ in ranked[: self.k]]

_retriever = HybridRetriever(_dense, _bm25, dense_weight=0.6, bm25_weight=0.4, k=6)
print(f"✅ Hybrid retriever ready — {_vectorstore._collection.count()} vectors")


# ─────────────────────────────────────────────────────────────────────────────
# 2. TOOLS
# ─────────────────────────────────────────────────────────────────────────────
class SearchInput(BaseModel):
    query: str = Field(
        description=(
            "Search query. CRITICAL: Use MAXIMUM 1 to 3 broad keywords (e.g., 'firm locations', 'taxonomy'). "
            "DO NOT use long phrases, full sentences, or highly specific combinations of constraints."
        )
    )

@tool(args_schema=SearchInput)
def cyber_ireland_search(query: str) -> str:
    """
    Searches the Cyber Ireland 2022 Report using hybrid semantic + keyword search.
    Always call this FIRST before attempting any answer.
    """
    docs = _retriever.invoke(query)
    if not docs:
        return "No results found. Try a different query."
    parts = []
    for doc in docs:
        page  = doc.metadata.get("page_number", "?")
        ctype = doc.metadata.get("chunk_type", "")
        label = f"PAGE {page}" + (f" | {ctype}" if ctype else "")
        parts.append(
            f"[SOURCE — {label}]\n"
            f"{doc.page_content.strip()}\n"
            f"[END SOURCE — PAGE {page}]"
        )
    return "\n\n---\n\n".join(parts)


class PythonCodeInput(BaseModel):
    code: str = Field(
        description=(
            "Valid Python code to execute. "
            "MANDATORY for any math, percentages, or growth rate calculations. "
            "Always use print() to output results. "
            "Use clean_num(val) to safely convert string percentages/currencies to floats."
        )
    )

@tool(args_schema=PythonCodeInput)
def python_repl(code: str) -> str:
    """Executes Python code. Always delegate math to this tool."""
    safe_prelude = textwrap.dedent("""
    import math
    import statistics
    import re

    def clean_num(val):
        if isinstance(val, (int, float)): return float(val)
        cleaned = re.sub(r'[^0-9.-]', '', str(val))
        return float(cleaned) if cleaned else 0.0
    """)

    if "print(" not in code:
        code += "\nprint('Result:', locals())"
    
    full_code = safe_prelude + "\n" + textwrap.dedent(code)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(full_code)
        tmp_path = tmp.name

    """ 
    This uses local subprocess execution for prototyping the autonomous math tool.
    In a production environment, this would be isolated inside a secure, 
    ephemeral sandbox (e.g., Docker, AWS Lambda, or E2B) to prevent RCE vulnerabilities.
    """    

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        if result.returncode != 0:
            return f"Code error:\n{stderr}\nHint: Did you forget to use clean_num() on a string? Fix the code and try again."
        if not stdout:
            return "Code ran successfully but produced no output. Add print() statements."
        return stdout

    except subprocess.TimeoutExpired:
        return "Execution timed out (10s limit). Simplify the code."
    except Exception as e:
        return f"Execution failed: {e}"
    finally:
        os.unlink(tmp_path)

TOOLS = [cyber_ireland_search, python_repl]


# ─────────────────────────────────────────────────────────────────────────────
# 3. LLM & GRAPH
# ─────────────────────────────────────────────────────────────────────────────
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY") 

print("LLM: Qwen-122B via NVIDIA NIM")

_llm = ChatOpenAI(
    model="qwen/qwen3.5-122b-a10b", 
    api_key=NVIDIA_API_KEY,
    base_url="https://integrate.api.nvidia.com/v1", 
    temperature=0.0 
)

SYSTEM = """You are an autonomous, highly precise data extraction and analysis agent.
Your objective is to route queries to your tools, evaluate the retrieved context, and output factual, cited answers.

CRITICAL OPERATING RULES:
1. SEARCH FIRST: You must ALWAYS use the search tool before attempting to answer. Rely ONLY on the retrieved context.
2. QUERY TRANSLATION & EXPANSION (CRITICAL): 
   - Documents often use formal taxonomies, specific proper nouns, or different terminology than the user's prompt.
   - BEFORE searching, use your internal reasoning to brainstorm synonyms and translate the user's concepts.
   - Translate broad geographic zones into specific major cities, counties, or states.
   - Translate industry jargon, slang, or colloquialisms into formal business or academic classifications.
   - Search using these specific, translated keywords.
3. KEEP SEARCHES SHORT: Search queries MUST be 1 to 3 words maximum to optimize keyword retrieval.
4. NO MENTAL MATH: For any calculations (percentages, growth rates, differences, sums), you MUST use the `python_repl` tool. 
   - Always include `print()` in your Python code to capture the output.
5. CITATIONS: Every number or factual claim in your final answer MUST include a citation format like [Page X], extracted exactly from the [SOURCE] tags.
6. ANTI-LOOP: If a search returns empty or irrelevant results, DO NOT repeat the exact same search. Brainstorm new synonyms, abstract your terms, or try broader keywords.

Do not add conversational filler. Be direct, factual, and precise.
"""

_graph = create_react_agent(
    model=_llm,
    tools=TOOLS,
    prompt=SYSTEM,
)

def _run_agent(query: str) -> str:
    """
    Execute the LangGraph agent. 
    Execution traces and latency are automatically logged to LangSmith.
    Returns only the final answer string.
    """
    result = _graph.invoke(
        {"messages": [("human", query)]}, 
        config={"recursion_limit": 15}
    )

    messages = result.get("messages", [])
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "ai" and not getattr(msg, "tool_calls", None):
            if msg.content.strip():
                return str(msg.content)
                
    return "I could not generate an answer."


# ─────────────────────────────────────────────────────────────────────────────
# 4. FASTAPI
# ─────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Cyber Ireland Agentic Backend", version="4.2.0")

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str

@app.post("/query", response_model=QueryResponse)
def process_query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    try:
        answer = _run_agent(req.query)
        
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

    return QueryResponse(answer=answer)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "vectors": _vectorstore._collection.count(),
        "model": "qwen3.5-122b-a10b",
        "observability": "LangSmith Active" if os.getenv("LANGCHAIN_TRACING_V2") == "true" else "Inactive"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)