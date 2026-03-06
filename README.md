# Data Analyst
> This repository contains a production-grade Agentic Retrieval-Augmented Generation (RAG) backend designed to autonomously query, analyze, and compute mathematical insights from the Cyber Ireland 2022 Report. Unlike standard linear RAG pipelines, this system utilizes a LangGraph ReAct Agent that orchestrates multiple tools, performs semantic query expansion, and executes self-healing Python code to prevent LLM math hallucinations.

---- 

### Setup and Execution Instructions
**1. Clone the Repository** 
```
git clone https://github.com/aursalan/data-analyst.git
cd data-analyst
```

**2. Environment Setup:**
```
python -m venv venv
```

- Activate virtual environment:
  - Windows:
  ```
  venv\Scripts\activate
  ```

  - Mac/Linux
  ```
  source venv/bin/activate
  ```

- Install dependencies:
```
pip install -r requirements.txt
```

- Create a .env file in the root directory with the following keys:
```
# Required APIs
LLAMA_CLOUD_API_KEY="your_llama_cloud_key"
NVIDIA_API_KEY="your_nvidia_nim_key"

# Optional: Observability (LangSmith)
LANGCHAIN_TRACING_V2="true"
LANGCHAIN_ENDPOINT="https://api.smith.langchain.com"
LANGCHAIN_API_KEY="your_langsmith_key"
LANGCHAIN_PROJECT="Cyber Ireland Assessment"
```

**3. Run the ETL Pipeline (Data Ingestion):**
- Ensure the `State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf` is in the root directory, then run:
```
python ingest.py
```
- This will split spreads, parse the document via LlamaCloud, chunk it by page, and build the ChromaDB and BM25 indexes.

**4. Start the FastAPI Backend:**
```
python agent.py
```

The server will start on http://0.0.0.0:8000.
You can test the agent via a POST request to /query:

```
// POST http://localhost:8000/query
{
    "query": "Compare the concentration of 'Pure-Play' cybersecurity firms in the South-West against the National Average."
}
```
---- 

### Architecture Justification
**1. ETL Strategy: LlamaCloud + Strict Page-Level Chunking**

- Standard text extractors destroy markdown tables. I chose LlamaCloud `agentic_plus` because it flawlessly preserves table structures in GitHub-flavored markdown.
- Why Page-Level Chunking? Financial and sector reports rely heavily on complex tables. Splitting a table across multiple chunks destroys its context. By strictly chunking by page, the LLM receives the entire table structure intact. Furthermore, injecting the page number directly into the chunk ensures 100% accurate page citations in the final output.

**2. Retrieval: Hybrid Search via Reciprocal Rank Fusion (RRF)**
- Dense Vectors (BAAI/bge-large-en-v1.5): Captures semantic intent (e.g., mapping "business locations" to geographical distribution sections).
- Sparse Vectors (BM25): Dense vectors struggle with exact numbers, acronyms, and proper nouns. BM25 guarantees that highly specific keywords (e.g., "Cork", "Dedicated") are retrieved instantly. I manually fused these using RRF to provide the agent with the highest-quality context.

**3. Agent Framework: LangGraph ReAct Workflow**
- A static RAG pipeline fails if the initial search misses the exact keywords. I implemented a LangGraph Reason-and-Act (ReAct) loop.
- This allows the agent to recognize when a search fails, brainstorm synonyms, and "drill down" into the data autonomously (e.g., translating user queries like "South-West" into formal document taxonomy like "Cork" before searching).

**4. Toolset: Search & Self-Healing Python REPL**
- LLMs are notoriously bad at arithmetic (e.g., calculating CAGR or percentage differences).
- Instead of relying on LLM mental math, the agent is equipped with a Python REPL Tool. The agent reads the retrieved data, writes a python script to calculate the answer, and executes it.
- Self-Healing: The tool is engineered to catch SyntaxErrors or missing print() statements and feed the traceback back to the LLM, allowing it to autonomously fix its own code.

**5. LLM: Qwen-122B via NVIDIA NIM**
- I selected `qwen3.5-122b-a10b` via the NVIDIA API. It provides frontier-level reasoning capabilities (essential for writing Python and evaluating complex tables) with high-speed inference, entirely bypassing local hardware RAM limitations.
  
----
### Limitations & Scaling for Production
While this architecture solves complex RAG challenges, a true production deployment would require the following upgrades:

**1. RCE Security Vulnerability (Python Tool):**
- Limitation: The current python_repl tool uses local subprocess.run(). This is fine for an isolated prototype, but in production, an LLM generating and executing code on the host machine is a severe Remote Code Execution (RCE) risk.
- Production Scale: I would isolate the code execution inside a secure, ephemeral sandbox environment like E2B, Docker containers, or serverless AWS Lambda functions.

**2. Context Window Inefficiency:**
- Limitation: Page-level chunking preserves table integrity, but passing 6 full pages (due to k=6) consumes a massive amount of the context window.
- Production Scale: I would implement Parent-Child Document Retrieval. The retriever would index small, localized text chunks (for high precision), but when matched, it would return the larger Parent Page to the LLM, optimizing both search accuracy and context usage.

**3. Local Vector Storage:**
- Limitation: ChromaDB and the BM25 .pkl file are currently stored locally on disk.
- Production Scale: I would migrate the dense vectors to a managed cloud database (e.g., Pinecone or Qdrant) and use Elasticsearch for the BM25 sparse index to allow for distributed, highly concurrent scaling.

----
### Observability & Tracing (LangSmith)
Because this backend uses an autonomous LangGraph agent, standard terminal logging is insufficient. I integrated LangSmith to capture the full loop.

This observability layer automatically logs:
- Exact tool inputs (e.g., the dynamically generated Python code).
- Token usage and context window consumption.
- Step-by-step latency.

Observability for test cases: 
- Test 1: https://smith.langchain.com/public/4a949852-60a8-4413-93ae-85d08e6a58d2/r
- Test 2: https://smith.langchain.com/public/1d6f945f-d6eb-4032-a7de-902a81d883f9/r
- Test 3: https://smith.langchain.com/public/f9c671a5-89cb-4fb3-abc1-e54fc5c9ab69/r
