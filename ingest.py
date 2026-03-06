"""
ETL Pipeline — Cyber Ireland 2022 Report
===============================================================
Parsing  : LlamaCloud agentic_plus (handles tables, diagrams, infographics)
Embedding: BAAI/bge-large-en-v1.5  (768-dim)
Search   : Hybrid — ChromaDB dense vector + BM25 keyword index
Chunking : Strict Page-Level (guarantees tables are never split and page #s are accurate)
"""

import os
import json
import asyncio
import pickle
import fitz
import shutil
from dotenv import load_dotenv
from llama_cloud import AsyncLlamaCloud
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

load_dotenv()

SEMAPHORE    = asyncio.Semaphore(5)
RAW_PDF      = "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"
ISOLATED_DIR = "./isolated_pages"
PERSIST_DIR  = "./chroma_db"
BM25_PATH    = "./bm25_index.pkl"
PAGES_CACHE  = "./parsed_pages.json"

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Isolate pages (spread splitting)
# ─────────────────────────────────────────────────────────────────────────────
def isolate_single_pages(input_path: str, output_dir: str) -> list[tuple[int, str]]:
    print(f"\n--- Step 1: Isolating pages ---")
    os.makedirs(output_dir, exist_ok=True)
    doc_in = fitz.open(input_path)
    paths, counter = [], 1

    for page in doc_in:
        rect = page.rect
        w, h = rect.width, rect.height
        if w > h:  # spread → split
            for clip in (
                fitz.Rect(rect.x0, rect.y0, rect.x0 + w / 2, rect.y1),
                fitz.Rect(rect.x0 + w / 2, rect.y0, rect.x1, rect.y1),
            ):
                out = fitz.open()
                p = out.new_page(width=clip.width, height=clip.height)
                p.show_pdf_page(p.rect, doc_in, page.number, clip=clip)
                path = os.path.join(output_dir, f"page_{counter}.pdf")
                out.save(path); out.close()
                paths.append((counter, path)); counter += 1
        else:
            out = fitz.open()
            p = out.new_page(width=w, height=h)
            p.show_pdf_page(p.rect, doc_in, page.number)
            path = os.path.join(output_dir, f"page_{counter}.pdf")
            out.save(path); out.close()
            paths.append((counter, path)); counter += 1

    doc_in.close()
    print(f"  ✅ {len(paths)} isolated page PDFs created")
    return paths

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Parse with LlamaCloud (with disk cache)
# ─────────────────────────────────────────────────────────────────────────────
async def parse_page(client, page_num: int, pdf_path: str) -> dict | None:
    async with SEMAPHORE:
        try:
            print(f"  Parsing page {page_num} …")
            file_obj = await client.files.create(file=pdf_path, purpose="parse")
            result   = await client.parsing.parse(
                file_id=file_obj.id,
                tier="agentic_plus",
                version="latest",
                output_options={"markdown": {"tables": {"output_tables_as_markdown": True}}},
                agentic_options={"custom_prompt": (
                    "Extract ALL text and tables exactly as they appear on this page. "
                    "Render every table in GitHub-flavoured Markdown using pipe characters. "
                    "Preserve all numbers, percentages, and statistics exactly. "
                    "If the page is purely decorative (no data), output: [Blank or Graphic Page]"
                )},
                expand=["markdown"],
            )
            md = ""
            if result.markdown and result.markdown.pages:
                md = result.markdown.pages[0].markdown or ""
            return {"page_number": page_num, "content": md.strip() or "[Blank or Graphic Page]"}
        except Exception as e:
            print(f"  ❌ Page {page_num} failed: {e}")
            return None

async def parse_all_pages(isolated_paths: list[tuple[int, str]]) -> list[dict]:
    if os.path.exists(PAGES_CACHE):
        print(f"  📦 Loading parsed pages from cache '{PAGES_CACHE}' …")
        with open(PAGES_CACHE) as f:
            return json.load(f)

    print("\n--- Step 2: Parsing with LlamaCloud agentic_plus ---")
    client  = AsyncLlamaCloud(api_key=os.environ["LLAMA_CLOUD_API_KEY"])
    tasks   = [parse_page(client, pn, path) for pn, path in isolated_paths]
    results = await asyncio.gather(*tasks)
    pages   = sorted([r for r in results if r], key=lambda x: x["page_number"])

    with open(PAGES_CACHE, "w") as f:
        json.dump(pages, f, indent=2)
    print(f"  ✅ {len(pages)} pages parsed and cached to '{PAGES_CACHE}'")
    return pages

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Page-Level Chunking
# ─────────────────────────────────────────────────────────────────────────────
def chunk_pages(pages: list[dict]) -> list[Document]:
    """
    Optimized Page-Level Chunking:
    We trust the model to read whole pages. 
    This guarantees tables are never split and page citations (Test 1) are 100% accurate.
    """
    chunks: list[Document] = []

    for page in pages:
        content = page["content"].strip()
        page_num = page["page_number"]
        
        # Skip purely decorative pages
        if content == "[Blank or Graphic Page]":
            continue

        meta = {
            "page_number": page_num, 
            "source": "Cyber Ireland 2022 Report",
            "chunk_type": "full_page"
        }
        
        # Prepend the exact page number directly into the text context
        chunks.append(Document(
            page_content=f"--- PAGE {page_num} ---\n{content}", 
            metadata=meta
        ))

    print(f"  Total Page-Level Chunks Created: {len(chunks)}")
    return chunks

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Embed: bge-large (768-dim) + BM25 keyword index
# ─────────────────────────────────────────────────────────────────────────────
def build_stores(chunks: list[Document]):
    """
    Builds TWO indexes:
    1. ChromaDB  — dense vector search
    2. BM25      — keyword/exact-match search
    """
    print("\n--- Step 4: Building dense + keyword indexes ---")
    print("  Loading BAAI/bge-large-en-v1.5 (768-dim) …")

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={"device": "cpu"}, 
        encode_kwargs={"normalize_embeddings": True},
    )

    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
        print(f"  🗑️ Cleared old '{PERSIST_DIR}' to prevent bad retrievals")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print(f"  ✅ ChromaDB: {vectorstore._collection.count()} full-page vectors stored")

    # BM25 guarantees exact-match on numbers and proper nouns
    bm25 = BM25Retriever.from_documents(chunks)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)
    print(f"  ✅ BM25 index saved to '{BM25_PATH}'")

    return vectorstore

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
async def main():
    if not os.path.exists(RAW_PDF):
        print(f"ERROR: '{RAW_PDF}' not found.")
        return

    print(f"\n=== ETL Pipeline ===")

    # 1. Isolate
    isolated = isolate_single_pages(RAW_PDF, ISOLATED_DIR)

    # 2. Parse (LlamaCloud, cached)
    pages = await parse_all_pages(isolated)

    # 3. Chunk
    print("\n--- Step 3: Page-Level Chunking ---")
    chunks = chunk_pages(pages)

    # 4. Embed + BM25
    build_stores(chunks)

    print(f"\n✅  ETL complete!")
    print(f"    Dense index : {PERSIST_DIR}/")
    print(f"    Keyword idx : {BM25_PATH}")
    print(f"    Page cache  : {PAGES_CACHE}")
    print(f"\n→  You are ready to run the FastAPI backend!")

if __name__ == "__main__":
    asyncio.run(main())