"""
ingest.py  —  RAG ingestion pipeline (Docker-aware)
----------------------------------------------------
All paths are read from environment variables so the same script
works both locally and inside Docker with mounted volumes.

Environment variables (all have sensible local defaults):
  PDF_FOLDER   path to folder containing PDF files      default: ./pdfs
  CHROMA_DIR   path to persist the ChromaDB vector store default: ./chroma_db
  BM25_PATH    path to save the BM25 pickle index        default: ./bm25.pkl

Improvements active:
  #1  Tuned chunking         : 600 chars, 200 overlap
  #5  Better embeddings      : text-embedding-3-large
  #7  BM25 hybrid index      : saved alongside ChromaDB
  #8  Better PDF parser      : PyMuPDF → PyPDF fallback
"""

import os
import sys
import pickle
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths from env (Docker mounts override these) ─────────────────────────────
PDF_FOLDER = Path(os.getenv("PDF_FOLDER", "pdfs"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "chroma_db"))
BM25_PATH  = Path(os.getenv("BM25_PATH",  "bm25.pkl"))

# ── Model / chunking config ────────────────────────────────────────────────────
COLLECTION      = "rag_docs"
CHUNK_SIZE      = 600
CHUNK_OVERLAP   = 200
EMBEDDING_MODEL = "text-embedding-3-large"  # #5

# ── Imports ────────────────────────────────────────────────────────────────────
try:
    from langchain_community.document_loaders import PyMuPDFLoader
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever


# ── #8  PDF loading ────────────────────────────────────────────────────────────
def _load_single_pdf(pdf_path: Path) -> list:
    if PYMUPDF_AVAILABLE:
        try:
            docs = PyMuPDFLoader(str(pdf_path)).load()
            if any(d.page_content.strip() for d in docs):
                print(f"  [PyMuPDF] {pdf_path.name}  ({len(docs)} pages)")
                return docs
        except Exception as e:
            print(f"  [PyMuPDF] failed ({e}), trying fallback…")
    try:
        docs = PyPDFLoader(str(pdf_path)).load()
        print(f"  [PyPDF]   {pdf_path.name}  ({len(docs)} pages)")
        return docs
    except Exception as e:
        print(f"  [PyPDF]   failed ({e}) — skipping {pdf_path.name}")
        return []


def load_pdfs(folder: Path) -> list:
    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"[ingest] No PDF files found in '{folder}'.")
        sys.exit(0)

    all_docs = []
    for pdf_path in pdf_files:
        docs = _load_single_pdf(pdf_path)
        for doc in docs:
            doc.metadata["source"]   = pdf_path.name
            doc.metadata["category"] = _infer_category(pdf_path.name)
        all_docs.extend(docs)

    print(f"\n[ingest] Loaded {len(all_docs)} pages from {len(pdf_files)} PDF(s).")
    return all_docs


def _infer_category(filename: str) -> str:
    name  = filename.lower()
    rules = {
        "finance":   ["finance", "budget", "revenue", "invoice", "annual"],
        "legal":     ["legal", "contract", "agreement", "terms", "policy"],
        "hr":        ["hr", "onboarding", "employee", "handbook", "leave"],
        "technical": ["spec", "technical", "architecture", "api", "design"],
        "manual":    ["manual", "guide", "user", "instruction"],
    }
    for category, keywords in rules.items():
        if any(kw in name for kw in keywords):
            return category
    return "general"


# ── #1  Chunking ───────────────────────────────────────────────────────────────
def split_documents(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    print(f"[ingest] Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    return chunks


# ── #5  Vector store ───────────────────────────────────────────────────────────
def build_vector_store(chunks: list) -> Chroma:
    print(f"[ingest] Embedding with {EMBEDDING_MODEL}…")
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"[ingest] ✓ ChromaDB saved → '{CHROMA_DIR}'  ({len(chunks)} vectors)")
    return vs


# ── #7  BM25 index ─────────────────────────────────────────────────────────────
def build_bm25_index(chunks: list) -> None:
    retriever = BM25Retriever.from_documents(chunks, k=6)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(retriever, f)
    print(f"[ingest] ✓ BM25 index saved → '{BM25_PATH}'")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key.startswith("sk-your"):
        print("[ingest] ERROR: Set a valid OPENAI_API_KEY.")
        sys.exit(1)

    PDF_FOLDER.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print(" RAG Ingestion Pipeline")
    print(f"  PDFs      : {PDF_FOLDER}")
    print(f"  ChromaDB  : {CHROMA_DIR}")
    print(f"  BM25      : {BM25_PATH}")
    print("=" * 50)

    docs   = load_pdfs(PDF_FOLDER)
    chunks = split_documents(docs)
    build_vector_store(chunks)
    build_bm25_index(chunks)

    print("\n[ingest] ✅ Done.")


if __name__ == "__main__":
    main()
