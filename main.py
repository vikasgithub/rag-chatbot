"""
main.py  —  RAG Chatbot API (Docker-aware)
------------------------------------------
All paths are read from environment variables so the same code
works locally and inside Docker with mounted volumes.

Environment variables:
  CHROMA_DIR     path to ChromaDB store          default: ./chroma_db
  BM25_PATH      path to BM25 pickle             default: ./bm25.pkl
  TEMPLATES_DIR  path to folder with index.html  default: ./templates
  STATIC_DIR     path to static assets folder    default: ./static
  OPENAI_API_KEY your OpenAI key

All 8 accuracy improvements active:
  #1 Tuned chunking · #2 MMR · #3 MultiQuery · #4 Cross-encoder reranker
  #5 text-embedding-3-large · #6 Strict prompt · #7 Hybrid BM25 · #8 PyMuPDF
"""

import os
import pickle
import logging
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.retrievers import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag")

# ── Paths from env ─────────────────────────────────────────────────────────────
CHROMA_DIR    = Path(os.getenv("CHROMA_DIR",    "chroma_db"))
BM25_PATH     = Path(os.getenv("BM25_PATH",     "bm25.pkl"))
TEMPLATES_DIR = Path(os.getenv("TEMPLATES_DIR", "templates"))
STATIC_DIR    = Path(os.getenv("STATIC_DIR",    "static"))

# ── Config ─────────────────────────────────────────────────────────────────────
COLLECTION      = "rag_docs"
EMBEDDING_MODEL = "text-embedding-3-large"
LLM_MODEL       = "gpt-4o-mini"
MEMORY_TURNS    = 5
TOP_K_VECTOR    = 6
TOP_K_BM25      = 6
TOP_K_RERANK    = 4
FETCH_K_MMR     = 20
MMR_LAMBDA      = 0.6
BM25_WEIGHT     = 0.4
VECTOR_WEIGHT   = 0.6
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── #6 Strict prompt ───────────────────────────────────────────────────────────
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""You are a precise and reliable document assistant. Follow these rules strictly:

1. Answer ONLY using information from the provided context. Never use outside knowledge.
2. If the answer is partially present, give what you can and clearly state what is missing.
3. If the answer is not in the context, respond: "I could not find this information in the provided documents."
4. Where possible, quote a short phrase from the source to support your answer.
5. Be concise and structured. Use markdown: bullet points, numbered lists, bold for key terms.
6. If the question is a follow-up, use Chat History to resolve pronouns and references.

Chat History:
{chat_history}

Retrieved Context:
{context}

Question: {question}

Answer:""",
)

app = FastAPI(title="RAG Chatbot API")

# Mount static files from env-configured path
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── RAG setup ──────────────────────────────────────────────────────────────────
def _load_vector_store() -> Chroma:
    if not CHROMA_DIR.exists() or not any(CHROMA_DIR.iterdir()):
        raise RuntimeError(f"Vector store not found at '{CHROMA_DIR}'. Ingestion may still be running.")
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR),
    )


def _load_bm25():
    if not BM25_PATH.exists():
        logger.warning(f"BM25 index not found at '{BM25_PATH}' — hybrid search disabled.")
        return None
    with open(BM25_PATH, "rb") as f:
        r = pickle.load(f)
    r.k = TOP_K_BM25
    return r


def _load_reranker():
    try:
        logger.info(f"Loading cross-encoder: {RERANKER_MODEL}")
        model      = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
        compressor = CrossEncoderReranker(model=model, top_n=TOP_K_RERANK)
        logger.info("Reranker ready.")
        return compressor
    except Exception as e:
        logger.warning(f"Reranker unavailable ({e}).")
        return None


def _build_chain(vector_store: Chroma) -> ConversationalRetrievalChain:
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

    # #2 MMR retriever
    mmr_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K_VECTOR, "fetch_k": FETCH_K_MMR, "lambda_mult": MMR_LAMBDA},
    )

    # #7 Hybrid BM25 + MMR
    bm25 = _load_bm25()
    base_retriever = (
        EnsembleRetriever(retrievers=[bm25, mmr_retriever], weights=[BM25_WEIGHT, VECTOR_WEIGHT])
        if bm25 else mmr_retriever
    )

    # #3 MultiQuery rewriting
    multi_query = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)

    # #4 Cross-encoder reranker
    reranker = _load_reranker()
    final_retriever = (
        ContextualCompressionRetriever(base_compressor=reranker, base_retriever=multi_query)
        if reranker else multi_query
    )

    memory = ConversationBufferWindowMemory(
        k=MEMORY_TURNS, memory_key="chat_history",
        return_messages=True, output_key="answer",
    )

    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=final_retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        return_source_documents=True,
        verbose=False,
    )


# Startup
try:
    _vector_store = _load_vector_store()
    _chain        = _build_chain(_vector_store)
    logger.info("RAG chain ready.")
except RuntimeError as exc:
    _vector_store = None  # type: ignore
    _chain        = None  # type: ignore
    logger.warning(str(exc))


# ── Schemas ────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str

class SourceDoc(BaseModel):
    source: str
    page: int
    category: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDoc]


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":             "ok",
        "vector_store_ready": _vector_store is not None,
        "bm25_ready":         BM25_PATH.exists(),
        "chroma_dir":         str(CHROMA_DIR),
        "templates_dir":      str(TEMPLATES_DIR),
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if _chain is None:
        raise HTTPException(status_code=503, detail="Vector store not ready. Check /health.")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        result = _chain.invoke({"question": req.question})
    except Exception as e:
        logger.error(f"Chain error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    seen, sources = set(), []
    for doc in result.get("source_documents", []):
        key = (doc.metadata.get("source", "unknown"), doc.metadata.get("page", 0))
        if key not in seen:
            seen.add(key)
            sources.append(SourceDoc(
                source=key[0], page=key[1],
                category=doc.metadata.get("category", "general"),
            ))
    return ChatResponse(answer=result["answer"], sources=sources)


@app.post("/ingest")
async def ingest_endpoint():
    import subprocess, sys
    proc = subprocess.run([sys.executable, "ingest.py"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=proc.stderr)
    global _vector_store, _chain
    _vector_store = _load_vector_store()
    _chain        = _build_chain(_vector_store)
    return {"detail": "Ingestion complete and chain reloaded.", "log": proc.stdout}


@app.get("/", response_class=HTMLResponse)
async def index():
    # Serve index.html from the env-configured templates dir (external mount)
    html_path = TEMPLATES_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"index.html not found at '{html_path}'. "
                   f"Mount your templates folder to {TEMPLATES_DIR}."
        )
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
