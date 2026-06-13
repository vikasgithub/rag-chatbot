# ── Stage 1: builder — install dependencies ────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# System deps needed by PyMuPDF, sentence-transformers, chromadb
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libglib2.0-0 libgl1 git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --prefix=/install --no-cache-dir -r requirements.txt


# ── Stage 2: runtime — lean final image ───────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Runtime system libs only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY ingest.py  .
COPY main.py    .

# Create mount-point directories
# These are overridden at runtime by docker volume mounts:
#   /data/pdfs       ← your PDF folder
#   /data/templates  ← your templates folder (index.html)
#   /data/chroma_db  ← persisted vector store (survives container restarts)
RUN mkdir -p /data/pdfs /data/templates /data/chroma_db /data/static

# Pre-download the cross-encoder model so the image is self-contained
# (no internet needed at runtime on your company laptop)
RUN python -c "\
from sentence_transformers import CrossEncoder; \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# Point the app at /data/* instead of local relative paths
ENV PDF_FOLDER=/data/pdfs \
    CHROMA_DIR=/data/chroma_db \
    BM25_PATH=/data/bm25.pkl \
    TEMPLATES_DIR=/data/templates \
    STATIC_DIR=/data/static

EXPOSE 8000

# Entrypoint: ingest PDFs first, then start the server
COPY docker-entrypoint.sh .
RUN chmod +x docker-entrypoint.sh

ENTRYPOINT ["./docker-entrypoint.sh"]
