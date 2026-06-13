#!/bin/bash
set -e

echo "============================================"
echo "  RAG Chatbot — Docker Startup"
echo "============================================"

# Validate required env var
if [ -z "$OPENAI_API_KEY" ]; then
  echo ""
  echo "ERROR: OPENAI_API_KEY is not set."
  echo "Pass it with:  -e OPENAI_API_KEY=sk-..."
  echo ""
  exit 1
fi

# Show mounted paths
echo "PDF folder     : $PDF_FOLDER"
echo "Templates dir  : $TEMPLATES_DIR"
echo "ChromaDB dir   : $CHROMA_DIR"
echo "BM25 index     : $BM25_PATH"
echo ""

# Count PDFs
PDF_COUNT=$(find "$PDF_FOLDER" -maxdepth 1 -name "*.pdf" 2>/dev/null | wc -l)
echo "Found $PDF_COUNT PDF file(s) in $PDF_FOLDER"

# Run ingestion if:
#   - there are PDFs, AND
#   - chroma_db is empty OR FORCE_INGEST=true
CHROMA_POPULATED=$(find "$CHROMA_DIR" -mindepth 1 2>/dev/null | head -1)

if [ "$PDF_COUNT" -gt 0 ] && { [ -z "$CHROMA_POPULATED" ] || [ "$FORCE_INGEST" = "true" ]; }; then
  echo ""
  echo "Running ingestion pipeline..."
  python ingest.py
  echo ""
else
  if [ "$PDF_COUNT" -eq 0 ]; then
    echo "WARNING: No PDFs found — skipping ingestion. Mount your PDF folder and restart."
  else
    echo "Vector store already populated — skipping ingestion."
    echo "Set FORCE_INGEST=true to re-ingest."
  fi
fi

echo ""
echo "Starting FastAPI server on port 8000..."
echo "Open http://localhost:8000 in your browser."
echo "============================================"

exec uvicorn main:app --host 0.0.0.0 --port 8000
