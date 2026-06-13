# RAG Chatbot — Docker Setup

## Folder layout expected on your machine

```
rag-chatbot/
├── pdfs/               ← 📂 Drop your PDF files here
├── templates/
│   └── index.html      ← 📄 The chat UI (edit freely)
├── chroma_db/          ← auto-created on first run (vector store)
├── static/             ← optional extra assets
├── .env                ← your OPENAI_API_KEY
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## One-time setup

```bash
# 1. Create your .env file
cp .env.example .env
# Edit .env and set:  OPENAI_API_KEY=sk-...

# 2. Add your PDFs
cp /path/to/your/docs/*.pdf pdfs/

# 3. Build the Docker image  (once — ~5 min first time)
docker build -t rag-chatbot .
```

---

## Run

```bash
docker compose up
```

Then open **http://localhost:8000**

On first run the container will:
1. Detect your PDFs in the mounted `pdfs/` folder
2. Run ingestion automatically (embed + store in `chroma_db/`)
3. Start the FastAPI server

Subsequent runs skip ingestion (vector store already populated).

---

## Add new PDFs without rebuilding

```bash
# 1. Copy new PDFs into pdfs/
cp new_doc.pdf pdfs/

# 2. Force re-ingestion
docker compose up -e FORCE_INGEST=true

# — OR — hit the Re-index button in the chat UI
```

---

## Useful commands

```bash
# View live logs
docker compose logs -f

# Stop
docker compose down

# Force re-ingest on next start
FORCE_INGEST=true docker compose up

# Check health
curl http://localhost:8000/health

# Run ingestion manually inside the container
docker exec rag-chatbot python ingest.py
```

---

## Volume mounts explained

| Local path     | Container path    | Purpose                              |
|----------------|-------------------|--------------------------------------|
| `./pdfs/`      | `/data/pdfs`      | Your PDF source files                |
| `./templates/` | `/data/templates` | `index.html` chat UI                 |
| `./chroma_db/` | `/data/chroma_db` | Persisted vector store (survives restarts) |
| `./static/`    | `/data/static`    | Optional CSS/JS assets               |

---

## Environment variables

| Variable        | Required | Default          | Description                          |
|-----------------|----------|------------------|--------------------------------------|
| `OPENAI_API_KEY`| ✅ Yes   | —                | Your OpenAI API key                  |
| `FORCE_INGEST`  | No       | `false`          | Set `true` to re-ingest on startup   |
| `PDF_FOLDER`    | No       | `/data/pdfs`     | Override PDF mount path              |
| `CHROMA_DIR`    | No       | `/data/chroma_db`| Override vector store path           |
| `TEMPLATES_DIR` | No       | `/data/templates`| Override templates path              |
