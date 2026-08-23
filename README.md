# RAG Knowledge Assistant

A resume-ready retrieval-augmented generation foundation for asking questions over private documents and webpages with traceable citations.

## Capabilities

- PDF, TXT, Markdown, and HTML document ingestion
- Webpage indexing with content cleanup
- Overlap-aware text chunking
- SQLite local development and PostgreSQL deployment support
- TF-IDF retrieval with unigram and bigram matching
- Optional sentence-transformer semantic embeddings with hybrid ranking
- Grounded responses that include ranked source citations
- Optional OpenAI answer generation with a deterministic local fallback
- FastAPI endpoints with OpenAPI documentation
- Streamlit knowledge workspace
- Isolated pytest coverage
- Docker and PostgreSQL Compose setup

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Terminal 1: API
uvicorn backend:app --reload --port 8010

# Terminal 2: dashboard
streamlit run app.py
```

Open the dashboard at `http://localhost:8501` and API docs at `http://localhost:8010/docs`.

## Test

```powershell
pytest -q
```

## Docker

```powershell
docker compose up --build
```

The API defaults to `rag.db` for local development. Set `DATABASE_URL` to a PostgreSQL URL for shared environments. For production-grade semantic retrieval, the `Retriever` boundary can be replaced with an embedding model and pgvector or Qdrant without changing the API contract.

## Advanced AI configuration

The assistant works without credentials using local extractive answers. Enable the semantic and LLM paths with environment variables:

```powershell
$env:RETRIEVAL_MODE = "hybrid"
$env:EMBEDDING_MODEL = "all-MiniLM-L6-v2"
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "gpt-4o-mini"
uvicorn backend:app --reload --port 8010
```

The first semantic query downloads the embedding model. For production, persist embeddings in PostgreSQL with pgvector or Qdrant instead of rebuilding the in-memory index per request.
