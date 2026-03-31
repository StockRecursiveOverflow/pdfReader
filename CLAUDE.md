# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

This project uses `uv` for dependency management.

```bash
# Install dependencies
uv sync

# Run the ingest pipeline
uv run python ingest.py

# Run the main entry point
uv run python main.py

# Run the FastAPI server (when implemented)
uv run uvicorn main:app --reload

# List available Gemini models
uv run python list_models.py
```

## Environment

Requires a `GEMINI_API_KEY` environment variable for Gemini embedding and model access.

## Architecture

This is an early-stage RAG (Retrieval-Augmented Generation) pipeline for reading and querying documents:

- **`ingest.py`** — Ingestion pipeline: reads text from `data/`, chunks it (200 chars per chunk), embeds each chunk via Gemini (`models/gemini-embedding-001`), and stores chunks + embeddings in an in-memory ChromaDB collection named `"docs"`.
- **`main.py`** — Entry point (currently a placeholder; intended to become a FastAPI app).
- **`list_models.py`** — Utility script to inspect available Gemini models and their supported methods.
- **`data/`** — Input documents directory. `ingest.py` currently reads `data/test.txt`.

**Key architectural note:** ChromaDB is initialized as an in-memory client in `ingest.py`, meaning ingested data does not persist between runs. Switching to a persistent client (`chromadb.PersistentClient`) will be needed for a production setup.

The dependency set (FastAPI + uvicorn + openai) suggests the planned architecture is: ingest documents → query via a REST API, with potential support for OpenAI models alongside Gemini.
