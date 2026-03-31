# pdfReader

A RAG (Retrieval-Augmented Generation) pipeline for ingesting and querying documents using Gemini embeddings and ChromaDB.

## Setup

Requires Python 3.13+ and [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

Set your Gemini API key:

```bash
export GEMINI_API_KEY=your_key_here
```

## Usage

**1. Ingest documents**

Place your text file at `data/test.txt`, then run:

```bash
uv run python ingest.py
```

This chunks the text, embeds each chunk via Gemini (`models/gemini-embedding-001`), and stores everything in `./chroma_db` (persisted on disk).

**2. Query**

```bash
uv run python query.py
```

Embeds your question and retrieves the most semantically similar chunks from the stored collection.

## How it works

```
Document → chunk (200 chars) → Gemini embed → ChromaDB (./chroma_db)
                                                        ↑
Question → Gemini embed → similarity search ────────────┘ → top-k chunks
```

## Utilities

```bash
# List available Gemini models
uv run python list_models.py
```
