# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Hyper-RAG is a hypergraph-driven Retrieval-Augmented Generation system designed to combat LLM hallucinations through comprehensive relationship modeling. It uses hypergraphs (via Hypergraph-DB) to model beyond-pairwise correlations in domain-specific knowledge, outperforming traditional Graph RAG and Light RAG approaches.

**Key Differentiators:**
- Uses native hypergraph database (Hypergraph-DB) for modeling high-order entity relationships
- Supports three query modes: `naive` (standard RAG), `hyper` (full hypergraph), and `hyper-lite` (lightweight variant)
- Includes a full-stack Web UI (React + FastAPI) for visualization and management
- Validated on medical domain datasets with 12.3% average improvement over direct LLM use

## Architecture

### Core Components

**hyperrag/** - Main RAG engine package
- `hyperrag.py`: Main HyperRAG class with query modes and configuration
- `operate.py`: Core operations (chunking, entity extraction, query implementations)
- `storage.py`: Storage abstractions (JsonKVStorage, NanoVectorDBStorage, HypergraphStorage)
- `llm.py`: LLM and embedding function wrappers (OpenAI integration)
- `prompt.py`: Prompt templates for entity extraction and query generation
- `base.py`: Abstract base classes and data structures (QueryParam, StorageNameSpace)
- `utils.py`: Utilities (EmbeddingFunc, logging, hash computation)

**web-ui/** - Full-stack visualization and management interface
- `backend/main.py`: FastAPI server with REST and WebSocket APIs
- `backend/db.py`: Database operations for hypergraph CRUD
- `backend/file_manager.py`: File upload and document processing management
- `backend/hyperdb/`: Local hypergraph database implementation
- `frontend/`: React application with Ant Design, AntV G6 for graph visualization

**reproduce/** - Research reproduction scripts
- `Step_0.py`: Data preprocessing
- `Step_1.py`: Build knowledge hypergraphs and vector databases
- `Step_2_extract_question.py`: Extract questions from datasets
- `Step_3_response_question.py`: Run Hyper-RAG to generate responses

**evaluate/** - Evaluation scripts
- `evaluate_by_scoring.py`: Scoring-based evaluation (requires reference answers)
- `evaluate_by_selection.py`: Selection-based evaluation (binary comparison)

### Data Flow

1. **Document Insertion**: Text → Chunking → Entity/Relation Extraction → Hypergraph + Vector Storage
2. **Query Processing**: Question → Entity/Relation Retrieval → Hypergraph Diffusion → Context Assembly → LLM Response
3. **Storage**: Working directory contains `kv_store_*.json`, `vdb_*.json`, and `*.hgdb` files

## Development Commands

### Initial Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Configure LLM and embedding API
cp config_temp.py my_config.py
# Edit my_config.py with your API credentials:
# - LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
# - EMB_BASE_URL, EMB_API_KEY, EMB_MODEL, EMB_DIM
```

### Running Examples

```bash
# Quick demo with toy example
python examples/hyperrag_demo.py

# Full research reproduction pipeline
python reproduce/Step_0.py          # Preprocess data
python reproduce/Step_1.py          # Build hypergraphs
python reproduce/Step_2_extract_question.py  # Extract questions
python reproduce/Step_3_response_question.py # Generate responses

# Evaluation
python evaluate/evaluate_by_scoring.py    # Scoring-based eval
python evaluate/evaluate_by_selection.py  # Selection-based eval
```

### Web UI Development

```bash
# Backend (from web-ui/backend/)
pip install -r requirements.txt
fastapi dev main.py  # Development server on port 8000

# Frontend (from web-ui/frontend/)
npm install          # or pnpm install
npm run dev          # Development server on port 5173

# Docker deployment (from web-ui/)
docker-compose up
```

### API Documentation

Access FastAPI interactive docs at `http://127.0.0.1:8000/docs` when backend is running.

## Configuration

### API Configuration (my_config.py)

Must create `my_config.py` from `config_temp.py` with:
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`: OpenAI-compatible LLM endpoint
- `EMB_BASE_URL`, `EMB_API_KEY`, `EMB_MODEL`, `EMB_DIM`: Embedding model settings

### HyperRAG Parameters

Key initialization parameters in HyperRAG class:
- `working_dir`: Cache directory for storage files
- `chunk_token_size`: Text chunk size (default 1200)
- `entity_extract_max_gleaning`: Entity extraction rounds (default 1)
- `llm_model_func`: Async callable for LLM completions
- `embedding_func`: EmbeddingFunc instance wrapping embedding callable

### Query Modes

Configure via `QueryParam(mode=...)`:
- `"naive"`: Standard RAG (text chunks only)
- `"hyper"`: Full hypergraph retrieval with entity/relation context
- `"hyper-lite"`: Lightweight variant (2x faster, similar performance)

Additional QueryParam options:
- `top_k`: Number of results to retrieve
- `max_token_for_text_unit`, `max_token_for_entity_context`, `max_token_for_relation_context`
- `only_need_context`: Return context only (no LLM generation)
- `response_type`: Output format hint
- `return_type`: "json" for structured output

## Key Implementation Patterns

### Async Operations

All core operations are async-first:
- Use `await rag.ainsert(texts)` for document insertion
- Use `await rag.aquery(question, param)` for queries
- Sync wrappers available: `rag.insert()`, `rag.query()`

### Working Directory Structure

```
working_dir/
├── kv_store_full_docs.json          # Full document cache
├── kv_store_text_chunks.json        # Text chunks
├── kv_store_llm_response_cache.json # LLM response cache
├── vdb_chunks.json                  # Chunk embeddings
├── vdb_entities.json                # Entity embeddings
├── vdb_relations.json               # Relation embeddings
└── hypergraph.hgdb                  # Hypergraph database
```

### Error Handling

Document insertion includes retry logic (see examples/hyperrag_demo.py):
```python
def insert_texts_with_retry(rag, texts, retries=3, delay=5):
    for _ in range(retries):
        try:
            rag.insert(texts)
            return
        except Exception as e:
            print(f"Error: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)
```

### Web UI Integration

Backend stores settings in `settings.json` with:
- API keys (masked when retrieved)
- Model configuration (provider, name, base URL)
- Selected database
- Embedding model settings

File upload flow:
1. Upload → File saved with metadata (file_id, database_name)
2. Embed → Content extracted and inserted into HyperRAG instance per database
3. Status tracking: uploaded → processing → embedded/error

WebSocket endpoint `/ws` provides real-time logs during document processing.

## Testing

Test files in `web-ui/backend/`:
- `test_hyperrag_api.py`: HyperRAG API integration tests
- `test_file_api.py`: File upload and embedding tests
- `test_websocket_logs.py`: WebSocket logging tests
- `test_database_name.py`: Database management tests

## Dependencies

Key external dependencies:
- `hypergraph-db`: Native hypergraph database backend
- `nano-vectordb`: Lightweight vector storage
- `openai`: LLM/embedding API client
- `tiktoken`: Token counting
- `fastapi`, `uvicorn`: Web framework (backend)
- `aiohttp`: Async HTTP client

## Notes

- Default LLM model is `gpt-4o-mini`, embedding is `text-embedding-3-small` (1536 dim)
- Cache directory defaults to `./caches/{data_name}/` or timestamped `./HyperRAG_cache_*`
- Web UI stores uploaded files in `web-ui/backend/files/` organized by database
- Multiple HyperRAG instances can be active simultaneously (one per database)
- Dataset downloads available at: https://pan.baidu.com/s/1mrDJVpMW59gLtRRSXafXdw?pwd=w642
