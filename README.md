# Keyword Retrieval Lab + Sarvam Summary

This project combines a classic keyword-based retrieval pipeline with a Sarvam summary and text-to-speech layer:

Ingest -> Preprocess -> Chunk -> Index -> Retrieve -> Summarize -> Speak

It supports HTML, PDF, and plain text uploads, lets you tune preprocessing and chunking, retrieves the most relevant chunks, and then turns those chunks into a concise Sarvam-generated answer with optional translation and audio.

## Features
- File upload or pasted text input
- Preprocessing: lowercase, HTML stripping, punctuation removal, tokenization, stop words, stemming, lemmatization
- Chunking: fixed-size, sentence, paragraph, recursive, semantic (heuristic)
- Output view for sentence, recursive, and semantic chunking side by side
- Retrieval: Pinecone vector search, ChromaDB vector search, TF-IDF + cosine, BM25, or cosine on TF
- LlamaIndex vector search with persisted local storage and OpenAI embeddings
- Sarvam summary based on retrieved chunks
- RAGAS batch evaluation with an uploaded or pasted golden dataset
- Ollama-backed evaluation pipeline for grounded answer generation, scoring, and metric inspection
- Optional translation and text-to-speech output with Sarvam
- Persistent Chroma collections stored locally in `chroma_db/`
- Local SQLite chunk catalog stored in `chunk_store.sqlite3`

## Run Locally
1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Add your Sarvam API key:

```powershell
$env:SARVAM_API_KEY="your_api_key_here"
$env:SARVAM_TIMEOUT_SECONDS="30"
```

3. Optional: enable Pinecone indexing and retrieval:

```powershell
$env:PINECONE_API_KEY="your_pinecone_api_key"
$env:PINECONE_INDEX_NAME="keyword-ret-sys"
$env:PINECONE_TECHNIQUE_INDEX_NAME="keyword-ret-sys-chunk-techniques"
$env:PINECONE_CLOUD="aws"
$env:PINECONE_REGION="us-east-1"
```

The app stores each chunk as a separate Pinecone vector inside a document-specific namespace and mirrors the full chunk text plus metadata in `chunk_store.sqlite3`. The chunking comparison output uses the dedicated technique index so sentence, recursive, semantic, and the active retrieval chunks land in a separate Pinecone index.

4. Optional: enable the RAG evaluation flow with Ollama:

```powershell
$env:OLLAMA_BASE_URL="http://localhost:11434"
$env:OLLAMA_GENERATOR_MODEL="llama3.1"
$env:OLLAMA_EVALUATOR_MODEL="llama3.1"
$env:OLLAMA_EMBEDDINGS_MODEL="nomic-embed-text"
$env:OLLAMA_API_KEY=""
```

The evaluation UI accepts a golden dataset in JSON, JSONL, or CSV. Each row must include `question`, and `ground_truth` is optional but recommended for the full metric set.

5. Optional: enable the LlamaIndex retrieval backend:

```powershell
$env:OPENAI_API_KEY="your_openai_api_key"
$env:LLAMAINDEX_EMBED_MODEL="text-embedding-3-small"
```

When `OPENAI_API_KEY` is set, the app can use the new `LlamaIndex Vector Search` retrieval option and will persist per-document indexes under `llamaindex_storage/`.

6. Start the app:

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Notes
- If `SARVAM_API_KEY` is missing, the app still retrieves supporting chunks but will not generate the Sarvam summary or audio.
- If `PINECONE_API_KEY` is configured, Pinecone becomes the default retrieval backend; otherwise the app defaults to ChromaDB.
- If `PINECONE_API_KEY` is configured, Pinecone remains the default retrieval backend; otherwise the app defaults to ChromaDB.
- Lemmatization is a lightweight, rule-based pass with no external corpora.
- Semantic chunking is heuristic and does not use embeddings.
- ChromaDB remains available as an offline retrieval backend with the same deterministic local hashing embedding.
- LlamaIndex uses OpenAI embeddings and persists its local index files under `llamaindex_storage/`.
- The chunking comparison view can build several chunking-specific LlamaIndex stores the first time you run a document, so the initial OpenAI embedding cost may be higher than a single-index flow.
- Pinecone uses the same deterministic 384-dimensional hashing embedding as the local Chroma backend, so both retrieval modes rank the same chunk representation.
- Lexical retrieval modes are still available when you want to compare ChromaDB against TF-IDF, BM25, or TF cosine scoring.
