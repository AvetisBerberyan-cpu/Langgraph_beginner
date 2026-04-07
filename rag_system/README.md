# SimpleRAG

This folder contains a single-file LangGraph RAG example built with:

- `LangGraph` for agent flow
- `Groq` for the chat model
- `Hugging Face` for embeddings
- `Chroma` for vector storage

The main script is [SimpleRAG.py](/home/cm-arm-08-l/Desktop/langgraph/rag_system/SimpleRAG.py).

## What It Does

`SimpleRAG.py` handles the full RAG pipeline in one file:

1. Loads documents from the `documents/` folder
2. Splits them into chunks
3. Stores chunks in a persistent Chroma database
4. Exposes a retriever tool to the agent
5. Uses Groq to answer questions with retrieved context

## Folder Structure

```text
rag_system/
├── documents/
├── chroma_db/
├── SimpleRAG.py
└── README.md
```

## Requirements

Make sure your virtual environment has these packages:

```bash
pip install langgraph langchain-groq langchain-huggingface langchain-chroma chromadb sentence-transformers python-dotenv
```

You also need a Groq API key in your environment:

```bash
export GROQ_API_KEY="your_api_key_here"
```

If you use a `.env` file, `SimpleRAG.py` will load it automatically with `python-dotenv`.

## Default Data Paths

By default, the script uses:

- documents directory: [documents](/home/cm-arm-08-l/Desktop/langgraph/rag_system/documents)
- Chroma directory: [chroma_db](/home/cm-arm-08-l/Desktop/langgraph/rag_system/chroma_db)
- collection name: `ai_engineering_docs`
- embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Groq model: `llama-3.3-70b-versatile`

## How To Run

### 1. Build the index and start the agent

```bash
python rag_system/SimpleRAG.py --rebuild
```

This will:

- load the source documents
- rebuild the Chroma collection
- start the interactive question-answer loop

### 2. Start the agent without rebuilding

```bash
python rag_system/SimpleRAG.py
```

Use this when the Chroma database already exists and you only want to query it.

## Example Usage

```bash
python rag_system/SimpleRAG.py --rebuild
```

Then ask:

```text
What is RAG in AI engineering?
```

Type `exit` or `quit` to stop.

## Useful Flags

### Change document location

```bash
python rag_system/SimpleRAG.py --input-dir rag_system/documents --rebuild
```

### Change file pattern

```bash
python rag_system/SimpleRAG.py --glob '*.txt' --rebuild
```

### Change embedding model

```bash
python rag_system/SimpleRAG.py \
  --embedding-model sentence-transformers/all-MiniLM-L6-v2 \
  --rebuild
```

### Change retrieval depth

```bash
python rag_system/SimpleRAG.py --top-k 5
```

### Change chunking settings

```bash
python rag_system/SimpleRAG.py \
  --chunk-size 700 \
  --chunk-overlap 150 \
  --rebuild
```

### Change Chroma collection or storage directory

```bash
python rag_system/SimpleRAG.py \
  --persist-directory rag_system/chroma_db \
  --collection-name ai_engineering_docs \
  --rebuild
```

## Notes

- The script uses `@lru_cache(maxsize=1)` for embeddings, Chroma, and retriever creation so those expensive objects are reused instead of rebuilt on every tool call.
- `--local-files-only` defaults to `True`, which is useful when the embedding model is already cached locally.
- If the Chroma collection already contains data and you do not pass `--rebuild`, the script will reuse the existing index.

## Common Problems

### Groq connection error

If you see a Groq connection error, check:

- your internet connection
- `GROQ_API_KEY`
- whether Groq is reachable from your environment

### Hugging Face model loading error

If the embedding model cannot be loaded:

- make sure `sentence-transformers` is installed
- make sure the model is already cached if you use `--local-files-only`
- or run once with network access to download the model

### No documents found

Make sure the input directory exists and contains files matching the selected `--glob` pattern.

## Main File

- [SimpleRAG.py](/home/cm-arm-08-l/Desktop/langgraph/rag_system/SimpleRAG.py)
