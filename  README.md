# Local LLM + RAG — Setup Guide

> Run a fully offline Retrieval-Augmented Generation pipeline on your MacBook Air M2.

---

## Your System

| Component | Detail                           |
| --------- | -------------------------------- |
| Machine   | MacBook Air (Mac14,2)            |
| Chip      | Apple M2                         |
| Cores     | 8 (4 performance + 4 efficiency) |
| RAM       | 16 GB unified memory             |
| Free Disk | ~42 GB                           |
| Python    | 3.13.2 ✅                        |
| Homebrew  | 5.1.0 ✅                         |
| Ollama    | 0.12.0 ✅                        |

---

## What is RAG?

```
Your Question
     │
     ▼
[Embed question] ──► [Vector DB: find similar docs] ──► top-k chunks
                                                              │
                                                              ▼
                                              [Prompt = context + question]
                                                              │
                                                              ▼
                                                    [Ollama local LLM]
                                                              │
                                                              ▼
                                                          Answer
```

**RAG = Retrieval-Augmented Generation**
Instead of relying on the LLM's training data alone, RAG first searches a knowledge base for relevant chunks, then passes them as context to the LLM — giving accurate, grounded answers.

---

## Stack

| Component  | Tool                                         | Purpose                          |
| ---------- | -------------------------------------------- | -------------------------------- |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) | Converts text → vectors locally |
| Vector DB  | `ChromaDB` (in-memory)                     | Stores & searches embeddings     |
| LLM        | `Ollama` (llama3.2)                        | Generates answers locally        |

Everything runs **100% offline** — no API keys, no cloud, no cost.

---

## Installation

### Step 1 — Start Ollama

```bash
ollama serve &
```

### Step 2 — Pull a model

```bash
ollama pull llama3.2
```

> Downloads ~5 GB (one-time only). Other options:

| Model           | Size  | Speed     | Best For              |
| --------------- | ----- | --------- | --------------------- |
| `llama3.2:3b` | ~2 GB | Very fast | Simple Q&A            |
| `llama3.2`    | ~5 GB | Fast      | **Recommended** |
| `mistral:7b`  | ~4 GB | Fast      | General use           |
| `llama3.1:8b` | ~5 GB | Fast      | Better quality        |

### Step 3 — Install Python packages

```bash
pip3 install chromadb sentence-transformers requests
```

### Step 4 — Run the example

```bash
cd ~/local_rag_example
python3 rag.py
```

---

## Project Structure

```
local_rag_example/
├── rag.py        # Main RAG script
└── README.md     # This file
```

---

## How the Code Works

### 1. Load documents into vector DB

```python
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(DOCUMENTS).tolist()
collection.add(documents=DOCUMENTS, embeddings=embeddings, ids=[...])
```

### 2. Embed the user question & retrieve similar chunks

```python
q_embedding = embedder.encode([question]).tolist()
results = collection.query(query_embeddings=q_embedding, n_results=3)
```

### 3. Send context + question to local LLM

```python
requests.post("http://localhost:11434/api/generate", json={
    "model": "llama3.2",
    "prompt": f"Context:\n{context}\n\nQuestion: {question}",
    "stream": False
})
```

---

## Expected Output

```
Loading embedding model...
Indexing documents...
Indexed 7 documents.

Q: What is RAG?
A: RAG stands for Retrieval-Augmented Generation. It combines search with LLMs.
------------------------------------------------------------
Q: Who created Python?
A: Python was created by Guido van Rossum.
------------------------------------------------------------
Q: What is the capital of France?
A: Paris, France.
------------------------------------------------------------
Q: What is the speed of light?
A: I don't know.
------------------------------------------------------------
```

---

## Troubleshooting

| Problem                              | Fix                                                                                  |
| ------------------------------------ | ------------------------------------------------------------------------------------ |
| `connection refused` on port 11434 | Run `ollama serve &` first                                                         |
| Model not found                      | Run `ollama pull llama3.2`                                                         |
| Slow response                        | Use smaller model:`ollama pull llama3.2:3b`                                        |
| `pip3 install` fails               | Try `pip3 install --break-system-packages chromadb sentence-transformers requests` |
| Check available models               | Run `ollama list`                                                                  |

---

## Why M2 is Great for Local LLMs

- **Unified memory** — CPU and GPU share the same 16 GB RAM, so no data transfer bottleneck
- **Metal 3 GPU** — Ollama uses Metal acceleration automatically on Apple Silicon
- **Efficiency cores** — background tasks don't slow down inference

---

## Next Steps

- **Add your own documents** — replace `DOCUMENTS` list in `rag.py` with your own text
- **Load from files** — read `.txt`, `.pdf`, or `.csv` files into the vector DB
- **Persist the DB** — use `chromadb.PersistentClient(path="./db")` to save embeddings to disk
- **Web UI** — add a simple Flask/FastAPI frontend for a chat interface
