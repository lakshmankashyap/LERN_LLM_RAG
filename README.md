# Local RAG Example

A fully local Retrieval-Augmented Generation (RAG) system — no cloud, no API keys.

| Component | Library |
|---|---|
| PDF parsing | PyMuPDF (`fitz`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB |
| LLM | Ollama (`llama3.2`) |

---

## Project Structure

```
local_rag_example/
├── rag.py          # Simple RAG with hardcoded text documents
├── rag_pdf.py      # RAG from a single PDF (no persistence)
├── ingest.py       # Index a folder of PDFs → saves to chroma_db/
├── query.py        # Query the saved index (no re-indexing needed)
├── pdfs/           # Put your PDF files here
└── chroma_db/      # Auto-created by ingest.py
```

---

## Prerequisites

**1. Install Python dependencies**

```bash
pip install sentence-transformers chromadb pymupdf requests
```

**2. Install and start Ollama**

```bash
# Install from https://ollama.com
ollama pull llama3.2
ollama serve          # runs on http://localhost:11434
```

---

## Usage

### Option A — Simple text-based RAG (`rag.py`)

Hardcoded documents, no PDF, no persistence. Good for understanding the basics.

```bash
python rag.py
```

---

### Option B — Single PDF RAG (`rag_pdf.py`)

Loads one PDF, answers questions, index is lost when the script exits.

```bash
# Single question
python rag_pdf.py --pdf ./sample.pdf --ask "What is RAG?"

# Interactive mode
python rag_pdf.py --pdf ./sample.pdf

# Control retrieved chunks
python rag_pdf.py --pdf ./sample.pdf --ask "..." --top-k 5
```

---

### Option C — Multi-PDF with persistent index (`ingest.py` + `query.py`)

Best for production use. Ingest once, query many times without re-indexing.

**Step 1 — Add your PDFs**

```bash
cp your_file1.pdf your_file2.pdf your_file3.pdf pdfs/
```

**Step 2 — Ingest (run once, or when PDFs change)**

```bash
python ingest.py --pdf-dir ./pdfs
```

Output:
```
Found 3 PDF(s): ['leave_policy.pdf', 'refund_policy.pdf', 'ai_notes.pdf']
  leave_policy.pdf → 5 chunks
  refund_policy.pdf → 4 chunks
  ai_notes.pdf → 6 chunks
Total chunks: 15
Done! Index saved to ./chroma_db
```

**Step 3 — Query anytime (no re-indexing)**

```bash
# Single question
python query.py --ask "What is the refund policy for electronics?"

# Show which PDF and page the answer came from
python query.py --ask "How many leave days?" --show-sources

# Retrieve more context chunks
python query.py --ask "Explain transformers" --top-k 5

# Interactive mode
python query.py
```

---

## How RAG Works

```
Your Question
     │
     ▼
Embed question → vector
     │
     ▼
Search ChromaDB → top-k matching chunks
     │
     ▼
Build prompt:  "Using only this context: ... Answer: ..."
     │
     ▼
Send to Ollama (llama3.2)
     │
     ▼
Answer
```

1. **Ingest** — each PDF is split into overlapping text chunks, embedded into vectors, and stored in ChromaDB on disk.
2. **Query** — your question is embedded, ChromaDB finds the most similar chunks, those chunks are passed as context to the LLM.
3. **Answer** — the LLM answers using only the retrieved context (no hallucination from training data).

---

## Options Reference

### `ingest.py`

| Flag | Default | Description |
|---|---|---|
| `--pdf-dir` | `./pdfs` | Folder containing PDF files |
| `--db-path` | `./chroma_db` | Where to save the index |
| `--chunk-size` | `500` | Characters per chunk |
| `--overlap` | `50` | Overlap between chunks |

### `query.py`

| Flag | Default | Description |
|---|---|---|
| `--ask` | — | Single question (omit for interactive mode) |
| `--top-k` | `3` | Number of chunks to retrieve |
| `--show-sources` | off | Print source PDF and page number |

### `rag_pdf.py`

| Flag | Default | Description |
|---|---|---|
| `--pdf` | required | Path to the PDF file |
| `--ask` | — | Single question (omit for interactive mode) |
| `--top-k` | `3` | Number of chunks to retrieve |

---

## Re-ingesting After Adding New PDFs

Just run `ingest.py` again — it clears the old collection and rebuilds from scratch.

```bash
cp new_document.pdf pdfs/
python ingest.py --pdf-dir ./pdfs
```
