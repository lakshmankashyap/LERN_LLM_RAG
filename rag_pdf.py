"""
PDF RAG Example
- PDF parsing:  PyMuPDF (fitz)
- Embeddings:   sentence-transformers (local)
- Vector DB:    ChromaDB (in-memory)
- LLM:          Ollama (local, via HTTP)

Usage:
    python rag_pdf.py --pdf your_file.pdf --ask "Your question here"
    python rag_pdf.py --pdf your_file.pdf          # interactive mode
"""

import argparse
import sys
import fitz  # PyMuPDF
import requests
import chromadb
from sentence_transformers import SentenceTransformer


# ── 1. PDF → text chunks ──────────────────────────────────────────────────────

def extract_chunks_from_pdf(pdf_path: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Extract text from every page and split into overlapping chunks."""
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text() + "\n"
    doc.close()

    # Simple character-level chunking with overlap
    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunk = full_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap  # slide forward with overlap

    return chunks


# ── 2. Build vector index from PDF ───────────────────────────────────────────

def build_index(pdf_path: str):
    print(f"Extracting text from: {pdf_path}")
    chunks = extract_chunks_from_pdf(pdf_path)
    print(f"Created {len(chunks)} chunks from the PDF.")

    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    print("Indexing chunks into ChromaDB...")
    client = chromadb.Client()
    collection = client.create_collection("pdf_knowledge")

    embeddings = embedder.encode(chunks).tolist()
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk{i}" for i in range(len(chunks))],
    )
    print(f"Indexed {len(chunks)} chunks.\n")
    return embedder, collection


# ── 3. RAG query ─────────────────────────────────────────────────────────────

def rag_query(question: str, embedder, collection, top_k: int = 3) -> str:
    q_embedding = embedder.encode([question]).tolist()

    results = collection.query(query_embeddings=q_embedding, n_results=top_k)
    context_chunks = results["documents"][0]
    context = "\n\n".join(f"[{i+1}] {chunk}" for i, chunk in enumerate(context_chunks))

    prompt = f"""Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3.2", "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


# ── 4. CLI entry point ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PDF RAG with local Ollama")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--ask", default=None, help="Single question (omit for interactive mode)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve (default 3)")
    args = parser.parse_args()

    embedder, collection = build_index(args.pdf)

    if args.ask:
        # Single-question mode
        print(f"Q: {args.ask}")
        answer = rag_query(args.ask, embedder, collection, top_k=args.top_k)
        print(f"A: {answer}")
    else:
        # Interactive mode
        print("Interactive mode — type your question (or 'quit' to exit).\n")
        while True:
            try:
                question = input("Q: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                sys.exit(0)

            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if not question:
                continue

            answer = rag_query(question, embedder, collection, top_k=args.top_k)
            print(f"A: {answer}\n{'-'*60}")


if __name__ == "__main__":
    main()
