"""
ingest.py — Run this ONCE (or when you add new PDFs).
Reads all PDFs from a folder, chunks them, embeds them,
and saves the vector index to disk at ./chroma_db/

Usage:
    python ingest.py --pdf-dir ./pdfs
    python ingest.py --pdf-dir ./pdfs --chunk-size 600 --overlap 80
"""

import argparse
import os
import fitz  # PyMuPDF
import chromadb
from sentence_transformers import SentenceTransformer


def extract_chunks(pdf_path: str, chunk_size: int, overlap: int) -> list[dict]:
    """Return list of {text, source, page} dicts from a PDF."""
    doc = fitz.open(pdf_path)
    filename = os.path.basename(pdf_path)
    chunks = []

    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text().strip()
        if not page_text:
            continue

        # Slide a window over the page text
        start = 0
        while start < len(page_text):
            chunk = page_text[start : start + chunk_size].strip()
            if chunk:
                chunks.append({
                    "text": chunk,
                    "source": filename,
                    "page": page_num,
                })
            start += chunk_size - overlap

    doc.close()
    return chunks


def ingest(pdf_dir: str, db_path: str, chunk_size: int, overlap: int):
    pdf_files = [
        os.path.join(pdf_dir, f)
        for f in os.listdir(pdf_dir)
        if f.lower().endswith(".pdf")
    ]

    if not pdf_files:
        print(f"No PDF files found in '{pdf_dir}'")
        return

    print(f"Found {len(pdf_files)} PDF(s): {[os.path.basename(p) for p in pdf_files]}")

    # Collect all chunks from all PDFs
    all_chunks = []
    for pdf_path in pdf_files:
        chunks = extract_chunks(pdf_path, chunk_size, overlap)
        print(f"  {os.path.basename(pdf_path)} → {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Embed
    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [c["text"] for c in all_chunks]
    print("Embedding chunks (this may take a moment)...")
    embeddings = embedder.encode(texts, show_progress_bar=True).tolist()

    # Persist to disk
    print(f"\nSaving index to '{db_path}' ...")
    client = chromadb.PersistentClient(path=db_path)

    # Delete existing collection so re-ingestion is clean
    try:
        client.delete_collection("pdf_knowledge")
        print("Cleared existing collection.")
    except Exception:
        pass

    collection = client.create_collection("pdf_knowledge")
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "page": c["page"]} for c in all_chunks],
        ids=[f"chunk{i}" for i in range(len(all_chunks))],
    )

    print(f"Done! {len(all_chunks)} chunks indexed and saved to '{db_path}'.")
    print("You can now run query.py to search.")


def main():
    parser = argparse.ArgumentParser(description="Ingest PDFs into a persistent ChromaDB")
    parser.add_argument("--pdf-dir", default="./pdfs", help="Folder containing PDF files (default: ./pdfs)")
    parser.add_argument("--db-path", default="./chroma_db", help="Where to persist the index (default: ./chroma_db)")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()

    os.makedirs(args.pdf_dir, exist_ok=True)
    ingest(args.pdf_dir, args.db_path, args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()
