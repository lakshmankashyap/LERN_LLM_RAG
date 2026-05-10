"""
query.py — Ask questions against the already-ingested PDF index.
Run ingest.py first to build the index.

Usage:
    python query.py --ask "What is the refund policy?"
    python query.py                        # interactive mode
    python query.py --top-k 5 --show-sources
"""

import argparse
import sys
import requests
import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "./chroma_db"
COLLECTION_NAME = "pdf_knowledge"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"


def load_index():
    try:
        client = chromadb.PersistentClient(path=DB_PATH)
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        print(f"ERROR: No index found at '{DB_PATH}'.")
        print("Run ingest.py first:  python ingest.py --pdf-dir ./pdfs")
        sys.exit(1)

    count = collection.count()
    print(f"Loaded index: {count} chunks from '{DB_PATH}'.")
    return collection


def ask(question: str, collection, embedder, top_k: int, show_sources: bool) -> str:
    q_embedding = embedder.encode([question]).tolist()

    results = collection.query(query_embeddings=q_embedding, n_results=top_k)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]

    context = "\n\n".join(
        f"[{i+1}] (source: {m['source']}, page {m['page']})\n{chunk}"
        for i, (chunk, m) in enumerate(zip(chunks, metas))
    )

    prompt = f"""Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""

    response = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    answer = response.json()["response"].strip()

    if show_sources:
        sources = "\n".join(
            f"  • {m['source']}  (page {m['page']})" for m in metas
        )
        answer += f"\n\nSources used:\n{sources}"

    return answer


def main():
    parser = argparse.ArgumentParser(description="Query the persisted PDF index")
    parser.add_argument("--ask", default=None, help="Single question")
    parser.add_argument("--top-k", type=int, default=3, help="Chunks to retrieve (default 3)")
    parser.add_argument("--show-sources", action="store_true", help="Print which PDF/page each answer came from")
    args = parser.parse_args()

    collection = load_index()

    print("Loading embedding model...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    if args.ask:
        print(f"\nQ: {args.ask}")
        answer = ask(args.ask, collection, embedder, args.top_k, args.show_sources)
        print(f"A: {answer}")
    else:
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

            answer = ask(question, collection, embedder, args.top_k, args.show_sources)
            print(f"A: {answer}\n{'-'*60}")


if __name__ == "__main__":
    main()
