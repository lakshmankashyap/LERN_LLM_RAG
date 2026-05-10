"""
Simple Local RAG Example
- Embeddings: sentence-transformers (runs locally)
- Vector DB:  ChromaDB (in-memory, no server needed)
- LLM:        Ollama (local, via HTTP)
"""

import requests
import chromadb
from sentence_transformers import SentenceTransformer

# ── 1. Sample knowledge base ──────────────────────────────────────────────────
DOCUMENTS = [
    "Python was created by Guido van Rossum and released in 1991.",
    "RAG stands for Retrieval-Augmented Generation. It combines search with LLMs.",
    "ChromaDB is an open-source vector database for storing and querying embeddings.",
    "Ollama lets you run large language models locally on your own machine.",
    "Sentence Transformers convert text into dense vector embeddings for semantic search.",
    "The Eiffel Tower is located in Paris, France, and was built in 1889.",
    "Machine learning is a subset of AI where models learn patterns from data.",
    "My name is lakshman",
    "I work as a software developer",
    "I live in delhi"
]

# ── 2. Setup embedding model and vector DB ────────────────────────────────────
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, ~80MB

client = chromadb.Client()
collection = client.create_collection("knowledge")

print("Indexing documents...")
embeddings = embedder.encode(DOCUMENTS).tolist()
collection.add(
    documents=DOCUMENTS,
    embeddings=embeddings,
    ids=[f"doc{i}" for i in range(len(DOCUMENTS))],
)
print(f"Indexed {len(DOCUMENTS)} documents.\n")


# ── 3. RAG query function ─────────────────────────────────────────────────────
def rag_query(question: str, top_k: int = 3) -> str:
    # Embed the question
    q_embedding = embedder.encode([question]).tolist()

    # Retrieve top-k relevant chunks
    results = collection.query(query_embeddings=q_embedding, n_results=top_k)
    context_chunks = results["documents"][0]
    context = "\n".join(f"- {chunk}" for chunk in context_chunks)

    # Build prompt
    prompt = f"""Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""

    print(f"prompt1111: {prompt}")
    # Call local Ollama LLM
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3.2", "prompt": prompt, "stream": False},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


# ── 4. Run example queries ────────────────────────────────────────────────────
questions = [
    "What is RAG?",
    "Who created Python?",
    "What is the capital of France?",  # answerable from context (Eiffel Tower doc)
    "What is the speed of light?",     # not in context → should say "I don't know"
    "What is my name?",     
    "What am i live?",     
]

for q in questions:
    print(f"Q: {q}")
    answer = rag_query(q)
    print(f"A: {answer}\n{'-'*60}")
