"""
Standalone exam-prep Q&A script. NOT part of the rag-infra package —
rag-infra stays retrieval-only per CLAUDE.md; this script is a separate
consumer that adds generation on top of it.

Flow: query rag-infra's /query endpoint for relevant chunks from your
notes/textbooks, then ask Claude to answer using only those chunks.

Usage:
    python scripts/exam_assistant.py "What is the CAP theorem?"

Requires:
    pip install anthropic requests
    export ANTHROPIC_API_KEY=...   (or `ant auth login`)
    rag-infra running at RAG_URL (default http://localhost:8000)
"""

import os
import sys

import anthropic
import requests

RAG_URL = os.environ.get("RAG_URL", "http://localhost:8000")
TOP_K = 5


def retrieve_chunks(query: str) -> list[dict]:
    resp = requests.post(f"{RAG_URL}/query", json={"query": query, "top_k": TOP_K}, timeout=30)
    resp.raise_for_status()
    return resp.json()["chunks"]


def answer(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['chunk_id']}]\n{c['text']}" for c in chunks
    )

    client = anthropic.Anthropic()
    response = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        system=(
            "You are an exam study assistant. Answer the question using ONLY "
            "the provided context chunks. If the context doesn't contain the "
            "answer, say so explicitly rather than guessing. Cite the chunk_id "
            "for any claim you make."
        ),
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            }
        ],
    )
    return next(b.text for b in response.content if b.type == "text")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/exam_assistant.py '<question>'")
        sys.exit(1)

    query = sys.argv[1]
    chunks = retrieve_chunks(query)

    if not chunks:
        print("No relevant chunks found in the indexed corpus.")
        return

    print(answer(query, chunks))


if __name__ == "__main__":
    main()
