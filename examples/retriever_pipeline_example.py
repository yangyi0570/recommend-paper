"""Example: index papers from metadata JSON and retrieve relevant chunks.

Run with:
    source ./set_uv_env.sh
    python examples/retriever_pipeline_example.py index data/papers/metadata_test
    python examples/retriever_pipeline_example.py retrieve "machine learning calibration"
    python examples/retriever_pipeline_example.py answer "machine learning calibration"

Defaults use an OpenAI-compatible local server:
    base_url: http://127.0.0.1:1234/v1
    embedding: text-embedding-bge-m3
    chat: qwen/qwen3.5-9b
"""

from __future__ import annotations

import sys

from dotenv import load_dotenv

load_dotenv()


def index(metadata_dir: str):
    from recommend_paper.tools.retriever import index_metadata_directory

    results = index_metadata_directory(metadata_dir)
    print(f"Indexed {len(results)} papers")
    for item in results:
        print(f"- {item['arxiv_id']}: {item['chunk_count']} chunks")


def retrieve(query: str):
    from recommend_paper.tools.retriever import retrieve_papers

    rows = retrieve_papers(query, limit=5)
    for idx, row in enumerate(rows, start=1):
        print(f"\n[{idx}] {row['title']} ({row['arxiv_id']}, p.{row['page_start']})")
        print((row["text"] or "")[:500])


def answer(query: str):
    from recommend_paper.tools.retriever import answer_with_openai_retrieval

    result = answer_with_openai_retrieval(query, limit=5)
    print(result["answer"])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "retrieve"

    if mode == "index":
        if len(sys.argv) < 3:
            print("Usage: python examples/retriever_pipeline_example.py index <metadata_dir>")
            sys.exit(1)
        index(sys.argv[2])
    elif mode == "retrieve":
        query = sys.argv[2] if len(sys.argv) > 2 else "retrieval augmented generation"
        retrieve(query)
    elif mode == "answer":
        query = sys.argv[2] if len(sys.argv) > 2 else "retrieval augmented generation"
        answer(query)
    else:
        print("Usage: python examples/retriever_pipeline_example.py [index|retrieve|answer] ...")
        sys.exit(1)
