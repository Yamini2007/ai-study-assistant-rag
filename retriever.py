"""
retriever.py — Query Embedding and Top-K Semantic Retrieval.

This module handles the "R" (Retrieval) step of RAG:
1. Embed the user's question using the exact same model (all-MiniLM-L6-v2)
   that was used to embed the PDF chunks.
2. Search ChromaDB for the top-k closest vectors using cosine similarity.
3. Return the matched chunks along with file name, page number, and similarity score.
"""

from ingest import (
    CHROMA_DIR,
    COLLECTION_NAME,
    get_chroma_collection,
    get_embedding_model,
)

DEFAULT_TOP_K = 4


def retrieve_chunks(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    min_similarity: float = 0.0,
) -> list[dict]:
    """
    Search ChromaDB for the top-k most relevant chunks for `query`.

    Returns a list of dicts sorted from highest similarity to lowest:
        [
            {
                "text": "...",
                "file_name": "notes.pdf",
                "page": 3,
                "chunk_index": 1,
                "similarity": 0.7842,
            },
            ...
        ]
    """
    if not query or not query.strip():
        return []

    collection = get_chroma_collection(
        chroma_dir=chroma_dir, collection_name=collection_name
    )

    # Guard: ChromaDB raises an error if you query an empty collection or ask
    # for more results than exist in the collection.
    total_stored = collection.count()
    if total_stored == 0:
        return []
    n_results = min(top_k, total_stored)

    # Embed the question using the same normalized embedding space.
    model = get_embedding_model()
    query_embedding = model.encode(
        [query.strip()], show_progress_bar=False, normalize_embeddings=True
    )[0].tolist()

    # Query ChromaDB for nearest neighbors.
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved: list[dict] = []
    for text, meta, distance in zip(documents, metadatas, distances):
        # With cosine space, ChromaDB returns cosine distance = 1 - cosine_similarity.
        # Converting back gives a friendly 0.0 to 1.0 similarity score.
        similarity = round(max(0.0, 1.0 - float(distance)), 4)

        if similarity < min_similarity:
            continue

        retrieved.append(
            {
                "text": text,
                "file_name": meta.get("file_name", "unknown.pdf"),
                "page": meta.get("page", "?"),
                "chunk_index": meta.get("chunk_index", 0),
                "similarity": similarity,
            }
        )

    # Sort descending by similarity just to guarantee strict rank ordering.
    retrieved.sort(key=lambda item: item["similarity"], reverse=True)
    return retrieved


def format_context(chunks: list[dict]) -> str:
    """
    Combine retrieved chunks into a labeled context string for the Gemini prompt.
    Including file name and page lets Gemini cite exact sources in its answer.
    """
    if not chunks:
        return "No relevant document chunks were retrieved."

    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[Chunk {idx} | Source: {chunk['file_name']}, Page {chunk['page']} "
            f"| Similarity: {chunk['similarity']:.2f}]"
        )
        formatted_blocks.append(f"{header}\n{chunk['text']}")

    return "\n\n---\n\n".join(formatted_blocks)


if __name__ == "__main__":
    # Quick manual test from terminal: `python retriever.py`
    sample_query = "What is Retrieval-Augmented Generation?"
    hits = retrieve_chunks(sample_query, top_k=DEFAULT_TOP_K)
    print(f"Query: {sample_query}\nFound {len(hits)} chunks:")
    for i, hit in enumerate(hits, start=1):
        preview = hit["text"][:120].replace("\n", " ")
        print(
            f"  {i}. {hit['file_name']} (p.{hit['page']}) "
            f"[sim={hit['similarity']:.4f}]: {preview}..."
        )
