"""
ingest.py — Document Loading, Chunking, Embedding, and Vector Storage.

This module handles the "Indexing" half of a RAG (Retrieval-Augmented Generation) pipeline:
1. Read text from each page of a PDF using PyMuPDF (fitz).
2. Split long page text into overlapping chunks using LangChain's RecursiveCharacterTextSplitter.
3. Convert each chunk into a 384-dimensional vector embedding using sentence-transformers (all-MiniLM-L6-v2).
4. Save the chunks, embeddings, and metadata (file name + page number) into ChromaDB on disk.
"""

from pathlib import Path
import chromadb
import fitz  # PyMuPDF library for reading PDF files
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Project-wide default settings (shared by retriever.py and evaluate.py)
# ---------------------------------------------------------------------------
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

# Module-level cache so we only load the embedding model into RAM once.
_EMBEDDING_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    if model_name not in _EMBEDDING_MODEL_CACHE:
        # First call downloads (if needed) and loads all-MiniLM-L6-v2 (~90 MB).
        _EMBEDDING_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDING_MODEL_CACHE[model_name]


def get_chroma_collection(
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """
    Connect to a persistent ChromaDB folder and return a collection configured
    to use cosine similarity.
    """
    # PersistentClient saves vectors to disk so data survives app restarts.
    client = chromadb.PersistentClient(path=chroma_dir)

    # "hnsw:space": "cosine" ensures ChromaDB measures angle similarity between
    # text vectors, which works best for sentence embeddings.
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def extract_pages_from_pdf(pdf_path: str) -> list[dict]:
    """
    Extract text page-by-page from a PDF file.

    Returns a list of dicts:
        [{"file_name": "notes.pdf", "page": 1, "text": "..."}, ...]
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[dict] = []

    # Open the PDF safely using a context manager so the file handle always closes.
    with fitz.open(path) as doc:
        for page_index, page in enumerate(doc):
            raw_text = page.get_text("text")
            # Collapse messy extra whitespace while keeping paragraph breaks readable.
            cleaned_text = "\n".join(
                line.strip() for line in raw_text.splitlines() if line.strip()
            )
            if not cleaned_text:
                # Skip blank pages or scanned image-only pages with no selectable text.
                continue

            pages.append(
                {
                    "file_name": path.name,
                    "page": page_index + 1,  # 1-based page numbers for human citations
                    "text": cleaned_text,
                }
            )

    return pages


def split_pages_into_chunks(
    pages: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split extracted PDF pages into smaller overlapping text chunks.

    Why overlap? If a sentence sits right on the boundary between chunk 1 and
    chunk 2, overlap ensures neither chunk loses the full meaning.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try splitting on paragraphs first, then lines, sentences, and words.
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    for page_info in pages:
        page_chunks = splitter.split_text(page_info["text"])
        for chunk_idx, chunk_text in enumerate(page_chunks):
            # Deterministic ID prevents duplicate entries if the same PDF is re-uploaded.
            chunk_id = f"{page_info['file_name']}__p{page_info['page']}__c{chunk_idx}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        "file_name": page_info["file_name"],
                        "page": page_info["page"],
                        "chunk_index": chunk_idx,
                    },
                }
            )

    return chunks


def ingest_pdf(
    pdf_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """
    Run the full ingestion pipeline on a single PDF:
    PDF -> Page Text -> Chunks -> Embeddings -> ChromaDB.

    Returns the number of chunks stored.
    """
    pages = extract_pages_from_pdf(pdf_path)
    if not pages:
        return 0

    chunks = split_pages_into_chunks(
        pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    if not chunks:
        return 0

    model = get_embedding_model()
    collection = get_chroma_collection(
        chroma_dir=chroma_dir, collection_name=collection_name
    )

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # normalize_embeddings=True scales every vector to length 1, making cosine
    # similarity fast and mathematically consistent.
    embeddings = model.encode(
        texts, show_progress_bar=False, normalize_embeddings=True
    ).tolist()

    # Upsert in batches so large PDFs never hit ChromaDB payload limits.
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    return len(chunks)


def ingest_directory(
    data_dir: str = "./data",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Ingest every PDF inside `data_dir` and return total chunks stored."""
    folder = Path(data_dir)
    if not folder.exists():
        return 0

    total_chunks = 0
    for pdf_file in sorted(folder.glob("*.pdf")):
        count = ingest_pdf(
            str(pdf_file),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        )
        total_chunks += count
    return total_chunks


def list_indexed_files(
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> list[str]:
    """Return a sorted list of unique PDF file names currently in ChromaDB."""
    collection = get_chroma_collection(
        chroma_dir=chroma_dir, collection_name=collection_name
    )
    if collection.count() == 0:
        return []

    data = collection.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []
    file_names = {m["file_name"] for m in metadatas if m and "file_name" in m}
    return sorted(file_names)


def clear_database(
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Delete all stored chunks by resetting the ChromaDB collection."""
    client = chromadb.PersistentClient(path=chroma_dir)
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        # Collection did not exist yet; nothing to delete.
        pass
    client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


if __name__ == "__main__":
    # Allow running `python ingest.py` from the terminal to index ./data/*.pdf
    total = ingest_directory("./data")
    files = list_indexed_files()
    print(f"Indexed {total} chunks from {len(files)} PDF(s): {files}")
