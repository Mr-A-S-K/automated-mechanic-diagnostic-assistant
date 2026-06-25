import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


INPUT_PATH = Path("loader/data/obd_chunks.json")
INDEX_PATH = Path("loader/data/obd_faiss.index")
METADATA_PATH = Path("loader/data/chunk_metadata.json")
REPORT_PATH = Path("loader/data/embedding_report.json")


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64


def load_chunks(path):
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not isinstance(chunks, list):
        raise ValueError("Input JSON must be a list of chunks.")

    return chunks


def validate_chunks(chunks):
    valid_chunks = []
    skipped_chunks = []

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text", "")

        if not chunk_id or not isinstance(text, str) or not text.strip():
            skipped_chunks.append(chunk)
            continue

        valid_chunks.append(chunk)

    return valid_chunks, skipped_chunks


def build_metadata(chunks):
    metadata = []

    for i, chunk in enumerate(chunks):
        metadata.append({
            "vector_id": i,
            "chunk_id": chunk.get("chunk_id"),
            "code": chunk.get("code"),
            "title": chunk.get("title"),
            "section": chunk.get("section"),
            "section_title": chunk.get("section_title"),
            "source_url": chunk.get("source_url"),
            "text": chunk.get("text"),
            "metadata": chunk.get("metadata", {})
        })

    return metadata


def main():
    print("Loading chunks...")
    chunks = load_chunks(INPUT_PATH)

    valid_chunks, skipped_chunks = validate_chunks(chunks)

    print(f"Total chunks loaded: {len(chunks)}")
    print(f"Valid chunks: {len(valid_chunks)}")
    print(f"Skipped chunks: {len(skipped_chunks)}")

    if not valid_chunks:
        print("No valid chunks found. Stopping.")
        return

    texts = [chunk["text"] for chunk in valid_chunks]

    print(f"\nLoading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating embeddings...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]

    print(f"\nEmbedding shape: {embeddings.shape}")
    print(f"Embedding dimension: {dimension}")

    print("\nBuilding FAISS index...")
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print(f"Vectors in index: {index.ntotal}")

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))

    metadata = build_metadata(valid_chunks)

    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    report = {
        "model_name": MODEL_NAME,
        "input_path": str(INPUT_PATH),
        "index_path": str(INDEX_PATH),
        "metadata_path": str(METADATA_PATH),
        "total_chunks_loaded": len(chunks),
        "valid_chunks_embedded": len(valid_chunks),
        "skipped_chunks": len(skipped_chunks),
        "embedding_dimension": dimension,
        "faiss_index_type": "IndexFlatIP",
        "normalized_embeddings": True,
        "similarity_metric": "cosine_similarity_via_inner_product"
    }

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nEmbedding complete")
    print(f"FAISS index saved to: {INDEX_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()