import os
import argparse
import json
import warnings
from functools import lru_cache
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore", category=FutureWarning)

import faiss
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = PROJECT_ROOT / "loader" / "data" / "obd_faiss.index"
METADATA_PATH = PROJECT_ROOT / "loader" / "data" / "chunk_metadata.json"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {INDEX_PATH}")

    return faiss.read_index(str(INDEX_PATH))


@lru_cache(maxsize=1)
def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if not isinstance(metadata, list):
        raise ValueError("Metadata must be a list.")

    return metadata


@lru_cache(maxsize=1)
def load_model():
    return SentenceTransformer(MODEL_NAME)


def load_resources():
    index = load_index()
    metadata = load_metadata()
    model = load_model()

    if index.ntotal != len(metadata):
        print(
            f"[Retriever warning] FAISS index count ({index.ntotal}) "
            f"does not match metadata count ({len(metadata)})."
        )

    return index, metadata, model


def embed_query(model, query):
    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embedding.astype("float32")


def search(query, top_k=5, section_filter=None, code_filter=None):
    index, metadata, model = load_resources()

    query_vector = embed_query(model, query)

    # If filters are used, search the full index first.
    # This prevents exact code/section matches from being missed.
    if code_filter or section_filter:
        candidate_k = index.ntotal
    else:
        candidate_k = min(max(top_k * 10, 25), index.ntotal)

    scores, indices = index.search(query_vector, candidate_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        item = metadata[idx]

        if section_filter and item.get("section") != section_filter:
            continue

        if code_filter and item.get("code", "").upper() != code_filter.upper():
            continue

        results.append({
            "score": float(score),
            "chunk_id": item.get("chunk_id"),
            "code": item.get("code"),
            "title": item.get("title"),
            "section": item.get("section"),
            "section_title": item.get("section_title"),
            "source_url": item.get("source_url"),
            "text": item.get("text"),
        })

        if len(results) >= top_k:
            break

    return results


def print_results(results):
    if not results:
        print("\nNo results found.")
        return

    print(f"\nTop {len(results)} results:\n")

    for i, result in enumerate(results, start=1):
        text = result.get("text") or ""

        print("=" * 80)
        print(f"Rank: {i}")
        print(f"Score: {result['score']:.4f}")
        print(f"Code: {result['code']}")
        print(f"Title: {result['title']}")
        print(f"Section: {result['section']}")
        print(f"Source: {result['source_url']}")
        print("-" * 80)
        print(text[:1500])

        if len(text) > 1500:
            print("... [truncated]")

        print()


def main():
    parser = argparse.ArgumentParser(
        description="Search the OBD-II FAISS vector index."
    )

    parser.add_argument(
        "query",
        type=str,
        help="Search query, e.g. 'what causes P0301?'"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return."
    )

    parser.add_argument(
        "--section",
        type=str,
        default=None,
        choices=[
            "overview",
            "description",
            "symptoms",
            "causes",
            "solutions",
            "full_context",
        ],
        help="Optional section filter."
    )

    parser.add_argument(
        "--code",
        type=str,
        default=None,
        help="Optional OBD code filter, e.g. P0301."
    )

    args = parser.parse_args()

    results = search(
        query=args.query,
        top_k=args.top_k,
        section_filter=args.section,
        code_filter=args.code,
    )

    print_results(results)


if __name__ == "__main__":
    main()
