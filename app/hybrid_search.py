
import re
import time
import uuid

import numpy as np
import ollama

from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient, models


# ============================================================
# CONFIG
# ============================================================

QDRANT_URL = "http://127.0.0.1:6333"
COLLECTION = "poslovna_dokumentacija_v2"
EMBEDDING_MODEL = "bge-m3"

CANDIDATES = 20
TOP_K = 5
RRF_K = 60
NEIGHBOR_COUNT = 1

client = QdrantClient(url=QDRANT_URL, timeout=120)


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):
    # Preserve technical terms such as C3, C3P, W33.
    return re.findall(
        r"[a-z0-9]+(?:[-./][a-z0-9]+)*",
        text.lower()
    )


# ============================================================
# LOAD ACTIVE QDRANT POINTS
# ============================================================

def load_active_points():
    print("[BM25] Loading active chunks from Qdrant...")

    points = []
    offset = None

    active_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="is_active",
                match=models.MatchValue(value=True)
            )
        ]
    )

    while True:
        batch, offset = client.scroll(
            collection_name=COLLECTION,
            scroll_filter=active_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        points.extend(batch)

        if offset is None:
            break

    print(f"[BM25] Loaded {len(points)} active chunks")

    return points


# ============================================================
# BM25 INDEX
# ============================================================

def create_bm25_index(points):
    print("[BM25] Building index...")

    corpus = [
        tokenize((point.payload or {}).get("text", ""))
        for point in points
    ]

    bm25 = BM25Okapi(corpus)

    # Fast lookup for neighboring chunks.
    chunk_lookup = {}

    for point in points:
        payload = point.payload or {}

        key = (
            payload.get("document_id"),
            payload.get("version"),
            payload.get("chunk_index")
        )

        chunk_lookup[key] = point

    print("[BM25] Index ready")

    return bm25, chunk_lookup


# ============================================================
# DENSE SEARCH
# ============================================================

def dense_search(query):
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )

    vector = response["embeddings"][0]

    result = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="is_active",
                    match=models.MatchValue(value=True)
                )
            ]
        ),
        limit=CANDIDATES,
        with_payload=True,
        with_vectors=False
    )

    return result.points


# ============================================================
# BM25 SEARCH
# ============================================================

def bm25_search(query, bm25, points):
    tokens = tokenize(query)

    if not tokens:
        return []

    scores = bm25.get_scores(tokens)

    best_indices = np.argsort(scores)[::-1][:CANDIDATES]

    results = []

    for index in best_indices:
        score = float(scores[index])

        if score <= 0:
            continue

        results.append((points[index], score))

    return results


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(dense_results, bm25_results):
    combined = {}

    for rank, point in enumerate(dense_results, start=1):
        key = str(point.id)

        combined[key] = {
            "point": point,
            "rrf_score": 1.0 / (RRF_K + rank),
            "dense_rank": rank,
            "bm25_rank": None
        }

    for rank, (point, _) in enumerate(bm25_results, start=1):
        key = str(point.id)

        if key not in combined:
            combined[key] = {
                "point": point,
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None
            }

        combined[key]["rrf_score"] += 1.0 / (
            RRF_K + rank
        )

        combined[key]["bm25_rank"] = rank

    return sorted(
        combined.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )


# ============================================================
# NEIGHBOR RETRIEVAL
# ============================================================

def get_neighbors(point, chunk_lookup):
    payload = point.payload or {}

    document_id = payload.get("document_id")
    version = payload.get("version")
    index = payload.get("chunk_index")

    if index is None:
        return [point]

    neighbors = []

    for current_index in range(
        max(0, index - NEIGHBOR_COUNT),
        index + NEIGHBOR_COUNT + 1
    ):
        key = (document_id, version, current_index)

        neighbor = chunk_lookup.get(key)

        if neighbor is not None:
            neighbors.append(neighbor)

    return neighbors


# ============================================================
# DISPLAY
# ============================================================

def print_ranking(title, results):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    for rank, (point, score) in enumerate(
        results[:TOP_K], start=1
    ):
        payload = point.payload or {}

        print(
            f"#{rank} | Score: {score:.5f} "
            f"| Page: {payload.get('page')} "
            f"| Chunk: {payload.get('chunk_index')}"
        )

        print(f"Document: {payload.get('filename')}")

        text = payload.get("text", "")
        preview = text[:180].replace("\n", " ")

        print(f"Text: {preview}...")
        print("-" * 80)


def print_hybrid_context(fused, chunk_lookup):
    print("\n" + "=" * 80)
    print("HYBRID RESULTS WITH NEIGHBOR CONTEXT")
    print("=" * 80)

    for rank, item in enumerate(fused[:TOP_K], start=1):
        point = item["point"]
        payload = point.payload or {}

        print(f"\n{'=' * 80}")
        print(f"RESULT #{rank}")
        print(f"RRF score: {item['rrf_score']:.6f}")
        print(f"Dense rank: {item['dense_rank']}")
        print(f"BM25 rank: {item['bm25_rank']}")
        print(f"Document: {payload.get('filename')}")
        print(f"Version: {payload.get('version')}")
        print(f"Matched chunk: {payload.get('chunk_index')}")

        neighbors = get_neighbors(point, chunk_lookup)

        for neighbor in neighbors:
            p = neighbor.payload or {}

            print(
                f"\n--- Page {p.get('page')} "
                f"| Chunk {p.get('chunk_index')} ---"
            )

            print(p.get("text", ""))


# ============================================================
# SEARCH
# ============================================================

def search(query, bm25, points, chunk_lookup):
    start = time.perf_counter()

    dense_results = dense_search(query)
    dense_time = time.perf_counter() - start

    bm25_start = time.perf_counter()
    bm25_results = bm25_search(query, bm25, points)
    bm25_time = time.perf_counter() - bm25_start

    fusion_start = time.perf_counter()

    fused = reciprocal_rank_fusion(
        dense_results,
        bm25_results
    )

    fusion_time = time.perf_counter() - fusion_start

    print_ranking(
        "DENSE SEARCH",
        [(point, point.score) for point in dense_results]
    )

    print_ranking(
        "BM25 SEARCH",
        bm25_results
    )

    print_ranking(
        "HYBRID SEARCH (RRF)",
        [
            (item["point"], item["rrf_score"])
            for item in fused
        ]
    )

    print_hybrid_context(fused, chunk_lookup)

    print("\n" + "=" * 80)
    print("PERFORMANCE")
    print("=" * 80)
    print(f"Dense:  {dense_time:.3f}s")
    print(f"BM25:   {bm25_time:.3f}s")
    print(f"Fusion: {fusion_time:.3f}s")
    print(
        f"Total:  "
        f"{time.perf_counter() - start:.3f}s"
    )


# ============================================================
# MAIN
# ============================================================

def main():
    points = load_active_points()

    if not points:
        raise RuntimeError("No active Qdrant points found")

    bm25, chunk_lookup = create_bm25_index(points)

    print("\n[READY] Hybrid search initialized")

    while True:
        query = input("\nQuestion (exit to quit): ").strip()

        if query.lower() in ("exit", "quit"):
            break

        if not query:
            continue

        try:
            search(query, bm25, points, chunk_lookup)
        except Exception as error:
            print(f"[ERROR] {error}")


if __name__ == "__main__":
    main()

