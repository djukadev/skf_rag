
import uuid
import time

import ollama
from qdrant_client import QdrantClient, models

QDRANT_URL = "http://127.0.0.1:6333"
COLLECTION = "poslovna_dokumentacija_v2"
EMBEDDING_MODEL = "bge-m3"

TOP_K = 5
NEIGHBOR_COUNT = 1

client = QdrantClient(url=QDRANT_URL, timeout=60)


def point_id(document_id, version, chunk_index):
    return str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"{document_id}:{version}:{chunk_index}"
    ))


def get_neighbors(point):
    payload = point.payload or {}

    document_id = payload["document_id"]
    version = payload["version"]
    index = payload["chunk_index"]

    indices = range(
        max(0, index - NEIGHBOR_COUNT),
        index + NEIGHBOR_COUNT + 1
    )

    ids = [
        point_id(document_id, version, i)
        for i in indices
    ]

    neighbors = client.retrieve(
        collection_name=COLLECTION,
        ids=ids,
        with_payload=True,
        with_vectors=False
    )

    # Defensive check against unexpected IDs or payloads.
    neighbors = [
        p for p in neighbors
        if (p.payload or {}).get("document_id") == document_id
        and (p.payload or {}).get("version") == version
    ]

    return sorted(
        neighbors,
        key=lambda p: p.payload["chunk_index"]
    )


def search(query):
    start = time.perf_counter()

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )

    vector = response["embeddings"][0]

    results = client.query_points(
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
        limit=TOP_K,
        with_payload=True
    )

    for rank, point in enumerate(results.points, start=1):
        payload = point.payload or {}
        neighbors = get_neighbors(point)

        print("\n" + "=" * 75)
        print(f"RESULT #{rank}")
        print(f"Score: {point.score:.4f}")
        print(f"Document: {payload.get('filename')}")
        print(f"Version: {payload.get('version')}")
        print(f"Matched chunk: {payload.get('chunk_index')}")
        print("=" * 75)

        for neighbor in neighbors:
            p = neighbor.payload
            index = p["chunk_index"]

            marker = (
                " [MATCH]"
                if index == payload["chunk_index"]
                else " [NEIGHBOR]"
            )

            print(
                f"\n--- Chunk {index}, "
                f"Page {p.get('page')}{marker} ---"
            )
            print(p.get("text", ""))

    elapsed = time.perf_counter() - start
    print(f"\nTotal search time: {elapsed:.3f}s")


while True:
    query = input("\nQuestion (exit to quit): ").strip()

    if query.lower() in ("exit", "quit"):
        break

    if query:
        try:
            search(query)
        except Exception as error:
            print(f"[ERROR] {error}")

