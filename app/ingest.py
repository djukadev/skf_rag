#!/usr/bin/env python3
"""Index PDF pages in the collection consumed by rag_v3.

Each document revision is uploaded inactive and activated only after all its
batches succeed. Older revisions remain available until activation succeeds.
"""
import argparse
import hashlib
import uuid
from pathlib import Path

import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

QDRANT_URL = 'http://127.0.0.1:6333'
COLLECTION_NAME = 'skf_documents_v3'
EMBEDDING_MODEL = 'bge-m3:latest'
DATA_DIR = Path(__file__).resolve().parent / 'dokumenti'
VECTOR_DIMENSION = 1024
BATCH_SIZE = 32
# Change this when extraction/chunking rules change to force a new revision.
PIPELINE_VERSION = 'page-chunks-v1'


def document_identity(path, root):
    relative = path.relative_to(root).as_posix()
    document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, 'skf-document:' + relative))
    digest = hashlib.sha256()
    digest.update(PIPELINE_VERSION.encode())
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return document_id, digest.hexdigest()


def extract_chunks(path, splitter):
    """Keep page boundaries and number pages as they appear in the PDF viewer."""
    reader = PdfReader(str(path))
    chunks = []
    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ''
        for text_chunk in splitter.split_text(text):
            chunks.append((page_number, text_chunk))
    if not chunks:
        raise ValueError(f'No extractable text in {path}; OCR may be required')
    return chunks


def revision_filter(document_id, version=None, active=None):
    conditions = [models.FieldCondition(key='document_id', match=models.MatchValue(value=document_id))]
    if version is not None:
        conditions.append(models.FieldCondition(key='version', match=models.MatchValue(value=version)))
    if active is not None:
        conditions.append(models.FieldCondition(key='is_active', match=models.MatchValue(value=active)))
    return models.Filter(must=conditions)


def ingest_document(client, path, root, splitter, batch_size):
    document_id, version = document_identity(path, root)
    old = models.Filter(must=[models.FieldCondition(key='document_id', match=models.MatchValue(value=document_id))],
                        must_not=[models.FieldCondition(key='version', match=models.MatchValue(value=version))])
    existing = client.count(collection_name=COLLECTION_NAME,
                            count_filter=revision_filter(document_id, version, True), exact=True).count
    if existing:
        # Finish a previous activation if it failed after enabling this revision.
        client.set_payload(collection_name=COLLECTION_NAME, payload={'is_active': False},
                           points=models.FilterSelector(filter=old), wait=True)
        print(f'[SKIP] {path.name}: revision already active ({existing} chunks)')
        return 0
    chunks = extract_chunks(path, splitter)
    print(f'[INDEX] {path.name}: {len(chunks)} chunks')
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = ollama.embed(model=EMBEDDING_MODEL, input=[text for _, text in batch])['embeddings']
        if len(vectors) != len(batch) or any(len(v) != VECTOR_DIMENSION for v in vectors):
            raise ValueError('Embedding count or dimensions do not match the input batch')
        points = []
        for offset, ((page, text), vector) in enumerate(zip(batch, vectors)):
            index = start + offset
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f'{document_id}:{version}:{index}'))
            points.append(models.PointStruct(id=point_id, vector=vector, payload={
                'document_id': document_id, 'version': version, 'chunk_index': index,
                'filename': path.name, 'page': page, 'text': text, 'is_active': False,
            }))
        client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
        print(f'[PROGRESS] {path.name}: {min(start + len(batch), len(chunks))}/{len(chunks)}', flush=True)
    # Activate first: failures cannot make the previous revision unavailable.
    client.set_payload(collection_name=COLLECTION_NAME, payload={'is_active': True},
                       points=models.FilterSelector(filter=revision_filter(document_id, version)), wait=True)
    client.set_payload(collection_name=COLLECTION_NAME, payload={'is_active': False},
                       points=models.FilterSelector(filter=old), wait=True)
    return len(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--qdrant', default=QDRANT_URL)
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    root = args.data_dir.resolve()
    if not root.is_dir():
        parser.error(f'Directory does not exist: {root}')
    files = sorted(root.rglob('*.pdf'))
    if not files:
        parser.error(f'No PDF files found in {root}')
    client = QdrantClient(url=args.qdrant, timeout=120)
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(collection_name=COLLECTION_NAME,
                                 vectors_config=models.VectorParams(size=VECTOR_DIMENSION, distance=models.Distance.COSINE))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150, length_function=len)
    total = 0
    for path in files:
        total += ingest_document(client, path, root, splitter, args.batch_size)
    print(f'[DONE] {len(files)} documents processed; {total} chunks indexed')


if __name__ == '__main__':
    main()
