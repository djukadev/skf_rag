#!/usr/bin/env python3
"""Dense retrieval plus explainable exact-code search over existing Qdrant payloads.
Read-only. Uses Ollama bge-m3 for dense embeddings. Python >=3.10.
"""
import re
import time
from collections import defaultdict

import ollama
from qdrant_client import QdrantClient, models

URL = 'http://127.0.0.1:6333'
COLLECTION = 'poslovna_dokumentacija_v2'
EMBEDDING_MODEL = 'bge-m3'
DENSE_LIMIT = 20
EXACT_LIMIT = 10
TOP_K = 5
NEIGHBORS = 1

client = QdrantClient(url=URL, timeout=90)
STOP = {'what','does','do','mean','means','indicate','indicates','in','an','a',
        'the','for','of','is','are','and','or','with','bearing','bearings',
        'designation','designations','suffix','prefix','skf','code','symbol',
        'explain','definition','define','which','how','on','to','by','from'}
# Deliberately conservative: only use precise lookup for digit-containing codes.
CODE_RE = re.compile(r'(?<![A-Za-z0-9])[A-Za-z]*\d[A-Za-z0-9]*(?![A-Za-z0-9])')


def get_codes(question):
    codes = [m.group(0).upper() for m in CODE_RE.finditer(question)]
    return list(dict.fromkeys(c for c in codes if len(c) <= 18))


def active_filter():
    return models.Filter(must=[models.FieldCondition(
        key='is_active', match=models.MatchValue(value=True))])


def load_active():
    points, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name=COLLECTION, scroll_filter=active_filter(),
            limit=256, offset=offset, with_payload=True, with_vectors=False)
        points.extend(batch)
        if offset is None:
            break
    lookup = {(p.payload.get('document_id'), p.payload.get('version'),
               p.payload.get('chunk_index')): p
              for p in points if p.payload}
    return points, lookup


def dense_search(question):
    vector = ollama.embed(model=EMBEDDING_MODEL, input=question)['embeddings'][0]
    if len(vector) != 1024:
        raise ValueError('Unexpected vector size')
    return client.query_points(collection_name=COLLECTION, query=vector,
                               query_filter=active_filter(), limit=DENSE_LIMIT,
                               with_payload=True).points


def code_match(text, code):
    return bool(re.search(r'(?<![A-Za-z0-9])' + re.escape(code) +
                          r'(?![A-Za-z0-9])', text, flags=re.I))


def exact_code_search(question, points, codes):
    # Expand the target code's immediate context. This is NOT generic full text search.
    query_terms = {t for t in re.findall(r'[a-z]{3,}', question.lower()) if t not in STOP}
    candidates = []
    for point in points:
        payload = point.payload or {}
        text = payload.get('text', '')
        if not text or not all(code_match(text, code) for code in codes):
            continue
        score = 0.0
        lines = text.splitlines()
        for code in codes:
            pattern = re.compile(r'(?<![A-Za-z0-9])' + re.escape(code) +
                                 r'(?![A-Za-z0-9])', re.I)
            score += 3.0
            for i, line in enumerate(lines):
                if not pattern.search(line):
                    continue
                # An explicit entry at the start of a line is usually better
                # than a product table where a code appears inside an identifier.
                if re.match(r'^\s*' + re.escape(code) + r'(?=\s|\W|$)', line, re.I):
                    score += 8.0
                    # Text immediately following a code is typical of definitions.
                    suffix = re.sub(r'^\s*' + re.escape(code), '', line, count=1, flags=re.I).strip()
                    if re.search(r'[A-Za-z]{3,}', suffix):
                        score += 2.0
                context = ' '.join(lines[max(0, i-1): min(len(lines), i+4)]).lower()
                score += min(3.0, sum(1 for t in query_terms if t in context))
                if re.search(r'\b(clearance|taper(?:ed)?|bore|seal|grease|contact|range)\b', context):
                    score += 1.0
                break
        candidates.append((point, score))
    candidates.sort(key=lambda x: (-x[1], str(x[0].id)))
    return candidates[:EXACT_LIMIT]


def context_for(point, lookup):
    p = point.payload or {}
    key = (p.get('document_id'), p.get('version'))
    index = p.get('chunk_index')
    if not isinstance(index, int):
        return [point]
    return [lookup[(key[0], key[1], i)] for i in
            range(max(0, index - NEIGHBORS), index + NEIGHBORS + 1)
            if (key[0], key[1], i) in lookup]


def display(items, label, lookup):
    print('\n' + '=' * 72 + '\n' + label + '\n' + '=' * 72)
    for rank, (point, score) in enumerate(items[:TOP_K], 1):
        p = point.payload or {}
        print(f'\n#{rank} score={score:.4f} | {p.get("filename")} | '
              f'page={p.get("page")} chunk={p.get("chunk_index")}')
        for neighbor in context_for(point, lookup):
            v = neighbor.payload or {}
            print(f'--- page {v.get("page")}, chunk {v.get("chunk_index")} ---')
            print(v.get('text', ''))


def main():
    start = time.perf_counter()
    points, lookup = load_active()
    print(f'[READY] {len(points)} active chunks loaded in {time.perf_counter()-start:.2f}s')
    while True:
        question = input('\nQuestion (exit to quit): ').strip()
        if question.lower() in ('exit', 'quit'):
            break
        if not question:
            continue
        start = time.perf_counter()
        codes = get_codes(question)
        dense = dense_search(question)
        dense_results = [(p, float(p.score)) for p in dense]
        display(dense_results, 'DENSE + NEIGHBORS', lookup)
        if codes:
            exact = exact_code_search(question, points, codes)
            print(f'\n[EXACT] Technical code(s): {codes}')
            display(exact, 'EXACT CODE MATCH + NEIGHBORS', lookup)
            # No uncalibrated merging. Inspect both rankings independently.
        print(f'\nTotal time: {time.perf_counter()-start:.3f}s')


if __name__ == '__main__':
    main()
