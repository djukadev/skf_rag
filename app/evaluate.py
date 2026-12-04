#!/usr/bin/env python3
"""Evaluate Dense, BM25 and RRF retrieval against grounded SKF handbook answers.
No writes to Qdrant. Requirements: pip install qdrant-client ollama rank-bm25 numpy
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import ollama
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient, models

from rag_v3 import COLLECTION
SKF_FILE = '0901d196808383d3_pdf_preview_medium.pdf'
STOPWORDS = set('a an the is are was were what which who when where why how does do did to for of on in at from by with as or and that this those these mean means according skf bearing bearings'.split())
# Questions, PDF page references and short answer fragments verified in the actual SKF handbook.
# Each reference is checked by matching an answer fragment in the retrieved chunk plus neighbors.
TESTS = [
 {'id':'T01','question':'What does the C3 suffix mean in an SKF bearing designation?', 'page':28, 'answer':'C3 Bearing internal clearance greater than Normal (CN)'},
 {'id':'T02','question':'What does the C2 clearance suffix indicate?', 'page':28, 'answer':'C2 Bearing internal clearance smaller than Normal (CN)'},
 {'id':'T03','question':'What does the C4 clearance suffix indicate?', 'page':28, 'answer':'C4 Bearing internal clearance greater than C3'},
 {'id':'T04','question':'What does the K30 designation suffix indicate for a bearing?', 'page':28, 'answer':'K30 Tapered bore, taper 1:30'},
 {'id':'T05','question':'What does the 2RS1 bearing designation suffix indicate?', 'page':29, 'answer':'2RS1 RS1 contact seal on both sides of the bearing'},
 {'id':'T06','question':'What is the purpose of external dynamic seals in bearing arrangements?', 'page':43, 'answer':'keep lubricant in and contaminants out'},
 {'id':'T07','question':'How should rolling bearings be stored before mounting to prevent corrosion?', 'page':45, 'answer':'Keep bearings in their original unopened packages'},
 {'id':'T08','question':'What inventory rotation policy does SKF recommend for stored bearings and lubricants?', 'page':45, 'answer':'first in, first out'},
 {'id':'T09','question':'What is the maximum recommended relative humidity for storage of elastomer seals?', 'page':46, 'answer':'65% maximum'},
 {'id':'T10','question':'At what temperature should elastomer seals be stored?', 'page':46, 'answer':'between 15 and 25'},
 {'id':'T11','question':'How should oil drums be positioned during lubricant storage?', 'page':47, 'answer':'Store oil drums on their sides'},
 {'id':'T12','question':'What does cloudy lubricating oil usually indicate?', 'page':185, 'answer':'contaminated with water'},
 {'id':'T13','question':'What is the SKF grease low temperature limit LTL?', 'page':190, 'answer':'start operating without difficulty'},
 {'id':'T14','question':'What happens to lubricant in total loss lubrication systems?', 'page':218, 'answer':'There is no reuse of lubricant'},
]


def norm(s):
    # Spoji reči prelomljene crticom u PDF-u:
    # "contam- inated" -> "contaminated"
    s = re.sub(r'(?<=[A-Za-z])-\s+(?=[A-Za-z])', '', s)

    # Ispravi konkretan PDF extraction problem:
    # "T apered" -> "Tapered"
    s = re.sub(r'\bT\s+apered\b', 'Tapered', s, flags=re.I)

    return re.sub(r'[^a-z0-9]+', ' ', s.casefold()).strip()

def tokenize(s, improved=False):
    tokens = re.findall(r'[a-z0-9]+(?:[-./][a-z0-9]+)*', s.casefold())
    if improved:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens


def active_filter():
    return models.Filter(must=[models.FieldCondition(key='is_active', match=models.MatchValue(value=True))])


def load_points(client):
    points, offset = [], None
    while True:
        batch, offset = client.scroll(collection_name=COLLECTION, scroll_filter=active_filter(),
                                      limit=256, offset=offset, with_payload=True, with_vectors=False)
        points.extend(batch)
        if offset is None:
            break
    return points


def build_index(points, improved):
    tokens = [tokenize((p.payload or {}).get('text', ''), improved) for p in points]
    bm25 = BM25Okapi([t or ['__empty__'] for t in tokens])
    lookup = {}
    for p in points:
        d = p.payload or {}
        lookup[(d.get('document_id'), d.get('version'), d.get('chunk_index'))] = p
    return bm25, lookup


def bm25_rank(bm25, points, question, improved, limit=20):
    tokens = tokenize(question, improved)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    top = np.argsort(-scores, kind='stable')[:limit]
    return [points[int(i)] for i in top if scores[int(i)] > 0]


def dense_rank(client, question, limit):
    vector = ollama.embed(model='bge-m3', input=question)['embeddings'][0]
    if len(vector) != 1024:
        raise RuntimeError(f'Wrong BGE-M3 embedding dimension: {len(vector)}')
    return client.query_points(collection_name=COLLECTION, query=vector,
                               query_filter=active_filter(), limit=limit,
                               with_payload=True, with_vectors=False).points


def rrf(a, b, k=60):
    fused = {}
    for results in (a, b):
        for i, point in enumerate(results, 1):
            pid = str(point.id)
            if pid not in fused:
                fused[pid] = [point, 0.0]
            fused[pid][1] += 1.0 / (k + i)
    return [pair[0] for pair in sorted(fused.values(), key=lambda x: -x[1])]


def matched(point, case, lookup, neighbors=1):
    meta = point.payload or {}
    if meta.get('filename') != SKF_FILE:
        return False
    idx = meta.get('chunk_index')
    if not isinstance(idx, int):
        return False
    parts, pages = [], set()
    for ix in range(max(0, idx - neighbors), idx + neighbors + 1):
        p = lookup.get((meta.get('document_id'), meta.get('version'), ix))
        if p is not None:
            payload = p.payload or {}
            parts.append(payload.get('text', ''))
            pages.add(payload.get('page'))
    # Page guard and answer text guard prevent credit for a merely related passage.
    return case['page'] in pages and norm(case['answer']) in norm(' '.join(parts))


def evaluate(ranked, case, lookup):
    hit_rank = next((i for i, p in enumerate(ranked[:10], 1) if matched(p, case, lookup)), None)
    return {'rank': hit_rank, 'recall_5': int(hit_rank is not None and hit_rank <= 5),
            'mrr_10': 1.0 / hit_rank if hit_rank else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--qdrant', default='http://127.0.0.1:6333')
    ap.add_argument('--output', default='evaluation_results')
    ap.add_argument('--candidates', type=int, default=20)
    args = ap.parse_args()
    if args.candidates < 10:
        ap.error('--candidates must be >= 10')
    client = QdrantClient(url=args.qdrant, timeout=120)
    points = load_points(client)
    if not points:
        raise RuntimeError('No active chunks in Qdrant')
    print(f'Loaded {len(points)} active chunks. Building BM25 indexes...')
    basic, lookup = build_index(points, False)
    improved, _ = build_index(points, True)
    methods = ['dense', 'bm25_original', 'bm25_filtered', 'rrf_original', 'rrf_filtered']
    rows = []
    for i, case in enumerate(TESTS, 1):
        t0 = time.perf_counter()
        dense = dense_rank(client, case['question'], args.candidates)
        dense_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        bm_basic = bm25_rank(basic, points, case['question'], False, args.candidates)
        bm_filtered = bm25_rank(improved, points, case['question'], True, args.candidates)
        bm_sec = time.perf_counter() - t1
        rankings = {'dense': dense, 'bm25_original': bm_basic, 'bm25_filtered': bm_filtered,
                    'rrf_original': rrf(dense, bm_basic), 'rrf_filtered': rrf(dense, bm_filtered)}
        for method, ranking in rankings.items():
            stats = evaluate(ranking, case, lookup)
            rows.append({'test_id': case['id'], 'question': case['question'], 'method': method,
                         **stats, 'dense_seconds': round(dense_sec, 4), 'bm25_seconds': round(bm_sec, 4)})
        ranks = ' | '.join(f'{m}: {evaluate(rankings[m], case, lookup)["rank"] or "–"}' for m in methods)
        print(f'[{i:02d}/{len(TESTS):02d}] {case["id"]}: {ranks}')
    print('\nMETHOD            Recall@5   MRR@10')
    print('-' * 40)
    summary = {}
    for method in methods:
        filtered = [r for r in rows if r['method'] == method]
        recall = sum(r['recall_5'] for r in filtered) / len(filtered)
        mrr = sum(r['mrr_10'] for r in filtered) / len(filtered)
        summary[method] = {'recall_at_5': round(recall, 4), 'mrr_at_10': round(mrr, 4)}
        print(f'{method:17s} {recall:7.1%}   {mrr:.3f}')
    path = Path(args.output)
    with path.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with path.with_suffix('.json').open('w', encoding='utf-8') as f:
        json.dump({'notes': 'Starter evaluation; tests focused on one SKF handbook. '
                            'A hit requires matching reference page and answer fragment in ±1 chunk.',
                   'test_cases': TESTS, 'summary': summary, 'results': rows},
                  f, indent=2, ensure_ascii=False)
    print(f'\nSaved {path.with_suffix(".csv")} and {path.with_suffix(".json")}')


if __name__ == '__main__':
    main()
