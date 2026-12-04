#!/usr/bin/env python3
"""Audit saved SKF RAG V3 results without rerunning the LLM.

Read-only: uses local Qdrant to reconstruct the source excerpts sent to Qwen3.
Requires rag_v3.py, qdrant-client, and ollama installed (no inference calls).

python evaluate_rag_v2.py --input rag_v3_eval.json
"""
import argparse
import csv
import json
import re
from pathlib import Path

from qdrant_client import QdrantClient
import rag_v3 as rag

SOURCE_RE = re.compile(r'^\[S(\d+)\]\s+(.+?)\s+— PDF page (\d+)\s+\((exact|dense), chunk (\d+)\)$')


def normalized(text):
    return re.sub(r'[^a-z0-9]+', ' ', rag.clean_text(text).casefold()).strip()


def contains_phrase(content, phrase):
    return bool(normalized(phrase)) and normalized(phrase) in normalized(content)


def source_body(point, method, code, lookup, char_limit):
    # Mirrors rag_v3.build_context, preserving exactly the content window sent to the LLM.
    if code and method == 'exact':
        body = rag.definition_snippet(point, code, char_limit)
        if len(body) < 120:
            body = '\n'.join(rag.clean_text((n.payload or {}).get('text', ''))
                             for n in rag.expand(point, lookup))[:char_limit]
    else:
        body = '\n'.join(
            f"[PDF page {(n.payload or {}).get('page')}] " +
            rag.clean_text((n.payload or {}).get('text', ''))
            for n in rag.expand(point, lookup)
        )[:char_limit]
    return body


def audit(saved, points, lookup, char_limit):
    # Primary id: filename+page+chunk. Checking all three avoids selecting wrong editions.
    by_locator = {}
    for point in points:
        meta = point.payload or {}
        key = (meta.get('filename'), meta.get('page'), meta.get('chunk_index'))
        by_locator.setdefault(key, []).append(point)
    out = []
    for case in saved['results']:
        codes = rag.technical_codes(case['question'])
        code = codes[0] if len(codes) == 1 and any('(exact,' in s for s in case['source_list']) else None
        inspected = []
        for legend in case['source_list']:
            m = SOURCE_RE.match(legend.strip())
            if not m:
                inspected.append({'legend': legend, 'error': 'Cannot parse source legend'})
                continue
            sid, filename, page, method, chunk = m.groups()
            candidates = by_locator.get((filename, int(page), int(chunk)), [])
            # There can be same-index duplicates across document versions. Prefer active unique point.
            if len(candidates) != 1:
                inspected.append({'source_id': int(sid), 'legend': legend,
                                  'error': f'Ambiguous/missing Qdrant point ({len(candidates)} matches)'})
                continue
            point = candidates[0]
            payload = point.payload or {}
            body = source_body(point, method, code, lookup, char_limit)
            neighbors = rag.expand(point, lookup)
            neighbor_text = '\n'.join((n.payload or {}).get('text', '') for n in neighbors)
            neighbor_pages = [((n.payload or {}).get('page')) for n in neighbors]
            reference_same_doc = payload.get('filename') == case['reference_file']
            reference_page_nearby = reference_same_doc and case['reference_page'] in neighbor_pages
            reference_page_selected = reference_same_doc and payload.get('page') == case['reference_page']
            reference_in_neighbors = reference_page_nearby and contains_phrase(neighbor_text, case['reference_answer'])
            reference_in_sent_text = reference_page_nearby and contains_phrase(body, case['reference_answer'])
            inspected.append({
                'source_id': int(sid), 'legend': legend, 'method': method,
                'filename': filename, 'page': int(page), 'chunk_index': int(chunk),
                'source_text_sent': body, 'source_text_characters': len(body),
                'is_reference_page': reference_page_selected,
                'reference_page_in_neighbor_window': reference_page_nearby,
                'reference_answer_in_neighbor_window': reference_in_neighbors,
                'reference_answer_in_sent_text': reference_in_sent_text,
            })
        cite_ids = case.get('cited_source_ids', [])
        cited = [s for s in inspected if s.get('source_id') in cite_ids]
        exact_in_sent = [s['source_id'] for s in inspected if s.get('reference_answer_in_sent_text')]
        exact_in_neighbor = [s['source_id'] for s in inspected if s.get('reference_answer_in_neighbor_window')]
        reference_page = [s['source_id'] for s in inspected if s.get('is_reference_page')]
        failures = [s for s in inspected if s.get('error')]
        row = dict(case)
        row['source_excerpts'] = inspected
        row['reference_page_selected_ids'] = reference_page
        row['reference_answer_in_sent_source_ids'] = exact_in_sent
        row['reference_answer_in_neighbor_ids'] = exact_in_neighbor
        row['cites_literal_reference_in_sent_text'] = bool(set(cite_ids) & set(exact_in_sent))
        row['answer_phrase_in_generated_answer'] = contains_phrase(case.get('answer', ''), case['reference_answer'])
        row['reconstruction_complete'] = not failures
        if failures:
            row['audit_status'] = 'INCOMPLETE_SOURCE_RECONSTRUCTION'
        elif exact_in_sent:
            row['audit_status'] = 'REFERENCE_TEXT_IN_MODEL_CONTEXT'
        elif exact_in_neighbor:
            row['audit_status'] = 'REFERENCE_ONLY_IN_NEIGHBOR_WINDOW'
        elif reference_page:
            row['audit_status'] = 'REFERENCE_PAGE_SELECTED_TEXT_NOT_FOUND'
        else:
            row['audit_status'] = 'OTHER_SOURCES_SELECTED_REVIEW_SEMANTICS'
        row['manual_answer_correctness'] = 'PENDING'
        row['manual_claim_citation_support'] = 'PENDING'
        row['audit_note'] = ('Exact-phrase matches are conservative. Other SKF passages can be equivalent; '
                             'citation-id validity and quoted wording do not prove factual support.')
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', default='rag_v3_eval.json')
    ap.add_argument('--output', default='rag_v3_audit_v2')
    ap.add_argument('--qdrant', default=rag.QDRANT_URL)
    ap.add_argument('--collection', default='poslovna_dokumentacija_v2',
                    help='Collection used by the saved run (default: historical v2)')
    args = ap.parse_args()
    rag.COLLECTION = args.collection
    saved = json.loads(Path(args.input).read_text(encoding='utf-8'))
    char_limit = int(saved.get('settings', {}).get('chars_per_source', 1400))
    client = QdrantClient(url=args.qdrant, timeout=90)
    points, lookup = rag.load_active(client)
    print(f'[READY] {len(points)} active chunks; saved answers: {len(saved["results"])}; NO LLM calls')
    results = audit(saved, points, lookup, char_limit)
    summary = {status: sum(r['audit_status'] == status for r in results)
               for status in sorted(set(r['audit_status'] for r in results))}
    payload = {
        'based_on': args.input,
        'llm_was_rerun': False,
        'excerpts_reconstructed_from': f'{rag.COLLECTION} (current active points)',
        'caveat': 'Reconstruction is only exact if Qdrant payloads and rag_v3.py have not changed since original run.',
        'counts': summary,
        'results': results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix('.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    fields = ['test_id', 'audit_status', 'reference_page_selected_ids',
              'reference_answer_in_sent_source_ids', 'reference_answer_in_neighbor_ids',
              'cites_literal_reference_in_sent_text', 'answer_phrase_in_generated_answer',
              'reconstruction_complete', 'manual_answer_correctness',
              'manual_claim_citation_support', 'answer']
    with output.with_suffix('.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in fields})
    for r in results:
        print(f"{r['test_id']}: {r['audit_status']} | ref-page={r['reference_page_selected_ids']} "
              f"sent-ref={r['reference_answer_in_sent_source_ids']} "
              f"neighbor-ref={r['reference_answer_in_neighbor_ids']}")
    print('Summary:', summary)
    print(f'[DONE] {output}.json / {output}.csv')
    print('No new embeddings or LLM generations were performed. Manual source validation remains necessary.')


if __name__ == '__main__':
    main()
