#!/usr/bin/env python3
"""End-to-end evaluation of rag_v3.py against the existing 14-case SKF benchmark.

Run alongside rag_v3.py and evaluate.py, with local Qdrant and Ollama running.
No Qdrant mutations. Lexical checks are diagnostics, NOT semantic correctness scores.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import ollama
from qdrant_client import QdrantClient

import rag_v3 as rag
from evaluate import TESTS, SKF_FILE, matched


def citations(text, count):
    refs = sorted(set(int(x) for x in re.findall(r'\[S(\d+)\]', text)))
    invalid = [x for x in refs if x < 1 or x > count]
    return refs, invalid


def text_of(point):
    return (point.payload or {}).get('text', '')


def run_case(case, client, points, lookup, args):
    question = case['question']
    start = time.perf_counter()
    dense = rag.dense_candidates(client, question, limit=10)
    codes = rag.technical_codes(question)
    exact = rag.exact_candidates(question, points, codes[0]) if len(codes) == 1 else []
    code = codes[0] if exact and len(codes) == 1 else None
    if code:
        selected = rag.select_sources(dense, exact, lookup, dense_count=1,
                                      exact_count=3, max_sources=min(args.sources, 4))
    else:
        selected = rag.select_sources(dense, exact, lookup, max_sources=args.sources)
    context, legend = rag.build_context(selected, lookup, args.chars_per_source, code=code)
    retrieval_s = time.perf_counter() - start
    # Baseline source evidence: whether any selected source's +/-1 neighbor contains
    # the verified answer fragment on the reference page. This is a strict check,
    # and can miss valid equivalent answers in another handbook.
    reference_hits = [i for i, (_, p, _) in enumerate(selected, 1)
                      if matched(p, case, lookup)]
    short = rag.is_short_definition(question, codes)
    guidance = (
        'Respond in 1-3 sentences, normally 40-80 words. Give the direct meaning first, '
        'then only a necessary bearing-type qualification. Cite the supporting source(s) '
        'inline. Avoid bullet lists, repetition, and a closing summary.'
        if short else
        'Answer as completely as needed for the question, without repeating yourself. '
        'Cite each substantive claim inline.'
    )
    token_limit = min(args.num_predict, args.definition_max_tokens) if short else args.num_predict
    answer = ''
    failure = ''
    prompt_count = generated_count = 0
    load_s = prompt_s = generation_s = 0.0
    done_reason = ''
    if args.mode == 'full' and context.strip():
        try:
            response = ollama.chat(
                model=args.model,
                messages=[{'role': 'system', 'content': rag.SYSTEM_PROMPT},
                          {'role': 'user', 'content':
                           f'QUESTION:\n{question}\n\nDOCUMENT EXTRACTS:\n{context}\n\nANSWER INSTRUCTIONS:\n{guidance}'}],
                options={'temperature': 0, 'num_ctx': args.num_ctx,
                         'num_thread': args.num_thread, 'num_predict': token_limit},
            )
            answer = response['message']['content']
            prompt_count = response.prompt_eval_count or 0
            generated_count = response.eval_count or 0
            load_s = (response.load_duration or 0) / 1e9
            prompt_s = (response.prompt_eval_duration or 0) / 1e9
            generation_s = (response.eval_duration or 0) / 1e9
            done_reason = str(response.get('done_reason') or '')
        except Exception as exc:
            failure = f'{type(exc).__name__}: {exc}'
    refs, invalid = citations(answer, len(selected))
    cited_reference = any(n in reference_hits for n in refs)
    # Do not require a verbatim answer match: a sound paraphrase would be a false negative.
    # Flag whether the reference answer fragment is literally present only as a review aid.
    lexical_match = rag.clean_text(case['answer']).casefold() in rag.clean_text(answer).casefold()
    elapsed = time.perf_counter() - start
    return {
        'test_id': case['id'], 'question': question, 'reference_file': SKF_FILE,
        'reference_page': case['page'], 'reference_answer': case['answer'],
        'source_count': len(selected), 'source_list': legend,
        'reference_source_ids': reference_hits,
        'reference_in_selected_sources': bool(reference_hits),
        'retrieval_seconds': round(retrieval_s, 3),
        'input_tokens': prompt_count, 'output_tokens': generated_count,
        'load_seconds': round(load_s, 3), 'prompt_seconds': round(prompt_s, 3),
        'generation_seconds': round(generation_s, 3),
        'total_seconds': round(elapsed, 3), 'answer': answer,
        'cited_source_ids': refs, 'invalid_citation_ids': invalid,
        'has_valid_citation': bool(refs) and not invalid,
        'cites_reference_source': cited_reference,
        'literal_reference_match': lexical_match,
        'done_reason': done_reason, 'error': failure,
        'manual_correctness': 'PENDING',
        'manual_citation_support': 'PENDING',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['full', 'retrieval'], default='retrieval',
                        help='retrieval: fast/no LLM; full: runs the CPU LLM, may take minutes')
    parser.add_argument('--limit', type=int, default=3,
                        help='Number of existing test cases, 1..14 (default: 3)')
    parser.add_argument('--output', default='rag_v3_eval', help='Output path prefix')
    parser.add_argument('--model', default=rag.CHAT_MODEL)
    parser.add_argument('--qdrant', default=rag.QDRANT_URL)
    parser.add_argument('--sources', type=int, default=4)
    parser.add_argument('--chars-per-source', type=int, default=1400)
    parser.add_argument('--num-thread', type=int, default=8)
    parser.add_argument('--num-ctx', type=int, default=8192)
    parser.add_argument('--num-predict', type=int, default=256)
    parser.add_argument('--definition-max-tokens', type=int, default=120)
    args = parser.parse_args()
    if not 1 <= args.limit <= len(TESTS):
        parser.error(f'--limit must be in 1..{len(TESTS)}')
    if not 1 <= args.sources <= 8:
        parser.error('--sources must be in 1..8')
    client = QdrantClient(url=args.qdrant, timeout=90)
    points, lookup = rag.load_active(client)
    print(f'[READY] {len(points)} chunks; {args.mode} mode; {args.limit} cases', flush=True)
    results = []
    for case in TESTS[:args.limit]:
        print(f"[RUN] {case['id']}: {case['question']}", flush=True)
        result = run_case(case, client, points, lookup, args)
        results.append(result)
        print(f"  reference source: {result['reference_source_ids'] or '-'}; "
              f"cites: {result['cited_source_ids'] or '-'}; "
              f"input: {result['input_tokens']}; "
              f"total: {result['total_seconds']:.1f}s" +
              (f"; ERROR: {result['error']}" if result['error'] else ''), flush=True)
        # Checkpoint every case: long runs can be interrupted safely.
        save_results(results, args)
    print(f'[DONE] Saved {args.output}.json and {args.output}.csv')
    if args.mode == 'full':
        valid = sum(bool(r['has_valid_citation']) for r in results)
        hits = sum(bool(r['reference_in_selected_sources']) for r in results)
        print(f'Reference evidence in selected sources: {hits}/{len(results)}')
        print(f'Answers with in-range citation IDs: {valid}/{len(results)}')
        print('NOTE: Neither metric proves answer correctness or citation support. Review manually.')


def save_results(results, args):
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'benchmark': 'SKF 14-case reference set from evaluate.py',
        'mode': args.mode,
        'notes': [
            'Source hit requires reference PDF page and answer fragment in +/-1 chunk.',
            'A cited source ID being valid does not imply the claim is supported.',
            'Manual correctness and factual citation-support review is required.',
            'This benchmark contains 14 positive, mostly single-source cases; it does not test abstention or multi-hop reasoning.'
        ],
        'settings': {'model': args.model, 'num_thread': args.num_thread,
                     'num_ctx': args.num_ctx, 'sources': args.sources,
                     'chars_per_source': args.chars_per_source},
        'results': results
    }
    path.with_suffix('.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    columns = ['test_id', 'question', 'reference_page', 'reference_answer',
               'reference_in_selected_sources', 'reference_source_ids', 'source_count',
               'input_tokens', 'output_tokens', 'retrieval_seconds', 'prompt_seconds',
               'generation_seconds', 'total_seconds', 'has_valid_citation',
               'cites_reference_source', 'literal_reference_match', 'done_reason',
               'manual_correctness', 'manual_citation_support', 'error', 'answer']
    with path.with_suffix('.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in columns})


if __name__ == '__main__':
    main()
