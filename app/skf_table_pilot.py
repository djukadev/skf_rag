#!/usr/bin/env python3
"""Conservative SKF radial-clearance table pilot. No LLM, no Qdrant writes.

Only verified layouts: PDF pages 392 (deep groove) and 404 (CARB, tapered bore)
of SKF 0901d196808383d3_pdf_preview_medium.pdf. Restricts extraction to
18 < d <= 200 mm: higher rows have known right-edge truncation in pdfplumber.
Inspect page screenshots and verify before expanding scope.
"""
import argparse
import json
import re
import sqlite3
from pathlib import Path

import pdfplumber

SOURCE_NAME = '0901d196808383d3_pdf_preview_medium.pdf'
PAGES = {
    392: ('deep_groove_ball', 'Deep groove ball bearings; radial internal clearance'),
    404: ('carb_tapered_bore', 'CARB toroidal roller bearings with tapered bore; radial internal clearance'),
}
CLASSES = ('C2', 'Normal', 'C3', 'C4', 'C5')
SETTINGS = {'vertical_strategy': 'text', 'horizontal_strategy': 'text'}


def parse_num(cell):
    raw = (cell or '').strip()
    if not re.fullmatch(r'\d+(?: \d{3})*', raw):
        return None
    return int(raw.replace(' ', ''))


def extract(page, pdf_page):
    tables = page.extract_tables(table_settings=SETTINGS)
    # Find exact 12-column SKF layout. Do not infer unknown column structures.
    candidates = [t for t in tables if any(len(r) == 12 and
                    [str(x).strip().lower() for x in r[:2]] == ['over', 'incl.']
                    for r in t)]
    if len(candidates) != 1:
        raise RuntimeError(f'PDF page {pdf_page}: expected exactly one 12-column clearance table, found {len(candidates)}')
    table = candidates[0]
    rows, rejected = [], []
    for cells in table:
        if len(cells) != 12:
            continue
        vals = [parse_num(x) for x in cells]
        if vals[0] is None or vals[1] is None:
            continue
        lower, upper = vals[:2]
        if lower < 18 or upper > 200 or lower >= upper:
            continue
        if any(v is None for v in vals):
            rejected.append({'range': [lower, upper], 'reason': 'missing/non-numeric cell', 'raw': cells})
            continue
        values = {klass: {'min': vals[2+2*i], 'max': vals[3+2*i]}
                  for i, klass in enumerate(CLASSES)}
        if any(v['min'] > v['max'] for v in values.values()):
            rejected.append({'range': [lower, upper], 'reason': 'min > max', 'raw': cells})
            continue
        # SKF clearance classes must be ordered monotonically at the same bore range.
        if any(vals[2+2*i] > vals[2+2*(i+1)] or vals[3+2*i] > vals[3+2*(i+1)]
               for i in range(4)):
            rejected.append({'range': [lower, upper], 'reason': 'clearance order invalid', 'raw': cells})
            continue
        rows.append({'lower_mm': lower, 'upper_mm': upper, 'values': values})
    if not rows:
        raise RuntimeError(f'PDF page {pdf_page}: no validated data rows')
    # Detect overlapping ranges; prefer rejection to fabricated mapping.
    rows.sort(key=lambda r: (r['lower_mm'], r['upper_mm']))
    for prev, curr in zip(rows, rows[1:]):
        if prev['upper_mm'] > curr['lower_mm']:
            raise RuntimeError(f'PDF page {pdf_page}: overlapping bore intervals {prev} and {curr}')
    return rows, rejected


def build(pdf_path, db_path):
    if pdf_path.name != SOURCE_NAME:
        raise ValueError(f'Pilot only supports the exact SKF PDF filename {SOURCE_NAME}')
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    data = []
    with pdfplumber.open(pdf_path) as pdf:
        for pdf_page, (family, title) in PAGES.items():
            rows, rejects = extract(pdf.pages[pdf_page-1], pdf_page)
            print(f'[EXTRACT] PDF page {pdf_page} {family}: {len(rows)} rows, {len(rejects)} rejected')
            data += [(pdf_page, family, title, r) for r in rows]
            for x in rejects:
                print(f'  [REJECTED] {x["range"]}: {x["reason"]}')
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS clearance (
              source_pdf TEXT NOT NULL, pdf_page INTEGER NOT NULL,
              family TEXT NOT NULL, title TEXT NOT NULL,
              lower_mm INTEGER NOT NULL, upper_mm INTEGER NOT NULL,
              clearance_class TEXT NOT NULL,
              min_um INTEGER NOT NULL, max_um INTEGER NOT NULL,
              PRIMARY KEY (source_pdf, pdf_page, family, lower_mm, upper_mm, clearance_class)
            );
        ''')
        db.execute('DELETE FROM clearance WHERE source_pdf=? AND pdf_page IN (392,404)', (SOURCE_NAME,))
        for page, family, title, row in data:
            for klass, values in row['values'].items():
                db.execute('INSERT INTO clearance VALUES (?,?,?,?,?,?,?,?,?)',
                           (SOURCE_NAME, page, family, title, row['lower_mm'], row['upper_mm'],
                            klass, values['min'], values['max']))
        count = db.execute('SELECT COUNT(*) FROM clearance').fetchone()[0]
    print(f'[DONE] {count} extracted clearance-class cells in {db_path}; no embeddings or Qdrant writes')


def lookup(db_path, family, bore, klass):
    with sqlite3.connect(db_path) as db:
        rows = db.execute('''SELECT source_pdf,pdf_page,family,lower_mm,upper_mm,
                               clearance_class,min_um,max_um
                            FROM clearance WHERE family=? AND clearance_class=?
                            AND lower_mm < ? AND ? <= upper_mm''',
                          (family, klass, bore, bore)).fetchall()
    if len(rows) != 1:
        print(json.dumps({'status': 'NOT_VERIFIED', 'message':
              'No unique validated range; do not guess from PDF text.', 'matches': len(rows)}, indent=2))
        return
    src, page, family, lo, hi, klass, minimum, maximum = rows[0]
    print(json.dumps({'status': 'EXTRACTED_LAYOUT_VALIDATED', 'family': family,
        'bore_mm': bore, 'bore_range_mm': {'over': lo, 'up_to_including': hi},
        'class': klass, 'clearance_um': {'min': minimum, 'max': maximum},
        'citation': {'pdf': src, 'pdf_page': page},
        'note': 'Pilot: visually review table when using values for engineering decisions.'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', default=SOURCE_NAME)
    parser.add_argument('--db', default='skf_clearance_pilot.sqlite')
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--family', choices=[v[0] for v in PAGES.values()])
    parser.add_argument('--bore', type=float)
    parser.add_argument('--class', dest='klass', choices=CLASSES)
    args = parser.parse_args()
    if args.build:
        build(Path(args.pdf), Path(args.db))
    if args.family or args.bore is not None or args.klass:
        if not (args.family and args.bore is not None and args.klass):
            parser.error('lookup requires --family, --bore and --class')
        lookup(Path(args.db), args.family, args.bore, args.klass)
    elif not args.build:
        parser.print_help()

if __name__ == '__main__':
    main()
