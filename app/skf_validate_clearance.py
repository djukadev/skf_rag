#!/usr/bin/env python3
"""Strukturna provera SKF pilot baze; ne proverava ćelije u PDF-u."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import sqlite3
import sys

SOURCE = '0901d196808383d3_pdf_preview_medium.pdf'
FAMILIES = {'deep_groove_ball': 392, 'carb_tapered_bore': 404}
CLASSES = ('C2', 'Normal', 'C3', 'C4', 'C5')
BOUNDS = (18, 24, 30, 40, 50, 65, 80, 100, 120, 140, 160, 180, 200)
INTERVALS = set(zip(BOUNDS, BOUNDS[1:]))
COLUMNS = ('source_pdf', 'pdf_page', 'family', 'title', 'lower_mm', 'upper_mm', 'clearance_class', 'min_um', 'max_um')


def open_readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)


def validate(db):
    """Return (errors, rows). Caller controls transaction for a consistent snapshot."""
    errors = []
    integrity = [row[0] for row in db.execute('PRAGMA integrity_check')]
    if integrity != ['ok']:
        errors.append(f'SQLite integrity_check: {integrity}')
    cols = {r[1] for r in db.execute('PRAGMA table_info(clearance)')}
    missing = set(COLUMNS) - cols
    if missing:
        return [f'Nedostaju kolone/tabela: {sorted(missing)}'], []
    rows = db.execute('SELECT ' + ','.join(COLUMNS) + ' FROM clearance').fetchall()
    if len(rows) != 120:
        errors.append(f'Broj zapisa: {len(rows)}, očekivano 120')
    keys = Counter()
    groups = defaultdict(dict)
    intervals = defaultdict(set)
    for i, (src, page, fam, title, lo, hi, klass, mn, mx) in enumerate(rows, 1):
        key = (fam, lo, hi, klass)
        keys[key] += 1
        if src != SOURCE or fam not in FAMILIES or page != FAMILIES.get(fam) or not isinstance(title, str) or not title.strip():
            errors.append(f'Red {i}: neispravan izvor, strana, porodica ili naslov')
        numeric = all(type(v) is int for v in (lo, hi, mn, mx))
        if not numeric:
            errors.append(f'Red {i}: granice i vrednosti moraju biti celi brojevi')
            continue
        if lo >= hi or (lo, hi) not in INTERVALS:
            errors.append(f'Red {i}: neočekivan interval ({lo}, {hi}]')
        if mn < 0 or mx < 0 or mn > mx:
            errors.append(f'Red {i}: neispravan min/max ({mn}, {mx})')
        if klass not in CLASSES:
            errors.append(f'Red {i}: nepoznata klasa {klass!r}')
        intervals[fam].add((lo, hi))
        groups[(fam, lo, hi)][klass] = (mn, mx)
    for key, n in keys.items():
        if n != 1:
            errors.append(f'Duplikat {key}: {n} zapisa')
    for fam in FAMILIES:
        missing_i, extra_i = INTERVALS - intervals[fam], intervals[fam] - INTERVALS
        if missing_i or extra_i:
            errors.append(f'{fam}: nedostaju intervali {sorted(missing_i)}, višak {sorted(extra_i)}')
        ordered = sorted(intervals[fam])
        for prev, cur in zip(ordered, ordered[1:]):
            if prev[1] != cur[0]:
                errors.append(f'{fam}: prekid ili preklapanje između {prev} i {cur}')
        for lo, hi in sorted(INTERVALS):
            values = groups[(fam, lo, hi)]
            if set(values) != set(CLASSES):
                errors.append(f'{fam} ({lo}, {hi}]: klase {sorted(values)}, očekivano {CLASSES}')
            if all(k in values for k in CLASSES):
                for a, b in zip(CLASSES, CLASSES[1:]):
                    if values[a][0] > values[b][0] or values[a][1] > values[b][1]:
                        errors.append(f'{fam} ({lo}, {hi}]: redosled klasa {a}, {b}')
    return errors, rows


def lookup(db, family, bore, klass):
    if family not in FAMILIES or klass not in CLASSES or not math.isfinite(bore):
        raise ValueError('Neispravna porodica, klasa ili prečnik')
    errors, rows = validate(db)
    if errors:
        raise ValueError('Strukturna provera baze nije prošla:\n' + '\n'.join(errors))
    matches = [r for r in rows if r[2] == family and r[6] == klass and r[4] < bore <= r[5]]
    if len(matches) != 1:
        raise ValueError(f'Nema tačno jednog rezultata za zadate parametre (pronađeno: {len(matches)}). Opseg je 18 < d ≤ 200 mm.')
    return matches[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', default='skf_clearance_pilot.sqlite')
    args = p.parse_args()
    try:
        with open_readonly(args.db) as db:
            db.execute('BEGIN')
            errors, rows = validate(db)
        print(f'Provereno zapisa: {len(rows)}')
        if errors:
            for e in errors: print('[GREŠKA]', e)
            print('REZULTAT: STRUKTURNA PROVERA NIJE PROŠLA')
            return 1
        print('REZULTAT: STRUKTURNA PROVERA JE PROŠLA (120 zapisa, 2 porodice, 12 intervala, 5 klasa).')
        print('Ovo NE potvrđuje da vrednosti odgovaraju pojedinačnim ćelijama PDF-a. Potrebna je nezavisna provera izvora.')
        return 0
    except (sqlite3.Error, OSError, ValueError) as exc:
        print(f'[GREŠKA] {exc}', file=sys.stderr)
        return 2

if __name__ == '__main__':
    sys.exit(main())
