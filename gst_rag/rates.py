#!/usr/bin/env python3
"""Point-in-time GST goods-rate table.

Rate questions ("rate of GST on X / HSN Y on date D") have exact answers, so they are
answered from structured rows, not from text search:

  1. Parse each base rate notification's Schedules into rows
     (schedule, CGST rate, S.No., chapter/heading/HSN, description, page).
  2. Each base is valid for a date range (1/2017-CT(R) from 1 Jul 2017; superseded by
     9/2025-CT(R) from 22 Sep 2025).
  3. Amendments: CBIC's official history (data/history.jsonl) lists every notification
     that amended a base. For each row we keep the amending notifications whose text
     mentions that S.No. under that Schedule, with the verbatim sentence, so an answer
     shows the base entry AND every change to it, instead of silently guessing.

    python gst_rag/rates.py build
    python gst_rag/rates.py lookup "roasted coffee" --date 2024-05-01
    python gst_rag/rates.py lookup 0901 --date 2025-10-01
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
DB = DATA / 'rates.sqlite'
sys.path.insert(0, str(Path(__file__).resolve().parent))

# base goods-rate notifications (Central Tax (Rate)); IGST rate = 2 x CGST, UTGST = CGST
BASES = [
    {'number': '1/2017-Central Tax (Rate)', 'match': r'^0?1/2017', 'from': '2017-07-01', 'to': '2025-09-21'},
    {'number': '9/2025-Central Tax (Rate)', 'match': r'^0?9/2025', 'from': '2025-09-22', 'to': None},
]
_ROMAN = {'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8}
_PREAMBLE_RATE = re.compile(r'([\d.]+)\s*per\s*cent\.?\s*in\s*respect\s*of\s*goods\s*specified\s*in\s*Schedule\s*([IVX]+)', re.I)
_HEADING = re.compile(r'^\s*Schedule\s*([IVX]+)\s*[–—-]\s*([\d.]+)\s*%', re.I | re.M)
_SNO = re.compile(r'^\s*(\d{1,4}[A-Z]{0,2})\s*\.?\s*$')


def _clean(t: str | None) -> str:
    return re.sub(r'\s+', ' ', (t or '').replace('​', ' ')).strip()


def parse_schedules(pdf: bytes) -> tuple[dict, list[dict]]:
    import pymupdf
    doc = pymupdf.open(stream=pdf, filetype='pdf')
    full = ' '.join(p.get_text() for p in doc[:3])
    rates = {s: float(r) for r, s in _PREAMBLE_RATE.findall(re.sub(r'\s+', ' ', full))}
    rows: list[dict] = []
    schedule = None
    for pno, page in enumerate(doc, 1):
        heads = [(page.search_for(m.group(0).strip()[:25]) or [None])[0] for m in _HEADING.finditer(page.get_text())]
        head_marks = [(r.y0 if r else 0.0, m.group(1)) for r, m in zip(heads, _HEADING.finditer(page.get_text()))]
        try:
            tables = page.find_tables().tables
        except Exception:
            tables = []
        for tb in sorted(tables, key=lambda t: t.bbox[1]):
            for y, s in head_marks:
                if y <= tb.bbox[1] + 2:
                    schedule = s
            if schedule is None:
                continue
            for cells in tb.extract():
                c = [_clean(x) for x in cells]
                if len(c) < 3 or 'S. No' in c[0] or c[0].lower().startswith(('s.', 'sl')) and 'no' in c[0].lower():
                    continue
                sno, hsn, desc = c[0], c[1], ' '.join(x for x in c[2:] if x)
                if re.fullmatch(r'\(?\d\)?', sno) and re.fullmatch(r'\(?\d\)?', hsn):
                    continue  # column-number row "(1) (2) (3)"
                m = _SNO.match(sno)
                if m:
                    rows.append({'schedule': schedule, 'sno': m.group(1), 'hsn': hsn, 'description': desc, 'page': pno})
                elif rows and rows[-1]['schedule'] == schedule and not sno:
                    if hsn and not rows[-1]['hsn']:
                        rows[-1]['hsn'] = hsn
                    elif hsn:
                        rows[-1]['hsn'] += ' ' + hsn
                    rows[-1]['description'] = (rows[-1]['description'] + ' ' + desc).strip()
        for y, s in head_marks:  # heading after the last table on the page
            schedule = s
    for r in rows:
        r['cgst_rate'] = rates.get(r['schedule'])
    return rates, rows


def _amend_mentions(text: str, schedule: str, sno: str) -> str | None:
    t = re.sub(r'\s+', ' ', text)
    for m in re.finditer(rf'Schedule\s*[–-]?\s*{schedule}\b', t):
        window = t[m.start(): m.start() + 2500]
        nxt = re.search(r'Schedule\s*[–-]?\s*(?!' + schedule + r'\b)[IVX]+\b', window[20:])
        if nxt:
            window = window[: nxt.start() + 20]
        hit = re.search(rf'(?:S\.?\s*No\.?|serial\s+number|S\.\s*No\.)\s*{re.escape(sno)}\b(?!\.\d)', window, re.I)
        if hit:
            s = max(0, hit.start() - 120)
            return window[s: hit.end() + 380]
    return None


def build() -> None:
    from cbic_client import CBIC
    inv = [json.loads(l) for l in (DATA / 'inventory.jsonl').open(encoding='utf-8')]
    hist = [json.loads(l) for l in (DATA / 'history.jsonl').open(encoding='utf-8')] if (DATA / 'history.jsonl').exists() else []
    c = None
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE base (number TEXT PRIMARY KEY, doc_id TEXT, valid_from TEXT, valid_to TEXT, rates TEXT);
    CREATE TABLE row (id INTEGER PRIMARY KEY, base TEXT, schedule TEXT, cgst_rate REAL, sno TEXT, hsn TEXT,
                      description TEXT, page INTEGER);
    CREATE VIRTUAL TABLE row_fts USING fts5(description, hsn, content='row', content_rowid='id', tokenize='porter unicode61');
    CREATE TABLE amendment (row_id INTEGER, by_number TEXT, by_date TEXT, by_doc_id TEXT, excerpt TEXT);
    """)
    for b in BASES:
        rec = next(r for r in inv if r['kind'] == 'notification' and r['series'] == 'Central Tax (Rate)'
                   and re.match(b['match'], r['number'].replace(' ', '')))
        raw = DATA / 'raw' / rec['path_en']
        if not raw.exists():
            c = c or CBIC(rps=1)
            raw.parent.mkdir(parents=True, exist_ok=True)
            raw.write_bytes(c.pdf(rec['path_en']))
        rates, rows = parse_schedules(raw.read_bytes())
        con.execute('INSERT INTO base VALUES (?,?,?,?,?)', (b['number'], rec['doc_id'], b['from'], b['to'], json.dumps(rates)))
        for r in rows:
            cur = con.execute('INSERT INTO row (base, schedule, cgst_rate, sno, hsn, description, page) VALUES (?,?,?,?,?,?,?)',
                              (b['number'], r['schedule'], r['cgst_rate'], r['sno'], r['hsn'], r['description'], r['page']))
            con.execute('INSERT INTO row_fts (rowid, description, hsn) VALUES (?,?,?)',
                        (cur.lastrowid, r['description'], r['hsn'] + ' ' + r['hsn'].replace(' ', '')))
        print(f"{b['number']}: {len(rows)} rows, schedules {sorted(set(r['schedule'] for r in rows), key=_ROMAN.get)}, rates {rates}")
        # amendments listed by CBIC for this base, matched to rows by Schedule + S.No.
        amenders = [h for h in hist if h['amended_doc_id'] == rec['doc_id']]
        n_links = 0
        for h in amenders:
            src = DATA / 'raw' / h['by_path'] if h.get('by_path') else None
            if not src or not src.exists():
                continue
            import pymupdf
            text = ' '.join(p.get_text() for p in pymupdf.open(src))
            for row_id, sch, sno in con.execute('SELECT id, schedule, sno FROM row WHERE base=?', (b['number'],)).fetchall():
                ex = _amend_mentions(text, sch, sno)
                if ex:
                    con.execute('INSERT INTO amendment VALUES (?,?,?,?,?)', (row_id, h['by_number'], h['by_date'], h['by_cbic_id'], ex))
                    n_links += 1
        print(f'   amendments: {len(amenders)} amending notifications listed by CBIC, {n_links} row-level links')
    con.commit()
    con.close()


def lookup(q: str, on: str | None = None, limit: int = 5) -> list[dict]:
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    on = on or '9999-12-31'
    bases = con.execute('SELECT number FROM base WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to >= ?)', (on, on)).fetchall()
    if not bases:
        return []
    base = bases[0][0]
    digits = re.sub(r'\D', '', q)
    rows = []
    if digits and len(digits) >= 2 and len(digits) == len(re.sub(r'\s', '', q)):
        cand = con.execute('SELECT id, hsn FROM row WHERE base=?', (base,)).fetchall()
        hits = [rid for rid, h in cand if any(digits.startswith(x) or x.startswith(digits)
                                              for x in re.findall(r'\d{2,8}', h.replace(' ', '')))]
        rows = hits[:limit]
    if not rows:
        words = [w for w in re.findall(r'[A-Za-z]{3,}', q)]
        if words:
            rows = [r[0] for r in con.execute(
                'SELECT r.id FROM row_fts f JOIN row r ON r.id=f.rowid WHERE row_fts MATCH ? AND r.base=? ORDER BY bm25(row_fts) LIMIT ?',
                (' OR '.join(f'"{w}"' for w in words), base, limit))]
    out = []
    for rid in rows:
        r = dict(zip(('id', 'base', 'schedule', 'cgst_rate', 'sno', 'hsn', 'description', 'page'),
                     con.execute('SELECT id, base, schedule, cgst_rate, sno, hsn, description, page FROM row WHERE id=?', (rid,)).fetchone()))
        r['igst_rate'] = r['cgst_rate'] * 2 if r['cgst_rate'] is not None else None
        r['amendments'] = [dict(zip(('by_number', 'by_date', 'by_doc_id', 'excerpt'), a)) for a in con.execute(
            'SELECT by_number, by_date, by_doc_id, excerpt FROM amendment WHERE row_id=? AND (by_date IS NULL OR by_date <= ?) ORDER BY by_date',
            (rid, on))]
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('build')
    lk = sub.add_parser('lookup')
    lk.add_argument('q')
    lk.add_argument('--date')
    a = ap.parse_args()
    if a.cmd == 'build':
        build()
    else:
        for r in lookup(a.q, a.date):
            print(f"{r['base']} Sch {r['schedule']} S.No {r['sno']} | HSN {r['hsn']} | CGST {r['cgst_rate']}% IGST {r['igst_rate']}% | {r['description'][:90]}")
            for am in r['amendments']:
                print(f"    amended by {am['by_number']} ({am['by_date']}): {am['excerpt'][:160]!r}")


if __name__ == '__main__':
    main()
