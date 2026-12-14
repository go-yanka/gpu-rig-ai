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
                      description TEXT, page INTEGER, valid_from TEXT, valid_to TEXT,
                      created_by TEXT, closed_by TEXT);
    CREATE TABLE replay_log (base TEXT, by_number TEXT, effective TEXT, op TEXT, schedule TEXT, sno TEXT, detail TEXT);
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
            cur = con.execute('INSERT INTO row (base, schedule, cgst_rate, sno, hsn, description, page, valid_from, '
                              'valid_to, created_by) VALUES (?,?,?,?,?,?,?,?,?,?)',
                              (b['number'], r['schedule'], r['cgst_rate'], r['sno'], r['hsn'], r['description'], r['page'],
                               b['from'], b['to'], b['number']))
            con.execute('INSERT INTO row_fts (rowid, description, hsn) VALUES (?,?,?)',
                        (cur.lastrowid, r['description'], r['hsn'] + ' ' + r['hsn'].replace(' ', '')))
        print(f"{b['number']}: {len(rows)} rows, schedules {sorted(set(r['schedule'] for r in rows), key=_ROMAN.get)}, rates {rates}")
        # amendments to this base: CBIC's records + links read from notification text
        import amendments as am
        import pymupdf
        by_doc = {r['doc_id']: r for r in inv}
        amenders = [e for e in am.chain(am.key_for_doc(rec['doc_id']) or '') if e['by_doc_id'] in by_doc]
        n_links = 0
        for e in amenders:
            src = DATA / 'raw' / (by_doc[e['by_doc_id']].get('path_en') or '')
            if not src.is_file():
                continue
            text = ' '.join(p.get_text() for p in pymupdf.open(src))
            for row_id, sch, sno in con.execute('SELECT id, schedule, sno FROM row WHERE base=?', (b['number'],)).fetchall():
                ex = _amend_mentions(text, sch, sno)
                if ex:
                    con.execute('INSERT INTO amendment VALUES (?,?,?,?,?)',
                                (row_id, by_doc[e['by_doc_id']]['number'], e['date'], e['by_doc_id'], ex))
                    n_links += 1
        print(f'   amendments: {len(amenders)} amending notifications (CBIC records + text), {n_links} row-level links')
        stats = replay(con, b, rates, [(by_doc[e['by_doc_id']], e) for e in amenders])
        print(f'   replay: {stats}')
    con.commit()
    con.close()


# ---------------------------------------------------------------- amendment replay
_MONTH = {m: i for i, m in enumerate(['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
                                      'september', 'october', 'november', 'december'], 1)}
_FORCE = re.compile(r'(?:come|came)\s+into\s+force\s+(?:on|with\s+effect\s+from)\s+(?:the\s+)?(\d{1,2})\s*(?:st|nd|rd|th)?\s*'
                    r'(?:day\s+of\s+)?([A-Za-z]+),?\s*(\d{4})', re.I)
_SCH_CTX = re.compile(r'Schedule\s*[–—-]?\s*([IVX]+)\b', re.I)
_OMIT_SCH = re.compile(r'(?:the\s+)?Schedule\s*[–—-]?\s*([IVX]+)\s*(?:[–—-]\s*[\d.]+\s*%)?\s*,?\s*and\s+the\s+entries\s+'
                       r'relating\s+thereto\s+shall\s+be\s+omitted', re.I)
_OMIT_ROW = re.compile(r'S\.?\s*No\.?\s*(\d{1,4}[A-Z]{0,2})\s*(?:,|and)?\s*(?:and\s+)?the\s+entries\s+relating\s+thereto\s*,?\s*'
                       r'shall\s+be\s+omitted', re.I)
_INSERT = re.compile(r'after\s+S\.?\s*No\.?\s*(\d{1,4}[A-Z]{0,2})\s*(?:and\s+the\s+entries\s+relating\s+thereto)?\s*,?\s*'
                     r'the\s+following\s+(?:S\.?\s*Nos?\.?|serial\s+numbers?)\s+and\s+(?:the\s+)?entries\s+shall\s+be\s+inserted', re.I)
_SUBST_ROW = re.compile(r'for\s+S\.?\s*No\.?\s*(\d{1,4}[A-Z]{0,2})\s*and\s+the\s+entries\s+relating\s+thereto\s*,?\s*'
                        r'the\s+following\s+(?:S\.?\s*No\.?|serial\s+number)\s+and\s+(?:the\s+)?entries\s+shall\s+be\s+substituted', re.I)
_SUBST_WORDS = re.compile(r'(?:against|in)\s+S\.?\s*No\.?\s*(\d{1,4}[A-Z]{0,2})\s*,\s*in\s+column\s*\(3\)\s*,\s*for\s+the\s+'
                          r'(?:words?|figures?)[^“"]*[“"](.+?)[”"]\s*,?\s*the\s+(?:words?|figures?)[^“"]*[“"](.+?)[”"]\s*shall\s+be\s+substituted', re.I)
_QUOTE = re.compile(r'[“"](.+?)[”"]', re.S)
_ENTRY = re.compile(r'(\d{1,4}[A-Z]{0,2})\s*\.\s+(.+?)(?=;\s*\d{1,4}[A-Z]{0,2}\s*\.\s|;?\s*$)', re.S)
_HSN = re.compile(r'^((?:\d[\d ]*\d|\d{2})(?:\s*(?:,|or|and)\s*\d[\d ]*\d)*(?:\s*\[?\(other than[^)]*\)\]?)?)\s+(.*)$', re.S)


def _effective(text: str, issued: str | None) -> str | None:
    m = _FORCE.search(text)
    if m and m.group(2).lower() in _MONTH:
        import datetime as _dt
        try:
            return _dt.date(int(m.group(3)), _MONTH[m.group(2).lower()], int(m.group(1))).isoformat()
        except ValueError:
            pass
    return issued


def _day_before(d: str) -> str:
    import datetime as _dt
    return (_dt.date.fromisoformat(d) - _dt.timedelta(days=1)).isoformat()


def _entries(block: str) -> list[tuple[str, str, str]]:
    out = []
    for m in _ENTRY.finditer(re.sub(r'\s+', ' ', block).strip()):
        sno, rest = m.group(1), m.group(2).strip().rstrip(';').strip()
        h = _HSN.match(rest)
        out.append((sno, h.group(1).strip() if h else '', (h.group(2) if h else rest).strip()))
    return out


def replay(con, base: dict, rates: dict, amenders: list) -> dict:
    """Apply insert / omit / substitute operations of each amending notification, in effective-date order."""
    import pymupdf
    stats = {'ops': 0, 'notifications_with_ops': 0, 'notifications_without_parsed_ops': []}
    events = []
    for rec, e in amenders:
        src = DATA / 'raw' / (rec.get('path_en') or '')
        if not src.is_file():
            continue
        text = re.sub(r'\s+', ' ', ' '.join(p.get_text() for p in pymupdf.open(src)))
        events.append((_effective(text, rec.get('date')) or '9999-12-31', rec, text))
    for eff, rec, text in sorted(events, key=lambda x: x[0]):
        if base['to'] and eff > base['to']:
            continue
        num = rec['number']
        body = text[text.find('hereby'):] if 'hereby' in text else text
        ops = []
        for rx, kind in ((_OMIT_SCH, 'omit_schedule'), (_OMIT_ROW, 'omit_row'), (_INSERT, 'insert'),
                         (_SUBST_ROW, 'substitute_row'), (_SUBST_WORDS, 'substitute_words')):
            for m in rx.finditer(body):
                ctx = None
                for c in _SCH_CTX.finditer(body, 0, m.start() + (len(m.group(0)) if kind == 'omit_schedule' else 0)):
                    ctx = c.group(1)
                ops.append((m.start(), kind, m, ctx))
        ops.sort(key=lambda o: o[0])
        # quoted entry blocks are consumed in order by the ops that need them
        blocks = [q.group(1) for q in _QUOTE.finditer(body) if _ENTRY.search(q.group(1))]
        n_before = stats['ops']
        for _, kind, m, sch in ops:
            if kind == 'omit_schedule':
                sch = m.group(1).upper()
                n = con.execute('UPDATE row SET valid_to=?, closed_by=? WHERE base=? AND schedule=? AND valid_from <= ? '
                                'AND (valid_to IS NULL OR valid_to >= ?)',
                                (_day_before(eff), num, base['number'], sch, eff, eff)).rowcount
                con.execute('INSERT INTO replay_log VALUES (?,?,?,?,?,?,?)', (base['number'], num, eff, kind, sch, None, f'{n} rows closed'))
                stats['ops'] += 1
            elif sch and kind == 'omit_row':
                _close(con, base, sch, m.group(1), eff, num)
                con.execute('INSERT INTO replay_log VALUES (?,?,?,?,?,?,?)', (base['number'], num, eff, kind, sch, m.group(1), ''))
                stats['ops'] += 1
            elif sch and kind in ('insert', 'substitute_row') and blocks:
                block = blocks.pop(0)
                if kind == 'substitute_row':
                    _close(con, base, sch, m.group(1), eff, num)
                for sno, hsn, desc in _entries(block):
                    _insert(con, base, sch, rates.get(sch), sno, hsn, desc, eff, num)
                con.execute('INSERT INTO replay_log VALUES (?,?,?,?,?,?,?)',
                            (base['number'], num, eff, kind, sch, m.group(1), block[:300]))
                stats['ops'] += 1
            elif sch and kind == 'substitute_words':
                old = _current(con, base, sch, m.group(1), eff)
                if old and m.group(2).strip() in old[2]:
                    _close(con, base, sch, m.group(1), eff, num)
                    _insert(con, base, sch, old[3], m.group(1), old[1], old[2].replace(m.group(2).strip(), m.group(3).strip()), eff, num)
                    con.execute('INSERT INTO replay_log VALUES (?,?,?,?,?,?,?)',
                                (base['number'], num, eff, kind, sch, m.group(1), f'{m.group(2)[:120]} -> {m.group(3)[:120]}'))
                    stats['ops'] += 1
        if stats['ops'] > n_before:
            stats['notifications_with_ops'] += 1
        else:
            stats['notifications_without_parsed_ops'].append(num)
    return stats


def _current(con, base, sch, sno, eff):
    return con.execute('SELECT id, hsn, description, cgst_rate FROM row WHERE base=? AND schedule=? AND sno=? '
                       'AND valid_from <= ? AND (valid_to IS NULL OR valid_to >= ?) ORDER BY id DESC LIMIT 1',
                       (base['number'], sch, sno, eff, eff)).fetchone()


def _close(con, base, sch, sno, eff, by):
    cur = _current(con, base, sch, sno, eff)
    if cur:
        con.execute('UPDATE row SET valid_to=?, closed_by=? WHERE id=?', (_day_before(eff), by, cur[0]))


def _insert(con, base, sch, rate, sno, hsn, desc, eff, by):
    cur = con.execute('INSERT INTO row (base, schedule, cgst_rate, sno, hsn, description, page, valid_from, valid_to, '
                      'created_by) VALUES (?,?,?,?,?,?,?,?,?,?)', (base['number'], sch, rate, sno, hsn, desc, None, eff,
                                                                   base['to'], by))
    con.execute('INSERT INTO row_fts (rowid, description, hsn) VALUES (?,?,?)',
                (cur.lastrowid, desc, hsn + ' ' + hsn.replace(' ', '')))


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
        cand = con.execute('SELECT id, hsn FROM row WHERE base=? AND valid_from <= ? AND (valid_to IS NULL OR valid_to >= ?)',
                           (base, on, on)).fetchall()

        def specificity(h: str) -> int:
            # exact/longer codes under the query first, then the broader headings it falls under
            best = -1
            for code in re.findall(r'\d{2,8}', re.sub(r'(?<=\d) (?=\d)', '', h)):
                if code.startswith(digits):
                    best = max(best, 100 - (len(code) - len(digits)))
                elif digits.startswith(code):
                    best = max(best, len(code))
            return best
        scored = sorted(((specificity(h), rid) for rid, h in cand), reverse=True)
        rows = [rid for sc, rid in scored if sc >= 0][:limit]
    if not rows:
        words = [w for w in re.findall(r'[A-Za-z]{3,}', q)]
        if words:
            rows = [r[0] for r in con.execute(
                'SELECT r.id FROM row_fts f JOIN row r ON r.id=f.rowid WHERE row_fts MATCH ? AND r.base=? '
                'AND r.valid_from <= ? AND (r.valid_to IS NULL OR r.valid_to >= ?) ORDER BY bm25(row_fts) LIMIT ?',
                (' OR '.join(f'"{w}"' for w in words), base, on, on, limit))]
    out = []
    for rid in rows:
        cols = ('id', 'base', 'schedule', 'cgst_rate', 'sno', 'hsn', 'description', 'page', 'valid_from', 'valid_to',
                'created_by', 'closed_by')
        r = dict(zip(cols, con.execute(f'SELECT {", ".join(cols)} FROM row WHERE id=?', (rid,)).fetchone()))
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
