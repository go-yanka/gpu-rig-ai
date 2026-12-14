#!/usr/bin/env python3
"""Merged amendment graph: CBIC's official history + links read from notification text.

CBIC's history records (data/history.jsonl) are authoritative but lag: in Dec 2026 they list
no amendments to 9/2025-Central Tax (Rate) even though later notifications amend it. The
regex extractor (rag/cbic_rag/amendment_graph.py, tested on CBIC wording) reads "amends /
rescinds / in supersession of / last amended by" sentences from the notifications themselves.
Both go into data/amendments.sqlite with their source, so answers can say which is which.

    python gst_rag/amendments.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
sys.path.insert(0, str(HERE.parent / 'rag' / 'cbic_rag'))
import amendment_graph as ag  # noqa: E402

DB = DATA / 'amendments.sqlite'


def _docs():
    for fp in sorted((DATA / 'parsed').glob('notification_*.json')):
        d = json.loads(fp.read_text(encoding='utf-8'))
        if d.get('format') != 'pdf':
            continue
        yield {'doc_id': d['doc']['doc_id'], 'title': d['doc'].get('title') or '',
               'doc_number': d['doc'].get('number') or '', 'text': '\n'.join(d['pages'])}


def main() -> None:
    inv = [json.loads(l) for l in (DATA / 'inventory.jsonl').open(encoding='utf-8')]
    key_of_doc = {}
    for r in inv:
        if r['kind'] == 'notification':
            k = ag.parse_key(f"{r['number']} {r.get('series') or ''}") or ag.parse_key(r['number'])
            if k:
                key_of_doc[r['doc_id']] = k
    text_db = DATA / 'amendment_graph_text.sqlite'
    if text_db.exists():
        text_db.unlink()
    stats = ag.build(_docs(), str(text_db))
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE edge (src TEXT, rel TEXT, dst TEXT, src_date TEXT, dst_date TEXT, evidence TEXT, source TEXT,
                       src_doc_id TEXT, PRIMARY KEY (src, rel, dst, source));
    CREATE INDEX idx_dst ON edge(dst);
    CREATE TABLE doc_key (doc_id TEXT PRIMARY KEY, key TEXT);
    CREATE INDEX idx_key ON doc_key(key);
    """)
    con.executemany('INSERT INTO doc_key VALUES (?,?)', key_of_doc.items())
    t = sqlite3.connect(text_db)
    n_text = 0
    for src, rel, dst, sd, dd, ev, frm in t.execute('SELECT src, rel, dst, src_date, dst_date, evidence, from_doc FROM edge'):
        con.execute('INSERT OR IGNORE INTO edge VALUES (?,?,?,?,?,?,?,?)', (src, rel, dst, sd, dd, ev, 'text', frm))
        n_text += 1
    n_cbic = 0
    for line in (DATA / 'history.jsonl').open(encoding='utf-8'):
        h = json.loads(line)
        dst = key_of_doc.get(h['amended_doc_id'])
        src = ag.parse_key(h['by_number']) or None
        if not (dst and src) or src == dst:  # CBIC's history sometimes lists the document itself
            continue
        rel = 'rescinds' if 'rescind' in (h['by_title'] or '').lower() else (
              'supersedes' if 'supersed' in (h['by_title'] or '').lower() else 'amends')
        con.execute('INSERT OR IGNORE INTO edge VALUES (?,?,?,?,?,?,?,?)',
                    (src, rel, dst, h['by_date'], None, h['by_title'], 'cbic', f"notification:{h['by_cbic_id']}"))
        n_cbic += 1
    date_of_key: dict[str, str] = {}
    for r in inv:
        k = key_of_doc.get(r['doc_id'])
        if k and r.get('date'):
            date_of_key.setdefault(k, r['date'])
    for k, d in date_of_key.items():  # text links whose date the extractor could not read
        con.execute('UPDATE edge SET src_date=? WHERE src=? AND src_date IS NULL', (d, k))
    con.commit()
    both = con.execute("SELECT COUNT(*) FROM (SELECT src, dst FROM edge GROUP BY src, dst HAVING COUNT(DISTINCT source)=2)").fetchone()[0]
    only_text = con.execute("SELECT COUNT(*) FROM (SELECT src, dst FROM edge GROUP BY src, dst HAVING MAX(source)='text' AND MIN(source)='text')").fetchone()[0]
    print(f'text extractor: {stats}; cbic links {n_cbic}; text links {n_text}; '
          f'agreed by both {both}; found only in text {only_text}')


def chain(key: str) -> list[dict]:
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    rows = con.execute('SELECT e.src, e.rel, MAX(e.src_date), GROUP_CONCAT(DISTINCT e.source), MAX(e.evidence), '
                       '(SELECT doc_id FROM doc_key k WHERE k.key = e.src LIMIT 1) FROM edge e '
                       'WHERE e.dst=? AND e.src != e.dst GROUP BY e.src, e.rel ORDER BY MAX(e.src_date)', (key,)).fetchall()
    return [{'by': s, 'relation': r, 'date': d, 'sources': sorted(src.split(',')), 'evidence': ev, 'by_doc_id': did}
            for s, r, d, src, ev, did in rows]


def key_for_doc(doc_id: str) -> str | None:
    con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True)
    r = con.execute('SELECT key FROM doc_key WHERE doc_id=?', (doc_id,)).fetchone()
    return r[0] if r else None


if __name__ == '__main__':
    if len(sys.argv) > 1:
        for e in chain(ag.parse_key(' '.join(sys.argv[1:]))):
            print(e['date'], e['by'], e['relation'], e['sources'], '|', (e['evidence'] or '')[:120])
    else:
        main()
