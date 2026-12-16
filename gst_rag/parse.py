#!/usr/bin/env python3
"""Parse downloaded CBIC files into structured JSON (data/parsed/<doc_id>.json).

HTML Act/Rule sections -> body paragraphs + amendment footnotes (w.e.f. date, instrument).
PDFs -> per-page text + tables (rows) + a scanned-page flag for OCR follow-up.

    python gst_rag/parse.py            # incremental: only files not parsed yet
    python gst_rag/parse.py --force
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
OUT = DATA / 'parsed'

_MONTHS = {m: i for i, m in enumerate(['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august',
                                       'september', 'october', 'november', 'december'], 1)}
_WEF = re.compile(r'w\.\s*e\.\s*f\.?\s*(?:the\s*)?(\d{1,2})\s*(?:st|nd|rd|th)?\s*(?:day\s+of\s+)?([A-Za-z]+),?\s*(\d{4})', re.I)
_WEF_NUM = re.compile(r'w\.\s*e\.\s*f\.?\s*(\d{1,2})[./-](\d{1,2})[./-](\d{4})', re.I)
_ACTION = re.compile(r'^\s*(Inserted|Substituted|Omitted|Added|Renumbered|Amended)', re.I)
_INSTR = re.compile(r'(Notification\s+No\.?\s*[\w./()-]+(?:\s*-\s*[A-Za-z.()\s]+?)?(?=,|\s+dated|\)|$)'
                    r'|Order\s+No\.?\s*[\w./-]+\s*-?\s*[A-Za-z.()\s]*?(?=\s+dated|,|$)'
                    r'|s(?:ection|\.)\s*\d+\s+of\s+The\s+[A-Z][\w\s(),.]*?Act,?\s*\d{4})', re.I)
_SCANNED_CHARS = 120
INVENTORIES = ('inventory.jsonl', 'inventory_extra.jsonl')  # CBIC + GST Council / GSTN (sources_extra.py)


def _clean(t: str) -> str:
    t = t.replace('​', ' ').replace('\xa0', ' ')
    return re.sub(r'\s+', ' ', t).strip()


def wef_date(text: str) -> str | None:
    m = _WEF.search(text)
    if m and m.group(2).lower() in _MONTHS:
        try:
            return date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1))).isoformat()
        except ValueError:
            return None
    m = _WEF_NUM.search(text)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
        except ValueError:
            return None
    return None


def parse_html(raw: str) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw, 'lxml')
    notes_div = soup.find('div', class_='footnotes')
    footnotes = []
    if notes_div:
        for p in notes_div.find_all('p'):
            t = _clean(p.get_text(' '))
            if not t:
                continue
            m = re.match(r'^(\*|\d+)\s*\.?\s*(.*)$', t)
            mark, body = (m.group(1), m.group(2)) if m else (None, t)
            act = _ACTION.match(body)
            ins = _INSTR.search(body)
            footnotes.append({'mark': mark, 'text': t, 'action': act.group(1).lower() if act else None,
                              'wef': wef_date(body), 'instrument': _clean(ins.group(0)) if ins else None,
                              'date_not_notified': bool(re.search(r'date yet to be notified', body, re.I))})
        notes_div.extract()
    body = soup.find('div', class_='pagebody') or soup.body or soup
    paras = [_clean(p.get_text(' ')) for p in body.find_all('p')]
    paras = [p for p in paras if p]
    if not paras:
        paras = [_clean(body.get_text(' '))]
    return {'format': 'html', 'paragraphs': paras, 'footnotes': footnotes}


def parse_pdf(raw: bytes, want_tables: bool) -> dict:
    import pymupdf
    doc = pymupdf.open(stream=raw, filetype='pdf')
    pages, tables, scanned = [], [], []
    for i, p in enumerate(doc):
        t = p.get_text()
        pages.append(t)
        if len(t.strip()) < _SCANNED_CHARS and p.get_images():
            scanned.append(i + 1)
        if want_tables:
            try:
                for tb in p.find_tables().tables:
                    rows = [[_clean(c or '') for c in r] for r in tb.extract()]
                    if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                        tables.append({'page': i + 1, 'rows': rows})
            except Exception:  # table detection is best-effort
                pass
    return {'format': 'pdf', 'pages': pages, 'tables': tables, 'scanned_pages': scanned,
            'page_count': doc.page_count}


def _wants_tables(r: dict) -> bool:
    return r['kind'] == 'notification' and '(Rate)' in (r.get('series') or '')


def parse_text_html(raw: str) -> dict:
    """A single web page that is one document (GSTN advisory): body text, block elements as paragraphs."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw, 'lxml')
    body = soup.body or soup
    for tag in body.find_all(['p', 'li', 'h1', 'h2', 'h3', 'h4', 'tr', 'div', 'br']):
        tag.insert_before('\n\n')
    text = re.sub(r'[ \t\xa0\u200b]+', ' ', body.get_text())
    text = re.sub(r'\n\s*\n+', '\n\n', text).strip()
    return {'format': 'text', 'pages': [text], 'tables': [], 'scanned_pages': [], 'page_count': 1}


def parse_one(r: dict) -> tuple[str, str]:
    out = OUT / (r['doc_id'].replace(':', '_') + '.json')
    src = DATA / 'raw' / r['path_en']
    try:
        if r['kind'] == 'gstn_advisory':
            parsed = parse_text_html(src.read_text(encoding='utf-8', errors='replace'))
        elif r['path_en'].lower().endswith(('.html', '.htm')):
            parsed = parse_html(src.read_text(encoding='utf-8', errors='replace'))
        else:
            parsed = parse_pdf(src.read_bytes(), _wants_tables(r))
    except Exception as e:
        return r['doc_id'], f'error: {e!r}'[:200]
    parsed['doc'] = {k: r.get(k) for k in ('doc_id', 'kind', 'series', 'number', 'date', 'title', 'path_en',
                                           'order', 'act_id', 'rule_id', 'chapter_id', 'is_amended', 'is_omitted',
                                           'source', 'url', 'meeting_no', 'venue', 'volume', 'module')}
    out.write_text(json.dumps(parsed, ensure_ascii=False), encoding='utf-8')
    return r['doc_id'], 'ok'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for inv in INVENTORIES if (DATA / inv).exists()
            for l in (DATA / inv).open(encoding='utf-8')]
    todo = [r for r in rows if r.get('sha256_en') and r.get('path_en') and r['kind'] != 'form' and not r.get('duplicate_of')
            and (DATA / 'raw' / r['path_en']).exists()
            and (a.force or not (OUT / (r['doc_id'].replace(':', '_') + '.json')).exists())]
    print(f'parsing {len(todo)} documents', flush=True)
    errs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for n, (did, st) in enumerate(ex.map(parse_one, todo, chunksize=4), 1):
            if st != 'ok':
                errs.append((did, st))
            if n % 200 == 0:
                print(f'  {n}/{len(todo)}', flush=True)
    print(f'done; {len(errs)} errors')
    for e in errs[:20]:
        print('  ', *e)
    sys.exit(1 if errs else 0)


if __name__ == '__main__':
    main()
