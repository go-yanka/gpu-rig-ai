#!/usr/bin/env python3
"""Non-CBIC GST sources from Vinamr's sheet (16-12-2026): GST Council and GSTN.

    python gst_rag/sources_extra.py council     # meetings (agenda + minutes), FAQs, Council circulars/advisories
    python gst_rag/sources_extra.py gstn        # GSTN advisories (needs Playwright + Chromium; the portal's WAF
                                                #  rejects plain HTTP clients, so we read its JSON from a real browser)
    python gst_rag/sources_extra.py report

Writes data/inventory_extra.jsonl (one record per document, same fields as data/inventory.jsonl, so
parse.py / build_units.py treat them like any other document) and stores every original file under
data/raw/gstcouncil/... and data/raw/gstn/... with its sha256. Incremental: files already on disk
with a matching size are not fetched again. TLS is always verified.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, unquote

import requests
from bs4 import BeautifulSoup

DATA = Path(__file__).resolve().parent / 'data'
RAW = DATA / 'raw'
INV = DATA / 'inventory_extra.jsonl'
COUNCIL = 'https://gstcouncil.gov.in'
GSTN = 'https://services.gst.gov.in'
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36'}

_S = requests.Session()
_S.headers.update(UA)


def _get(url: str, tries: int = 4, **kw) -> requests.Response:
    for i in range(tries):
        try:
            r = _S.get(url, timeout=kw.pop('timeout', 120), **kw)
            if r.status_code == 200:
                return r
            err = f'HTTP {r.status_code}'
        except requests.RequestException as e:
            err = repr(e)
        time.sleep(2 * (i + 1))
    raise RuntimeError(f'{url}: {err}')


def _date(s: str) -> str | None:
    s = re.sub(r'(\d)(st|nd|rd|th)', r'\1', (s or '').strip()).replace(',', '')
    for fmt in ('%d-%b-%Y', '%d %B %Y', '%d-%m-%Y', '%m/%d/%Y', '%d/%m/%Y', '%d %b %Y'):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _save(url: str, rel: str) -> tuple[str, int]:
    """Download url to data/raw/<rel> (streamed, atomic); return (sha256, bytes)."""
    dest = RAW / rel
    if dest.exists() and dest.stat().st_size > 0:
        b = dest.read_bytes()
        return hashlib.sha256(b).hexdigest(), len(b)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    h, n = hashlib.sha256(), 0
    for attempt in range(4):
        try:
            with _S.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                h, n = hashlib.sha256(), 0
                with tmp.open('wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        h.update(chunk)
                        n += len(chunk)
            break
        except requests.RequestException as e:
            if attempt == 3:
                raise RuntimeError(f'{url}: {e!r}')
            time.sleep(5 * (attempt + 1))
    head = tmp.open('rb').read(5)
    if rel.endswith('.pdf') and head != b'%PDF-':
        tmp.unlink()
        raise RuntimeError(f'{url}: not a PDF (starts {head!r})')
    tmp.rename(dest)
    return h.hexdigest(), n


def _fname(url: str) -> str:
    name = unquote(url.rstrip('/').split('/')[-1]).strip()
    return re.sub(r'[^\w.\-]+', '_', name)


def _pages(path: str, last: int) -> list[BeautifulSoup]:
    out = []
    for p in range(last + 1):
        out.append(BeautifulSoup(_get(f'{COUNCIL}{path}?page={p}').text, 'lxml'))
    return out


def _last_page(soup: BeautifulSoup) -> int:
    nums = [int(m) for a in soup.select('a[href*="page="]') for m in re.findall(r'page=(\d+)', a['href'])]
    return max(nums) if nums else 0


def _rows(soup: BeautifulSoup) -> list[list]:
    t = soup.find('table')
    if not t:
        return []
    out = []
    for tr in t.find_all('tr'):
        cells = tr.find_all('td')
        if cells:
            out.append([(c.get_text(' ', strip=True), [urljoin(COUNCIL, a['href'].strip()) for a in c.find_all('a', href=True)])
                        for c in cells])
    return out


def council() -> list[dict]:
    recs: list[dict] = []
    # --- meetings: agenda + minutes ------------------------------------------------------------
    first = BeautifulSoup(_get(f'{COUNCIL}/en/gst-council-meeting').text, 'lxml')
    pages = [first] + _pages('/en/gst-council-meeting', _last_page(first))[1:]
    for soup in pages:
        for row in _rows(soup):
            if len(row) < 5:
                continue
            name, dt, venue = row[0][0], _date(row[1][0]), row[2][0]
            m = re.search(r'(\d+)', name)
            if not m:
                continue
            mno = int(m.group(1))
            for col, kind in ((3, 'council_agenda'), (4, 'council_minutes')):
                links = list(dict.fromkeys(u for u in row[col][1] if u.lower().split('?')[0].endswith('.pdf')))
                for vol, url in enumerate(links, 1):
                    sub = 'agenda' if kind == 'council_agenda' else 'minutes'
                    rel = f'gstcouncil/meetings/{mno:03d}_{sub}' + (f'_v{vol}' if len(links) > 1 else '') + '.pdf'
                    what = 'Agenda' if kind == 'council_agenda' else 'Minutes'
                    recs.append({'kind': kind, 'source': 'GST Council', 'series': 'GST Council Meeting',
                                 'number': f'{_ordinal(mno)} GST Council Meeting', 'meeting_no': mno, 'date': dt,
                                 'venue': venue, 'volume': vol if len(links) > 1 else None,
                                 'title': f'{what} of the {_ordinal(mno)} GST Council Meeting held at {venue} on {row[1][0]}'
                                          + (f' (volume {vol})' if len(links) > 1 else ''),
                                 'url': url, 'path_en': rel, 'doc_id': f'{kind}:{mno}' + (f':{vol}' if len(links) > 1 else '')})
    # --- FAQs ----------------------------------------------------------------------------------
    first = BeautifulSoup(_get(f'{COUNCIL}/en/faq').text, 'lxml')
    pages = [first] + _pages('/en/faq', _last_page(first))[1:]
    seen = set()
    for soup in pages:
        for row in _rows(soup):
            if len(row) < 3:
                continue
            for url in dict.fromkeys(row[2][1]):
                if url in seen or not url.lower().endswith('.pdf'):
                    continue
                seen.add(url)
                sr = re.sub(r'\D', '', row[0][0]) or str(len(seen))
                recs.append({'kind': 'council_faq', 'source': 'GST Council', 'series': 'GST Council FAQ',
                             'number': None, 'faq_sr': int(sr), 'date': None, 'title': row[1][0], 'url': url,
                             'path_en': f'gstcouncil/faq/{int(sr):03d}_{_fname(url)}', 'doc_id': f'council_faq:{sr}'})
    # --- Council circulars / advisories ------------------------------------------------------
    soup = BeautifulSoup(_get(f'{COUNCIL}/en/circularsadvisory').text, 'lxml')
    for row in _rows(soup):
        if len(row) < 5:
            continue
        links = list(dict.fromkeys(u for u in row[4][1] if u.lower().endswith('.pdf')))
        for url in links[:1]:
            sr = re.sub(r'\D', '', row[0][0])
            recs.append({'kind': 'council_circular', 'source': 'GST Council', 'series': 'GST Council Circular/Advisory',
                         'number': row[1][0], 'date': _date(row[2][0]), 'title': row[3][0], 'url': url,
                         'path_en': f'gstcouncil/circulars/{int(sr):02d}_{_fname(url)}', 'doc_id': f'council_circular:{sr}'})
    return recs


def gstn() -> list[dict]:
    """GSTN 'News and Updates' advisories. The portal page is an Angular app reading
    /master/advisories/updated/<year>; its WAF rejects non-browser clients, so fetch from a page context."""
    import asyncio
    from playwright.async_api import async_playwright

    years = range(2017, datetime.now().year + 1)

    async def run() -> dict[int, list]:
        async with async_playwright() as p:
            exe = None
            for cand in sorted(Path('/opt/pw-browsers').glob('chromium-*/chrome-linux64/chrome')):
                exe = str(cand)
            b = await p.chromium.launch(**({'executable_path': exe} if exe else {}))
            pg = await b.new_page()
            await pg.goto(f'{GSTN}/services/advisory/advisoryandreleases', wait_until='networkidle', timeout=180000)
            out = {}
            for y in years:
                txt = await pg.evaluate(f"fetch('/master/advisories/updated/{y}').then(r => r.text())")
                out[y] = json.loads(txt).get('data') or []
            await b.close()
            return out

    data = asyncio.run(run())
    recs = []
    for y, items in data.items():
        dest = RAW / 'gstn' / 'advisories' / f'{y}.json'
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({'data': items}, ensure_ascii=False, indent=0), encoding='utf-8')
        for a in items:
            aid = a['id']
            body = BeautifulSoup(a.get('content') or '', 'lxml')
            links = [urljoin('https://www.gst.gov.in/', x['href'].strip()) for x in body.find_all('a', href=True)]
            page = RAW / 'gstn' / 'advisories' / f'{aid}.html'
            # one self-contained, citable HTML file per advisory (what the portal displays)
            page.write_text(f"<html><head><meta charset='utf-8'><title>{html.escape(a['title'])}</title></head><body>"
                            f"<h1>{html.escape(a['title'])}</h1><p>Date: {html.escape(a.get('date') or '')} · "
                            f"Module: {html.escape(a.get('module') or '')}</p>{a.get('content') or ''}</body></html>",
                            encoding='utf-8')
            recs.append({'kind': 'gstn_advisory', 'source': 'GSTN', 'series': 'GSTN Advisory',
                         'number': f'GSTN Advisory #{aid}', 'gstn_id': aid, 'date': _date(a.get('date') or ''),
                         'module': a.get('module'), 'title': (a.get('title') or '').strip(),
                         'url': f'{GSTN}/services/advisory/advisoryandreleases', 'attachments': links,
                         'external_link': a.get('linkURl') or None,
                         'path_en': f'gstn/advisories/{aid}.html', 'doc_id': f'gstn_advisory:{aid}'})
    return recs


def _merge(new: list[dict], kinds: set[str]) -> None:
    old = [json.loads(l) for l in INV.open(encoding='utf-8')] if INV.exists() else []
    keep = [r for r in old if r['kind'] not in kinds]
    prev = {r['doc_id']: r for r in old}
    now = datetime.now().isoformat(timespec='seconds')
    out, errors = [], []
    for r in new:
        try:
            if r['path_en'].endswith('.pdf'):
                sha, n = _save(r['url'], r['path_en'])
            else:
                b = (RAW / r['path_en']).read_bytes()
                sha, n = hashlib.sha256(b).hexdigest(), len(b)
            r['sha256_en'], r['bytes_en'] = sha, n
            p = prev.get(r['doc_id'])
            r['fetched_at'] = p['fetched_at'] if p and p.get('sha256_en') == sha else now
        except Exception as e:
            r['sha256_en'], r['error'] = None, str(e)[:300]
            errors.append(r['doc_id'])
        out.append(r)
        print(f"  {r['doc_id']:<28} {r.get('bytes_en') or 0:>12,}  {r.get('error', '')[:80]}", flush=True)
    first: dict[str, str] = {}
    for r in keep + out:  # the same file listed twice on a site (e.g. the Hindi FAQ) is indexed once
        if r.get('sha256_en'):
            r.pop('duplicate_of', None)
            if r['sha256_en'] in first:
                r['duplicate_of'] = first[r['sha256_en']]
            else:
                first[r['sha256_en']] = r['doc_id']
    INV.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in keep + out), encoding='utf-8')
    print(f'{len(out)} records ({len(errors)} errors) -> {INV}')


def report() -> None:
    from collections import Counter
    rows = [json.loads(l) for l in INV.open(encoding='utf-8')]
    c, ok, size = Counter(), Counter(), Counter()
    for r in rows:
        c[r['kind']] += 1
        if r.get('sha256_en'):
            ok[r['kind']] += 1
            size[r['kind']] += r.get('bytes_en') or 0
    for k in c:
        print(f'{k:<18} {ok[k]:>4}/{c[k]:<4} {size[k] / 1e6:>8.1f} MB')
    for r in rows:
        if r.get('error'):
            print('  ERR', r['doc_id'], r['error'][:120])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['council', 'gstn', 'report'])
    a = ap.parse_args()
    if a.cmd == 'council':
        _merge(council(), {'council_agenda', 'council_minutes', 'council_faq', 'council_circular'})
    elif a.cmd == 'gstn':
        _merge(gstn(), {'gstn_advisory'})
    else:
        report()


if __name__ == '__main__':
    sys.exit(main())
