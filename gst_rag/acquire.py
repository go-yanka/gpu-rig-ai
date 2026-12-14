#!/usr/bin/env python3
"""Inventory and download every GST document CBIC publishes.

    python gst_rag/acquire.py inventory            # API listings -> data/inventory.jsonl
    python gst_rag/acquire.py download [--hindi]   # files -> data/raw/..., sha256 in inventory
    python gst_rag/acquire.py history              # CBIC's own amendment chains -> data/history.jsonl
    python gst_rag/acquire.py report               # counts by kind / series / year

Covers: notifications (8 GST series), circulars, instructions, orders, the GST Acts and
Rules section by section (the site's section pages are kept current with amendment
footnotes; the whole-Act PDFs are years stale), and forms (metadata; PDFs optional).
Re-running is incremental: files already on disk with a matching sha256 are skipped.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cbic_client import CBIC, GST_TAX_ID  # noqa: E402

DATA = Path(__file__).resolve().parent / 'data'
INV = DATA / 'inventory.jsonl'

NOTIF_SERIES = ['Central Tax', 'Central Tax (Rate)', 'Integrated Tax', 'Integrated Tax (Rate)',
                'Union Territory Tax', 'Union Territory Tax (Rate)', 'Compensation Cess',
                'Compensation Cess (Rate)']


def _tax(x) -> int | None:
    t = x.get('tax') or x.get('cbicTaxMst') or x.get('taxId') or {}
    return t.get('id') if isinstance(t, dict) else t


def _d(v) -> str | None:
    return v[:10] if isinstance(v, str) and len(v) >= 10 else None


def _rec(kind, x, **kw) -> dict:
    r = {'kind': kind, 'cbic_id': x.get('id'), 'content_id': x.get('contentId'),
         'is_amended': x.get('isAmended') or None, 'is_omitted': x.get('isOmitted') or None}
    r.update(kw)
    r['doc_id'] = f"{kind}:{x.get('id')}"
    for k in ('path_en', 'path_hi'):
        r[k] = CBIC.repo_path(r.get(k) or '') or None
    return r


def inventory(c: CBIC) -> list[dict]:
    out: list[dict] = []
    for series in NOTIF_SERIES:
        rows = c.api(f'cbic-notification-msts/fetchNotificationByCategory/{GST_TAX_ID}/{quote(series)}')
        for x in rows:
            out.append(_rec('notification', x, series=series, number=(x.get('notificationNo') or '').strip(),
                            date=_d(x.get('notificationDt')), title=(x.get('notificationName') or '').strip(),
                            path_en=x.get('docFilePath'), path_hi=x.get('docFilePathHi'),
                            is_history=x.get('isHistory'), parent_cbic_id=x.get('parentId')))
        print(f'notifications {series:28} {len(rows)}', flush=True)

    rows = c.api(f'cbic-circular-msts/fetchAllCircularsByTaxId/{GST_TAX_ID}')
    for x in rows:
        out.append(_rec('circular', x, series=x.get('circularCategory'), number=(x.get('circularNo') or '').strip(),
                        date=_d(x.get('circularDt')), title=(x.get('circularName') or '').strip(),
                        path_en=x.get('docFilePath'), path_hi=x.get('docFilePathHi')))
    print(f'circulars {len(rows)}', flush=True)

    for kind, ep, no, dt, name, cat in (
            ('instruction', 'cbic-instruction-msts', 'instructionNo', 'instructionDt', 'instructionName', 'instructionCategory'),
            ('order', 'cbic-order-msts', 'orderNo', 'orderDt', 'orderName', 'orderCategory')):
        rows = [x for x in c.api(ep) if _tax(x) == GST_TAX_ID]
        for x in rows:
            out.append(_rec(kind, x, series=x.get(cat) or None, number=(x.get(no) or '').strip(),
                            date=_d(x.get(dt)), title=(x.get(name) or '').strip(),
                            path_en=x.get('docFilePath'), path_hi=x.get('docFilePathHi')))
        print(f'{kind}s {len(rows)}', flush=True)

    acts = [a for a in c.api('cbic-act-msts') if _tax(a) == GST_TAX_ID]
    for a in acts:
        secs = c.api(f'cbic-act-section-msts/findByActId/{a["id"]}') or []
        for i, x in enumerate(secs):
            out.append(_rec('act_section', x, series=a['actName'], number=(x.get('sectionNo') or '').strip(),
                            title=(x.get('sectionName') or '').strip(), order=i, act_id=a['id'],
                            chapter_id=(x.get('chapterId') or {}).get('id') if isinstance(x.get('chapterId'), dict) else None,
                            date=_d(x.get('amendDt')) or _d(x.get('issueDt')),
                            path_en=x.get('contentFilePath'), path_hi=x.get('contentFilePathHi')))
        print(f'act {a["actName"][:60]:60} sections {len(secs)}', flush=True)

    rules = [r for r in c.api('cbic-rule-msts') if _tax(r) == GST_TAX_ID]
    for rl in rules:
        secs = c.api(f'cbic-rule-section-msts/findSectionByRuleId/{rl["id"]}') or []
        for i, x in enumerate(secs):
            out.append(_rec('rule_section', x, series=rl.get('ruleDocName'), number=(x.get('sectionNo') or '').strip(),
                            title=(x.get('sectionName') or '').strip(), order=i, rule_id=rl['id'],
                            date=_d(x.get('amendDt')) or _d(x.get('issueDt')),
                            path_en=x.get('contentFilePath'), path_hi=x.get('contentFilePathHi')))
        print(f'rules {str(rl.get("ruleDocName"))[:60]:60} sections {len(secs)}', flush=True)

    forms = [f for f in c.api('cbic-form-msts') if _tax(f) == GST_TAX_ID]
    for x in forms:
        out.append(_rec('form', x, series=x.get('formCategory'), number=(x.get('formNo') or '').strip(),
                        title=(x.get('formName') or '').strip(), date=_d(x.get('amendDt')) or _d(x.get('issueDt')),
                        path_en=x.get('contentFilePath') or x.get('docFilePath'), path_hi=x.get('contentFilePathHi')))
    print(f'forms {len(forms)}', flush=True)

    DATA.mkdir(parents=True, exist_ok=True)
    with INV.open('w', encoding='utf-8') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'inventory: {len(out)} records -> {INV}')
    return out


def load() -> list[dict]:
    return [json.loads(l) for l in INV.open(encoding='utf-8')]


def save(rows: list[dict]) -> None:
    tmp = INV.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    tmp.replace(INV)


def download(c: CBIC, hindi: bool, forms: bool, workers: int) -> None:
    rows = load()

    def one(r):
        for lang in (('en', 'hi') if hindi else ('en',)):
            p = r.get(f'path_{lang}')
            if not p or (r['kind'] == 'form' and not forms):
                continue
            dest = DATA / 'raw' / p
            sha = r.get(f'sha256_{lang}')
            if sha and dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == sha:
                continue
            try:
                body = c.html(p).encode('utf-8') if p.lower().endswith(('.html', '.htm')) else c.pdf(p)
            except Exception as e:  # recorded, retried on the next run
                r[f'error_{lang}'] = str(e)[:300]
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
            r[f'sha256_{lang}'] = hashlib.sha256(body).hexdigest()
            r[f'bytes_{lang}'] = len(body)
            r.pop(f'error_{lang}', None)

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(one, rows):
            done += 1
            if done % 100 == 0:
                print(f'  {done}/{len(rows)}', flush=True)
                save(rows)
    save(rows)
    errs = [r for r in rows if any(k.startswith('error_') for k in r)]
    print(f'download done; {len(errs)} records with errors (re-run to retry)')


def history(c: CBIC) -> None:
    """CBIC's official list of notifications/circulars that amend each document."""
    out = DATA / 'history.jsonl'
    rows = [r for r in load() if r['kind'] in ('notification', 'circular') and r.get('content_id')]
    n = 0
    with out.open('w', encoding='utf-8') as f:
        for r in rows:
            ep = 'fetchNotificationHistory' if r['kind'] == 'notification' else 'fetchCircularHistory'
            base = 'cbic-notification-msts' if r['kind'] == 'notification' else 'cbic-circular-msts'
            try:
                items = c.api(f'{base}/{ep}/{r["content_id"]}') or []
            except RuntimeError:
                items = []
            for it in items:
                f.write(json.dumps({'amended_doc_id': r['doc_id'], 'amended_number': r['number'],
                                    'by_number': (it.get('notificationNo') or it.get('circularNo') or '').strip(),
                                    'by_cbic_id': it.get('id'), 'by_date': _d(it.get('notificationDt') or it.get('circularDt')),
                                    'by_title': (it.get('notificationName') or it.get('circularName') or '').strip(),
                                    'by_path': CBIC.repo_path(it.get('docFilePath') or ''),
                                    'remarks': it.get('ntRemarks') or it.get('cirRemarks')}, ensure_ascii=False) + '\n')
                n += 1
    print(f'history: {n} amendment links over {len(rows)} documents -> {out}')


def report() -> None:
    rows = load()
    by = collections.Counter((r['kind'], r.get('series') if r['kind'] == 'notification' else '') for r in rows)
    for k, v in sorted(by.items()):
        print(f'{k[0]:14} {str(k[1]):28} {v}')
    got = sum(1 for r in rows if r.get('sha256_en'))
    mb = sum(r.get('bytes_en', 0) for r in rows) / 1e6
    print(f'total {len(rows)} | downloaded (en) {got} | {mb:.0f} MB | '
          f'errors {sum(1 for r in rows if r.get("error_en"))} | no file {sum(1 for r in rows if not r.get("path_en"))}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['inventory', 'download', 'history', 'report'])
    ap.add_argument('--hindi', action='store_true')
    ap.add_argument('--forms', action='store_true', help='also download form PDFs')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--rps', type=float, default=3.0)
    a = ap.parse_args()
    if a.cmd == 'report':
        report()
        return
    c = CBIC(rps=a.rps)
    if a.cmd == 'inventory':
        inventory(c)
    elif a.cmd == 'history':
        history(c)
    else:
        download(c, a.hindi, a.forms, a.workers)


if __name__ == '__main__':
    main()
