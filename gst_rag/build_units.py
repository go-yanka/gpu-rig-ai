#!/usr/bin/env python3
"""Turn parsed documents into retrieval units (data/units.jsonl).

Structure-aware, not fixed-size windows:
  * Act / Rule section -> the whole section if short, else one unit per top-level
    sub-section "(1)", "(2)" ... with its clauses, provisos and explanations kept together.
    Amendment footnotes referenced inside a unit travel with it (w.e.f. date, instrument).
  * Notification / circular / instruction / order -> paragraph groups of ~1,500 chars,
    never splitting a numbered paragraph unless it is longer than the hard cap.
Every unit carries a deterministic citation header (no LLM-written context, so it cannot
hallucinate) that is indexed with the text.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
TARGET, CAP = 1500, 3000

_SHORT_ACT = {
    'Central Goods and Services Tax Act, 2017': 'CGST Act, 2017',
    'Integrated Goods And Services Tax Act, 2017': 'IGST Act, 2017',
    'Union Territory Goods And Services Tax Act, 2017': 'UTGST Act, 2017',
    'Goods And Services Tax (Compensation To States) Act, 2017': 'GST (Compensation to States) Act, 2017',
    'Central Goods and Services Tax Rules, 2017': 'CGST Rules, 2017',
    'Integrated Goods and Services Tax Rules, 2017': 'IGST Rules, 2017',
}
_TOP_SUBSEC = re.compile(r'^(?:\d+\s*\[\s*)?\((\d+[A-Z]?)\)\s')
_FOOT_MARK = re.compile(r'(?<![\w(])(\d{1,3})\s*\[')


def uid(*parts) -> str:
    return hashlib.sha1('|'.join(map(str, parts)).encode()).hexdigest()[:16]


# What weight a passage carries. Shown with every hit so law is never confused with commentary.
AUTHORITY = {'act_section': 'law', 'rule_section': 'law', 'notification': 'law',
             'circular': 'clarification', 'instruction': 'clarification', 'order': 'law',
             'council_minutes': 'council_record', 'council_agenda': 'council_record',
             'council_faq': 'guidance', 'council_circular': 'guidance', 'gstn_advisory': 'portal_advisory',
             'statute_pdf': 'law', 'gstat_notice': 'official_notice', 'commentary': 'commentary'}
AUTHORITY_LABEL = {'law': 'Law', 'clarification': 'CBIC clarification',
                   'council_record': 'GST Council record (recommendation, not law)',
                   'guidance': 'GST Council guidance (not law)',
                   'portal_advisory': 'GSTN portal advisory (procedure, not law)',
                   'official_notice': 'GSTAT notice/order (official, administrative)',
                   'commentary': 'Expert commentary (interpretation, not law)'}


def _extra_citation(doc: dict) -> str | None:
    k, d = doc['kind'], doc.get('date')
    on = f' dated {d}' if d else ''
    if k in ('council_minutes', 'council_agenda'):
        what = 'Minutes' if k == 'council_minutes' else 'Agenda'
        vol = f", Volume {doc['volume']}" if doc.get('volume') else ''
        return f"{what} of the {doc.get('number')}{vol}{on}"
    if k == 'council_faq':
        return f"GST Council FAQ: {doc.get('title')}"
    if k == 'council_circular':
        return f"GST Council Circular/Advisory No. {doc.get('number')}{on}"
    if k == 'gstn_advisory':
        return f"GSTN Advisory: {doc.get('title')}{on}"
    if k in ('statute_pdf', 'gstat_notice', 'commentary'):
        return doc.get('title')
    return None


def citation(doc: dict, sub: str | None = None) -> str:
    k, num = doc['kind'], (doc.get('number') or '').strip()
    extra = _extra_citation(doc)
    if extra:
        return extra
    if k in ('act_section', 'rule_section'):
        src = _SHORT_ACT.get(doc.get('series') or '', doc.get('series') or '')
        c = f'{src}, {num}' if num else src
        return c + (f'({sub})' if sub else '')
    label = {'notification': 'Notification No.', 'circular': 'Circular No.', 'instruction': 'Instruction No.',
             'order': 'Order No.'}.get(k, '')
    d = f" dated {doc['date']}" if doc.get('date') else ''
    if num.lower().startswith('corrigendum'):
        title = (doc.get('title') or '').strip()
        what = title if title.lower().startswith('corrigendum') else f"Corrigendum ({doc.get('series') or k})"
        return f'{what}{d}'
    if not num:
        return f"{label.replace(' No.', '')}{d}".strip()
    num = re.sub(rf'^{re.escape(label.split()[0])}\s*No\.?\s*', '', num, flags=re.I)  # "Instruction No. 01/2022" stored as the number
    return f'{label} {num}{d}'.strip()


def header(doc: dict, sub: str | None = None) -> str:
    bits = [citation(doc, sub)]
    if doc.get('title') and doc['kind'] not in ('council_faq', 'gstn_advisory', 'statute_pdf', 'gstat_notice', 'commentary'):
        bits.append(doc['title'])
    if doc['kind'] in ('council_minutes', 'council_agenda') and doc.get('venue'):
        bits.append(f"Venue: {doc['venue']}")
    if doc['kind'] == 'gstn_advisory' and doc.get('module'):
        bits.append(f"Module: {doc['module']}")
    if doc['kind'] == 'statute_pdf':
        bits.append('Statute text as published in this PDF (the CBIC section pages carry the current amended text)')
    if AUTHORITY.get(doc['kind']) not in (None, 'law', 'clarification'):
        bits.append(AUTHORITY_LABEL[AUTHORITY[doc['kind']]])
    if doc['kind'] == 'notification' and doc.get('series'):
        bits.append(f"Series: {doc['series']}")
    return ' — '.join(bits)


def _group(paras: list[str]) -> list[list[str]]:
    groups, cur, size = [], [], 0
    for p in paras:
        if cur and size + len(p) > TARGET:
            groups.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        text = '\n'.join(g)
        while len(text) > CAP:
            cut = text.rfind('. ', 0, CAP)
            cut = cut + 1 if cut > CAP // 2 else CAP
            out.append([text[:cut]])
            text = text[cut:].lstrip()
        out.append([text])
    return out


def _paragraphs_from_pages(pages: list[str]) -> list[tuple[int, str]]:
    """Rejoin PDF lines into paragraphs; keep the page of each paragraph's start."""
    out: list[tuple[int, str]] = []
    for pno, t in enumerate(pages, 1):
        buf = []
        for line in t.splitlines():
            s = line.strip()
            if not s:
                if buf:
                    out.append((pno, ' '.join(buf)))
                    buf = []
                continue
            starts_new = bool(re.match(r'^(\(?\d+[.)]|\([a-z]{1,4}\)|\([ivx]+\)|Provided|Explanation|Note)', s))
            if starts_new and buf:
                out.append((pno, ' '.join(buf)))
                buf = []
            buf.append(s)
        if buf:
            out.append((pno, ' '.join(buf)))
    return [(p, re.sub(r'\s+', ' ', t).strip()) for p, t in out if len(t.strip()) > 1]


def section_units(parsed: dict) -> list[dict]:
    doc, paras, notes = parsed['doc'], parsed['paragraphs'], parsed['footnotes']
    by_mark = {n['mark']: n for n in notes if n['mark']}
    title_para = paras[0] if paras else ''
    body = paras[1:] if len(paras) > 1 else paras
    if sum(map(len, body)) <= CAP:
        blocks = [(None, body)]
    else:
        blocks, cur, label = [], [], None
        for p in body:
            m = _TOP_SUBSEC.match(p)
            if m and cur:
                blocks.append((label, cur))
                cur = []
            if m:
                label = m.group(1)
            cur.append(p)
        if cur:
            blocks.append((label, cur))
    units = []
    for label, ps in blocks:
        for g in _group(ps):
            text = '\n'.join(g)
            marks = sorted(set(_FOOT_MARK.findall(text)) | ({'*'} if '*' in title_para else set()), key=str)
            amend = [by_mark[m] for m in marks if m in by_mark]
            wefs = [a['wef'] for a in amend if a.get('wef')]
            units.append({'sub': label, 'text': text, 'amendments': amend,
                          'last_amended': max(wefs) if wefs else None})
    return units


def doc_units(parsed: dict) -> list[dict]:
    paras = _paragraphs_from_pages(parsed['pages'])
    units, cur, size, start = [], [], 0, None
    for pno, p in paras:
        if cur and size + len(p) > TARGET:
            units.append({'page': start, 'text': '\n'.join(cur)})
            cur, size = [], 0
        if not cur:
            start = pno
        cur.append(p)
        size += len(p)
    if cur:
        units.append({'page': start, 'text': '\n'.join(cur)})
    out = []
    for u in units:
        for g in _group([u['text']]):
            out.append({'page': u['page'], 'text': g[0]})
    return out


# ---- finer-grained "leaf" units, indexed alongside their parent passage (small-to-big retrieval) ----
_ROMAN = {'i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii'}
_LEAF_SUBSEC = re.compile(r'^(?:\d+\s*\[\s*)?\(\s*(\d+[A-Z]?)\s*\)\s')  # "(1)" or "( 1 )"
_CLAUSE = re.compile(r'^(?:\d{1,3}\s*)?\[?\s*\(([a-z]{1,3})\)\s')


def _is_next_clause(tok: str, prev: str | None) -> bool:
    """A lower-case clause label like (a), (aa), (fa), (b) that continues the clause sequence.
    Roman numerals (i), (ii) are sub-clauses unless they follow (h) / (u) etc. in sequence."""
    if prev is None:
        return tok == 'a' or (tok not in _ROMAN and len(tok) == 1)
    if tok.startswith(prev[0]) and len(tok) > 1 and tok not in _ROMAN:
        return True                                   # (aa), (ab), (fa) after (a)/(f)
    if len(tok) == 1 and ord(tok) == ord(prev[0]) + 1:
        return True                                   # (b) after (a)/(ab), (i) after (h), (v) after (u)
    return False


def clause_leaves(text: str, prev: str | None = None, unit_sub: str | None = None) -> tuple[list[tuple[str, str]], str | None]:
    """Split a statute passage into its lettered clauses, each with its sub-clauses, provisos and
    explanations. `prev` is the last clause label of the previous passage of the same sub-section, so
    a passage that starts mid-list ("(i) any tax paid ...") continues the sequence.
    Returns ([(label, text)], last label). A single clause counts only when it starts the passage."""
    lines = text.split('\n')
    out, cur, label, subsec = [], [], None, None
    for ln in lines:
        ms = _LEAF_SUBSEC.match(ln.strip())
        if ms:  # a new sub-section "(1)" restarts the clause list; clauses are cited as (1)(b)
            if label and cur:
                out.append((label, '\n'.join(cur)))
            subsec, label, prev, cur = ms.group(1), None, None, []
            continue
        m = _CLAUSE.match(ln.strip())
        if m and _is_next_clause(m.group(1), prev):
            if label and cur:
                out.append((label, '\n'.join(cur)))
            label = f'{subsec})({m.group(1)}' if subsec and subsec != unit_sub else m.group(1)
            prev, cur = m.group(1), [ln]
        elif label:
            cur.append(ln)
    if label and cur:
        out.append((label, '\n'.join(cur)))
    starts_with_clause = bool(out) and text.lstrip().startswith(out[0][1].lstrip()[:40])
    return (out if len(out) >= 2 or (out and starts_with_clause) else []), (prev if not out else out[-1][0].split('(')[-1])


_QA = re.compile(r'(?m)^\s*(?:Q\.?\s*(\d{1,3})|Question\s*(\d{1,3}))\s*[:.)-]?\s+')


def qa_leaves(pages: list[str]) -> list[dict]:
    """Question-and-answer pairs in handbooks ("Q12. ... Ans. ..."), one unit each, with the page."""
    text, starts, pos = '', [], 0
    for pno, t in enumerate(pages, 1):
        starts.append((len(text), pno))
        text += t + '\n'
    def page_of(off: int) -> int:
        return max(p for o, p in starts if o <= off)
    qs = list(_QA.finditer(text))
    out = []
    for i, m in enumerate(qs):
        end = qs[i + 1].start() if i + 1 < len(qs) else min(len(text), m.end() + 3000)
        block = re.sub(r'[ \t]+', ' ', text[m.start():end]).strip()
        if not re.search(r'\bAns(?:wer)?\s*[.:]', block, re.I) or len(block) < 40:
            continue
        out.append({'q': m.group(1) or m.group(2), 'page': page_of(m.start()), 'text': block[:CAP]})
    return out


def _leaf_rec(parent: dict, label: str, text: str, citation_: str, i: int) -> dict:
    rec = dict(parent)
    rec.update({'unit_id': uid(parent['unit_id'], 'leaf', label, i), 'parent_unit_id': parent['unit_id'],
                'level': 'leaf', 'citation': citation_, 'text': text,
                'header': parent['header'].replace(parent['citation'], citation_, 1)})
    if parent.get('amendments'):  # keep only the footnotes this clause actually carries
        marks = set(_FOOT_MARK.findall(text))
        rec['amendments'] = [a for a in parent['amendments'] if a.get('mark') in marks]
    return rec


def main() -> None:
    n_docs = n_units = n_leaves = 0
    with (DATA / 'units.jsonl').open('w', encoding='utf-8') as f:
        for fp in sorted((DATA / 'parsed').glob('*.json')):
            parsed = json.loads(fp.read_text(encoding='utf-8'))
            doc = parsed['doc']
            n_docs += 1
            raw = section_units(parsed) if parsed['format'] == 'html' else doc_units(parsed)
            last_clause, last_sub = None, object()
            for i, u in enumerate(raw):
                cite = citation(doc, u.get('sub'))
                rec = {'unit_id': uid(doc['doc_id'], i), 'doc_id': doc['doc_id'], 'kind': doc['kind'],
                       'series': doc.get('series'), 'number': doc.get('number'), 'doc_date': doc.get('date'),
                       'title': doc.get('title'), 'citation': cite, 'header': header(doc, u.get('sub')),
                       'text': u['text'], 'page': u.get('page'), 'seq': i, 'path_en': doc.get('path_en'),
                       'amendments': u.get('amendments') or [], 'last_amended': u.get('last_amended'),
                       'source': doc.get('source') or 'CBIC', 'authority': AUTHORITY.get(doc['kind'], 'other'),
                       'url': doc.get('url')}
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                n_units += 1
                if doc['kind'] in ('act_section', 'rule_section'):
                    if u.get('sub') != last_sub:
                        last_clause, last_sub = None, u.get('sub')
                    leaves, last_clause = clause_leaves(u['text'], last_clause, u.get('sub'))
                    for j, (lab, txt) in enumerate(leaves):
                        f.write(json.dumps(_leaf_rec(rec, lab, txt, f'{cite}({lab})', j), ensure_ascii=False) + '\n')
                        n_leaves += 1
            if doc['kind'] == 'commentary':
                for j, qa in enumerate(qa_leaves(parsed['pages'])):
                    rec = {'unit_id': uid(doc['doc_id'], 'qa', j), 'doc_id': doc['doc_id'], 'kind': doc['kind'],
                           'series': doc.get('series'), 'number': None, 'doc_date': doc.get('date'),
                           'title': doc.get('title'), 'citation': f"{doc.get('title')}, Q{qa['q']}",
                           'header': header(doc).replace(citation(doc), f"{doc.get('title')}, Q{qa['q']}", 1),
                           'text': qa['text'], 'page': qa['page'], 'seq': 100000 + j, 'path_en': doc.get('path_en'),
                           'amendments': [], 'last_amended': None, 'source': doc.get('source'),
                           'authority': AUTHORITY.get(doc['kind'], 'other'), 'url': doc.get('url'),
                           'level': 'leaf', 'parent_unit_id': None}
                    f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                    n_leaves += 1
    print(f'{n_docs} documents -> {n_units} passages + {n_leaves} leaf units (clauses, Q&A) -> {DATA / "units.jsonl"}')


if __name__ == '__main__':
    main()
