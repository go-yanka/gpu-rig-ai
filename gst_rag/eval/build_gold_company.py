#!/usr/bin/env python3
"""Test questions from real practitioner material: the Q&A in the ICAI handbooks and guides that
Vinamr ji shared (kind 'commentary'). Writes eval/gold_company_v0.jsonl.

    python gst_rag/eval/build_gold_company.py

Each "Q12. <question> ... Ans. <answer>" block becomes one item. The expected references are the
sections / rules that ICAI's own answer cites (the Act is CGST unless the answer names IGST/UTGST),
so the test asks: does search find the provision the expert answer rests on? Items whose answer cites
no provision are kept with no refs (they still count for the commentary passage itself, see below).
The question text also appears in the handbook, so the scorer only counts law units (Acts, Rules,
notifications) for these refs; matching the handbook's own copy of the question earns nothing.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'

_Q = re.compile(r'(?m)^\s*(?:Q\.?\s*(\d{1,3})|Question\s*(\d{1,3}))\s*[:.)-]?\s+')
_ANS = re.compile(r'\bAns(?:wer)?\s*[.:]', re.I)
_SEC = re.compile(r'\bsec(?:tion|\.)?\s*(\d{1,3}[A-Z]?)((?:\s*\(\s*[0-9A-Za-z]{1,4}\s*\))*)', re.I)
_RULE = re.compile(r'\brule\s*(\d{1,3}[A-Z]?)((?:\s*\(\s*[0-9A-Za-z]{1,4}\s*\))*)', re.I)
_HEADER_NOISE = re.compile(r'(?m)^\s*(Ch \d+:.*|Sec\. [\d\- /A-Za-z]+|CGST Act|\d{1,4}|Handbook on .*|Technical Guide .*)\s*$')


def _clean(t: str) -> str:
    t = _HEADER_NOISE.sub(' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def _refs(answer: str) -> list[str]:
    act = 'IGST' if re.search(r'\bIGST\b|Integrated', answer) else 'UTGST' if re.search(r'\bUTGST\b', answer) else 'CGST'
    out = []
    for m in _SEC.finditer(answer):
        sub = re.sub(r'\s+', '', m.group(2) or '')
        out.append(f'Section {m.group(1)}{sub} {act} Act')
    for m in _RULE.finditer(answer):
        sub = re.sub(r'\s+', '', m.group(2) or '')
        out.append(f'Rule {m.group(1)}{sub} {act} Rules')
    return list(dict.fromkeys(out))[:4]


def main() -> None:
    items, seen = [], set()
    for f in sorted((DATA / 'parsed').glob('commentary_*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        doc = d['doc']
        pages = d['pages']
        text = '\n'.join(pages)
        starts = [m for m in _Q.finditer(text)]
        for i, m in enumerate(starts):
            block = text[m.end(): starts[i + 1].start() if i + 1 < len(starts) else m.end() + 4000]
            a = _ANS.search(block)
            if not a:
                continue
            q_raw = block[:a.start()]
            q_raw = re.split(r'\n\s*\(a\)\s*\n?', q_raw)[0]          # drop multiple-choice options
            q = _clean(q_raw)
            ans = _clean(block[a.end(): a.end() + 1500])
            if not (15 <= len(q) <= 400) or not q.rstrip().endswith(('?', '.')) and '?' not in q:
                continue
            if re.match(r'(which|what) of the following|choose|select the', q, re.I):
                continue  # multiple-choice drills are not how people ask
            q = re.sub(r'\s*\bBGM on GST\b.*$', '', q)
            key = re.sub(r'\W+', ' ', q.lower())
            if key in seen:
                continue
            seen.add(key)
            page = text[:m.start()].count('\f') + 1 if '\f' in text else None
            items.append({'id': f"co_{len(items) + 1:04d}", 'source': 'company_handbooks_2026_12',
                          'question': q, 'reference_answer': ans[:600], 'conclusion_keywords': [],
                          'as_of': '2026-12-01', 'as_of_is_estimate': True, 'expected_refs': _refs(ans),
                          'must_not_say': [], 'answerable': True, 'difficulty': 'practitioner',
                          'topic': doc['title'][:60], 'from_doc': doc['doc_id'], 'page': page,
                          'needs_review': True,
                          'review_note': 'Question and answer from the handbook; refs are the provisions its answer cites.'})
    out = HERE / 'gold_company_v0.jsonl'
    out.write_text(''.join(json.dumps(i, ensure_ascii=False) + '\n' for i in items), encoding='utf-8')
    with_refs = sum(1 for i in items if i['expected_refs'])
    print(f'{len(items)} questions ({with_refs} with provisions cited in the answer) -> {out}')


if __name__ == '__main__':
    main()
