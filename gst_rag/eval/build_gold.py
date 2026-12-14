#!/usr/bin/env python3
"""Assemble the GST evaluation set v0 (gst_rag/eval/gold_v0.jsonl).

Sources, none of them generated from our own passages (that leak inflated the old G1):
  * CBIC "GST Rates FAQs" and "Sectoral FAQs" (cbic-gst.gov.in): official questions and
    answers. Written in 2017-19, so answers reflect the law THEN. They get an as_of date
    and are flagged for review; rates changed since (e.g. GST 2.0, 22 Sep 2025).
  * GST + refusal items from eval/gold_set.yaml: expert-style, with expected sections,
    conclusion keywords and things the answer must not say. as_of = 2026-04-21.

Every item stays `needs_review: true` until a person (Vinamr) confirms it in the tester UI.

    python gst_rag/eval/build_gold.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import requests
import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'gold_v0.jsonl'
FAQ_PAGES = [('cbic_rates_faq', 'https://cbic-gst.gov.in/gst-rates-faq.html', '2018-12-31'),
             ('cbic_sectoral_faq', 'https://cbic-gst.gov.in/sectoral-faq.html', '2017-09-30')]
_REF = re.compile(r'(?:section|rule)\s*\d+[A-Z]?(?:\s*\(\s*\w+\s*\))*|notification\s*no\.?\s*[\d/]+[-\w\s().]*?\d{4}'
                  r'|heading\s*\d{4}|chapter\s*\d{1,2}|S\.\s*No\.\s*\d+', re.I)


def _clean(t: str) -> str:
    return re.sub(r'\s+', ' ', t).strip()


def faq_items() -> list[dict]:
    items = []
    for src, url, as_of in FAQ_PAGES:
        html = requests.get(url, timeout=60).text
        n = 0
        for tr in BeautifulSoup(html, 'lxml').find_all('tr'):
            td = tr.find_all('td')
            if len(td) < 3 or not td[0].get_text(strip=True).isdigit():
                continue
            q, a = _clean(td[1].get_text(' ')), _clean(td[2].get_text(' '))
            if len(q) < 10 or len(a) < 5:
                continue
            n += 1  # the page restarts its own numbering per sector, so ids use a running count
            items.append({'id': f'{src}_{n:03d}', 'source': src, 'source_url': url,
                          'question': q, 'reference_answer': a, 'as_of': as_of, 'as_of_is_estimate': True,
                          'expected_refs': sorted(set(_clean(m) for m in _REF.findall(a))), 'must_not_say': [],
                          'answerable': True, 'needs_review': True,
                          'review_note': 'Official FAQ from the 2017-19 era: check the answer still applies on as_of.'})
    return items


def curated_items() -> list[dict]:
    g = yaml.safe_load((ROOT / 'eval' / 'gold_set.yaml').read_text(encoding='utf-8'))['items']
    out = []
    for x in g:
        refuse = x['subcategory'].startswith('refuse')
        if x['category'] != 'gst' and not refuse:
            continue
        refs = [*(x.get('expected_sections') or []), *(x.get('expected_rules') or []),
                *(x.get('expected_notifications') or [])]
        out.append({'id': x['id'], 'source': 'curated_gold_set_2026_04', 'question': _clean(x['question']),
                    'reference_answer': None, 'conclusion_keywords': x.get('expected_conclusion_keywords') or [],
                    'as_of': '2026-04-21', 'as_of_is_estimate': False, 'expected_refs': refs,
                    'must_not_say': x.get('must_not_say') or [], 'answerable': not refuse,
                    'difficulty': x.get('difficulty'), 'topic': x['subcategory'], 'needs_review': True,
                    'review_note': x.get('notes')})
    return out


def main() -> None:
    items = curated_items() + faq_items()
    with OUT.open('w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    by = {}
    for it in items:
        by[it['source']] = by.get(it['source'], 0) + 1
    print(f'{len(items)} items -> {OUT}  {by}  refuse={sum(not i["answerable"] for i in items)}')


if __name__ == '__main__':
    main()
