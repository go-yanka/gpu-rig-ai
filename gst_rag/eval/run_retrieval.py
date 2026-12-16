#!/usr/bin/env python3
"""Retrieval score on gold_v0: is an expected provision in the top-k? Deterministic, no LLM judge.

A hit = a retrieved unit cites the expected section/rule/notification (normalised legal keys,
and the right Act when the reference names one), or for "heading 8421" contains that heading.
Items without expected references are skipped (most FAQs) and reported as such.

    python gst_rag/eval/run_retrieval.py [--k 10] [--source curated_gold_set_2026_04]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import index as idx  # noqa: E402

_ACTS = {'IGST': 'IGST', 'CGST': 'CGST', 'UTGST': 'UTGST'}


def ref_matchers(ref: str):
    r = ref.strip()
    if re.match(r'^\d', r):
        r = 'section ' + r
    keys = set(idx.legal_keys(r, query=True).split())
    act = next((a for a in _ACTS if re.search(rf'\b{a}\b', ref)), None)
    head = re.search(r'heading\s*(\d{4})', ref, re.I)
    return keys, act, head.group(1) if head else None


def hit(unit: dict, ref: str) -> bool:
    """The unit must cover the expected provision: its own citation is the provision itself or
    an ancestor on the same path (Section 17(5) covers 17(5)(a); Section 17(1) does not)."""
    if ref.startswith('doc:'):  # a whole document is expected (Council minutes, GSTN advisory, ...)
        want = ref[4:]
        return unit['doc_id'] == want or unit['doc_id'].startswith(want + ':')
    keys, act, head = ref_matchers(ref)
    if head:
        return head in unit['text']
    if not keys:
        return False
    if act is not None and act not in unit['citation']:
        return False
    target = max(keys, key=len)
    same = [k for k in idx.legal_keys(unit['citation']).split() if k[0] == target[0]]
    if not same:
        return False
    own = max(same, key=len)  # the unit's own (most specific) provision, not its parents
    # the unit is the provision, an ancestor of it, or (when a whole section is expected) a part of it
    return (target == own or target.startswith(own + 'x') or own.startswith(target + 'x')
            or (target[0] == 'n' and target in same))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--source')
    ap.add_argument('--show-misses', action='store_true')
    ap.add_argument('--gold', default='gold_v0.jsonl', help='test set file in eval/ (e.g. gold_sources_v0.jsonl)')
    a = ap.parse_args()
    items = [json.loads(l) for l in (HERE / a.gold).open(encoding='utf-8')]
    items = [i for i in items if i['answerable'] and i['expected_refs'] and (not a.source or i['source'] == a.source)]
    index = idx.Index()
    hits, misses = 0, []
    for it in items:
        units = index.search(it['question'], a.k)
        ok = any(hit(u, r) for u in units for r in it['expected_refs'])
        hits += ok
        if not ok:
            misses.append((it['id'], it['expected_refs'], [u['citation'] for u in units[:3]]))
    print(f'recall@{a.k}: {hits}/{len(items)} = {hits / max(1, len(items)):.3f}')
    if a.show_misses:
        for m in misses:
            print('  MISS', m)


if __name__ == '__main__':
    main()
