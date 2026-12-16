#!/usr/bin/env python3
"""Hybrid index over data/units.jsonl.

  * Keyword: SQLite FTS5 BM25 over header + text + normalised legal keys, so "s.16(2)(aa)",
    "section 16 (2)(aa)" and "16(2)(aa)" all match, and "9/2025-CT(R)", "09/2025- Central Tax
    (Rate)" and "Notification 9 of 2025" match the same notification.
  * Meaning: Qwen3-Embedding (0.6B on CPU by default) over header + text, cached per unit hash
    so a rebuild only embeds new or changed units.
  * Fusion: reciprocal-rank fusion of both lists.

    python gst_rag/index.py build [--no-dense] [--model Qwen/Qwen3-Embedding-0.6B]
    python gst_rag/index.py search "can ITC be claimed on a car used for business"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'data'
DB = DATA / 'index.sqlite'
VEC = DATA / 'dense.npy'
VEC_IDS = DATA / 'dense_ids.json'
DEFAULT_MODEL = 'Qwen/Qwen3-Embedding-0.6B'
RERANK_POOL = int(os.environ.get('RERANK_POOL', '40'))
LEAF_WEIGHT = float(os.environ.get('W_LEAF', '0.6'))  # clause / Q&A units vs whole passages
CANDIDATES = int(os.environ.get('CANDIDATES', '600'))  # per retriever, before source weighting
STATUTE_SHARE = float(os.environ.get('STATUTE_SHARE', '0.4'))
MAX_TOKENS = 512  # 95% of units are under ~400 tokens; caps attention cost on CPU
# bfloat16 ran 4x faster than float32 on the CPUs this was built on; override with EMBED_DTYPE=float32
EMBED_DTYPE = os.environ.get('EMBED_DTYPE', 'bfloat16')
QUERY_PROMPT = ('Instruct: Given a question about Indian GST law, retrieve the statutory provision, '
                'notification or circular that answers it\nQuery: ')

_SERIES = [(r'central\s*tax\s*\(\s*rate\s*\)|ct\s*\(\s*r\s*\)|ctr', 'ctr'), (r'central\s*tax|c\.?\s*t\.?', 'ct'),
           (r'integrated\s*tax\s*\(\s*rate\s*\)|it\s*\(\s*r\s*\)|itr', 'itr'), (r'integrated\s*tax', 'it'),
           (r'union\s*territory\s*tax\s*\(\s*rate\s*\)|utt\s*\(\s*r\s*\)', 'uttr'), (r'union\s*territory\s*tax', 'utt'),
           (r'compensation\s*cess\s*\(\s*rate\s*\)', 'ccr'), (r'compensation\s*cess', 'cc'), (r'gst', 'gst')]
_NOTIF = re.compile(r'(?<![\d/])(\d{1,3})\s*/\s*(20\d{2}|\d{2})\s*[-–—]?\s*(' + '|'.join(p for p, _ in _SERIES) + r')', re.I)
_NOTIF_OF = re.compile(r'notification\s*(?:no\.?)?\s*(\d{1,3})\s*(?:of|/)\s*(20\d{2})', re.I)
_CIRC = re.compile(r'(\d{1,3})\s*/\s*(\d{1,3})\s*/\s*(20\d{2})\s*[-–—]?\s*gst', re.I)
_SEC = re.compile(r'(?:section|sec\.?|s\.|rule|r\.)\s*(\d{1,3}[A-Z]{0,2})((?:\s*\(\s*[0-9a-z]{1,4}\s*\))*)', re.I)


def legal_keys(text: str, query: bool = False) -> str:
    """Normalised citation tokens. Documents get both the series-specific and the bare
    notification key; a query naming a series gets only the specific one, so
    "9/2025-Central Tax (Rate)" does not also match 9/2025-Central Tax."""
    keys = []
    for m in _NOTIF.finditer(text):
        if _CIRC.match(text, m.start()):
            continue
        yr = m.group(2) if len(m.group(2)) == 4 else '20' + m.group(2)
        ser = next(code for pat, code in _SERIES if re.fullmatch(pat, m.group(3).strip(), re.I))
        keys.append(f'n{int(m.group(1))}x{yr}x{ser}')
        if not query:
            keys.append(f'n{int(m.group(1))}x{yr}')
    for m in _NOTIF_OF.finditer(text):
        bare = f'n{int(m.group(1))}x{m.group(2)}'
        if not (query and any(k.startswith(bare + 'x') for k in keys)):
            keys.append(bare)
    for m in _CIRC.finditer(text):
        keys.append(f'c{int(m.group(1))}x{int(m.group(2))}x{m.group(3)}')
    for m in _SEC.finditer(text):
        base = m.group(1).lower()
        parts = re.findall(r'\(\s*([0-9a-z]{1,4})\s*\)', m.group(2) or '', re.I)
        kind = 'r' if m.group(0).lower().startswith(('rule', 'r.')) else 's'
        keys.append(f'{kind}{base}')
        acc = f'{kind}{base}'
        for p in parts:
            acc += 'x' + p.lower()
            keys.append(acc)
    return ' '.join(dict.fromkeys(keys))


def load_model(name: str):
    """Load from the local cache first (Hugging Face rate-limits anonymous hub checks)."""
    import torch
    from sentence_transformers import SentenceTransformer
    device = os.environ.get('EMBED_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float16 if device.startswith('cuda') else getattr(torch, EMBED_DTYPE)
    kw = dict(device=device, model_kwargs={'dtype': dtype})
    try:
        m = SentenceTransformer(name, local_files_only=True, **kw)
    except Exception:
        m = SentenceTransformer(name, **kw)
    m.max_seq_length = MAX_TOKENS
    return m


def _units() -> list[dict]:
    return [json.loads(l) for l in (DATA / 'units.jsonl').open(encoding='utf-8')]


def _embed_text(u: dict) -> str:
    return (u['header'] + '\n' + u['text'])[:4000]


def build(dense: bool, model_name: str, batch: int) -> None:
    units = _units()
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)
    con.execute('CREATE TABLE unit (rowid INTEGER PRIMARY KEY, unit_id TEXT UNIQUE, json TEXT)')
    con.execute("CREATE VIRTUAL TABLE fts USING fts5(header, body, keys, tokenize='porter unicode61')")
    for i, u in enumerate(units, 1):
        con.execute('INSERT INTO unit VALUES (?,?,?)', (i, u['unit_id'], json.dumps(u, ensure_ascii=False)))
        con.execute('INSERT INTO fts (rowid, header, body, keys) VALUES (?,?,?,?)',
                    (i, u['header'], u['text'], legal_keys(u['header'] + ' ' + u['text'])))
    con.commit()
    con.close()
    print(f'keyword index: {len(units)} units')
    if dense:
        build_dense(units, model_name, batch)


def build_dense(units: list[dict], model_name: str, batch: int) -> None:
    import torch
    cache_f = DATA / f'dense_cache_{model_name.replace("/", "_")}.npz'
    cache = {}
    if cache_f.exists():
        z = np.load(cache_f)
        cache = dict(zip(z['keys'].tolist(), z['vecs']))
    keys = [hashlib.sha1(_embed_text(u).encode()).hexdigest() for u in units]
    todo = [i for i, k in enumerate(keys) if k not in cache]
    print(f'dense: {len(units) - len(todo)} cached, {len(todo)} to embed with {model_name}', flush=True)
    if todo:
        torch.set_num_threads(max(1, torch.get_num_threads()))
        m = load_model(model_name)
        t0 = time.time()
        order = sorted(todo, key=lambda i: len(_embed_text(units[i])))
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            vecs = m.encode([_embed_text(units[i]) for i in ids], batch_size=batch, normalize_embeddings=True)
            for i, v in zip(ids, vecs):
                cache[keys[i]] = v.astype(np.float16)
            done = s + len(ids)
            if done % (batch * 25) < batch or done == len(order):
                rate = done / (time.time() - t0)
                print(f'  {done}/{len(order)}  {rate:.1f}/s  eta {(len(order) - done) / rate / 60:.0f} min', flush=True)
                np.savez(cache_f, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())))
        np.savez(cache_f, keys=np.array(list(cache)), vecs=np.stack(list(cache.values())))
    np.save(VEC, np.stack([cache[k] for k in keys]))
    VEC_IDS.write_text(json.dumps({'model': model_name, 'unit_ids': [u['unit_id'] for u in units]}))
    print(f'dense index: {len(units)} x {len(next(iter(cache.values())))}')


STATUTE_KINDS = ('act_section', 'rule_section')

# Council papers and portal advisories are many (agenda papers alone are >half of all units) and are not law.
# Unless the question is about them, their fused score is scaled down so they cannot crowd out the
# Acts, Rules, notifications and circulars. Tuned on gold_v0 + gold_sources_v0 (see README).
SOURCE_WEIGHT = {'council_agenda': float(os.environ.get('W_AGENDA', '0.6')),
                 'council_minutes': float(os.environ.get('W_MINUTES', '0.8')),
                 'council_faq': float(os.environ.get('W_FAQ', '0.9')),
                 'council_circular': 1.0,
                 'gstn_advisory': float(os.environ.get('W_GSTN', '0.9')),
                 'commentary': float(os.environ.get('W_COMMENTARY', '0.6')),
                 'statute_pdf': float(os.environ.get('W_STATUTE_PDF', '0.6')),  # prefer the current section pages
                 'gstat_notice': float(os.environ.get('W_GSTAT', '0.8'))}
_COUNCIL_INTENT = re.compile(r'\b(council|meeting|agenda|minutes|GoM|group of ministers|fitment committee|'
                             r'law committee|recommend\w*)\b', re.I)
_PORTAL_INTENT = re.compile(r'\b(portal|GSTN|advisory|offline tool|webinar|online|login|ARN|OTP|EVC|DSC|'
                            r'utility|JSON|e-?invoice portal|how (?:do|can|to) (?:i|we)\b)', re.I)


_TRIBUNAL_INTENT = re.compile(r'\b(GSTAT|tribunal|bench|benches)\b', re.I)
_AMEND_ACT_INTENT = re.compile(r'\b(amendment act|finance act|finance \(no\. ?\d\) act)\b', re.I)


def source_weights(q: str) -> dict[str, float]:
    w = dict(SOURCE_WEIGHT)
    if _TRIBUNAL_INTENT.search(q):
        w['gstat_notice'] = 1.0
    if _AMEND_ACT_INTENT.search(q):
        w['statute_pdf'] = 1.0
    if _COUNCIL_INTENT.search(q):
        for k in ('council_agenda', 'council_minutes', 'council_faq'):
            w[k] = 1.0
    if _PORTAL_INTENT.search(q):
        w['gstn_advisory'] = 1.0
    return w


def collapse_families(units: list[dict]) -> list[dict]:
    """A clause (leaf) and its parent passage say the same thing: keep whichever ranks first and drop
    the other, so they do not take two of the top-k slots. Sibling clauses are all kept."""
    out, leaf_parents, kept_ids = [], set(), set()
    for u in units:
        pid = u.get('parent_unit_id')
        if pid and pid in kept_ids:
            continue                      # parent already shown, it contains this clause
        if not pid and u['unit_id'] in leaf_parents:
            continue                      # one of its clauses is already shown
        out.append(u)
        kept_ids.add(u['unit_id'])
        if pid:
            leaf_parents.add(pid)
    return out


def apply_statute_share(ranked: list, k: int, is_statute, share: float = None) -> list:
    """Reorder so at least `share` of the top k are statute units, if any were retrieved.

    Circulars and notifications quote sections constantly, so they crowd the Act/Rule
    text itself out of the top k."""
    share = STATUTE_SHARE if share is None else share
    want = int(round(k * share))
    top = ranked[:k]
    have = [r for r in top if is_statute(r)]
    extra = [r for r in ranked[k:] if is_statute(r)][:max(0, want - len(have))]
    if not extra:
        return ranked
    others = [r for r in top if not is_statute(r)][:k - len(have) - len(extra)]
    chosen = set(map(id, have + others + extra))
    head = [r for r in ranked if id(r) in chosen]
    return head + [r for r in ranked if id(r) not in chosen]


class Index:
    def __init__(self, model_name: str | None = None):
        self.con = sqlite3.connect(f'file:{DB}?mode=ro', uri=True, check_same_thread=False)
        self.vecs = self.model = None
        self._kinds: dict[int, str] = {}
        self._leaf: dict[int, bool] = {}
        if VEC.exists() and VEC_IDS.exists():
            meta = json.loads(VEC_IDS.read_text())
            ids = [r[0] for r in self.con.execute('SELECT unit_id FROM unit ORDER BY rowid')]
            if meta['unit_ids'] != ids:  # vectors were built for another set of units: never mix them up
                import sys
                print(f"WARNING: dense vectors ({len(meta['unit_ids'])}) do not match the keyword index ({len(ids)}); "
                      f"meaning search is off until `python gst_rag/index.py build` is rerun", file=sys.stderr)
            else:
                self.vecs = np.load(VEC).astype(np.float32)
                self.row_of = {u: i + 1 for i, u in enumerate(meta['unit_ids'])}
                self.model_name = model_name or meta['model']

    def _model(self):
        if self.model is None:
            self.model = load_model(self.model_name)
        return self.model

    def _kind(self, rowid: int) -> str:
        if rowid not in self._kinds:
            u = self.unit(rowid)
            self._kinds[rowid] = u['kind']
            self._leaf[rowid] = u.get('level') == 'leaf'
        return self._kinds[rowid]

    def _is_leaf(self, rowid: int) -> bool:
        self._kind(rowid)
        return self._leaf[rowid]

    def unit(self, rowid: int) -> dict:
        return json.loads(self.con.execute('SELECT json FROM unit WHERE rowid=?', (rowid,)).fetchone()[0])

    def unit_by_id(self, unit_id: str) -> dict | None:
        row = self.con.execute('SELECT json FROM unit WHERE unit_id=?', (unit_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def keyword(self, q: str, n: int = 100) -> list[int]:
        words = [w for w in re.findall(r'[A-Za-z0-9]+', q.lower()) if len(w) > 1 and w not in _STOP]
        terms = [f'"{w}"' for w in dict.fromkeys(words)] + [f'keys:"{k}"' for k in legal_keys(q, query=True).split()]
        if not terms:
            return []
        return [r[0] for r in self.con.execute(
            'SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY bm25(fts, 4.0, 1.0, 8.0) LIMIT ?',
            (' OR '.join(terms), n))]

    def dense(self, q: str, n: int = 100) -> list[int]:
        if self.vecs is None:
            return []
        v = self._model().encode([QUERY_PROMPT + q], normalize_embeddings=True)[0]
        sims = self.vecs @ v
        top = np.argpartition(-sims, min(n, len(sims) - 1))[:n]
        return [int(i) + 1 for i in top[np.argsort(-sims[top])]]

    def search(self, q: str, k: int = 20, n: int = CANDIDATES, statute_share: float = STATUTE_SHARE) -> list[dict]:
        lists = [self.keyword(q, n), self.dense(q, n)]
        score: dict[int, float] = {}
        for lst in lists:
            for rank, rid in enumerate(lst):
                score[rid] = score.get(rid, 0.0) + 1.0 / (60 + rank + 1)
        w = source_weights(q)
        if any(v != 1.0 for v in w.values()) or LEAF_WEIGHT != 1.0:
            for rid in score:
                score[rid] *= w.get(self._kind(rid), 1.0) * (LEAF_WEIGHT if self._is_leaf(rid) else 1.0)
        ranked = sorted(score, key=score.get, reverse=True)
        if statute_share:
            ranked = apply_statute_share(ranked, k, lambda r: self._kind(r) in STATUTE_KINDS, statute_share)
        import rerank
        want = max(k, RERANK_POOL) if rerank.enabled() else k
        out = []
        for rid in ranked:  # collapse clause/parent pairs while filling the pool
            u = self.unit(rid)
            u['score'] = round(score[rid], 5)
            u['found_by'] = [name for name, lst in zip(('keyword', 'meaning'), lists) if rid in lst]
            out = collapse_families(out + [u])
            if len(out) >= want:
                break
        if rerank.enabled():
            out = rerank.rerank(q, out, len(out))
            if statute_share:
                out = apply_statute_share(out, k, lambda u: u['kind'] in STATUTE_KINDS, statute_share)
        return out[:k]


_STOP = set('the of and to a in for is on by with or as be at an this that from are under any which it its shall '
            'such said may has have was were not no if into our we my can what how does do i he she they their '
            'there than then also all other been will would should could whether about me us you your'.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--no-dense', action='store_true')
    b.add_argument('--model', default=DEFAULT_MODEL)
    b.add_argument('--batch', type=int, default=16)
    s = sub.add_parser('search')
    s.add_argument('q')
    s.add_argument('-k', type=int, default=8)
    a = ap.parse_args()
    if a.cmd == 'build':
        build(not a.no_dense, a.model, a.batch)
    else:
        for u in Index().search(a.q, a.k):
            print(f"{u['score']:.4f} {','.join(u['found_by']):16} {u['citation']} | {u['text'][:110]!r}")


if __name__ == '__main__':
    main()
