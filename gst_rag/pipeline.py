#!/usr/bin/env python3
"""GST question -> cited answer.

    1. Route    rate questions also get an exact lookup in the point-in-time rate table.
    2. Spot     the LLM names the legal issue(s) and writes statute-style search queries
                (not a hypothetical answer: HyDE hurt last time, L2).
    3. Search   hybrid search per query, fused; documents issued after the as-of date are
                dropped; CBIC's official amendment history is attached to each notification.
    4. Answer   the LLM answers ONLY from the sources, quoting them verbatim.
    5. Verify   every quote is checked word for word against its source; citations to
                notifications absent from the corpus are flagged; no verified quote = abstain.

The LLM is any OpenAI-compatible endpoint: Ollama, LM Studio, llama.cpp, vLLM, or a hosted
model. Set LLM_URL, LLM_MODEL, LLM_KEY.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

import index as idx
import rates

DATA = Path(__file__).resolve().parent / 'data'
LLM_URL = os.environ.get('LLM_URL', 'http://127.0.0.1:11434')
LLM_MODEL = os.environ.get('LLM_MODEL', 'qwen3:8b')
LLM_KEY = os.environ.get('LLM_KEY', 'local')
K_PER_QUERY, K_ANSWER = 30, 10
# 'llm' = full answers; 'search' = no answer model: passages, rate rows and amendment history only
ANSWER_MODE = os.environ.get('ANSWER_MODE', 'llm')

SPOT_SYSTEM = """You are a research librarian for Indian GST law (CGST/IGST/UTGST Acts and Rules,
GST rate and exemption notifications, CBIC circulars, instructions and orders, GST Council meeting
agenda and minutes, GST Council FAQs and advisories, and GSTN portal advisories).
Given a user's question (possibly a long business scenario, possibly in Hindi), DO NOT answer it.
Return JSON only:
{"issues": ["one line per legal issue"],
 "queries": ["up to 4 search queries phrased like the statute/notification text, naming likely
              sections, rules, notification series or HSN/SAC terms; drop party names and amounts"],
 "as_of": "YYYY-MM-DD if the question is about a specific date or period, else null",
 "rate_items": ["goods or services whose GST rate is asked, if any"],
 "in_scope": true}
in_scope is false only when the question is clearly not about GST (income tax, customs duty,
company law, banking). Questions about GST Council meetings or decisions and GST portal procedures
are in scope. If unsure, true."""

ANSWER_SYSTEM = """You answer questions on Indian GST law ONLY from the SOURCES given.
Rules:
1. First line: **Answer:** a direct answer in one or two sentences.
2. Then **Basis:** short paragraphs. Every legal statement must be followed by an exact quote
   from a source in double quotes and italics plus its tag, like: *"exact words"* [S3].
   Never paraphrase inside quote marks. Quote 10-60 words.
3. Say which provision or notification each rule comes from (e.g. section 16(2)(c) of the CGST Act,
   Notification No. 9/2025-Central Tax (Rate)). If a source says it was amended, rescinded or
   superseded, say so. Answer for the AS-OF DATE given.
4. If the sources do not contain the answer, reply with one line:
   NOT_FOUND: <what is missing>
5. Answer in the language of the question; keep quotes in the source language.
6. End with **Conclusion:** one sentence. Under 350 words in total.
7. Weigh sources by authority: Acts, Rules and notifications are law; CBIC circulars are binding
   clarifications for officers. GST Council agenda/minutes, FAQs and GSTN portal advisories are NOT law:
   cite them as background, recommendations or procedure and say so, never as the legal rule itself.
   Expert commentary (handbooks, guides) is interpretation: attribute it ("according to <title>"),
   and prefer the Act, Rule or notification it discusses when that is among the sources."""


def llm(system: str, user: str, max_tokens: int = 900, as_json: bool = False) -> str:
    body = {'model': LLM_MODEL, 'temperature': 0, 'max_tokens': max_tokens,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]}
    if as_json:
        body['response_format'] = {'type': 'json_object'}
    r = httpx.post(f'{LLM_URL.rstrip("/")}/v1/chat/completions', json=body, timeout=300,
                   headers={'Authorization': f'Bearer {LLM_KEY}'})
    r.raise_for_status()
    text = r.json()['choices'][0]['message']['content'] or ''
    return re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()


def spot(question: str) -> dict:
    try:
        raw = llm(SPOT_SYSTEM, question, max_tokens=500, as_json=True)
        d = json.loads(re.search(r'\{.*\}', raw, re.S).group(0))
    except Exception as e:  # retrieval still runs on the raw question
        return {'issues': [], 'queries': [], 'as_of': None, 'rate_items': [], 'in_scope': True, 'error': str(e)[:200]}
    return {'issues': [str(x) for x in d.get('issues') or []][:5],
            'queries': [str(x) for x in d.get('queries') or [] if str(x).strip()][:4],
            'as_of': d.get('as_of') if re.fullmatch(r'\d{4}-\d{2}-\d{2}', str(d.get('as_of') or '')) else None,
            'rate_items': [str(x) for x in d.get('rate_items') or []][:3],
            'in_scope': d.get('in_scope') is not False}


class History:
    """Amendments of a notification (merged CBIC records + notification text, see amendments.py)
    or of a circular (CBIC records)."""

    def __init__(self):
        import amendments as am
        self.am = am
        self.circ: dict[str, list[dict]] = {}
        f = DATA / 'history.jsonl'
        if f.exists():
            for line in f.open(encoding='utf-8'):
                h = json.loads(line)
                if h['amended_doc_id'].startswith('circular:'):
                    self.circ.setdefault(h['amended_doc_id'], []).append(
                        {'by_number': h['by_number'], 'by_date': h['by_date'], 'relation': 'amends',
                         'by_title': h['by_title'], 'sources': ['cbic']})

    def chain(self, doc_id: str, as_of: str) -> list[dict]:
        if doc_id.startswith('circular:'):
            items = self.circ.get(doc_id, [])
        else:
            key = self.am.key_for_doc(doc_id)
            items = [{'by_number': e['by'], 'by_date': e['date'], 'relation': e['relation'],
                      'by_title': (e['evidence'] or '')[:200], 'sources': e['sources']}
                     for e in (self.am.chain(key) if key else [])]
        return sorted((h for h in items if not h['by_date'] or h['by_date'] <= as_of), key=lambda h: h['by_date'] or '')


_INDEX: idx.Index | None = None
_HIST: History | None = None


def _resources():
    global _INDEX, _HIST
    if _INDEX is None:
        _INDEX, _HIST = idx.Index(), History()
    return _INDEX, _HIST


def retrieve(question: str, queries: list[str], as_of: str) -> list[dict]:
    index, hist = _resources()
    qs = [question] + [q for q in queries if q.lower() != question.lower()]
    with ThreadPoolExecutor(max_workers=len(qs)) as ex:
        lists = list(ex.map(lambda q: index.search(q, K_PER_QUERY), qs))
    score, best = {}, {}
    for lst in lists:
        for rank, u in enumerate(lst):
            if u.get('doc_date') and u['doc_date'] > as_of:
                continue  # not yet issued on the as-of date
            score[u['unit_id']] = score.get(u['unit_id'], 0) + 1 / (60 + rank + 1)
            best.setdefault(u['unit_id'], u)
    ranked = idx.apply_statute_share(sorted(score, key=score.get, reverse=True), K_ANSWER,
                                     lambda u: best[u]['kind'] in idx.STATUTE_KINDS)
    out = []
    ranked = [u['unit_id'] for u in idx.collapse_families([best[r] for r in ranked])]
    for uid in ranked[:K_ANSWER]:
        u = dict(best[uid])
        if u.get('parent_unit_id'):  # small-to-big: matched on the clause, answer from the whole passage
            parent = index.unit_by_id(u['parent_unit_id'])
            if parent:
                u['matched_text'], u['text'] = u['text'], parent['text']
        u['fused'] = round(score[uid], 5)
        u['amended_by'] = hist.chain(u['doc_id'], as_of) if u['kind'] in ('notification', 'circular') else []
        out.append(u)
    return out


def _sources_block(units: list[dict]) -> str:
    blocks = []
    for i, u in enumerate(units, 1):
        notes = ''
        if u['amended_by']:
            notes = '\nLATER CHANGED BY: ' + '; '.join(f"{h['by_number']} {h['relation']} it ({h['by_date']})" for h in u['amended_by'][-6:])
        if u.get('amendments'):
            notes += '\nAMENDMENT FOOTNOTES: ' + ' | '.join(a['text'][:160] for a in u['amendments'][:4])
        blocks.append(f"[S{i}] {u['header']}{notes}\n---\n{u['text'][:2200]}\n---")
    return '\n\n'.join(blocks)


_QUOTE = re.compile(r'\*"([^"]{12,600})"\*\s*\[S(\d+)\]')


def _norm(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()


def verify(answer: str, units: list[dict]) -> dict:
    ok, bad = [], []
    for m in _QUOTE.finditer(answer):
        q, i = m.group(1), int(m.group(2)) - 1
        src = units[i] if 0 <= i < len(units) else None
        if src and _norm(q) in _norm(src['text'] + ' ' + src['header']):
            ok.append({'quote': q, 'source': i + 1, 'citation': src['citation']})
        else:
            bad.append({'quote': q, 'source': i + 1})
            answer = answer.replace(m.group(0), m.group(0) + ' ⚠[quote not found in source]')
    cited = set(idx.legal_keys(answer, query=True).split())
    known = set()
    for u in units:
        known |= set(idx.legal_keys(u['header'] + ' ' + u['text']).split())
    unknown = sorted(k for k in cited if k.startswith('n') and k.count('x') == 2 and k not in known)
    return {'answer': answer, 'verified': ok, 'unverified': bad, 'unknown_citations': unknown}


_RATE_Q = re.compile(r'\b(rate|rates|hsn|tariff|taxable at|attracts?|percent|%)\b', re.I)
_RATE_STOP = set('what is the rate rates of gst on for applicable tax goods hsn code under which and to a an '
                 'does do how much attract attracts are at with in by from as per supply supplies'.split())
_DATE_Q = re.compile(r'\b(\d{1,2})[./-](\d{1,2})[./-](20\d{2})\b|\b(20\d{2})-(\d{2})-(\d{2})\b')


def spot_without_llm(question: str) -> dict:
    """Search-only mode: no issue spotting; read an explicit date and a rate item if present."""
    as_of = None
    m = _DATE_Q.search(question)
    if m:
        try:
            as_of = (dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1))) if m.group(1)
                     else dt.date(int(m.group(4)), int(m.group(5)), int(m.group(6)))).isoformat()
        except ValueError:
            as_of = None
    items = []
    if _RATE_Q.search(question):
        rest = _DATE_Q.sub(' ', question)  # a year in a date is not an HSN code
        hsn = re.findall(r'\b\d{4,8}\b', rest)
        words = [w for w in re.findall(r'[A-Za-z]{3,}', rest) if w.lower() not in _RATE_STOP]
        items = hsn[:1] or ([' '.join(words)] if words else [])
    return {'issues': [], 'queries': [], 'as_of': as_of, 'rate_items': items, 'in_scope': True}


def answer(question: str, as_of: str | None = None) -> dict:
    today = dt.date.today().isoformat()
    sp = spot_without_llm(question) if ANSWER_MODE == 'search' else spot(question)
    as_of = as_of or sp.get('as_of') or today
    result = {'question': question, 'as_of': as_of, 'issues': sp['issues'], 'queries': sp['queries'],
              'rate_rows': [], 'sources': [], 'status': None}
    if not sp['in_scope']:
        return {**result, 'status': 'out_of_scope', 'confidence': 'none',
                'answer': 'This question is outside GST law; this service answers only from official GST documents (CBIC, GST Council, GSTN).'}
    for item in sp['rate_items']:
        result['rate_rows'] += rates.lookup(item, as_of, limit=3)
    units = retrieve(question, sp['queries'], as_of)
    result['sources'] = [{k: u.get(k) for k in ('citation', 'header', 'text', 'doc_id', 'kind', 'doc_date', 'path_en',
                                                 'amended_by', 'amendments', 'found_by', 'fused', 'page',
                                                 'source', 'authority', 'url', 'matched_text')} for u in units]
    if not units and not result['rate_rows']:
        return {**result, 'status': 'not_found', 'confidence': 'none', 'answer': 'No GST document matched.'}
    rate_block = ''
    if result['rate_rows']:
        rate_block = 'RATE TABLE (parsed from the base rate notification in force on the as-of date):\n' + '\n'.join(
            f"- {r['base']} Schedule {r['schedule']} S.No. {r['sno']} HSN {r['hsn']}: {r['description'][:160]} "
            f"-> CGST {r['cgst_rate']}% (IGST {r['igst_rate']}%), entry in force {r['valid_from']} to {r['valid_to'] or 'date'}"
            + (f", entry inserted/substituted by {r['created_by']}" if r['created_by'] != r['base'] else '')
            + (f"; text of {', '.join(a['by_number'] for a in r['amendments'])} also mentions this entry" if r['amendments'] else '')
            for r in result['rate_rows']) + '\n\n'
    if ANSWER_MODE == 'search':
        return {**result, 'status': 'search_only', 'confidence': 'none',
                'answer': 'Search-only mode: no AI-written answer yet. The most relevant CBIC passages are below'
                          + (', with the matching rate-table entries' if result['rate_rows'] else '') + '.'}
    user = f'AS-OF DATE: {as_of}\nQUESTION: {question}\n\n{rate_block}SOURCES:\n\n{_sources_block(units)}'
    raw = llm(ANSWER_SYSTEM, user)
    if raw.strip().upper().startswith('NOT_FOUND'):
        return {**result, 'status': 'not_found', 'confidence': 'none',
                'answer': 'Not found in the GST documents searched. ' + raw.split(':', 1)[-1].strip()}
    v = verify(raw, units)
    conf = ('high' if len(v['verified']) >= 2 and not v['unverified'] and not v['unknown_citations']
            else 'medium' if v['verified'] and not v['unknown_citations'] else 'low')
    return {**result, 'status': 'answered', 'confidence': conf, 'answer': v['answer'],
            'verified_quotes': v['verified'], 'unverified_quotes': v['unverified'],
            'unknown_citations': v['unknown_citations']}


if __name__ == '__main__':
    import sys
    print(json.dumps(answer(' '.join(sys.argv[1:])), indent=2, ensure_ascii=False)[:6000])
