#!/usr/bin/env python3
"""GST RAG tester service (for Vinamr).

    GST_TOKENS=tokens.json GST_ADMIN_TOKEN=... LLM_URL=... LLM_MODEL=... \
        python -m uvicorn server:app --app-dir gst_rag --port 9700

Endpoints (tester token in X-Tester-Token or ?t=):
    POST /api/ask            {question, as_of?}       cited answer + sources + rate rows
    GET  /api/rate?q=&date=                           point-in-time rate table lookup
    GET  /api/notification?q=                         a notification and CBIC's amendment chain
    POST /api/feedback       rating of one answer
    GET  /api/review/next                             next test question needing human review
    POST /api/review         confirm / correct a test question (builds the human-checked gold set)
    GET  /api/export/{feedback|review}.csv            admin token
"""
from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

import index as idx
import pipeline
import rates

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
GOLD = HERE / 'eval' / 'gold_v0.jsonl'
LOG_DB = os.environ.get('GST_LOG_DB', str(DATA / 'tester_log.sqlite'))
TOKENS = os.environ.get('GST_TOKENS')
ADMIN = os.environ.get('GST_ADMIN_TOKEN')
OPEN = os.environ.get('GST_OPEN') == '1'
if not TOKENS and not OPEN:
    raise SystemExit('Set GST_TOKENS=<json {"name": "token"}> (or GST_OPEN=1 for local development).')

app = FastAPI(title='gst-rag-tester')
_ask_lock = threading.BoundedSemaphore(int(os.environ.get('GST_MAX_CONCURRENT', '1')))


def _db():
    con = sqlite3.connect(LOG_DB, timeout=30)
    con.execute('PRAGMA journal_mode=WAL')
    return con


with _db() as c:
    c.executescript("""
    CREATE TABLE IF NOT EXISTS ask (id INTEGER PRIMARY KEY, ts REAL, tester TEXT, question TEXT, as_of TEXT,
        status TEXT, confidence TEXT, answer TEXT, sources TEXT, ms INTEGER);
    CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY, ts REAL, ask_id INTEGER, tester TEXT,
        answer_correct TEXT, refs_correct TEXT, correct_reference TEXT, would_rely INTEGER, comment TEXT);
    CREATE TABLE IF NOT EXISTS review (id INTEGER PRIMARY KEY, ts REAL, gold_id TEXT, tester TEXT,
        verdict TEXT, as_of TEXT, correct_answer TEXT, correct_refs TEXT, comment TEXT);
    """)


def tester(request: Request) -> str:
    if OPEN:
        return 'dev'
    tok = request.headers.get('x-tester-token') or request.query_params.get('t')
    names = {v: k for k, v in json.loads(Path(TOKENS).read_text()).items()}
    if tok not in names:
        raise HTTPException(401, 'Missing or unknown tester key.')
    return names[tok]


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    as_of: Optional[str] = Field(default=None, pattern=r'^\d{4}-\d{2}-\d{2}$')


class Feedback(BaseModel):
    ask_id: int
    answer_correct: Literal['yes', 'partly', 'no', 'unsure']
    refs_correct: Literal['yes', 'partly', 'no', 'unsure']
    correct_reference: Optional[str] = Field(default=None, max_length=1000)
    would_rely: Optional[int] = Field(default=None, ge=1, le=5)
    comment: Optional[str] = Field(default=None, max_length=4000)


class Review(BaseModel):
    gold_id: str
    verdict: Literal['correct', 'corrected', 'outdated', 'not_gst', 'skip']
    as_of: Optional[str] = Field(default=None, pattern=r'^\d{4}-\d{2}-\d{2}$')
    correct_answer: Optional[str] = Field(default=None, max_length=4000)
    correct_refs: Optional[str] = Field(default=None, max_length=1000)
    comment: Optional[str] = Field(default=None, max_length=2000)


@app.get('/api/health')
def health():
    ok = {'index': (DATA / 'index.sqlite').exists(), 'dense': (DATA / 'dense.npy').exists(),
          'rates': (DATA / 'rates.sqlite').exists(), 'history': (DATA / 'history.jsonl').exists()}
    ok['mode'] = pipeline.ANSWER_MODE
    if pipeline.ANSWER_MODE == 'search':
        return ok
    try:
        import httpx
        ok['llm'] = httpx.get(f'{pipeline.LLM_URL.rstrip("/")}/v1/models', timeout=5).status_code == 200
    except Exception:
        ok['llm'] = False
    return {**ok, 'model': pipeline.LLM_MODEL}


@app.get('/api/me')
def me(name: str = Depends(tester)):
    return {'tester': name}


@app.post('/api/ask')
def ask(req: Ask, name: str = Depends(tester)):
    if not _ask_lock.acquire(timeout=300):
        raise HTTPException(503, 'Busy answering another question - try again in a minute.')
    t0 = time.time()
    try:
        r = pipeline.answer(req.question.strip(), req.as_of)
    except Exception as e:
        raise HTTPException(502, f'Answering failed: {e}')
    finally:
        _ask_lock.release()
    ms = int((time.time() - t0) * 1000)
    with _db() as c:
        cur = c.execute('INSERT INTO ask (ts, tester, question, as_of, status, confidence, answer, sources, ms) '
                        'VALUES (?,?,?,?,?,?,?,?,?)',
                        (time.time(), name, r['question'], r['as_of'], r['status'], r.get('confidence'), r['answer'],
                         json.dumps([s['citation'] for s in r['sources']]), ms))
    return {**r, 'ask_id': cur.lastrowid, 'ms': ms}


@app.get('/api/rate')
def rate(q: str, date: Optional[str] = None, name: str = Depends(tester)):
    return {'rows': rates.lookup(q, date, limit=8), 'as_of': date}


@app.get('/api/notification')
def notification(q: str, name: str = Depends(tester)):
    keys = set(idx.legal_keys(q, query=True).split())
    if not keys:
        raise HTTPException(400, 'Write it like 9/2025-Central Tax (Rate) or Circular 164/20/2021-GST.')
    inv = [json.loads(l) for l in (DATA / 'inventory.jsonl').open(encoding='utf-8')]
    hits = [r for r in inv if r['kind'] in ('notification', 'circular')
            and keys & set(idx.legal_keys(f"{r['number']} {r.get('series') or ''}").split())]
    hist = pipeline.History()
    return {'matches': [{**{k: r.get(k) for k in ('doc_id', 'kind', 'series', 'number', 'date', 'title', 'path_en')},
                         'amended_by': hist.chain(r['doc_id'], '9999-12-31')} for r in hits[:5]]}


@app.post('/api/feedback')
def feedback(req: Feedback, name: str = Depends(tester)):
    with _db() as c:
        if not c.execute('SELECT 1 FROM ask WHERE id=?', (req.ask_id,)).fetchone():
            raise HTTPException(404, 'Unknown question id.')
        c.execute('INSERT INTO feedback (ts, ask_id, tester, answer_correct, refs_correct, correct_reference, '
                  'would_rely, comment) VALUES (?,?,?,?,?,?,?,?)',
                  (time.time(), req.ask_id, name, req.answer_correct, req.refs_correct, req.correct_reference,
                   req.would_rely, req.comment))
    return {'ok': True}


def _gold() -> list[dict]:
    return [json.loads(l) for l in GOLD.open(encoding='utf-8')]


@app.get('/api/review/next')
def review_next(source: Optional[str] = None, name: str = Depends(tester)):
    with _db() as c:
        done = {r[0] for r in c.execute('SELECT gold_id FROM review')}
    items = [g for g in _gold() if g['id'] not in done and (not source or g['source'] == source)]
    total = len(_gold())
    return {'item': items[0] if items else None, 'remaining': len(items), 'total': total}


@app.post('/api/review')
def review(req: Review, name: str = Depends(tester)):
    if req.gold_id not in {g['id'] for g in _gold()}:
        raise HTTPException(404, 'Unknown test question.')
    with _db() as c:
        c.execute('INSERT INTO review (ts, gold_id, tester, verdict, as_of, correct_answer, correct_refs, comment) '
                  'VALUES (?,?,?,?,?,?,?,?)', (time.time(), req.gold_id, name, req.verdict, req.as_of,
                                               req.correct_answer, req.correct_refs, req.comment))
    return {'ok': True}


@app.get('/api/export/{what}.csv', response_class=PlainTextResponse)
def export(what: Literal['feedback', 'review'], request: Request):
    if not ADMIN or request.headers.get('x-admin-token') != ADMIN:
        raise HTTPException(403, 'Admin token required.')
    q = {'feedback': 'SELECT a.id, datetime(a.ts, \'unixepoch\'), a.tester, a.question, a.as_of, a.status, a.confidence, '
                     'a.ms, a.sources, a.answer, f.answer_correct, f.refs_correct, f.correct_reference, f.would_rely, '
                     'f.comment FROM ask a LEFT JOIN feedback f ON f.ask_id = a.id ORDER BY a.id',
         'review': 'SELECT id, datetime(ts, \'unixepoch\'), gold_id, tester, verdict, as_of, correct_answer, correct_refs, '
                   'comment FROM review ORDER BY id'}[what]
    with _db() as c:
        cur = c.execute(q)
        rows, cols = cur.fetchall(), [d[0] for d in cur.description]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    w.writerows(rows)
    return buf.getvalue()


@app.get('/')
def ui():
    return FileResponse(HERE / 'ui' / 'index.html')
