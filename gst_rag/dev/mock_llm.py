#!/usr/bin/env python3
"""DEV ONLY: a deterministic stand-in for the LLM, OpenAI-compatible, so the GST service can
be exercised end to end without a model. Its answers quote a real source sentence but say
nothing about real quality.

    python gst_rag/dev/mock_llm.py --port 9555
"""
import argparse
import json
import re

import uvicorn
from fastapi import Body, FastAPI

app = FastAPI()
STOP = set('the of and to a in for is on by with or as be at an this that from are under any which can what how does do'.split())


def toks(s):
    return [w for w in re.findall(r'[a-z0-9]+', s.lower()) if w not in STOP and len(w) > 2]


@app.get('/v1/models')
def models():
    return {'object': 'list', 'data': [{'id': 'mock'}]}


@app.post('/v1/chat/completions')
def chat(body: dict = Body(...)):
    system, user = body['messages'][0]['content'], body['messages'][1]['content']
    if 'research librarian' in system:
        out = json.dumps({'issues': ['(mock) ' + ' '.join(toks(user)[:6])], 'queries': [' '.join(toks(user)[:12])],
                          'as_of': None, 'rate_items': [m for m in re.findall(r'rate (?:of|on|for) ([a-z ]{3,30})', user.lower())][:1],
                          'in_scope': not re.search(r'income.?tax|TDS|194J|company law', user, re.I)})
    else:
        q = re.search(r'QUESTION: (.*?)\n', user).group(1)
        qt, best = set(toks(q)), None
        for m in re.finditer(r'\[S(\d+)\] [^\n]*(?:\n(?!---)[^\n]*)*\n---\n(.*?)\n---', user, re.S):
            for sent in re.split(r'(?<=[.;:])\s+', m.group(2)):
                sent = sent.strip()
                if 30 <= len(sent) <= 300 and '"' not in sent:
                    ov = len(qt & set(toks(sent)))
                    if not best or ov > best[0]:
                        best = (ov, m.group(1), sent)
        out = ('NOT_FOUND: nothing relevant' if not best or best[0] < 2 else
               f'**Answer:** (mock) see source.\n\n**Basis:** *"{best[2]}"* [S{best[1]}]\n\n**Conclusion:** (mock)')
    return {'choices': [{'message': {'role': 'assistant', 'content': out}}]}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=9555)
    uvicorn.run(app, host='127.0.0.1', port=ap.parse_args().port, log_level='warning')
