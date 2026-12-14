#!/usr/bin/env python3
"""Start the GST tester site on this machine (Windows or Linux).

    python gst_rag/start_server.py --search-only          # no answer model needed
    python gst_rag/start_server.py --model qwen3:14b      # full answers via local Ollama
    python gst_rag/start_server.py --model qwen3:14b --reranker Qwen/Qwen3-Reranker-4B

Creates data/tester_tokens.json (one key per tester) and data/admin_token.txt on first run,
prints each tester's link, and checks the answer model is reachable before starting.
Share with a tester:  cloudflared tunnel --url http://localhost:9700  then send https://<url>/?t=<key>
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--search-only', action='store_true', help='no answer model: passages, rates, history')
    ap.add_argument('--llm-url', default='http://127.0.0.1:11434', help='OpenAI-compatible server (Ollama default)')
    ap.add_argument('--model', default='qwen3:14b')
    ap.add_argument('--reranker', default=None, help='e.g. Qwen/Qwen3-Reranker-4B (GPU) or -0.6B (CPU)')
    ap.add_argument('--port', type=int, default=9700)
    ap.add_argument('--host', default='127.0.0.1', help='use 0.0.0.0 only on a trusted network')
    ap.add_argument('--tester', action='append', default=[], help='add a tester by name (repeatable)')
    a = ap.parse_args()

    for f in ('index.sqlite', 'units.jsonl', 'rates.sqlite', 'amendments.sqlite'):
        if not (DATA / f).exists():
            sys.exit(f'Missing data/{f}. Unpack the data bundle into {DATA} or rebuild it (see README.md).')

    tokens_f = DATA / 'tester_tokens.json'
    tokens = json.loads(tokens_f.read_text()) if tokens_f.exists() else {}
    for name in ['owner', *a.tester]:
        tokens.setdefault(name, secrets.token_urlsafe(18))
    tokens_f.write_text(json.dumps(tokens, indent=2))
    admin_f = DATA / 'admin_token.txt'
    if not admin_f.exists():
        admin_f.write_text(secrets.token_urlsafe(24))

    env = os.environ
    env['GST_TOKENS'] = str(tokens_f)
    env['GST_ADMIN_TOKEN'] = admin_f.read_text().strip()
    env['ANSWER_MODE'] = 'search' if a.search_only else 'llm'
    env.setdefault('STATUTE_SHARE', '0.4')
    if a.reranker:
        env['RERANKER'] = a.reranker
    if not a.search_only:
        env['LLM_URL'], env['LLM_MODEL'] = a.llm_url, a.model
        try:
            import httpx
            httpx.get(f'{a.llm_url.rstrip("/")}/v1/models', timeout=5).raise_for_status()
        except Exception as e:
            sys.exit(f'Answer model not reachable at {a.llm_url} ({e}).\n'
                     f'Start Ollama and run `ollama pull {a.model}`, or use --search-only.')

    print(f"\nMode: {'search only' if a.search_only else 'answers with ' + a.model}"
          f"{' + reranker ' + a.reranker if a.reranker else ''}")
    for name, tok in tokens.items():
        print(f'  {name:12} http://localhost:{a.port}/?t={tok}')
    print(f'Feedback export: curl -H "X-Admin-Token: <data/admin_token.txt>" http://localhost:{a.port}/api/export/review.csv\n')

    import uvicorn
    sys.path.insert(0, str(HERE))
    uvicorn.run('server:app', app_dir=str(HERE), host=a.host, port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
