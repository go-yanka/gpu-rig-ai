"""Optional second-stage reranker (Qwen3-Reranker), off unless RERANKER is set.

    RERANKER=Qwen/Qwen3-Reranker-0.6B   # CPU-testable
    RERANKER=Qwen/Qwen3-Reranker-4B     # for the RTX 3090 (set RERANK_DEVICE=cuda)

Scores each (question, passage) pair as P("yes") that the passage answers the question,
using the model's documented yes/no prompt. Research on legal retrieval found weak
rerankers can *hurt* recall, so keep it only if run_retrieval.py shows a gain.
"""
from __future__ import annotations

import os

MODEL = os.environ.get('RERANKER')
DEVICE = os.environ.get('RERANK_DEVICE')  # default: cuda when available, else cpu
INSTRUCT = ('Given a question about Indian GST law, judge whether this passage from an Act, Rule, '
            'notification or circular helps answer it')
_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
           'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
_SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
_state: dict = {}


def enabled() -> bool:
    return bool(MODEL)


def _load():
    if not _state:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        global DEVICE
        DEVICE = DEVICE or ('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = torch.bfloat16 if DEVICE == 'cpu' else torch.float16
        try:
            tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left', local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, local_files_only=True)
        except Exception:
            tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
            model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype)
        _state.update(tok=tok, model=model.to(DEVICE).eval(), torch=torch,
                      yes=tok.convert_tokens_to_ids('yes'), no=tok.convert_tokens_to_ids('no'))
    return _state


def scores(question: str, passages: list[str], batch: int = 8, max_len: int = 1024) -> list[float]:
    s = _load()
    tok, model, torch = s['tok'], s['model'], s['torch']
    out: list[float] = []
    for i in range(0, len(passages), batch):
        texts = [f'{_PREFIX}<Instruct>: {INSTRUCT}\n<Query>: {question}\n<Document>: {p}{_SUFFIX}'
                 for p in passages[i:i + batch]]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :]
        pair = torch.stack([logits[:, s['no']], logits[:, s['yes']]], dim=1).float()
        out += torch.softmax(pair, dim=1)[:, 1].tolist()
    return out


def rerank(question: str, units: list[dict], keep: int) -> list[dict]:
    sc = scores(question, [(u['header'] + '\n' + u['text'])[:3000] for u in units])
    for u, v in zip(units, sc):
        u['rerank'] = round(v, 4)
    return sorted(units, key=lambda u: -u['rerank'])[:keep]
