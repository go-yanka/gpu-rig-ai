#!/usr/bin/env python3
"""OCR image-only pages of parsed PDFs (Tesseract, CPU) and write the text back.

    python gst_rag/ocr.py               # every parsed doc with scanned_pages and no OCR yet
    python gst_rag/ocr.py --workers 4   # pages run in parallel (one Tesseract thread each)

Pages are rendered at 300 dpi. OCR text is marked with text_source='ocr'/'mixed' and the page
numbers in ocr_pages, so answers built on it can say so (OCR can misread digits in rates and dates).
Each document is written back as soon as all of its pages are done, so an interrupted run resumes.
Hindi pages are read with the Hindi model when it is installed (tesseract-ocr-hin).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
os.environ.setdefault('OMP_THREAD_LIMIT', '1')


def _langs() -> str:
    have = subprocess.run(['tesseract', '--list-langs'], capture_output=True, text=True).stdout.split()
    return 'eng+hin' if 'hin' in have else 'eng'


def ocr_page(job: tuple[str, int, str]) -> tuple[str, int, str]:
    import pymupdf
    path, pno, langs = job
    doc = pymupdf.open(DATA / 'raw' / path)
    pix = doc[pno - 1].get_pixmap(dpi=300)
    with tempfile.TemporaryDirectory() as td:
        img = Path(td) / 'p.png'
        pix.save(img)
        r = subprocess.run(['tesseract', str(img), '-', '-l', langs, '--psm', '6'],
                           capture_output=True, text=True, timeout=600)
    return path, pno, r.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    if not shutil.which('tesseract'):
        raise SystemExit('tesseract not installed (apt-get install tesseract-ocr)')
    langs = _langs()
    docs, jobs = {}, []
    for fp in sorted((DATA / 'parsed').glob('*.json')):
        d = json.loads(fp.read_text(encoding='utf-8'))
        if not d.get('scanned_pages') or d.get('ocr_pages'):
            continue
        path = d['doc']['path_en']
        docs[path] = {'fp': fp, 'd': d, 'left': set(d['scanned_pages'])}
        jobs += [(path, p, langs) for p in d['scanned_pages']]
    print(f'{len(jobs)} pages in {len(docs)} documents, {a.workers} workers, lang {langs}', flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for path, pno, text in ex.map(ocr_page, jobs, chunksize=1):
            st = docs[path]
            st['d']['pages'][pno - 1] = text
            st['left'].discard(pno)
            done += 1
            if not st['left']:
                d = st['d']
                d['ocr_pages'] = d['scanned_pages']
                d['text_source'] = 'ocr' if len(d['scanned_pages']) == d['page_count'] else 'mixed'
                st['fp'].write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
                print(f"OCR {d['doc']['doc_id']}: {len(d['scanned_pages'])} pages  [{done}/{len(jobs)}]", flush=True)
                st['d'] = None
    print(f'{len(docs)} documents OCRed')


if __name__ == '__main__':
    main()
