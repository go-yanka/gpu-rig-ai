#!/usr/bin/env python3
"""OCR image-only pages of parsed PDFs (Tesseract, CPU) and write the text back.

    python gst_rag/ocr.py          # every parsed doc with scanned_pages and no ocr yet

Pages are rendered at 300 dpi. OCR text is marked with text_source='ocr' so answers
built on it can say so (OCR can misread digits in rates and dates).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

DATA = Path(__file__).resolve().parent / 'data'


def ocr_page(page: pymupdf.Page) -> str:
    pix = page.get_pixmap(dpi=300)
    with tempfile.TemporaryDirectory() as td:
        img = Path(td) / 'p.png'
        pix.save(img)
        r = subprocess.run(['tesseract', str(img), '-', '-l', 'eng', '--psm', '6'],
                           capture_output=True, text=True, timeout=300)
    return r.stdout


def main() -> None:
    if not shutil.which('tesseract'):
        raise SystemExit('tesseract not installed (apt-get install tesseract-ocr)')
    n = 0
    for fp in sorted((DATA / 'parsed').glob('*.json')):
        d = json.loads(fp.read_text(encoding='utf-8'))
        if not d.get('scanned_pages') or d.get('ocr_pages'):
            continue
        doc = pymupdf.open(DATA / 'raw' / d['doc']['path_en'])
        for pno in d['scanned_pages']:
            d['pages'][pno - 1] = ocr_page(doc[pno - 1])
        d['ocr_pages'] = d['scanned_pages']
        d['text_source'] = 'ocr' if len(d['scanned_pages']) == d['page_count'] else 'mixed'
        fp.write_text(json.dumps(d, ensure_ascii=False), encoding='utf-8')
        n += 1
        print(f"OCR {d['doc']['number']}: {len(d['scanned_pages'])} pages, {sum(len(p) for p in d['pages'])} chars", flush=True)
    print(f'{n} documents OCRed')


if __name__ == '__main__':
    main()
