#!/usr/bin/env python3
"""Package the GST RAG project for moving to another machine.

    python gst_rag/make_bundle.py --out /path/to/dir

Writes two zips plus SHA256SUMS:
  gst_rag_code_<date>.zip   code, test set, docs (small; also on GitHub)
  gst_rag_data_<date>.zip   data/: downloaded CBIC files, parsed text, indexes, rate table,
                            amendment graph (large; rebuildable from CBIC in ~2-3 hours)
Tester logs and keys (tester_log.sqlite, tester_tokens.json, admin_token.txt) are left out.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP_NAMES = {'tester_log.sqlite', 'tester_log.sqlite-wal', 'tester_log.sqlite-shm', 'tester_tokens.json',
              'admin_token.txt'}


def _zip(dest: Path, files: list[Path], base: Path) -> None:
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, f.relative_to(base))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.date.today().isoformat()
    base = HERE.parent
    code = [p for p in HERE.rglob('*') if p.is_file() and 'data' not in p.relative_to(HERE).parts[:1]
            and '__pycache__' not in p.parts]
    data = [p for p in (HERE / 'data').rglob('*') if p.is_file() and p.name not in SKIP_NAMES]
    z_code, z_data = out / f'gst_rag_code_{stamp}.zip', out / f'gst_rag_data_{stamp}.zip'
    _zip(z_code, code, base)
    _zip(z_data, data, base)
    lines = []
    for z in (z_code, z_data):
        h = hashlib.sha256()
        with z.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        lines.append(f'{h.hexdigest()}  {z.name}')
        print(f'{z.name}: {z.stat().st_size / 1e6:.0f} MB, {len(code) if z is z_code else len(data)} files')
    (out / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
