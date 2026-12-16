#!/usr/bin/env python3
"""Package the GST RAG project for moving to another machine.

    python gst_rag/make_bundle.py --out /path/to/dir [--part-mb 380]

Writes zips plus SHA256SUMS:
  gst_rag_code_<date>.zip              code, test set, docs (small; also on GitHub)
  gst_rag_data_<date>_partNofM.zip     data/: every downloaded original (CBIC, GST Council, GSTN), parsed
                                       text, indexes, rate table, amendment graph. Split into self-contained
                                       parts of at most --part-mb so each one downloads on its own; unzip
                                       all parts into the same folder. Rebuildable from the sources.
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
SKIP_SUFFIXES = ('.part',)  # unfinished downloads


def _zip(dest: Path, files: list[Path], base: Path) -> None:
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            # PDFs are already compressed; storing them is as small and far faster
            z.write(f, f.relative_to(base), compress_type=zipfile.ZIP_STORED if f.suffix.lower() == '.pdf' else None)


def _parts(files: list[Path], limit: int) -> list[list[Path]]:
    """Greedy packing in path order (keeps a source's files together)."""
    parts, cur, size = [], [], 0
    for f in sorted(files):
        n = f.stat().st_size
        if cur and size + n > limit:
            parts.append(cur)
            cur, size = [], 0
        cur.append(f)
        size += n
    if cur:
        parts.append(cur)
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--part-mb', type=int, default=380, help='max size of each data part in MiB')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.date.today().isoformat()
    base = HERE.parent
    code = [p for p in HERE.rglob('*') if p.is_file() and 'data' not in p.relative_to(HERE).parts[:1]
            and '__pycache__' not in p.parts]
    for extra in ('CBIC_PROJECT_SUMMARY.md',):
        if (base / extra).exists():
            code.append(base / extra)
    data = [p for p in (HERE / 'data').rglob('*') if p.is_file() and p.name not in SKIP_NAMES
            and not p.name.endswith(SKIP_SUFFIXES)]
    zips = [(out / f'gst_rag_code_{stamp}.zip', code)]
    parts = _parts(data, a.part_mb * 1024 * 1024)
    zips += [(out / f'gst_rag_data_{stamp}_part{i}of{len(parts)}.zip', fs) for i, fs in enumerate(parts, 1)]
    lines = []
    for z, fs in zips:
        _zip(z, fs, base)
        h = hashlib.sha256()
        with z.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        lines.append(f'{h.hexdigest()}  {z.name}')
        print(f'{z.name}: {z.stat().st_size / 2**20:.0f} MiB, {len(fs)} files', flush=True)
    (out / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
