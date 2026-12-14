"""Polite, verified HTTP client for taxinformation.cbic.gov.in.

The CBIC server sends only its leaf certificate, without the Sectigo intermediate,
so normal TLS verification fails. Instead of turning verification off (as the
2026-04 scraper did), we ship the public intermediate, pin its SHA-256, and add
it to the default trust bundle. The chain still has to validate to a trusted root.
"""
from __future__ import annotations

import base64
import hashlib
import os
import ssl
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

import certifi
import requests

BASE = 'https://taxinformation.cbic.gov.in'
GST_TAX_ID = 1000001
_HERE = Path(__file__).resolve().parent
_INTERMEDIATE = _HERE / 'certs' / 'sectigo_public_server_auth_ca_ov_r36.pem'
_INTERMEDIATE_SHA256 = '6542d176bed50f193c0ce297ae44ecd8a0a86bec2ede682769344059b4e78530'


def _trust_bundle() -> str:
    pem = _INTERMEDIATE.read_bytes()
    der = ssl.PEM_cert_to_DER_cert(pem.decode())
    if hashlib.sha256(der).hexdigest() != _INTERMEDIATE_SHA256:
        raise RuntimeError(f'{_INTERMEDIATE} does not match the pinned Sectigo intermediate')
    base = os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('SSL_CERT_FILE') or certifi.where()
    out = Path(tempfile.gettempdir()) / 'cbic_trust_bundle.pem'
    out.write_bytes(Path(base).read_bytes() + b'\n' + pem)
    return str(out)


class CBIC:
    def __init__(self, rps: float = 2.0, timeout: int = 120):
        self.s = requests.Session()
        # passed per request: REQUESTS_CA_BUNDLE in the environment overrides Session.verify
        self.verify = _trust_bundle()
        self.s.headers.update({
            'User-Agent': 'Mozilla/5.0 (research; GST RAG corpus builder)',
            'Accept': 'application/json, text/plain, */*',
            'Referer': BASE + '/',
        })
        self.timeout = timeout
        self._gap = 1.0 / rps
        self._last = 0.0
        self._lock = threading.Lock()

    def _wait(self):
        with self._lock:
            d = self._last + self._gap - time.time()
            if d > 0:
                time.sleep(d)
            self._last = time.time()

    def get(self, path: str, *, as_json: bool = True, tries: int = 4):
        url = path if path.startswith('http') else f'{BASE}/{path.lstrip("/")}'
        err = None
        for i in range(tries):
            self._wait()
            try:
                r = self.s.get(url, timeout=self.timeout, verify=self.verify)
                if r.status_code == 200 and 'Request Rejected' not in r.text[:300]:
                    return r.json() if as_json else r
                err = f'HTTP {r.status_code}: {r.text[:120]!r}'
                if r.status_code == 404:
                    break
            except (requests.RequestException, ValueError) as e:
                err = repr(e)
            time.sleep(3 * (i + 1))
        raise RuntimeError(f'GET {url} failed: {err}')

    def api(self, path: str):
        return self.get('api/' + path.lstrip('/'))

    @staticmethod
    def repo_path(p: str) -> str:
        return (p or '').replace('\\', '/').strip().lstrip('/')

    def pdf(self, repo_path: str) -> bytes:
        """CBIC serves PDFs as JSON {"data": base64}; occasionally as raw PDF."""
        r = self.get('content/pdf/' + quote(self.repo_path(repo_path)), as_json=False)
        body = r.content
        if body[:4] != b'%PDF':
            body = base64.b64decode(r.json()['data'])
        if body[:4] != b'%PDF':
            raise RuntimeError(f'not a PDF: {repo_path}')
        return body

    def html(self, repo_path: str) -> str:
        r = self.get('content/html/' + quote(self.repo_path(repo_path)), as_json=False)
        r.encoding = r.encoding or 'utf-8'
        return r.text
