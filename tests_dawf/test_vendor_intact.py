"""Vendored B files (B_VENDOR_MANIFEST.json, git archive of commit 7772bdbd) are byte-identical (md5)."""
import hashlib
import json
import os

from conftest import REPO


def test_vendor_files_md5_match():
    man = json.load(open(os.path.join(REPO, 'B_VENDOR_MANIFEST.json'), encoding='utf-8'))
    files = man['files']
    assert len(files) > 0
    missing, bad, crlf_only = [], [], []
    for rel, want in sorted(files.items()):
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p):
            missing.append(rel)
            continue
        data = open(p, 'rb').read()
        got = hashlib.md5(data).hexdigest()
        if got != want:
            if hashlib.md5(data.replace(b'\r\n', b'\n')).hexdigest() == want:
                crlf_only.append(rel)
            else:
                bad.append(rel)
    msg = []
    if missing:
        msg.append('missing: %s' % missing)
    if bad:
        msg.append('content changed: %s' % bad)
    if crlf_only:
        msg.append('only CRLF line endings differ (checkout converted LF -> CRLF; .gitattributes wants LF): %s'
                   % crlf_only)
    assert not msg, '\n'.join(msg)
