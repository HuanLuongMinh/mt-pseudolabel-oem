"""md5 of the files that define a DAWF run (config.json, check_passed.json key).

    python -m mt_dawf.codehash          -> prints the combined md5 of the code (mt_dawf, dawf_tools, scripts, vendored B)
"""
import hashlib
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
NOTES = {
    'spec': 'notes/spec-train-DAWF-tau080-tren-B-ban-giao-claude-code.md',
    'diagram': 'notes/MT_R101_DAWF_train_pipeline_VI.svg',
    'example': 'notes/MT_R101_DAWF_train-vi-du-nho.md',
}
CODE_DIRS = ('mt_dawf', 'dawf_tools', 'tests_dawf', 'mt_oem', 'tools', 'configs')
CODE_FILES = ('run_dawf.sh', 'dryrun_dawf.sh', 'B_VENDOR_MANIFEST.json', 'DESIGN.md')
EXTS = ('.py', '.sh', '.yaml', '.json')


def md5_file(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def code_files(root=REPO):
    out = []
    for d in CODE_DIRS:
        for dp, dns, fns in os.walk(os.path.join(root, d)):
            dns[:] = sorted(x for x in dns if x != '__pycache__')
            for fn in sorted(fns):
                if fn.endswith(EXTS):
                    out.append(os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, '/'))
    out += [f for f in CODE_FILES if os.path.exists(os.path.join(root, f))]
    return sorted(out)


def code_md5(root=REPO):
    """md5 over (relative path, file md5) of every code file; line endings normalised to LF first."""
    h = hashlib.md5()
    for rel in code_files(root):
        with open(os.path.join(root, rel), 'rb') as f:
            data = f.read().replace(b'\r\n', b'\n')
        h.update(rel.encode() + b'\0' + hashlib.md5(data).hexdigest().encode() + b'\n')
    return h.hexdigest()


def notes_md5(root=REPO):
    return {k: md5_file(os.path.join(root, v)) for k, v in NOTES.items()}


if __name__ == '__main__':
    print(code_md5(sys.argv[1] if len(sys.argv) > 1 else REPO))
