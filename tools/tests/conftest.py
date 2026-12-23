"""Shared fixtures of the CPU tests (spec 8). Fake OEM data at 1024 px (spec 8.1) generated once per session."""
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)


@pytest.fixture(scope='session')
def fake_root(tmp_path_factory):
    out = tmp_path_factory.mktemp('fake_oem')
    subprocess.run([sys.executable, os.path.join(REPO, 'tools', 'tests', 'make_fake_oem.py'), '--out', str(out),
                    '--n_train', '32', '--n_val', '8', '--size', '1024'], check=True, capture_output=True)
    return str(out)


@pytest.fixture(scope='session')
def splits(fake_root, tmp_path_factory):
    """1_8 and 1_4 splits of the fake data + cities json; returns dict tag -> part_dir and part_root."""
    part = str(tmp_path_factory.mktemp('part'))
    out = {'part_root': part}
    for s in ('1_8', '1_4'):
        r = subprocess.run([sys.executable, os.path.join(REPO, 'tools', 'prepare_oem.py'), '--split', s,
                            '--data_root', os.path.join(fake_root, 'oem'), '--part_root', part],
                           check=True, capture_output=True, text=True)
        out[s] = [l for l in r.stdout.splitlines() if l.startswith('PART_DIR=')][-1].split('=', 1)[1]
    return out
