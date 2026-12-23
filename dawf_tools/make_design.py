"""Rebuild design.txt (first half of the unlabeled split) exactly like the offline run (spec 6).

    python dawf_tools/make_design.py --unlabeled <B part dir>/unlabeled.txt --out_dir /kaggle/working/dawf_lists
                                     [--expect_md5 313a5d98e2e83a57ec1d9551ef8b03f6] [--allow_md5_mismatch]

Source (copied, Huan's own code): ../Offline/daw_offline/splits.py make_design_confirm + read_lines/write_lines:
unlabeled.txt in file order, perm = np.random.RandomState(0).permutation(n), first floor(n/2) of perm -> design.txt
(lines in perm order, '\n' line ends, trailing '\n'). Change: the confirm half is NOT written (it must never be
used by training, spec 6); only design.txt is created.
Last stdout lines: DESIGN_MD5=<md5> and DESIGN_LIST=<path>. Exit 2 on md5 mismatch (unless --allow_md5_mismatch)
or if <out_dir>/design.txt already exists with a different content.
"""
import argparse
import hashlib
import os
import sys

import numpy as np

DESIGN_MD5 = '313a5d98e2e83a57ec1d9551ef8b03f6'


def read_lines(path):                       # = Offline splits.read_lines
    with open(path, encoding='utf-8') as f:
        return [ln.rstrip('\r\n') for ln in f if ln.strip()]


def design_lines(unlabeled_txt):
    """Lines of design.txt (pure, nothing written)."""
    lines = read_lines(unlabeled_txt)
    n = len(lines)
    perm = np.random.RandomState(0).permutation(n)
    return [lines[i] for i in perm[:n // 2]]


def design_text(unlabeled_txt):
    return '\n'.join(design_lines(unlabeled_txt)) + '\n'   # = Offline splits.write_lines


def md5_text(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def make_design(unlabeled_txt, out_dir):
    """Write <out_dir>/design.txt -> (path, md5). Refuses (ValueError) to overwrite a different existing file."""
    if os.path.basename(unlabeled_txt).lower() == 'confirm.txt':
        raise ValueError('refusing confirm.txt as input')
    text = design_text(unlabeled_txt)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'design.txt')
    if os.path.exists(path):
        with open(path, encoding='utf-8', newline='') as f:
            if f.read() != text:
                raise ValueError('%s exists with a different content; not overwriting' % path)
    else:
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
    return path, md5_text(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--unlabeled', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--expect_md5', default=DESIGN_MD5)
    p.add_argument('--allow_md5_mismatch', action='store_true', help='fake-data tests only')
    a = p.parse_args()
    try:
        path, md5 = make_design(a.unlabeled, a.out_dir)
    except ValueError as e:
        print('[make_design] ERROR: %s' % e, file=sys.stderr)
        sys.exit(2)
    ok = md5 == a.expect_md5
    print('[make_design] design.txt md5 = %s (expected %s)%s' % (md5, a.expect_md5, '' if ok else '  MISMATCH'))
    if not ok and not a.allow_md5_mismatch:
        print('[make_design] LOI: md5 design.txt khac %s -> dung lai va hoi Huan (spec 10).\n'
              '[make_design] ERROR: design.txt md5 differs from the offline run -> stop and ask Huan (spec 10).'
              % a.expect_md5, file=sys.stderr)
        sys.exit(2)
    print('DESIGN_MD5=%s' % md5)
    print('DESIGN_LIST=%s' % path.replace(os.sep, '/'))


if __name__ == '__main__':
    main()
