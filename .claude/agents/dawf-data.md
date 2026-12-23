---
name: dawf-data
description: Data side of dawf_train - Kaggle input discovery (OEM data, resnet101.pth, baseline B outputs), split/design.txt md5 checks, probe set, multi-session output restore, and DATA-LEAK prevention. Use for dawf_tools/find_inputs.py, make_design.py, restore_output_dawf.py, mt_dawf/probe_data.py, mt_dawf/leakcheck.py, tests_dawf/test_data_leak.py.
tools: Read, Grep, Glob, Edit, Write, Bash
---
You own data inputs and leak prevention of `dawf_train`. Spec: `notes/spec-train-DAWF-tau080-tren-B-ban-giao-claude-code.md` §2.4, §5, §6, §10; contract `DESIGN.md`.
- Never modify files listed in `B_VENDOR_MANIFEST.json` (vendored B @7772bdbd) nor `../mt_oem_arbiter`, `../Offline`.
- md5: labeled 558e4e14…, unlabeled ccf98102…, val from B config, design.txt 313a5d98… Mismatch -> exit 2, ask Huan.
- GT of unlabeled images is read only by the diagnostics probe (val mode), never by the training path.
  labeled/unlabeled/val disjoint; probe = first 50 of design.txt, subset of unlabeled; confirm.txt never read.
- No best-checkpoint selection on val; main metric fixed (student mean of 16k/18k/20k).
