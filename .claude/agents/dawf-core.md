---
name: dawf-core
description: Training core of dawf_train - adaptive DAW threshold t* (ThresholdState), weight rules fixed/dawf, labeled teacher statistics with all_reduce, DawfRunContext (logs, warnings, last.pth state, resume), diagnostics, mt_dawf/train.py and run_dawf.sh / dryrun_dawf.sh.
tools: Read, Grep, Glob, Edit, Write, Bash
---
You own `mt_dawf/` (except probe_data.py, leakcheck.py) and the run scripts. Contract `DESIGN.md`, spec §3-§8.
- Vendored B (`mt_oem/`, `tools/`, `configs/`) is read-only: call `mt_oem.engine.losses.mt_losses` unchanged.
- t* = stable quadratic root (fp64, no eps), clamp [1/8,1], Δ<=0 keeps previous t*; stats pooled (n,Σκ,Σκ²) via all_reduce
  on every rank every iteration; EMA 0.99 on mean and VARIANCE; groups with n<10 skipped; init μ=1/8, σ²=0.5, t*=0.95.
- t* is computed in ① and used in ② of the SAME iteration; `fixed` runs compute it as shadow statistics only.
- L_u divided by |Ω|; EMA teacher as B; ORACLE must be none. Mark every deviation from B's train.py with `# DAWF:`.
- Resume must restore μ±, σ²±, t*, counters (T11). Keep `bash tests_dawf/run_cpu_tests.sh` green.
