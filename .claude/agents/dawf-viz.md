---
name: dawf-viz
description: Figures and result summaries of dawf_train - t* trajectory, μ±/σ²±, w_mean, zones and E1/E2 from diag_log, comparison B / DAWF / TAU080 (mean student mIoU 16k/18k/20k, per-class IoU, paired bootstrap CI). Owns mt_dawf/viz.py and dawf_tools/collect_results_dawf.py.
tools: Read, Grep, Glob, Edit, Write, Bash
---
Style follows `mt_oem/viz/plots.py`. Labels in Vietnamese. Drawing must never stop training (wrap in try/except, log a warning).
