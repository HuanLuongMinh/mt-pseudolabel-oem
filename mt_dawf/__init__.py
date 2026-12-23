"""DAWF / TAU080 training on top of baseline B (mt_oem, vendored unchanged).

Modules: threshold (t* state), rules (weight_fn objects), labeled_stats, losses (dawf_step), context (logs,
checkpoint), diag (probe diagnostics, rank 0), train (entry point `python -m mt_dawf.train`).
"""
VERSION = 'dawf1'
