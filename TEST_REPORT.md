# TEST_REPORT (DAWF CPU tests, spec 7 step A)

- date: 2026-12-23 09:37:02
- command: `bash tests_dawf/run_cpu_tests.sh` -> `python -m pytest -p no:cacheprovider -rA -v --junitxml=test_work/tests_dawf/junit.xml --basetemp=test_work/tests_dawf/tmp tests_dawf`
- runtime: 239 s (pytest rc 0)
- env: python 3.12.9 | torch 2.13.0+cpu | numpy 2.2.6 | pytest 9.1.1 | Windows-11-10.0.26300-SP0
- tolerances: 1e-6 default, real t* (T4) 1e-9, T5 1e-3 (answers parsed from the JSON block of notes/MT_R101_DAWF_train-vi-du-nho.md)

| group | what | result | pass | fail | skip | time s |
|---|---|---|---|---|---|---|
| T1 | split by GT, drop 255 | PASS | 3 | 0 | 0 | 0.0 |
| T2 | pool 2 GPUs (+ gloo 2 proc), min_group | PASS | 4 | 0 | 0 | 7.6 |
| T3 | EMA mu, var | PASS | 3 | 0 | 0 | 0.0 |
| T4 | t* (example, real B, A~0, Delta<=0, clamp) | PASS | 17 | 0 | 0 | 0.1 |
| T5 | start-up trajectory | PASS | 2 | 0 | 0 | 0.0 |
| T6 | CutMix same box | PASS | 2 | 0 | 0 | 0.0 |
| T7 | weight_fn 3 rules, padding, boundary | PASS | 9 | 0 | 0 | 0.0 |
| T8 | L_u / |Omega|, no grad at w=0 | PASS | 6 | 0 | 0 | 0.0 |
| T9 | EMA teacher | PASS | 2 | 0 | 0 | 0.0 |
| T10 | isolation (teacher, GT, diag/shadow) | PASS | 7 | 0 | 0 | 161.7 |
| T11 | resume | PASS | 3 | 0 | 0 | 0.8 |
| T12 | regression vs B 7772bdbd | PASS | 4 | 0 | 0 | 1.8 |
| T13 | diag zones, E1/E2 | PASS | 4 | 0 | 0 | 0.0 |
| core-smoke |  | PASS | 5 | 0 | 0 | 0.0 |
| data-leak |  | PASS | 12 | 0 | 0 | 21.7 |
| viz |  | PASS | 24 | 0 | 0 | 29.4 |
| vendor |  | PASS | 1 | 0 | 0 | 0.0 |

**Failing groups: 0**

