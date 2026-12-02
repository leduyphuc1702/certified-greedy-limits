# Kill test and regime analysis: code

Implements PREREG_v3.md. Every file listed in SHA256SUMS is frozen; check with
`shasum -a 256 -c SHA256SUMS` (or `sha256sum -c SHA256SUMS`).

| File | Role |
|---|---|
| kt.py | model with HP weights and LP codes per cell, signals, decoding loops, Learn-then-Test helpers |
| run.py | one model on one prompt split: arrays, threshold grids, M1, screening Delta_h |
| score.py | calibration choices, simulation of M2/M2x/S_k/K, test results, kill vote, R1 |
| realcheck.py | real M2 and S_4 at batch 1 against the simulation |
| selftest.py | bitwise checks of the LP storage and of the HP mode |
| check_env.py | package versions and Hugging Face revisions against the frozen ones |
| run_all.sh | the whole pipeline for one model |
| ../paper_eval/dump.py | prompt construction (WikiText filter, chat template, 48 prompt tokens) |

## Running one model

```bash
pip install -r requirements-killtest.txt      # on CUDA: the torch build for your driver
KT_DEV=cuda bash run_all.sh Qwen/Qwen2.5-1.5B-Instruct qwen15
python check_env.py
```

Defaults: `KT_STORE=dense` (FP32 HP + FP32 dequantized LP; about 12 GB for Qwen2.5-1.5B plus
activations). `KT_STORE=hpbf16` keeps the HP projection weights in their original BF16 and upcasts them
per call (same speed for LP calls, less memory); `KT_STORE=compact` also keeps the LP weights as codes +
scales and expands them per call (least memory, slower). selftest.py shows that all three give bitwise
the same logits.
On CUDA, TF32 is switched off in kt.py; all arithmetic is FP32. `KT_BMAX` (default 16) must stay at
16 so that batch shapes match the frozen runs.

Outputs: `kt_{tag}_{split}_{cell}.npz`, `kt_{tag}_calib_{cell}_params.json` (every choice made on the
calibration prompts), `kt_{tag}_test_{cell}_realcheck.json`, `kt_results_test.json`. A run that
stops can be restarted with the same command; finished cells are skipped.

Order matters: the test run of a cell reads that cell's calibration grid and the M1 threshold
certified on the calibration prompts. The scoring of the kill vote and of R1 over several models:
`python score.py qwen tinyllama qwen15`.
