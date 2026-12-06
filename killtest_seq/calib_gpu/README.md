# Calibration of Qwen2.5-1.5B-Instruct and TinyLlama-1.1B-Chat (run by G. Du)

Calibration choices for the two models, committed before any run on their test prompts.

- Code: commit 2df4938, unchanged (SHA256SUMS verified before the run).
- Hardware: one NVIDIA A10G (24 GB), driver 595.112.07, CUDA 13.2, `KT_DEV=cuda`, `KT_STORE=dense`.
- Software: Python 3.11.15, torch 2.15.0+cu132; all other packages as in `requirements-killtest.txt`
  (`check_env.txt`, `env_calib.txt`).
- `selftest.py` passed on both models before calibration.
- Deviation from the preregistration: CUDA instead of MPS.

Parameter files: `../kt_{qwen15,tinyllama}_calib_*_params.json`, hashes in `../CALIB_SHA256SUMS_qwen15_tinyllama`.
`calib_report.txt` regenerates byte for byte from these files with `python calib_report.py <tag> fp8 int4 int8 head-int4 int8-lastq int8-lasth`.
The compressed logit dumps (`.npz`) were not transferred, so only the parameter files are hashed.
