# Kill test + regime analysis: calibrated precision triggers vs speculative verification

Author: Le Duy Phuc (independent researcher). The design was worked out in correspondence with
Gaoyuan Du (University of Tennessee, Knoxville), who runs the Qwen2.5-1.5B cells.
Status: FROZEN v3. Incorporates Du's eight suggestions of 2026-11-30 and his five points of
2026-12-01. This file and the code listed in SHA256SUMS are pushed to
github.com/leduyphuc1702/certified-greedy-limits (folder killtest_seq) and registered on OSF before
any test-prompt run of the study.

Data used before freezing: an exploratory pilot (Qwen2.5-0.5B, FP8 and INT4) on the CALIBRATION
prompts only (PILOT_RESULTS.md); hidden-state gaps, including the transition-cell screen below, on 50
GSM8K test questions 0-49 (screening only, disjoint from the test prompts); the full calibration runs
of this design (section "Calibration runs before freezing"). See also the disclosure below.

## Disclosure: one smoke run touched test prompts
While the v3 code was written, one smoke run of the test path (2 + 2 test prompts: WikiText-2 test
rows 80-81 and GSM8K test questions 80-81; 32 generated tokens; Qwen2.5-0.5B; cells FP8, HEAD-INT4,
INT8-last-quarter) was executed by mistake on 2026-12-02. Its only purpose was to check that the
code runs end to end (scoring and the real-implementation check completed); its outputs were not
used for any choice in this document and are kept, unanalysed, in smoke_touched_test/. The code now refuses smoke runs on the test split, and the test path
is rehearsed on a separate dev split (WikiText-2 validation rows 64-127 + GSM8K train 64-127), which
is not part of the study. The four prompts stay in the test set; results are also reported without
them.

## Question
In free-running greedy decoding with a low-precision (LP) model and a high-precision (HP) reference,
(a) does a calibrated confidence trigger reach a sequence-level fidelity target with clearly fewer HP
passes than exact speculative verification? (kill test), and (b) how does the share of divergences
that a head-only repair fixes depend on the measured hidden-state gap? (regime analysis).

## Arithmetic and gate
- All arithmetic FP32 on Apple MPS (HP = original weights). Gate per model: the HP model's
  teacher-forced argmax along its own free-running greedy reference must agree at 100 % of test
  positions (pilot: 100.000 %). A model failing the gate is excluded from both analyses.
- No BF16 arm in this study. BF16 multi-token verification is not bit-identical to batch-1 decoding
  (Vega-Fafnir, arXiv:2611.27554); a BF16 arm would require running S_k for real and is left out.

## Models and cells
- Models: Qwen2.5-0.5B-Instruct, TinyLlama-1.1B-Chat-v1.0, Qwen2.5-1.5B-Instruct.
- LP formats (simulated by quantize-dequantize; LP weights kept as codes + scales and dequantized
  per layer at run time, checked bitwise against the pilot's dequantized weights):
  - Kill cells: FP8 E4M3 per-output-channel scale; INT4 symmetric RTN, group 128. Applied to every
    q/k/v/o/gate/up/down projection and the LM head.
  - Regime-only cells (not in the kill vote): INT8 symmetric per-output-channel (all projections +
    head); HEAD-INT4 = LM head only in INT4 g128, body HP (positive control, Delta_h = 0 by
    construction).
  - Transition cells (regime only, not in the kill vote): INT8 per-output-channel on the q/k/v/o/
    gate/up/down projections of the LAST QUARTER, resp. the LAST HALF, of the decoder layers, plus
    the LM head in INT8; all other weights HP. The layer subsets are fixed here for every model and
    not tuned per model. Screening (Qwen2.5-0.5B, FP32 arithmetic): Delta_h 0.029 and 0.049, inside
    the untested range between the BF16-vs-FP16 point (0.01) and full INT8 (0.121).
  - LP self-consistency gate: in every cell the LP model's teacher-forced argmax along its own
    free-running greedy output must agree at 100 % of calibration positions; otherwise that cell is
    scored from real runs only (the simulation assumes this agreement).
- Tied heads (both Qwen models): the LP head is an untied quantized copy; input embeddings stay HP
  in every cell (verified for the pilot).
- Compute: FP32 with two resident copies fits on the 16 GB laptop for Qwen2.5-0.5B; TinyLlama needs
  the code+scale LP storage. Qwen2.5-1.5B (5.8 GiB per FP32 copy) does not fit and is run with the
  same frozen code on Du's GPU after verification on the smaller models. If that is not possible,
  the 1.5B cells are dropped and the kill vote uses 4 cells (see below), decided before any
  test-prompt run.

## Prompts
- Test: 64 WikiText-2 test paragraphs (rows 80-143 of the filter in dump.py) + 64 GSM8K test
  questions 80-143. Calibration: 64 WikiText-2 validation (rows 0-63) + 64 GSM8K train (0-63), the
  same prompts as the pilot. 48 prompt tokens, 256 generated tokens, EOS ignored.

## Methods
- Confidence signals of the LP model at each step: top-2 logit margin, entropy, top-1 probability.
- M0 LP only.
- M1 trigger, current position only: on fire, recompute the current position with HP weights over
  the LP KV cache. Uncapped.
- M2 trigger with prefix re-verification: on fire, verify all tokens since the last verified position
  in one batched HP pass (keep the longest matching prefix, replace the first mismatch with the HP
  token). No final verification. Uncapped.
- M2x = M2 + final verification, draft length capped at 16 (exact).
- S_k fixed draft length k in {2, 4, 8, 16} (exact). "Best S_k" = the k with the lowest C2 on the
  CALIBRATION prompts, chosen the same way as the trigger threshold; used in the kill vote. The
  lowest test-set C2 over k is reported as a secondary number only.
- K Kangaroo-style: draft until LP top-1 probability < theta, cap 16 (exact).
- Prior work these map to: CALM (Schuster et al., NeurIPS 2022) for calibrated per-token exits;
  Precision on Demand (arXiv:2611.14418) and Mixture-of-Quants (Preprints.org 202610.2435, Oct 2026;
  margin-gated 4-to-8-bit recompute at 27-31B, judged by task accuracy) for gated precision
  escalation; CERTA (arXiv:2610.26937) for a calibrated quantized-vs-BF16 certificate at the
  decision level; Wu et al. (arXiv:2608.06564) for margin-based prediction of quantization flip
  rates; Kangaroo
  (2404.18911), SpecDec++ (2405.19715), BiLD (2302.07863) for confidence-adaptive drafting.

## Calibration of the triggers (M1, M2): Learn-then-Test
- Grid: for each signal, thresholds at the calibration quantiles {0.01, 0.02, ..., 0.60} of that
  signal, ordered from most to least firing.
- Loss per prompt = 1 if the sequence differs from the reference anywhere. Fixed-sequence testing
  along the grid of H0: risk > 0.05 with the exact binomial p-value, run separately for each of the
  three signals at delta = 0.05/3 (Bonferroni over the signal choice, family-wise delta = 0.05);
  keep the last threshold rejected before the first non-rejection. With n = 128 this allows at most
  1 non-identical calibration sequence (binomial CDF 0.0109 at 1, 0.0426 at 2, against 0.0167).
  No monotonicity assumption is needed.
- For each method, the signal is chosen on the calibration prompts as the one whose certified
  threshold gives the lowest calibration C2. If no threshold is certified for any signal, the method
  fails the cell.
- Exact methods: theta of K and the length of S_k chosen on the calibration prompts (lowest C2).

## Cost (per generated token, prompt prefill excluded)
- C1 HP token forward passes, including re-verified and rejected tokens.
- C2 sequential HP calls.
- C3 HP weight bytes read, counting BF16 storage (2 bytes per HP parameter). An HP call reads all
  HP weights, except in HEAD-INT4 cells where an M1 recompute reads only the HP head. LP bytes are
  reported separately.

## Simulation and its check
M2, M2x, S_k and K are scored from teacher-forced arrays plus LP free-running continuations after
every teacher-forced mismatch. For uncapped M2, each continuation is stored until every signal has
fallen below its smallest grid threshold, or the sequence ends; this makes the simulation exact on
the grid. M1 is run for real, with one exception: in HEAD-INT4 cells the LP body equals the HP body,
so while M1 follows the reference its hidden states and KV cache are the reference's and a fired
position returns the reference token; a sequence is then identical exactly when the trigger fires at
every teacher-forced mismatch. There the calibration counts along the grid are computed from the
teacher-forced arrays, and the certified threshold of each signal is run for real; its count must
agree, otherwise that threshold is not certified (checked: 18 of 18 grid points agree on a smoke run). Check: real M2 (certified threshold) and real S_4 on 16 test
prompts per kill cell at 256 tokens. Tokens and C2 must match exactly and C1 within 1 %; otherwise
the simulation is not used and the cell is scored from real runs only.

## Kill criterion (scored per kill cell: model x {FP8, INT4})
PASS in a cell if M1 or M2, with the certified threshold, has on the test prompts
(a) sequence identity >= 95 %, and
(b) C2 <= 0.67 x C2 of the best S_k (at least 1.5x fewer HP calls), and
(c) C1 <= C1 of the best S_k.
The claim survives if at least 4 of 6 cells pass (at least 3 of 4 if the 1.5B cells are dropped).

## Regime analysis (all cells)
- Delta_h as measured in Du et al. (camera-ready Sec. 7.3): ||h_A - h_B|| / (0.5 (||h_A|| + ||h_B||)),
  final-norm output at the last prompt token, full prefill without cache, mean over GSM8K test
  questions 0-49 with the prompt "Solve step by step:\n{q}\nAnswer:"; A = HP, B = LP. Primary.
  Secondary: the same quantity at each first-divergence position of the test sequences.
  Implementation check: TinyLlama BF16 vs FP16 gives 0.0102 (paper: 0.0105).
- Head-fixable share = share of first divergences (M0 vs reference) where the HP head applied to the
  LP final hidden state gives the reference token.
- Prediction R1: Spearman(Delta_h, head-fixable share) <= -0.6 over the non-control cells (FP8,
  INT4, INT8 and the two transition cells per model: 15 cells, or 10 if the 1.5B cells are dropped).
  HEAD-INT4 cells are excluded because their share is 100 % by construction.
- Descriptive, no prediction: per model, the Delta_h at which the head-fixable share crosses 50 %
  (linear interpolation between adjacent cells), if it is crossed.
- Sanity check S (not a prediction): in HEAD-INT4 cells the LP final hidden state equals the HP one,
  so the head-fixable share must be 100 %; M1 sequence identity is reported.
- Screening values already measured (Qwen2.5-0.5B, FP32 vs LP): INT8 last quarter 0.029, last half
  0.049, all layers 0.121; FP8 0.165; INT4 0.621. For reference, not used as cells: BF16 arithmetic
  with HP weights 0.063, FP16 arithmetic 0.0075 (reduced-precision arithmetic would also break the
  LP self-consistency the simulation relies on).

## Expected outcome (written before running)
Kill test: FAIL in every kill cell, as in the pilot. Regime: R1 holds; sanity check S passes.

## Implementation and frozen revisions
- Code: kt.py, run.py, score.py, realcheck.py, selftest.py (with pilot.py, the pilot's reference
  quantizer), check_env.py, run_all.sh, calib_report.py, ../paper_eval/dump.py (prompt
  construction); hashes in SHA256SUMS; README_KILLTEST.md explains
  how to run one model. requirements-killtest.txt: torch 2.15.0, transformers 5.24.1, datasets 5.2.0,
  numpy 2.4.6 (Python 3.11.15).
- Hugging Face revisions: Qwen2.5-0.5B-Instruct 7ae557604adf67be50417f59c2c2f167def9a775,
  TinyLlama-1.1B-Chat-v1.0 fe8a4ea1ffedaf415f4da2f062534de366a451e6, Qwen2.5-1.5B-Instruct
  989aa7980e4cf806f80c7fef2b1adb7bc71aa306, openai/gsm8k 740312add88f781978c0658806c59bc2815b9866,
  Salesforce/wikitext b08601e04326c79dfdd32d625aee71d232d685c3 (check_env.py compares them).
- Qwen2.5-0.5B and TinyLlama run on Apple MPS (FP32), Qwen2.5-1.5B on CUDA (FP32, TF32 off) with
  the same code. Batches group prompts of equal length, at most 16 per batch, on every device.
- Any deviation from this document is reported with the results.

## Calibration runs before freezing
Qwen2.5-0.5B, all six cells, 128 calibration prompts, this code (KT_STORE=hpbf16, which selftest.py
shows to give bitwise the same logits as dense). Every choice made on these prompts is in
kt_qwen_calib_{cell}_params.json (hashes in CALIB_SHA256SUMS). Both gates are 100 % in all six
cells. Per generated token, certified thresholds:

| Cell | Delta_h | M0 identical | M2 (signal, q): identical, C1, C2 | M1 | best S_k: C1, C2 | M2 C2 / S_k C2 |
|---|---|---|---|---|---|---|
| FP8 | 0.165 | 2.3 % | margin 0.10: 0.992, 0.739, 0.101 | not certified | k=16: 1.203, 0.073 | 1.38 |
| INT4 | 0.621 | 0 % | margin 0.35: 0.992, 0.951, 0.355 | not certified | k=16: 2.474, 0.150 | 2.37 |
| INT8 | 0.121 | 10.2 % | margin 0.04: 0.992, 0.683, 0.041 | not certified | k=16: 1.087, 0.066 | 0.62 |
| HEAD-INT4 | 0 | 0 % | margin 0.15: 1.000, 0.783, 0.151 | margin 0.21: 0.992, C2 0.210 | k=16: 1.468, 0.089 | 1.70 |
| INT8 last quarter | 0.029 | 28.1 % | margin 0.03: 1.000, 0.610, 0.030 | not certified | k=16: 1.049, 0.064 | 0.47 |
| INT8 last half | 0.049 | 18.8 % | margin 0.05: 1.000, 0.672, 0.050 | not certified | k=16: 1.064, 0.065 | 0.77 |

"Not certified" means that already the most-firing grid threshold leaves more than one calibration
sequence non-identical (M1 repairs only the head, so it cannot fix a divergence that starts in the
quantized body). These are calibration numbers and do not decide the test; on calibration both kill
cells would fail criterion (b). In HEAD-INT4 the M1 thresholds were found with the exact head-only
computation and each certified threshold was confirmed by a real run (same count).

Checks before freezing, all passed: realcheck.py on calibration prompts 0-7 and 64-71 for FP8 and
INT4 (real M2 and S_4 equal the simulation in tokens, C2 and C1 for 64 of 64 runs); selftest.py on
Qwen2.5-0.5B (dense, hpbf16, compact) and TinyLlama (compact; hpbf16 exceeds the laptop's MPS memory
limit, so TinyLlama runs with KT_STORE=compact); a CPU run of the calibration and dev paths (2 + 2
prompts, 32 tokens) as a check of the non-MPS code path.

Calibration of TinyLlama-1.1B and Qwen2.5-1.5B is run with the frozen code after freezing, on the
calibration prompts only. Its params files are committed to the repository before the test run of
that model, and a test run reads only its own model's calibration files.

## Changes from v1
FP32 stated with a gate; head-only and INT8 regime cells; tied-head handling stated; M1/M2 uncapped;
three signals; Learn-then-Test instead of conformal risk control; regime predictions; best S_k over
k in {2, 4, 8, 16}; larger real-implementation check; compute plan for the 1.5B model.

## Changes from v2
Bonferroni delta/3 over the three signals (at most 1 non-identical calibration sequence); best S_k
chosen on calibration prompts; R1 on non-control cells, R2 relabelled as a sanity check; two
transition cells per model (INT8 on the last quarter / last half of the layers) plus an LP
self-consistency gate; Mixture-of-Quants, CERTA and Wu et al. added to the prior-work mapping.
