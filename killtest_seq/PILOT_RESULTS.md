# Free-running pilot: calibrated margin trigger vs speculative verification

Le Duy Phuc, 2026-11-29. Exploratory pilot, NOT preregistered. Run only on the 128 calibration
prompts of PREREG_DRAFT.md (64 WikiText-2 validation paragraphs + 64 GSM8K train questions); the
128 test prompts have not been used. Code: pilot.py, score_pilot.py, summarize.py.

## Setup
- Qwen2.5-0.5B-Instruct. HP = original weights, LP = all q/k/v/o/gate/up/down projections and the
  LM head quantize-dequantized: FP8 E4M3 (per-output-channel scale) or INT4 RTN (symmetric, group
  128). FP32 arithmetic on Apple MPS, 48 prompt tokens, 256 greedy tokens, EOS ignored.
- Reference = the HP model's own free-running greedy sequence. Teacher-forced HP argmax matches it
  at 100.000 % of positions, so the reference is self-consistent.
- Cost per generated token, prompt prefill excluded: C1 = HP token forward passes (re-verified and
  rejected tokens included); C2 = sequential HP calls (at batch 1 each is roughly one read of the
  HP weights).
- Methods:
  - M1: margin trigger, HP recompute of the current position only, over the LP KV cache (run
    directly).
  - M2: margin trigger, HP re-verification of the unverified prefix, no final verification.
  - S_k: speculative decoding with fixed LP draft length k (exact).
  - M2x: M2 plus a final verification, i.e. margin-adaptive draft length (exact).
  - K: drafting stops when the LP top-1 probability falls below a threshold, Kangaroo-style (exact).
  - Draft length is capped at 16 for all methods.
- Simulation of M2 / S_k / M2x / K from teacher-forced arrays plus LP continuations after each
  mismatch. Checked against real speculative decoding (S_4 and M2x) on 4 prompts × 48 tokens × 2
  formats: output tokens identical in 16/16 runs; HP call counts identical in 16/16; HP token-pass
  counts identical in 15/16 (one run off by 3 of 91).
- To favour the trigger, its threshold is chosen in-sample, as the cheapest one reaching >= 95 %
  identical sequences on these same 128 prompts.

## Results (Qwen2.5-0.5B, 128 prompts × 256 tokens)

| | FP8 | INT4 |
|---|---|---|
| teacher-forced LP token mismatch | 2.2 % | 12.1 % |
| LP-only sequences identical to reference | 2.3 % | 0 % |
| first divergence fixed by HP head on LP hidden state (head-only repair) | 38 % | 16 % |
| M1 identical, trigger firing at about 10 % / 30 % / 100 % of positions | 10.9 / 10.9 / 10.9 % | not run / 0 / 0 % |
| M2 at >= 95 % identical: fewest HP calls (C2), with its C1 | 0.094 (C1 1.008) | 0.306 (C1 1.019) |
| best exact speculative decoding by C2 (S_16), with its C1 | 0.073 (C1 1.203) | 0.150 (C1 2.474) |
| M2 fewest HP token passes (C1), with its C2 | 0.977 (C2 0.184) | 0.991 (C2 0.475) |
| best exact method by C1 (M2x / K), with its C2 | 1.000 (C2 0.36–0.40) | 1.001 (C2 0.60) |

## Reading
1. Recompute at the current position does not work in free-running decoding. Even when the HP
   model recomputes every position over the LP KV cache, only 10.9 % (FP8) and 0 % (INT4) of
   sequences match the reference. The error lives in the cache and the body: head-only repair
   fixes only 38 % / 16 % of first divergences.
2. With prefix re-verification, the trigger is adaptive-length self-speculative decoding without
   the final check. At a 95 % sequence target it needs more HP calls than exact fixed-length
   speculative decoding (0.094 vs 0.073 per token with FP8, 0.306 vs 0.150 with INT4). Dropping
   the guarantee buys at most 2.3 % (FP8) or 0.9 % (INT4) fewer HP token passes than the exact
   methods.
3. Pass criterion of PREREG_DRAFT.md (at least 1.5x fewer HP calls than the best S_k, and no more
   HP token passes): fails in both cells, even with the in-sample threshold.
4. Among exact methods, the margin-adaptive and confidence-stop drafts do not lower C2 below fixed
   k = 16 here. Their only gain is at C1 near 1.0, where they need fewer calls than S_1. This is
   a trade-off between the two cost measures, not a dominance.

Limitations: one 0.5B model; simulated quantization; in-sample threshold; draft length capped at
16 (a longer cap would only make S_k cheaper in C2); no wall-clock latency.
