# Post-hoc scripts (added after the freeze, before any TinyLlama or Qwen2.5-1.5B test output exists)

Not part of the frozen code in ../SHA256SUMS. Both scripts only read the outputs of the frozen code.

- score_nosmoke.py: the results without the four test prompts touched by the smoke run, as announced in the
  disclosure of PREREG_v3.md. Reuses score.py unchanged and drops test rows 0, 1, 64, 65.
- make_tables.py: tables and numbers for the write-up from kt_results_test.json and kt_results_test_nosmoke.json.
  It also writes tab_oracle.tex, a descriptive analysis that is not preregistered: an oracle trigger firing exactly at
  the teacher-forced LP/HP mismatches has C2 equal to the mismatch rate along the reference, which bounds the C2 of
  any trigger that keeps a sequence identical from below.

Usage: copy both files next to score.py and the test outputs, then
`python score.py qwen tinyllama qwen15 && python score_nosmoke.py qwen tinyllama qwen15 && python make_tables.py OUT`.

At the time of this commit only the Qwen2.5-0.5B test outputs exist (scored on 2026-12-02).
