"""Runs one model on one prompt split (PREREG_v3.md).

run.py MODEL TAG calib CELL [CELL ...]  calibration prompts: arrays, threshold grids, M1 by
                                        Learn-then-Test, screening Delta_h
run.py MODEL TAG test CELL [CELL ...]   test prompts: the same arrays with the calibration grids,
                                        M1 at its calibration-certified threshold
run.py MODEL TAG dev CELL [CELL ...]    as test, on 128 further calibration-source prompts (dress
                                        rehearsal of the test path; not part of the study)
Writes kt_{TAG}_{split}_{cell}.npz and kt_{TAG}_{split}_ref.npy (HP greedy reference). Existing
outputs are skipped, so an interrupted run can be restarted with the same command.
"""
import json
import os
import sys
import time

import numpy as np

import kt
import score


def m1_ltt(m, ps, ref, grid, head_only):
    """Fixed-sequence testing for M1 along each signal's grid, run in growing blocks and stopped at
    the first non-rejection (M1 cannot be simulated, so every tested threshold is a real run)."""
    B, G = len(ps), len(kt.GRID_Q)
    fails = {s: [] for s in range(len(kt.SIGNALS))}
    done, block = set(), 1
    pairs, toks, fires = [], [], []
    while len(done) < len(fails):
        todo = [(s, g) for s in fails if s not in done for g in range(len(fails[s]), min(len(fails[s]) + block, G))]
        t0 = time.time()
        t, f = kt.run_m1(m, ps, todo, grid, head_only)
        for k, (s, g) in enumerate(todo):
            pairs.append((s, g))
            toks.append(t[k].astype(np.int32))
            fires.append(f[k])
            fails[s].append(int((t[k] != ref).any(1).sum()))
        for s in fails:
            if s in done:
                continue
            _, stopped = kt.fixed_sequence(fails[s], B)
            if stopped or len(fails[s]) == G:
                done.add(s)
        print(f"  M1 block of {len(todo)} thresholds {time.time() - t0:.0f}s; non-identical so far "
              f"{ {kt.SIGNALS[s]: v for s, v in fails.items()} }", flush=True)
        block *= 2
    return pairs, np.array(toks), np.array(fires)


def m1_head_exact(m, ps, ref, grid, rec):
    """M1 in head-only cells. The LP body equals the HP body, so while M1 follows the reference its
    hidden states and KV cache are the reference's, and a fired position returns the reference token
    (HP gate). Hence a sequence is identical iff the trigger fires at every teacher-forced mismatch,
    which gives the number of non-identical sequences at every grid point from the teacher-forced
    arrays. Fixed-sequence testing uses these counts; the certified threshold of each signal is then
    run for real, and its count must equal the computed one."""
    B, G = len(ps), len(kt.GRID_Q)
    mis = rec["arg"] != ref
    worst = np.where(mis[..., None], rec["conf"], -np.inf).max(1)
    fails = np.array([[int((worst[:, s] >= grid[s, g]).sum()) for g in range(G)]
                      for s in range(len(kt.SIGNALS))], np.int64)
    pairs = []
    for s in range(len(kt.SIGNALS)):
        cert, _ = kt.fixed_sequence(list(fails[s]), B)
        if cert is not None:
            pairs.append((s, cert))
    if not pairs:
        return pairs, np.zeros((0, B, kt.N), np.int32), np.zeros((0, B), np.int64), fails
    toks, fires = kt.run_m1(m, ps, pairs, grid, True)
    for k, (s, g) in enumerate(pairs):
        real = int((toks[k] != ref).any(1).sum())
        print(f"  M1 exact {kt.SIGNALS[s]} q={kt.GRID_Q[g]}: computed {fails[s, g]}, real {real} non-identical"
              + ("" if real == fails[s, g] else "  MISMATCH"), flush=True)
    return pairs, toks, fires, fails


def main():
    name, tag, split, cells = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    if kt.SMOKE or kt.N != 256:
        tag += f"_smoke{kt.SMOKE}n{kt.N}"
    assert split in ("calib", "test", "dev") and all(c in kt.CELLS for c in cells)
    tok = kt.tokenizer(name)
    ps = kt.split_prompts(tok, split)
    print(f"{tag} {split} on {kt.DEV}, store {kt.STORE}, BMAX {kt.BMAX}", flush=True)
    for cell in cells:
        out = f"kt_{tag}_{split}_{cell}.npz"
        if os.path.exists(out):
            print(f"{out} exists, skipped", flush=True)
            continue
        t0 = time.time()
        m, info = kt.build(name, cell)
        ref_path = f"kt_{tag}_{split}_ref.npy"
        if os.path.exists(ref_path):
            ref = np.load(ref_path)
        else:
            ref = kt.run_greedy(m, ps, "hp")
            np.save(ref_path, ref)
            print(f"{tag} {split} HP reference {time.time() - t0:.0f}s", flush=True)
        part = f"kt_{tag}_{split}_{cell}_partial.npz"
        if os.path.exists(part):
            z = np.load(part)
            rec = {k: z[k] for k in ("hp_arg", "arg", "conf", "headfix", "dh")}
            grid, cc, ct, m0, lp_gate = z["grid"], z["cc"], z["ct"], z["m0"], float(z["lp_gate"])
            hp_gate = float((rec["hp_arg"] == ref).mean())
            print(f"{cell}: arrays loaded from {part}", flush=True)
        else:
            grid, rec, cc, ct, m0, hp_gate, lp_gate = arrays(m, ps, ref, tag, split, cell)
            np.savez(part, grid=grid, cc=cc, ct=ct, m0=m0, lp_gate=lp_gate, **rec)
        head_only = cell in kt.CONTROL_CELLS
        t1 = time.time()
        m1_exact = np.zeros((0, len(kt.GRID_Q)), np.int64)
        if split == "calib":
            if head_only:
                pairs, m1_tok, m1_fires, m1_exact = m1_head_exact(m, ps, ref, grid, rec)
            else:
                pairs, m1_tok, m1_fires = m1_ltt(m, ps, ref, grid, head_only)
            gap = kt.screening_gap(m, tok)
        else:
            p = score.calib_params(tag, cell)["M1"]
            pairs = [tuple(p["pair"])] if p else []
            if pairs:
                m1_tok, m1_fires = kt.run_m1(m, ps, pairs, grid, head_only)
            else:
                m1_tok, m1_fires = np.zeros((0, len(ps), kt.N), np.int32), np.zeros((0, len(ps)), np.int64)
            gap = float("nan")
        print(f"{cell}: M1 {time.time() - t1:.0f}s; screening Delta_h {gap:.4f}", flush=True)
        np.savez_compressed(out, ref=ref, grid=grid, cc=cc, ct=ct, m0=m0,
                            m1_pairs=np.array(pairs, np.int64).reshape(-1, 2), m1_tok=np.asarray(m1_tok, np.int32),
                            m1_fires=m1_fires, m1_exact_fails=m1_exact, hp_gate=hp_gate, lp_gate=lp_gate,
                            screening_gap=gap, info=json.dumps(info), **rec)
        os.remove(part)
        print(f"{cell}: saved {out}, total {time.time() - t0:.0f}s", flush=True)
        del m
        kt.free()


def arrays(m, ps, ref, tag, split, cell):
    """Teacher-forced arrays, threshold grid, LP continuations, M0 and the LP self-consistency gate."""
    t1 = time.time()
    rec = kt.run_forced(m, ps, ref)
    hp_gate = float((rec["hp_arg"] == ref).mean())
    if split == "calib":
        grid = np.array([[np.quantile(rec["conf"][..., s], q) for q in kt.GRID_Q]
                         for s in range(len(kt.SIGNALS))], np.float32)
    else:
        grid = np.load(f"kt_{tag}_calib_{cell}.npz")["grid"]
    print(f"{cell}: forced {time.time() - t1:.0f}s, HP gate {hp_gate:.6f}, teacher-forced mismatch "
          f"{float((rec['arg'] != ref).mean()):.4f}", flush=True)
    t1 = time.time()
    cc, ct, calls = kt.run_continuations(m, ps, ref, rec["arg"], grid[:, -1])
    print(f"{cell}: continuations {time.time() - t1:.0f}s, {calls} LP calls", flush=True)
    t1 = time.time()
    m0 = kt.run_greedy(m, ps, "lp")
    lp_gate = kt.lp_self_consistency(m, ps, m0)
    print(f"{cell}: M0 identical {float((m0 == ref).all(1).mean()):.3f}, LP self-consistency "
          f"{lp_gate:.6f}, {time.time() - t1:.0f}s", flush=True)
    return grid, rec, cc, ct, m0, hp_gate, lp_gate


if __name__ == "__main__":
    main()
