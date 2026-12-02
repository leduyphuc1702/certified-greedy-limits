"""Scoring for PREREG_v3.md. Needs only numpy.

score.py TAG [TAG ...] [--dev]  per cell: calibration choices, test (or dev) results, kill vote,
                                regime analysis. Writes kt_results_{test|dev}.json.

Costs per generated token (HP prefill of the prompt excluded):
  C1 HP token forwards (tokens fed to HP, including re-verified and rejected tokens)
  C2 sequential HP calls
  C3 HP weight bytes, BF16 storage: C2 x bytes of one HP call (all HP weights; in head-only cells an
     M1 recompute reads only the HP head)
A verification that decides positions t0..u feeds u - t0 + 1 tokens; the final verification of an
exact method decides t0..N-1 and feeds N - t0 tokens.
"""
import json
import os
import sys

import numpy as np

import kt

K_S = (2, 4, 8, 16)
CAP = 16
TARGET = 0.95
C2_RATIO = 0.67


def simulate(match, conf, cconf, th, cap, exact):
    """One prompt, one signal. match[t]: teacher-forced LP argmax equals the reference. conf[t]: LP
    confidence along the reference. cconf[j, s]: LP confidence at position j + 1 + s after the wrong
    token at j. The trigger fires at u when the confidence is below th or the draft holds cap tokens;
    HP then verifies the drafts and decides position u. Returns (identical, C1, C2, LP forwards,
    end) where end = (t0, j) for a non-identical sequence: reference up to j, the LP token at j,
    then the stored continuation."""
    N = len(match)
    t0 = c1 = c2 = lpf = 0
    while t0 < N:
        j, u = None, t0
        while u < N:
            c = conf[u] if j is None else cconf[j, u - j - 1]
            if c != c:
                raise RuntimeError(f"continuation after position {j} not stored far enough")
            lpf += 1
            if (cap is not None and u - t0 == cap) or c < th:
                break
            if j is None and not match[u]:
                j = u
            u += 1
        if u < N:
            c2 += 1
            c1 += u - t0 + 1
            t0 = u + 1 if j is None else j + 1
            continue
        if j is None:
            if exact and N > t0:
                c2 += 1
                c1 += N - t0
            return True, c1, c2, lpf, None
        if not exact:
            return False, c1, c2, lpf, (t0, j)
        c2 += 1
        c1 += N - t0
        t0 = j + 1
    return True, c1, c2, lpf, None


def run(z, s, th, cap, exact):
    match = z["arg"] == z["ref"]
    conf, cc = z["conf"][..., s], z["cc"][..., s]
    r = [simulate(match[i], conf[i], cc[i], th, cap, exact) for i in range(len(match))]
    a = np.array([x[:4] for x in r], float)
    n = match.shape[1]
    return dict(identical=float(a[:, 0].mean()), C1=float(a[:, 1].mean() / n), C2=float(a[:, 2].mean() / n),
                LP=float(a[:, 3].mean() / n), fails=int((a[:, 0] == 0).sum()))


def load(tag, split, cell):
    return dict(np.load(f"kt_{tag}_{split}_{cell}.npz"))


def calib_params(tag, cell):
    """Every choice made on the calibration prompts (cached in kt_{tag}_calib_{cell}_params.json)."""
    path = f"kt_{tag}_calib_{cell}_params.json"
    if os.path.exists(path):
        return json.load(open(path))
    z = load(tag, "calib", cell)
    B, G = z["ref"].shape[0], len(kt.GRID_Q)
    grid = z["grid"]
    out = {"grid": grid.tolist()}

    m2 = {}
    for s, sname in enumerate(kt.SIGNALS):
        rows = [run(z, s, grid[s, g], None, False) for g in range(G)]
        cert, _ = kt.fixed_sequence([r["fails"] for r in rows], B)
        m2[sname] = dict(certified=None if cert is None else dict(pair=[s, cert], q=kt.GRID_Q[cert], **rows[cert]),
                         sweep=[dict(q=kt.GRID_Q[g], **r) for g, r in enumerate(rows)])
    cands = [v["certified"] for v in m2.values() if v["certified"]]
    out["M2"] = min(cands, key=lambda r: r["C2"]) if cands else None
    out["M2_by_signal"] = m2

    ref = z["ref"]
    exact = z["m1_exact_fails"] if "m1_exact_fails" in z and len(z["m1_exact_fails"]) else None
    m1 = {}
    for s, sname in enumerate(kt.SIGNALS):
        ks = [k for k, (ss, _) in enumerate(z["m1_pairs"]) if ss == s]
        ks.sort(key=lambda k: z["m1_pairs"][k][1])
        rows = [dict(q=kt.GRID_Q[z["m1_pairs"][k][1]], g=int(z["m1_pairs"][k][1]),
                     fails=int((z["m1_tok"][k] != ref).any(1).sum()),
                     identical=float((z["m1_tok"][k] == ref).all(1).mean()),
                     C2=float(z["m1_fires"][k].sum() / ref.size)) for k in ks]
        if exact is None:
            cert, _ = kt.fixed_sequence([r["fails"] for r in rows], B)
            row = None if cert is None else rows[cert]
        else:
            # head-only cells: fixed-sequence testing on the computed counts, then the real run at the
            # certified threshold, whose count must agree (otherwise the threshold is not certified)
            cert, _ = kt.fixed_sequence(list(exact[s]), B)
            row = next((r for r in rows if r["g"] == cert), None) if cert is not None else None
            if row is not None and row["fails"] != int(exact[s, cert]):
                row = None
        m1[sname] = dict(certified=None if row is None else dict(pair=[s, row["g"]], **row), tested=rows,
                         computed_fails=None if exact is None else [int(x) for x in exact[s]])
    cands = [v["certified"] for v in m1.values() if v["certified"]]
    out["M1"] = min(cands, key=lambda r: r["C2"]) if cands else None
    out["M1_by_signal"] = m1

    sk = {k: run(z, 0, -np.inf, k, True) for k in K_S}
    k_best = min(K_S, key=lambda k: sk[k]["C2"])
    out["S_k"] = dict(k=k_best, calib=sk[k_best], all={str(k): v for k, v in sk.items()})
    p1 = kt.SIGNALS.index("p1")
    kr = [run(z, p1, grid[p1, g], CAP, True) for g in range(G)]
    g_best = min(range(G), key=lambda g: kr[g]["C2"])
    out["K"] = dict(pair=[p1, g_best], q=kt.GRID_Q[g_best], calib=kr[g_best])
    mx = [(s, g, run(z, s, grid[s, g], CAP, True)) for s in range(len(kt.SIGNALS)) for g in range(G)]
    s, g, r = min(mx, key=lambda x: x[2]["C2"])
    out["M2x"] = dict(pair=[s, g], signal=kt.SIGNALS[s], q=kt.GRID_Q[g], calib=r)
    out["gates"] = dict(hp=float(z["hp_gate"]), lp=float(z["lp_gate"]))
    out["screening_gap"] = float(z["screening_gap"])
    json.dump(out, open(path, "w"), indent=1)
    return out


def first_divergence(a, ref):
    hit = (a != ref).any(1)
    return hit, np.where(hit, (a != ref).argmax(1), -1)


def evaluate(tag, cell, split="test"):
    p = calib_params(tag, cell)
    z = load(tag, split, cell)
    info = json.loads(str(z["info"]))
    ref, grid = z["ref"], z["grid"]
    B, N = ref.shape
    assert np.array_equal(grid, np.array(p["grid"], np.float32))
    res = dict(cell=cell, gates=dict(hp_calib=p["gates"]["hp"], lp_calib=p["gates"]["lp"],
                                     hp_test=float(z["hp_gate"]), lp_test=float(z["lp_gate"])))
    res["M0"] = dict(identical=float((z["m0"] == ref).all(1).mean()))
    bytes_call, bytes_head = info["hp_bytes_call"], info["hp_bytes_head"]

    def with_c3(r, head=False):
        r = dict(r)
        r["C3"] = r["C2"] * (bytes_head if head else bytes_call)
        return r

    if p["M2"]:
        s, g = p["M2"]["pair"]
        res["M2"] = with_c3(dict(signal=kt.SIGNALS[s], q=kt.GRID_Q[g], **run(z, s, grid[s, g], None, False)))
    else:
        res["M2"] = None
    if p["M1"]:
        s, g = p["M1"]["pair"]
        assert len(z["m1_pairs"]) == 1 and list(z["m1_pairs"][0]) == [s, g]
        t, f = z["m1_tok"][0], z["m1_fires"][0]
        res["M1"] = with_c3(dict(signal=kt.SIGNALS[s], q=kt.GRID_Q[g], identical=float((t == ref).all(1).mean()),
                                 C1=float(f.sum() / ref.size), C2=float(f.sum() / ref.size)),
                            head=cell in kt.CONTROL_CELLS)
    else:
        res["M1"] = None
    k = p["S_k"]["k"]
    res["S_k"] = with_c3(dict(k=k, **run(z, 0, -np.inf, k, True)))
    sk_all = {kk: run(z, 0, -np.inf, kk, True) for kk in K_S}
    kt_best = min(K_S, key=lambda kk: sk_all[kk]["C2"])
    res["S_k_test_best_secondary"] = dict(k=kt_best, **sk_all[kt_best])
    s, g = p["K"]["pair"]
    res["K"] = with_c3(dict(q=kt.GRID_Q[g], **run(z, s, grid[s, g], CAP, True)))
    s, g = p["M2x"]["pair"]
    res["M2x"] = with_c3(dict(signal=kt.SIGNALS[s], q=kt.GRID_Q[g], **run(z, s, grid[s, g], CAP, True)))

    if cell in kt.KILL_CELLS:
        base = res["S_k"]
        ok = {}
        for mth in ("M1", "M2"):
            r = res[mth]
            ok[mth] = bool(r and r["identical"] >= TARGET and r["C2"] <= C2_RATIO * base["C2"] and r["C1"] <= base["C1"])
        res["kill"] = dict(PASS=any(ok.values()), by_method=ok)

    hit, first = first_divergence(z["m0"], ref)
    rows = np.nonzero(hit)[0]
    fx = first[rows]
    res["regime"] = dict(
        screening_gap=p["screening_gap"],
        first_divergences=int(len(rows)),
        head_fixable_share=float((z["headfix"][rows, fx] == ref[rows, fx]).mean()) if len(rows) else None,
        m0_matches_teacher_forced_at_divergence=float((z["m0"][rows, fx] == z["arg"][rows, fx]).mean()) if len(rows) else None,
        gap_at_first_divergence_mean=float(z["dh"][rows, fx].mean()) if len(rows) else None,
    )
    res["bytes"] = dict(hp_call=bytes_call, hp_head=bytes_head, lp_call=info["lp_bytes_call"])
    return res


def spearman(x, y):
    def rank(v):
        v = np.asarray(v, float)
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[o] = np.arange(len(v))
        for val in np.unique(v):
            r[v == val] = r[v == val].mean()
        return r
    rx, ry = rank(x), rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    args = sys.argv[1:]
    split = "dev" if "--dev" in args else "test"
    tags = [a for a in args if a != "--dev"]
    out = {}
    for tag in tags:
        for cell in kt.CELLS:
            if os.path.exists(f"kt_{tag}_{split}_{cell}.npz"):
                out[f"{tag}/{cell}"] = evaluate(tag, cell, split)
    kill = {k: v["kill"]["PASS"] for k, v in out.items() if "kill" in v}
    n_models = len({k.split("/")[0] for k in kill})
    need = 4 if n_models == 3 else 3
    reg = [(v["regime"]["screening_gap"], v["regime"]["head_fixable_share"], k) for k, v in out.items()
           if v["cell"] not in kt.CONTROL_CELLS and v["regime"]["head_fixable_share"] is not None]
    rho = spearman([r[0] for r in reg], [r[1] for r in reg]) if len(reg) > 2 else None
    sanity = {k: v["regime"]["head_fixable_share"] for k, v in out.items() if v["cell"] in kt.CONTROL_CELLS}
    summary = dict(kill_cells=kill, kill_passes=int(sum(kill.values())), kill_needed=need,
                   claim_survives=bool(sum(kill.values()) >= need) if n_models >= 2 else None,
                   R1_cells=len(reg), R1_spearman=rho, R1_holds=None if rho is None else bool(rho <= -0.6),
                   sanity_head_only_share=sanity)
    json.dump(dict(split=split, summary=summary, cells=out), open(f"kt_results_{split}.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for k, v in out.items():
        line = f"{k:22s} M0 {v['M0']['identical']:.3f}"
        for mth in ("M1", "M2", "S_k", "M2x", "K"):
            r = v[mth]
            line += f" | {mth} " + ("none" if r is None else f"{r['identical']:.3f}/C1 {r['C1']:.3f}/C2 {r['C2']:.3f}")
        print(line)


if __name__ == "__main__":
    main()
