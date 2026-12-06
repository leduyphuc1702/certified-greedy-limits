"""Supplementary scoring required by PREREG_v3.md (disclosure): the same results without the four test
prompts touched by the smoke run of 2026-12-02 (WikiText-2 test rows 80-81, GSM8K test 80-81 = test rows
0, 1, 64, 65). Not part of the frozen code; it reuses score.py unchanged and only drops these rows from
every per-prompt array before scoring. The kill vote and R1 of record are those of score.py.

score_nosmoke.py TAG [TAG ...]  -> kt_results_test_nosmoke.json
"""
import json
import sys

import numpy as np

import score

DROP = (0, 1, 64, 65)
_load = score.load


def load_without_smoke(tag, split, cell):
    z = _load(tag, split, cell)
    B = z["ref"].shape[0]
    keep = np.setdiff1d(np.arange(B), DROP)
    out = {}
    for k, v in z.items():
        if k in ("m1_tok", "m1_fires"):
            out[k] = v[:, keep]
        elif v.ndim >= 1 and v.shape[0] == B:
            out[k] = v[keep]
        else:
            out[k] = v
    return out


def main():
    tags = sys.argv[1:]
    score.load = load_without_smoke
    out = {}
    for tag in tags:
        for cell in score.kt.CELLS:
            try:
                out[f"{tag}/{cell}"] = score.evaluate(tag, cell, "test")
            except FileNotFoundError:
                pass
    kill = {k: v["kill"]["PASS"] for k, v in out.items() if "kill" in v}
    n_models = len({k.split("/")[0] for k in kill})
    need = 4 if n_models == 3 else 3
    reg = [(v["regime"]["screening_gap"], v["regime"]["head_fixable_share"]) for v in out.values()
           if v["cell"] not in score.kt.CONTROL_CELLS and v["regime"]["head_fixable_share"] is not None]
    rho = score.spearman([r[0] for r in reg], [r[1] for r in reg]) if len(reg) > 2 else None
    summary = dict(dropped_test_rows=list(DROP), prompts=128 - len(DROP), kill_cells=kill,
                   kill_passes=int(sum(kill.values())), kill_needed=need,
                   claim_survives=bool(sum(kill.values()) >= need) if n_models >= 2 else None,
                   R1_cells=len(reg), R1_spearman=rho, R1_holds=None if rho is None else bool(rho <= -0.6))
    json.dump(dict(split="test_nosmoke", summary=summary, cells=out), open("kt_results_test_nosmoke.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for k, v in out.items():
        line = f"{k:22s} M0 {v['M0']['identical']:.3f}"
        for mth in ("M1", "M2", "S_k"):
            r = v[mth]
            line += f" | {mth} " + ("none" if r is None else f"{r['identical']:.3f}/C1 {r['C1']:.3f}/C2 {r['C2']:.3f}")
        print(line)


if __name__ == "__main__":
    main()
