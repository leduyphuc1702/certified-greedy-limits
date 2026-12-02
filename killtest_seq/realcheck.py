"""Real-implementation check of the simulation (PREREG_v3.md, "Simulation and its check").

realcheck.py MODEL TAG SPLIT CELL
Runs real M2 (calibration-certified signal and threshold; the most-firing margin threshold if none is
certified) and real S_4 at batch 1 without a KV cache on prompts 0-7 (WikiText) and 64-71 (GSM8K)
of the split, and compares with the simulation: tokens and C2 must match exactly, C1 within 1 %.
Writes kt_{TAG}_{SPLIT}_{CELL}_realcheck.json.
"""
import json
import sys

import numpy as np
import torch

import kt
import score

H = kt.SMOKE or 64
IDX = list(range(min(8, H))) + list(range(H, H + min(8, H)))


@torch.no_grad()
def logits(m, seq, md):
    with mode_(md):
        return m(input_ids=kt.tensor([seq])).logits[0]


def mode_(md):
    return kt.mode(md)


def spec(m, p, s, th, cap, exact):
    N = kt.N
    out, c1, c2 = [], 0, 0
    while len(out) < N:
        drafts, fired = [], False
        while len(out) + len(drafts) < N:
            lg = logits(m, p + out + drafts, "lp")[-1:]
            c = float(kt.signals(lg)[0, s])
            if (cap is not None and len(drafts) == cap) or c < th:
                fired = True
                break
            drafts.append(int(lg.argmax()))
            kt.free()
        if not fired and not exact:
            out += drafts
            break
        hl = logits(m, p + out + drafts, "hp")[len(p) + len(out) - 1:]
        c2 += 1
        c1 += len(drafts) + (1 if fired else 0)
        hp_tok = hl.argmax(-1).tolist()
        a = 0
        while a < len(drafts) and drafts[a] == hp_tok[a]:
            a += 1
        out += drafts[:a]
        if len(out) < N:
            out.append(hp_tok[a])
        kt.free()
    return out, c1, c2


def sim_tokens(z, i, end):
    ref = z["ref"][i].tolist()
    if end is None:
        return ref
    _, j = end
    return ref[:j] + [int(z["arg"][i, j])] + z["ct"][i, j, :kt.N - 1 - j].tolist()


def main():
    name, tag, split, cell = sys.argv[1:5]
    tok = kt.tokenizer(name)
    ps = kt.split_prompts(tok, split)
    z = score.load(tag, split, cell)
    p = score.calib_params(tag, cell)
    m2 = tuple(p["M2"]["pair"]) if p["M2"] else (0, 0)
    m, _ = kt.build(name, cell)
    match = z["arg"] == z["ref"]
    rows, ok = [], True
    for label, (s, g), cap, exact in (("M2", m2, None, False), ("S_4", (0, None), 4, True)):
        th = -np.inf if g is None else z["grid"][s, g]
        for i in IDX:
            sim = score.simulate(match[i], z["conf"][i, :, s], z["cc"][i, :, :, s], th, cap, exact)
            o, c1, c2 = spec(m, list(ps[i]), s, th, cap, exact)
            st = sim_tokens(z, i, sim[4])
            r = dict(method=label, prompt=i, tokens_match=o == st, C2_real=c2, C2_sim=sim[2], C1_real=c1, C1_sim=sim[1],
                     identical_real=o == z["ref"][i].tolist(), identical_sim=bool(sim[0]))
            r["ok"] = r["tokens_match"] and c2 == sim[2] and abs(c1 - sim[1]) <= 0.01 * max(sim[1], 1)
            ok &= r["ok"]
            rows.append(r)
            print(json.dumps(r), flush=True)
    json.dump(dict(all_ok=ok, m2_pair=list(m2), rows=rows), open(f"kt_{tag}_{split}_{cell}_realcheck.json", "w"), indent=1)
    print(f"{tag} {split} {cell} realcheck all_ok={ok}", flush=True)


if __name__ == "__main__":
    main()
