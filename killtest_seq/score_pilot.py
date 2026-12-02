"""Score the pilot (calibration prompts only, not preregistered).

score_pilot.py TAG FMT              -> tables from pilot_{TAG}_{FMT}.npz, written to pilot_{TAG}_{FMT}.json
score_pilot.py --validate MODEL TAG FMT
                                    -> run real speculative decoding (fixed k = 4 and margin-adaptive)
                                       on the smoke prompts and compare tokens and HP-call counts with
                                       the simulation

Costs per generated token, HP prefill of the prompt excluded for every method:
  C1 = HP token-forwards (tokens fed to HP, including re-verified and rejected tokens)
  C2 = HP calls (sequential HP passes; at batch 1 each is about one read of the HP weights)
A verification that decides positions t0..u feeds u - t0 + 1 tokens (the last decided token plus
the drafts); the final verification of an exact method decides t0..N-1 and feeds N - t0 tokens.
"""
import json
import sys

import numpy as np

KMAX = 16
K_FIXED = (1, 2, 3, 4, 6, 8, 12, 16)


def simulate(match, conf, cconf, th, cap, exact):
    """One prompt. match[t]: teacher-forced LP argmax == reference. conf[t]: LP confidence along the
    reference. cconf[j, s]: LP confidence at position j + 1 + s after the wrong token at j.
    The trigger fires at u when the confidence is below th or the draft reached cap tokens; HP then
    verifies the drafts and decides position u. Returns (identical, C1, C2, LP token-forwards)."""
    N = len(match)
    t0, c1, c2, lpf = 0, 0, 0, 0
    while t0 < N:
        j, u = None, t0
        while u < N:
            c = conf[u] if j is None else cconf[j, u - j - 1]
            lpf += 1
            if u - t0 == cap or c < th:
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
            return True, c1, c2, lpf
        if not exact:
            return False, c1, c2, lpf
        c2 += 1
        c1 += N - t0
        t0 = j + 1
    return True, c1, c2, lpf


def run(z, sig, th, cap, exact):
    match = z["arg"] == z["ref"]
    conf = z["margin"] if sig == "margin" else z["p1"]
    cconf = z["cm"] if sig == "margin" else z["cp"]
    r = np.array([simulate(match[i], conf[i], cconf[i], th, cap, exact) for i in range(len(match))], float)
    n = match.shape[1]
    return dict(identical=r[:, 0].mean(), C1=r[:, 1].mean() / n, C2=r[:, 2].mean() / n, LP=r[:, 3].mean() / n)


def score(tag, fmt):
    z = dict(np.load(f"pilot_{tag}_{fmt}.npz"))
    ref, arg = z["ref"], z["arg"]
    n_seq, N = ref.shape
    first = np.where((arg != ref).any(1), (arg != ref).argmax(1), -1)
    hit = first >= 0
    out = dict(
        prompts=n_seq, tokens=N,
        hp_self_mismatch=float((z["hp_arg"] != ref).mean()),
        tf_mismatch=float((arg != ref).mean()),
        M0_identical=float((~hit).mean()),
        head_only_fixes_first_divergence=float((z["headfix"][hit, first[hit]] == ref[hit, first[hit]]).mean()) if hit.any() else None,
    )
    out["M1"] = [dict(tau=float(t), identical=float((o == ref).all(1).mean()), C1=float(f.sum() / ref.size), C2=float(f.sum() / ref.size))
                 for t, o, f in zip(z["m1_tau"], z["m1_out"], z["m1_fires"])]
    out["S_k"] = [dict(k=k, **run(z, "margin", -np.inf, k, True)) for k in K_FIXED]
    qs = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    out["M2x_margin"] = [dict(tau=float(np.quantile(z["margin"], q)), **run(z, "margin", float(np.quantile(z["margin"], q)), KMAX, True)) for q in qs]
    out["M2_margin"] = [dict(tau=float(np.quantile(z["margin"], q)), **run(z, "margin", float(np.quantile(z["margin"], q)), KMAX, False)) for q in qs]
    out["K_p1"] = [dict(theta=float(np.quantile(z["p1"], q)), **run(z, "p1", float(np.quantile(z["p1"], q)), KMAX, True)) for q in qs]
    json.dump(out, open(f"pilot_{tag}_{fmt}.json", "w"), indent=1, default=float)
    return out


def validate(name, tag, fmt):
    import torch
    import pilot
    from datasets import load_dataset
    from transformers import AutoTokenizer
    z = dict(np.load(f"pilot_{tag}_smoke_{fmt}.npz"))
    ref = z["ref"]
    N = ref.shape[1]
    tok = AutoTokenizer.from_pretrained(name)
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")["question"]
    ps = pilot.prompts(tok, pilot.wiki("validation", 0, 64), gsm_train[0:64])
    k = len(ref) // 2
    ps = ps[:k] + ps[64:64 + k]
    hp, lp = pilot.load(name), pilot.load(name, fmt)
    tau = float(np.quantile(z["margin"], 0.1))

    @torch.no_grad()
    def logits(m, seq):
        return m(input_ids=torch.tensor([seq], device=pilot.DEV)).logits[0]

    def spec(p, cap, th):
        out, c1, c2 = [], 0, 0
        while len(out) < N:
            drafts = []
            while len(out) + len(drafts) < N:
                lg = logits(lp, p + out + drafts)[-1]
                v = lg.topk(2).values
                if len(drafts) == cap or float(v[0] - v[1]) < th:
                    break
                drafts.append(int(lg.argmax()))
            hl = logits(hp, p + out + drafts)[len(p) + len(out) - 1:]
            final = len(out) + len(drafts) == N
            c2 += 1
            c1 += len(drafts) + (0 if final else 1)
            hp_tok = hl.argmax(-1).tolist()
            a = 0
            while a < len(drafts) and drafts[a] == hp_tok[a]:
                a += 1
            out += drafts[:a]
            if len(out) < N:
                out.append(hp_tok[a])
        return out, c1, c2

    for label, cap, th, sig in (("S_4", 4, -np.inf, "margin"), ("M2x", KMAX, tau, "margin")):
        sim = [simulate(z["arg"][i] == ref[i], z[sig][i], z["cm"][i], th, cap, True) for i in range(len(ref))]
        for i, p in enumerate(ps):
            o, c1, c2 = spec(p, cap, th)
            print(f"{label} prompt {i}: real identical={o == ref[i].tolist()} C1={c1} C2={c2} | "
                  f"sim C1={sim[i][1]} C2={sim[i][2]}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--validate":
        validate(*sys.argv[2:5])
    else:
        print(json.dumps(score(sys.argv[1], sys.argv[2]), indent=1, default=float))
