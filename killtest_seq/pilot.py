"""Pilot of the free-running kill test on the CALIBRATION prompts only (the 128 test prompts in
PREREG_DRAFT.md are not touched). Not preregistered.

Usage: pilot.py MODEL TAG [fmt ...]   e.g. pilot.py Qwen/Qwen2.5-0.5B-Instruct qwen fp8 int4

All arithmetic in FP32 on MPS; prompts of equal length are decoded together as one batch. HP =
original weights. LP = every q/k/v/o/gate/up/down projection and the LM head quantize-dequantized
(fp8: E4M3, per-output-channel scale; int4: symmetric RTN, group 128). Greedy = raw argmax, 256
tokens, EOS not treated specially.

Saved per format (pilot_{tag}_{fmt}.npz): reference tokens, teacher-forced HP argmax (reference
self-consistency), teacher-forced LP argmax / top-2 margin / top-1 probability along the reference,
HP head applied to the LP hidden state (head-only repair), LP free-running continuations (margin,
top-1 prob; KMAX steps) after every teacher-forced mismatch, and method M1 (current-position HP
recompute over the LP KV cache) outputs for several taus. Exact methods (speculative decoding,
adaptive drafts) are scored from these arrays by score_pilot.py: with greedy verification the LP
state at the start of each draft is the reference prefix, so a draft follows the teacher-forced
argmax until its first mismatch and the free-running continuation after it.
"""
import os
import sys
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "paper_eval"))
from dump import prompts, wiki  # noqa: E402

DEV = "mps"
N = int(os.environ.get("PILOT_N", 256))
SMOKE = int(os.environ.get("PILOT_SMOKE", 0))
KMAX = 16
CHUNK = 1
BMAX = int(os.environ.get("PILOT_BMAX", 16))
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
M1_FIRE = tuple(float(x) for x in os.environ.get("PILOT_M1_FIRE", "0.1,0.3").split(","))


def quant(w, fmt):
    w = w.detach().float().cpu()
    if fmt == "fp8":
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 448
        return (w / s).to(torch.float8_e4m3fn).float() * s
    if fmt == "int8":
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        return (w / s).round().clamp(-127, 127) * s
    o, i = w.shape
    g = w.view(o, i // 128, 128)
    s = g.abs().amax(2, keepdim=True).clamp_min(1e-12) / 7
    return ((g / s).round().clamp(-8, 7) * s).view(o, i)


def load(name, fmt=None):
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    with torch.no_grad():
        for prm in m.parameters():
            prm.data = prm.data.to(DEV).float()
            torch.mps.empty_cache()
    if fmt:
        with torch.no_grad():
            for n, mod in m.named_modules():
                if n.split(".")[-1] in PROJ:
                    mod.weight.copy_(quant(mod.weight, fmt).to(DEV))
            m.lm_head.weight = torch.nn.Parameter(quant(m.lm_head.weight, fmt).to(DEV))
            m.config.tie_word_embeddings = False
    torch.mps.empty_cache()
    return m.eval()


def crop_to(cache, length):
    extra = cache.get_seq_length() - length
    if extra > 0:
        cache.crop(-extra)


def step(m, X, cache):
    """X: LongTensor (B, T) on DEV. Returns last-position logits (B, V)."""
    return m(input_ids=X, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]


def tidy(t):
    # The MPS caching allocator keeps every freed block of the growing KV cache; without this,
    # driver memory grows quadratically with the number of decoding steps.
    if t % 8 == 0:
        torch.mps.empty_cache()


def margin_p1(lg):
    v = lg.topk(2, -1).values
    return v[:, 0] - v[:, 1], torch.exp(v[:, 0] - torch.logsumexp(lg, -1))


def groups(ps):
    by = {}
    for i, p in enumerate(ps):
        by.setdefault(len(p), []).append(i)
    return [(np.array(ix[b:b + BMAX]), torch.tensor([ps[i] for i in ix[b:b + BMAX]], device=DEV))
            for ix in by.values() for b in range(0, len(ix), BMAX)]


@torch.no_grad()
def greedy(m, X):
    cache = DynamicCache()
    lg = step(m, X, cache)
    out = []
    for t in range(N):
        out.append(lg.argmax(-1))
        tidy(t)
        if t < N - 1:
            lg = step(m, out[-1][:, None], cache)
    return torch.stack(out, 1).cpu().numpy()


@torch.no_grad()
def forced(hp, lp, X, R):
    P = X.shape[1]
    keys = ("hp_arg", "arg", "margin", "p1", "headfix")
    acc = {k: [] for k in keys}
    for lo in range(0, len(X), CHUNK):
        x = torch.cat([X[lo:lo + CHUNK], R[lo:lo + CHUNK]], 1)
        acc["hp_arg"].append(hp(input_ids=x, logits_to_keep=N + 1).logits[:, :N].argmax(-1))
        torch.mps.empty_cache()
        o = lp(input_ids=x, output_hidden_states=True, logits_to_keep=N + 1)
        L = o.logits[:, :N]
        h = o.hidden_states[-1][:, P - 1:P - 1 + N]
        del o
        assert torch.allclose(lp.lm_head(h), L, atol=1e-3), "hidden_states[-1] is not the head input"
        mg, p1 = margin_p1(L.reshape(-1, L.shape[-1]))
        acc["arg"].append(L.argmax(-1))
        acc["margin"].append(mg.view(len(x), N))
        acc["p1"].append(p1.view(len(x), N))
        del L
        torch.mps.empty_cache()
        acc["headfix"].append(hp.lm_head(h).argmax(-1))
        del h
        torch.mps.empty_cache()
    return {k: torch.cat(v).cpu().numpy() for k, v in acc.items()}


@torch.no_grad()
def continuations(lp, X, R, arg):
    B = len(X)
    cm = np.full((B, N, KMAX), np.nan, np.float32)
    cp = np.full((B, N, KMAX), np.nan, np.float32)
    Rn = R.cpu().numpy()
    for j in range(N - 1):
        rows = np.nonzero(arg[:, j] != Rn[:, j])[0]
        if not len(rows):
            continue
        ri = torch.tensor(rows, device=DEV)
        cache = DynamicCache()
        step(lp, torch.cat([X[ri], R[ri, :j]], 1), cache)
        tok = torch.tensor(arg[rows, j], device=DEV)
        for s in range(min(KMAX, N - 1 - j)):
            lg = step(lp, tok[:, None], cache)
            mg, p1 = margin_p1(lg)
            cm[rows, j, s] = mg.cpu().numpy()
            cp[rows, j, s] = p1.cpu().numpy()
            tok = lg.argmax(-1)
            tidy(s + 1)
        del cache
        torch.mps.empty_cache()
    return cm, cp


@torch.no_grad()
def m1(hp, lp, X, tau):
    cache = DynamicCache()
    lg = step(lp, X, cache)
    last = X[:, -1]
    out, fires = [], torch.zeros(len(X), dtype=torch.long, device=DEV)
    for t in range(N):
        mg, _ = margin_p1(lg)
        fire = mg < tau
        tok = lg.argmax(-1)
        if bool(fire.any()):
            L = cache.get_seq_length()
            crop_to(cache, L - 1)
            hl = step(hp, last[:, None], cache)
            crop_to(cache, L - 1)
            step(lp, last[:, None], cache)
            tok = torch.where(fire, hl.argmax(-1), tok)
            fires += fire.long()
        out.append(tok)
        last = tok
        tidy(t)
        if t < N - 1:
            lg = step(lp, tok[:, None], cache)
    return torch.stack(out, 1).cpu().numpy(), fires.cpu().numpy()


def main():
    name, tag, fmts = sys.argv[1], sys.argv[2], sys.argv[3:]
    tok = AutoTokenizer.from_pretrained(name)
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")["question"]
    ps = prompts(tok, wiki("validation", 0, 64), gsm_train[0:64])
    assert len(ps) == 128
    if SMOKE:
        ps, tag = ps[:SMOKE] + ps[64:64 + SMOKE], tag + "_smoke"
    G = groups(ps)
    hp = load(name)
    ref_path = f"pilot_{tag}_ref.npy"
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
    else:
        t0 = time.time()
        ref = np.zeros((len(ps), N), np.int64)
        for ix, X in G:
            ref[ix] = greedy(hp, X)
        np.save(ref_path, ref)
        print(f"{tag} reference done {time.time() - t0:.0f}s", flush=True)
    for fmt in fmts:
        lp = load(name, fmt)
        t0 = time.time()
        rec = {}
        cm = np.full((len(ps), N, KMAX), np.nan, np.float32)
        cp = cm.copy()
        for ix, X in G:
            R = torch.tensor(ref[ix], device=DEV)
            for k, v in forced(hp, lp, X, R).items():
                rec.setdefault(k, np.zeros((len(ps), N), v.dtype))[ix] = v
        del hp
        torch.mps.empty_cache()
        for ix, X in G:
            R = torch.tensor(ref[ix], device=DEV)
            cm[ix], cp[ix] = continuations(lp, X, R, rec["arg"][ix])
        hp = load(name)
        print(f"{tag} {fmt} forced+continuations {time.time() - t0:.0f}s, teacher-forced mismatch "
              f"{float((rec['arg'] != ref).mean()):.4f}, HP self-mismatch "
              f"{float((rec['hp_arg'] != ref).mean()):.5f}", flush=True)
        taus = [float("inf")] + [float(np.quantile(rec["margin"], q)) for q in M1_FIRE]
        m1_out = np.zeros((len(taus), len(ps), N), np.int64)
        m1_fires = np.zeros((len(taus), len(ps)), np.int64)
        for a, tau in enumerate(taus):
            t0 = time.time()
            for ix, X in G:
                m1_out[a, ix], m1_fires[a, ix] = m1(hp, lp, X, tau)
            same = float((m1_out[a] == ref).all(1).mean())
            print(f"{tag} {fmt} M1 tau={tau:.3g}: identical {same:.3f}, fire "
                  f"{m1_fires[a].sum() / (len(ps) * N):.3f}, {time.time() - t0:.0f}s", flush=True)
        np.savez(f"pilot_{tag}_{fmt}.npz", ref=ref, cm=cm, cp=cp, m1_tau=np.array(taus),
                 m1_out=m1_out, m1_fires=m1_fires, **rec)
        del lp
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
