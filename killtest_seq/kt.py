"""Core of the preregistered kill test and regime analysis (PREREG_v3.md).

One model object holds the HP weights and the LP weights of a cell; every linear layer switches
between them with `mode("hp")` / `mode("lp")`, so embeddings, norms and biases are shared and stay
HP. All arithmetic is FP32.

Storage (env KT_STORE):
  dense    HP weights FP32, LP weights dequantized to FP32 once.
  hpbf16   HP projection weights kept in their original BF16 and upcast per call (exact), LP weights
           dequantized to FP32 once. LP calls run as fast as dense with about 0.7 GB less memory
           for Qwen2.5-0.5B.
  compact  HP weights as in hpbf16, LP weights kept as codes + scales and dequantized per call.
All three give bitwise the same weights (selftest.py); compact is used where two FP32 copies do not
fit.

Cells (fmt, where):
  fp8, int4, int8   every q/k/v/o/gate/up/down projection + LM head        (fp8/int4 = kill cells)
  head-int4         LM head only, body HP (positive control)
  int8-lastq        projections of the last floor(L/4) decoder layers + LM head in INT8
  int8-lasth        projections of the last floor(L/2) decoder layers + LM head in INT8
LP formats: fp8 E4M3 with per-output-channel scale; int8 symmetric per output channel; int4
symmetric round-to-nearest, group 128. Tied LM heads are replaced by an untied LP copy; the input
embeddings stay HP.

Confidence signals (low = uncertain; a trigger fires when the signal is below its threshold):
  margin  top-1 minus top-2 logit
  negent  minus the entropy of the softmax
  p1      top-1 softmax probability
"""
import contextlib
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_eval"))
from dump import prompts as _prompts, wiki  # noqa: E402

DEV = os.environ.get("KT_DEV") or ("cuda" if torch.cuda.is_available() else "mps")
STORE = os.environ.get("KT_STORE", "dense")
BMAX = int(os.environ.get("KT_BMAX", 16))
N = int(os.environ.get("KT_N", 256))  # smoke runs only; the study uses 256
SMOKE = int(os.environ.get("KT_SMOKE", 0))  # smoke runs only: first SMOKE prompts of each half
KMAX = 16
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SIGNALS = ("margin", "negent", "p1")
GRID_Q = tuple(round(0.01 * i, 2) for i in range(60, 0, -1))  # most to least firing
DELTA = 0.05
RISK = 0.05
CELLS = {
    "fp8": ("fp8", "all"), "int4": ("int4", "all"), "int8": ("int8", "all"),
    "head-int4": ("int4", "head"), "int8-lastq": ("int8", "lastq"), "int8-lasth": ("int8", "lasth"),
}
KILL_CELLS = ("fp8", "int4")
CONTROL_CELLS = ("head-int4",)
if DEV == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def free():
    if DEV == "mps":
        torch.mps.empty_cache()
    elif DEV == "cuda":
        torch.cuda.empty_cache()


def tidy(t):
    # The caching allocator keeps every freed block of the growing KV cache; without this, driver
    # memory grows quadratically with the number of decoding steps.
    if t % 8 == 0:
        free()


_MODE = ["hp"]


@contextlib.contextmanager
def mode(m):
    old, _MODE[0] = _MODE[0], m
    try:
        yield
    finally:
        _MODE[0] = old


# ---------------------------------------------------------------- quantization

def encode(w, fmt):
    """Codes and scales; decode(*encode(w, fmt)) equals pilot.quant(w, fmt) bitwise."""
    w = w.detach().float().cpu()
    if fmt == "fp8":
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 448
        return (w / s).to(torch.float8_e4m3fn).view(torch.uint8), s
    if fmt == "int8":
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        return (w / s).round().clamp(-127, 127).to(torch.int8), s
    o, i = w.shape
    g = w.view(o, i // 128, 128)
    s = g.abs().amax(2, keepdim=True).clamp_min(1e-12) / 7
    return (g / s).round().clamp(-8, 7).to(torch.int8).view(o, i), s


_FP8 = {}


def decode(codes, s, fmt, rows=8192):
    o, i = codes.shape
    out = torch.empty(o, i, dtype=torch.float32, device=codes.device)
    if fmt == "fp8" and codes.device not in _FP8:
        _FP8[codes.device] = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().to(codes.device)
    for r in range(0, o, rows):
        c = codes[r:r + rows]
        if fmt == "fp8":
            out[r:r + rows] = _FP8[codes.device][c.long()] * s[r:r + rows]
        elif fmt == "int8":
            out[r:r + rows] = c.float() * s[r:r + rows]
        else:
            out[r:r + rows] = (c.view(len(c), i // 128, 128).float() * s[r:r + rows]).view(len(c), i)
    return out


class DualLinear(torch.nn.Module):
    def __init__(self, hp, bias, fmt):
        super().__init__()
        self.fmt = fmt
        self.bias = None if bias is None else bias.detach().to(DEV).float()
        hp32 = hp.detach().float()
        if fmt:
            codes, s = encode(hp32, fmt)
            if STORE != "compact":
                self.lp = decode(codes.to(DEV), s.to(DEV), fmt)
            else:
                self.codes, self.scale = codes.to(DEV), s.to(DEV)
        self.hp = hp32.to(DEV) if STORE == "dense" or hp.dtype == torch.float32 else hp.detach().to(DEV)
        self.shape = tuple(hp.shape)

    def weight(self, m):
        if m == "lp" and self.fmt:
            return self.lp if STORE != "compact" else decode(self.codes, self.scale, self.fmt)
        return self.hp if self.hp.dtype == torch.float32 else self.hp.float()

    def forward(self, x):
        return F.linear(x, self.weight(_MODE[0]), self.bias)


def build(name, cell):
    """Model for one cell. Returns (model, info) with HP/LP byte counts for the cost C3."""
    fmt, where = CELLS[cell]
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    L = m.config.num_hidden_layers
    first_q = {"all": 0, "head": L, "lastq": L - L // 4, "lasth": L - L // 2}[where]
    emb = m.get_input_embeddings()
    tied = m.lm_head.weight.data_ptr() == emb.weight.data_ptr()
    lp_bytes = hp_lin = 0
    with torch.no_grad():
        for name_, mod in list(m.named_modules()):
            if name_.split(".")[-1] not in PROJ:
                continue
            layer = int(name_.split(".")[2])
            f = fmt if layer >= first_q else None
            parent = m.get_submodule(name_.rsplit(".", 1)[0])
            setattr(parent, name_.rsplit(".", 1)[1], DualLinear(mod.weight, mod.bias, f))
            n = mod.weight.numel() + (0 if mod.bias is None else mod.bias.numel())
            hp_lin += n
            lp_bytes += lp_cost(mod.weight.shape, f) + (0 if mod.bias is None else 2 * mod.bias.numel())
            free()
        head_w = m.lm_head.weight
        for p in m.parameters():
            p.data = p.data.to(DEV).float()
            free()
        head = DualLinear(emb.weight if tied else head_w, None, fmt)
        if tied:
            head.hp = emb.weight.data
        m.lm_head = head
        m.config.tie_word_embeddings = False
        norms = sum(p.numel() for n_, p in m.named_parameters() if "norm" in n_)
    free()
    hn = head.shape[0] * head.shape[1]
    info = dict(cell=cell, fmt=fmt, layers=L, first_quantized_layer=first_q, tied=tied,
                hp_bytes_call=2 * (hp_lin + hn + norms), hp_bytes_head=2 * hn,
                lp_bytes_call=lp_bytes + lp_cost(head.shape, fmt) + 2 * norms)
    return m.eval(), info


def lp_cost(shape, fmt):
    o, i = shape
    if fmt is None:
        return 2 * o * i
    if fmt == "int4":
        return o * i // 2 + 4 * o * (i // 128)
    return o * i + 4 * o


# ---------------------------------------------------------------- data

def tokenizer(name):
    return AutoTokenizer.from_pretrained(name)


def split_prompts(tok, split):
    if split == "calib":
        gsm = load_dataset("openai/gsm8k", "main", split="train")["question"]
        ps = _prompts(tok, wiki("validation", 0, 64), gsm[0:64])
    elif split == "test":
        if SMOKE:
            raise SystemExit("smoke runs must not touch the test prompts; use split dev")
        gsm = load_dataset("openai/gsm8k", "main", split="test")["question"]
        ps = _prompts(tok, wiki("test", 80, 144), gsm[80:144])
    elif split == "dev":  # dress rehearsal of the test path only, never part of the study
        gsm = load_dataset("openai/gsm8k", "main", split="train")["question"]
        ps = _prompts(tok, wiki("validation", 64, 128), gsm[64:128])
    else:
        raise ValueError(split)
    assert len(ps) == 128
    return ps[:SMOKE] + ps[64:64 + SMOKE] if SMOKE else ps


def screening_questions():
    return load_dataset("openai/gsm8k", "main", split="test")["question"][:50]


def batches(ps, rows=None):
    """Indices into rows (default: all prompts) grouped by prompt length, at most BMAX per batch."""
    rows = list(range(len(ps))) if rows is None else rows
    by = {}
    for r in rows:
        by.setdefault(len(ps[r if not isinstance(r, tuple) else r[0]]), []).append(r)
    return [ix[b:b + BMAX] for ix in by.values() for b in range(0, len(ix), BMAX)]


def tensor(x):
    return torch.tensor(np.asarray(x), device=DEV)


# ---------------------------------------------------------------- decoding

def step(m, X, cache, hidden=False):
    o = m(input_ids=X, past_key_values=cache, use_cache=True, logits_to_keep=1, output_hidden_states=hidden)
    return (o.logits[:, -1], o.hidden_states[-1][:, -1]) if hidden else o.logits[:, -1]


def signals(lg):
    """(B, V) logits -> (B, 3) confidences margin, negent, p1."""
    top = lg.topk(2, -1).values
    lse = torch.logsumexp(lg, -1)
    logp = lg - lse[:, None]
    negent = (logp.exp() * logp).sum(-1)
    return torch.stack([top[:, 0] - top[:, 1], negent, torch.exp(top[:, 0] - lse)], -1)


@torch.no_grad()
def greedy(m, X):
    """Greedy N tokens in the current mode. X (B, P) on DEV."""
    cache = DynamicCache()
    lg = step(m, X, cache)
    out = []
    for t in range(N):
        out.append(lg.argmax(-1))
        tidy(t)
        if t < N - 1:
            lg = step(m, out[-1][:, None], cache)
    return torch.stack(out, 1).cpu().numpy()


def run_greedy(m, ps, md):
    out = np.zeros((len(ps), N), np.int64)
    with mode(md):
        for ix in batches(ps):
            out[ix] = greedy(m, tensor([ps[i] for i in ix]))
    return out


@torch.no_grad()
def forced_row(m, p, r):
    """One prompt along the HP reference r. Returns HP argmax, LP argmax, LP signals, HP-head-on-LP
    argmax and the hidden-state gap at every position."""
    x = tensor([list(p) + list(r)])
    P = len(p)
    with mode("hp"):
        o = m(input_ids=x, output_hidden_states=True, logits_to_keep=N + 1)
        hp_arg = o.logits[0, :N].argmax(-1)
        h_hp = o.hidden_states[-1][0, P - 1:P - 1 + N].cpu().double()
        del o
    free()
    with mode("lp"):
        o = m(input_ids=x, output_hidden_states=True, logits_to_keep=N + 1)
        L = o.logits[0, :N]
        h = o.hidden_states[-1][0, P - 1:P - 1 + N]
        del o
        assert torch.allclose(m.lm_head(h), L, atol=1e-3), "hidden_states[-1] is not the head input"
    sig = signals(L)
    arg = L.argmax(-1)
    del L
    free()
    with mode("hp"):
        headfix = m.lm_head(h).argmax(-1)
    hd = h.cpu().double()
    dh = (h_hp - hd).norm(dim=-1) / (0.5 * (h_hp.norm(dim=-1) + hd.norm(dim=-1)))
    out = [t.cpu().numpy() for t in (hp_arg, arg, sig, headfix, dh)]
    del h, hd, h_hp
    free()
    return out


def run_forced(m, ps, ref):
    B = len(ps)
    rec = dict(hp_arg=np.zeros((B, N), np.int64), arg=np.zeros((B, N), np.int64),
               conf=np.zeros((B, N, 3), np.float32), headfix=np.zeros((B, N), np.int64),
               dh=np.zeros((B, N), np.float64))
    for i in range(B):
        for k, v in zip(rec, forced_row(m, ps[i], ref[i])):
            rec[k][i] = v
    return rec


@torch.no_grad()
def lp_self_consistency(m, ps, m0):
    """Share of positions where the LP teacher-forced argmax along its own greedy output m0 equals m0."""
    agree = 0
    with mode("lp"):
        for i, p in enumerate(ps):
            lg = m(input_ids=tensor([list(p) + list(m0[i])]), logits_to_keep=N + 1).logits[0, :N]
            agree += int((lg.argmax(-1).cpu().numpy() == m0[i]).sum())
            del lg
            free()
    return agree / (len(ps) * N)


@torch.no_grad()
def run_continuations(m, ps, ref, arg, th_min):
    """LP free-running continuation after every teacher-forced mismatch at position j < N - 1.
    Stored from position j + 1 until every signal has fallen below its least-firing grid threshold
    th_min and at least KMAX steps are done, or the sequence ends.
    Returns conf (B, N, N, 3) and tokens (B, N, N): [i, j, s] is position j + 1 + s."""
    B = len(ps)
    cc = np.full((B, N, N, 3), np.nan, np.float32)
    ct = np.full((B, N, N), -1, np.int32)
    thm = torch.tensor(th_min, dtype=torch.float32, device=DEV)
    calls = 0
    with mode("lp"):
        for j in range(N - 1):
            rows = [i for i in range(B) if arg[i, j] != ref[i, j]]
            for ix in batches(ps, rows):
                ix = np.array(ix)
                cache = DynamicCache()
                step(m, tensor([list(ps[i]) + list(ref[i, :j]) for i in ix]), cache)
                tok = tensor(arg[ix, j])
                live = torch.arange(len(ix), device=DEV)
                crossed = torch.zeros(len(ix), 3, dtype=torch.bool, device=DEV)
                for s in range(N - 1 - j):
                    lg = step(m, tok[:, None], cache)
                    calls += 1
                    sg = signals(lg)
                    nt = lg.argmax(-1)
                    li = ix[live.cpu().numpy()]
                    cc[li, j, s] = sg.cpu().numpy()
                    ct[li, j, s] = nt.cpu().numpy()
                    crossed |= sg < thm
                    keep = ~(crossed.all(-1) & (s + 1 >= KMAX))
                    if not bool(keep.any()):
                        break
                    if not bool(keep.all()):
                        k = keep.nonzero()[:, 0]
                        cache.batch_select_indices(k)
                        live, crossed, nt = live[k], crossed[k], nt[k]
                    tok = nt
                    tidy(s + 1)
                del cache
                free()
    return cc, ct, calls


@torch.no_grad()
def m1_batch(m, X, th, sig, head_only):
    """Method M1 for a batch of rows sharing a prompt length. th, sig: per-row threshold (float32)
    and signal index. On fire, the current position is recomputed with the HP weights over the LP KV
    cache (in head-only cells the body is identical, so this is the HP head on the LP hidden state).
    Returns tokens (B, N) and fire counts (B,)."""
    th = torch.tensor(np.asarray(th, np.float32), device=DEV)
    sig = torch.tensor(np.asarray(sig), device=DEV)
    rows = torch.arange(len(X), device=DEV)
    cache = DynamicCache()
    with mode("lp"):
        o = step(m, X, cache, hidden=head_only)
    lg, h = o if head_only else (o, None)
    last = X[:, -1]
    out, fires = [], torch.zeros(len(X), dtype=torch.long, device=DEV)
    for t in range(N):
        fire = signals(lg)[rows, sig] < th
        tok = lg.argmax(-1)
        if bool(fire.any()):
            if head_only:
                with mode("hp"):
                    hl = m.lm_head(h)
            else:
                L = cache.get_seq_length()
                cache.crop(-1)
                with mode("hp"):
                    hl = step(m, last[:, None], cache)
                assert cache.get_seq_length() == L
                cache.crop(-1)
                with mode("lp"):
                    step(m, last[:, None], cache)
            tok = torch.where(fire, hl.argmax(-1), tok)
            fires += fire.long()
        out.append(tok)
        last = tok
        tidy(t)
        if t < N - 1:
            with mode("lp"):
                o = step(m, tok[:, None], cache, hidden=head_only)
            lg, h = o if head_only else (o, None)
    return torch.stack(out, 1).cpu().numpy(), fires.cpu().numpy()


def run_m1(m, ps, pairs, grid, head_only):
    """M1 for every prompt and every (signal, grid index) pair. Returns tokens (K, B, N), fires (K, B)."""
    B = len(ps)
    rows = [(i, k) for k in range(len(pairs)) for i in range(B)]
    toks = np.zeros((len(pairs), B, N), np.int64)
    fires = np.zeros((len(pairs), B), np.int64)
    for ix in batches(ps, rows):
        X = tensor([ps[i] for i, _ in ix])
        th = [grid[pairs[k][0], pairs[k][1]] for _, k in ix]
        sg = [pairs[k][0] for _, k in ix]
        t, f = m1_batch(m, X, th, sg, head_only)
        for r, (i, k) in enumerate(ix):
            toks[k, i], fires[k, i] = t[r], f[r]
    return toks, fires


# ---------------------------------------------------------------- statistics

def binom_cdf(k, n, p=RISK):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def ltt_pass(fails, n, delta=DELTA / len(SIGNALS)):
    """Reject H0: risk > RISK with the exact binomial p-value."""
    return binom_cdf(int(fails), n) <= delta


def fixed_sequence(fails_by_g, n):
    """fails_by_g: number of non-identical sequences at grid indices 0, 1, ... in order (may be a
    prefix of the grid). Returns (last certified index or None, stopped) where stopped means a
    non-rejection was reached."""
    cert = None
    for g, f in enumerate(fails_by_g):
        if not ltt_pass(f, n):
            return cert, True
        cert = g
    return cert, False


@torch.no_grad()
def screening_gap(m, tok):
    """Delta_h of Du et al. (camera-ready Sec. 7.3) between the HP and LP modes of m."""
    gaps = []
    for q in screening_questions():
        ids = tok(f"Solve step by step:\n{q}\nAnswer:", return_tensors="pt").input_ids.to(DEV)
        hs = []
        for md in ("hp", "lp"):
            with mode(md):
                hs.append(m(input_ids=ids, output_hidden_states=True).hidden_states[-1][0, -1].float().cpu().double())
            free()
        a, b = hs
        gaps.append(float((a - b).norm() / (0.5 * (a.norm() + b.norm()))))
    return float(np.mean(gaps))
