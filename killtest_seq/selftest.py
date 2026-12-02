"""Setup checks on calibration data only (no test prompts).

selftest.py MODEL
 1. LP weights from codes + scales equal the pilot's dequantized weights bitwise (all cells' formats).
 2. For each storage mode in KT_SELFTEST_STORES (default dense,hpbf16,compact), the dual model's
    HP mode gives bitwise the logits of the plain FP32 model, and its LP mode (cell int4) bitwise the
    logits of the pilot's quantize-dequantized FP32 model. Only one model is resident at a time, so
    this also runs where two FP32 copies do not fit (e.g. KT_SELFTEST_STORES=compact).
"""
import os
import sys

import torch

import kt
import pilot

pilot.DEV = kt.DEV
if kt.DEV != "mps":
    torch.mps.empty_cache = kt.free


def logits(m, X):
    with torch.no_grad():
        return m(input_ids=X).logits.cpu()


def main():
    name = sys.argv[1]
    stores = os.environ.get("KT_SELFTEST_STORES", "dense,hpbf16,compact").split(",")
    tok = kt.tokenizer(name)
    ps = kt.split_prompts(tok, "calib")
    X = kt.tensor([ps[0] + list(range(100, 140))])
    plain = pilot.load(name)
    ref = {"hp": logits(plain, X)}
    with torch.no_grad():
        mats = [mod for n, mod in plain.named_modules() if n.split(".")[-1] in kt.PROJ] + [plain.lm_head]
        bad = {f: 0 for f in ("fp8", "int8", "int4")}
        for mod in mats:
            w = mod.weight.detach().cpu()
            for fmt in bad:
                c, s = kt.encode(w, fmt)
                bad[fmt] += not torch.equal(kt.decode(c.to(kt.DEV), s.to(kt.DEV), fmt).cpu(), pilot.quant(w, fmt))
                del c, s
                kt.free()
            del w
    for fmt, b in bad.items():
        print(f"1. {fmt}: codes+scales == pilot weights for {len(mats) - b}/{len(mats)} matrices", flush=True)
    del plain, mats
    kt.free()
    lp = pilot.load(name, "int4")
    ref["lp"] = logits(lp, X)
    del lp
    kt.free()
    print(f"   pilot LP differs from HP (sanity): {not torch.equal(ref['lp'], ref['hp'])}", flush=True)
    for store in stores:
        kt.STORE = store
        m, info = kt.build(name, "int4")
        for md in ("hp", "lp"):
            with kt.mode(md):
                out = logits(m, X)
            print(f"2. {store} {md} == pilot {md.upper()} logits: {torch.equal(out, ref[md])}", flush=True)
        del m
        kt.free()


if __name__ == "__main__":
    main()
