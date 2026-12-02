"""Screening Delta_h for candidate transition cells (Du, 2026-12-01 point 4): LP arms that should land
between the BF16-vs-FP16 gap (0.01) and full INT8 (0.12). Same 50 GSM8K screening questions as
deltah.py; FP32 original weights are the reference.

deltah_transition.py MODEL
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import pilot
from deltah import gap, hidden


def partial(name, fmt, keep):
    """fmt-quantize the projections for which keep(layer_index, proj_name) is true; head stays HP."""
    m = pilot.load(name)
    with torch.no_grad():
        for n, mod in m.named_modules():
            parts = n.split(".")
            if parts[-1] in pilot.PROJ and keep(int(parts[2]), parts[-1]):
                mod.weight.copy_(pilot.quant(mod.weight, fmt).to(pilot.DEV))
    torch.mps.empty_cache()
    return m


def main():
    name = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(name)
    m = pilot.load(name)
    L = m.config.num_hidden_layers
    ref = hidden(m, tok)
    del m
    torch.mps.empty_cache()
    attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    arms = {
        "bf16-arith": lambda: AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(pilot.DEV).eval(),
        "fp16-arith": lambda: AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(pilot.DEV).eval(),
        "int8-all-body": lambda: partial(name, "int8", lambda i, p: True),
        "int8-attn": lambda: partial(name, "int8", lambda i, p: p in attn),
        "int8-mlp": lambda: partial(name, "int8", lambda i, p: p not in attn),
        "int8-first-half": lambda: partial(name, "int8", lambda i, p: i < L // 2),
        "int8-last-half": lambda: partial(name, "int8", lambda i, p: i >= L // 2),
        "int8-first-quarter": lambda: partial(name, "int8", lambda i, p: i < L // 4),
        "int8-last-quarter": lambda: partial(name, "int8", lambda i, p: i >= L - L // 4),
    }
    for arm, build in arms.items():
        m = build()
        print(f"{name} FP32 vs {arm}: Delta_h = {gap(ref, hidden(m, tok)):.4f}", flush=True)
        del m
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
