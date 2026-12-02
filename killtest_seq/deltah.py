"""Hidden-state gap as measured in Du et al. (camera-ready Sec. 7.3, definition given by G. Du by email):
Delta_h = ||h_A - h_B|| / (0.5 (||h_A|| + ||h_B||)), h = final-norm output (LM-head input) at the last prompt
token, full prefill without cache, mean over the first 50 GSM8K test questions, prompt
"Solve step by step:\\n{q}\\nAnswer:".

deltah.py check            -> TinyLlama BF16 vs FP16 (Du reports 0.0105)
deltah.py MODEL fmt ...    -> FP32 original vs the pilot's quantized weights (pilot.load)
"""
import sys

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import pilot

QS = load_dataset("openai/gsm8k", "main", split="test")["question"][:50]


@torch.no_grad()
def hidden(m, tok):
    out = []
    for q in QS:
        ids = tok(f"Solve step by step:\n{q}\nAnswer:", return_tensors="pt").input_ids.to(pilot.DEV)
        out.append(m(input_ids=ids, output_hidden_states=True).hidden_states[-1][0, -1].float().cpu().double())
        torch.mps.empty_cache()
    return out


def gap(A, B):
    return float(np.mean([(a - b).norm() / (0.5 * (a.norm() + b.norm())) for a, b in zip(A, B)]))


def main():
    if sys.argv[1] == "check":
        name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tok = AutoTokenizer.from_pretrained(name)
        hs = {}
        for dt in (torch.bfloat16, torch.float16):
            m = AutoModelForCausalLM.from_pretrained(name, dtype=dt).to(pilot.DEV).eval()
            hs[dt] = hidden(m, tok)
            del m
            torch.mps.empty_cache()
        print(f"TinyLlama BF16 vs FP16: Delta_h = {gap(hs[torch.bfloat16], hs[torch.float16]):.4f} (Du: 0.0105)", flush=True)
        return
    name, fmts = sys.argv[1], sys.argv[2:]
    tok = AutoTokenizer.from_pretrained(name)
    m = pilot.load(name)
    ref = hidden(m, tok)
    del m
    torch.mps.empty_cache()
    for fmt in fmts:
        m = pilot.load(name, fmt)
        emb_same = torch.equal(m.model.embed_tokens.weight.cpu(),
                               AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).model.embed_tokens.weight)
        print(f"{name} FP32 vs {fmt}: Delta_h = {gap(ref, hidden(m, tok)):.4f}  (input embeddings unquantized: {emb_same})", flush=True)
        del m
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
