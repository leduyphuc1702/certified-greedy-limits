"""Tables for the write-up from kt_results_test.json (of record) and kt_results_test_nosmoke.json.

make_tables.py OUTDIR  -> OUTDIR/RESULTS.md, OUTDIR/tab_kill.tex, OUTDIR/tab_regime.tex, OUTDIR/tab_oracle.tex,
                          OUTDIR/numbers.tex
tab_oracle.tex is descriptive and not preregistered: an oracle trigger that fires exactly at the teacher-forced
LP/HP mismatches has C2 equal to the mismatch rate along the reference, a lower bound on M2's C2.
"""
import glob
import json
import os
import sys

import numpy as np

MODELS = {"qwen": "Qwen2.5-0.5B", "tinyllama": "TinyLlama-1.1B", "qwen15": "Qwen2.5-1.5B"}
CELLS = {"fp8": "FP8", "int4": "INT4", "int8": "INT8", "head-int4": "HEAD-INT4",
         "int8-lastq": "INT8 last quarter", "int8-lasth": "INT8 last half"}

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
R = json.load(open("kt_results_test.json"))
N = json.load(open("kt_results_test_nosmoke.json")) if os.path.exists("kt_results_test_nosmoke.json") else None
S, C = R["summary"], R["cells"]
keys = [f"{m}/{c}" for m in MODELS for c in CELLS if f"{m}/{c}" in C]


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def meth(r):
    return None if r is None else (r["identical"], r["C1"], r["C2"])


md = ["# Kill test and regime analysis: test results", "",
      f"Kill cells passing: {S['kill_passes']} of {len(S['kill_cells'])} (needed {S['kill_needed']}); "
      f"claim survives: {S['claim_survives']}.",
      f"R1: Spearman(Delta_h, head-fixable share) = {f3(S['R1_spearman'])} over {S['R1_cells']} non-control cells "
      f"(prediction <= -0.6): holds = {S['R1_holds']}.",
      f"Sanity check (head-only cells, share must be 1): {S['sanity_head_only_share']}.", ""]
if N:
    md.append(f"Without the four smoke-touched prompts ({N['summary']['prompts']} prompts): kill passes "
              f"{N['summary']['kill_passes']}, R1 Spearman {f3(N['summary']['R1_spearman'])}.")
    md.append("")
md += ["| Model | Cell | Gates HP/LP | M0 id. | M1 id./C1/C2 | M2 id./C1/C2 | best S_k (k) id./C1/C2 | M2/S_k C2 | Kill |",
       "|---|---|---|---|---|---|---|---|---|"]
kill_rows, reg_rows = [], []
for k in keys:
    v = C[k]
    m, c = k.split("/")
    g = v["gates"]
    m1, m2, sk = meth(v["M1"]), meth(v["M2"]), v["S_k"]
    ratio = v["M2"]["C2"] / sk["C2"] if v["M2"] else None
    kill = ("PASS" if v["kill"]["PASS"] else "fail") if "kill" in v else ""
    fmt = lambda t: "none" if t is None else f"{t[0]:.3f}/{t[1]:.3f}/{t[2]:.3f}"
    md.append(f"| {MODELS[m]} | {CELLS[c]} | {g['hp_test']:.3f}/{g['lp_test']:.3f} | {v['M0']['identical']:.3f} | "
              f"{fmt(m1)} | {fmt(m2)} | ({sk['k']}) {sk['identical']:.3f}/{sk['C1']:.3f}/{sk['C2']:.3f} | "
              f"{f3(ratio)} | {kill} |")
    tm = lambda t: "\\multicolumn{3}{c}{not certified}" if t is None else f"{pct(t[0])} & {t[1]:.3f} & {t[2]:.3f}"
    kill_rows.append(f"{MODELS[m]} & {CELLS[c]} & {pct(v['M0']['identical'])} & {tm(m2)} & {tm(m1)} & {sk['k']} & "
                     f"{sk['C1']:.3f} & {sk['C2']:.3f} & {f3(ratio)} & {kill} \\\\")
    rg = v["regime"]
    reg_rows.append(f"{MODELS[m]} & {CELLS[c]} & {rg['screening_gap']:.3f} & {rg['first_divergences']} & "
                    f"{f3(rg['head_fixable_share'])} & {f3(rg['gap_at_first_divergence_mean'])} \\\\")
md += ["", "| Model | Cell | Delta_h | first divergences | head-fixable share | gap at first divergence |",
       "|---|---|---|---|---|---|"]
for k in keys:
    rg = C[k]["regime"]
    m, c = k.split("/")
    md.append(f"| {MODELS[m]} | {CELLS[c]} | {rg['screening_gap']:.4f} | {rg['first_divergences']} | "
              f"{f3(rg['head_fixable_share'])} | {f3(rg['gap_at_first_divergence_mean'])} |")
open(os.path.join(out, "RESULTS.md"), "w").write("\n".join(md) + "\n")

open(os.path.join(out, "tab_kill.tex"), "w").write(
    "\\begin{tabular}{llr rrr rrr rrr rl}\n\\toprule\n"
    "& & M0 & \\multicolumn{3}{c}{M2 (certified)} & \\multicolumn{3}{c}{M1 (certified)} & \\multicolumn{3}{c}{best $S_k$} & M2/$S_k$ & \\\\\n"
    "Model & Cell & id.\\,\\% & id.\\,\\% & C1 & C2 & id.\\,\\% & C1 & C2 & $k$ & C1 & C2 & C2 & kill \\\\\n\\midrule\n"
    + "\n".join(kill_rows) + "\n\\bottomrule\n\\end{tabular}\n")
open(os.path.join(out, "tab_regime.tex"), "w").write(
    "\\begin{tabular}{llrrrr}\n\\toprule\n"
    "Model & Cell & $\\Delta_h$ & first div. & head-fixable & gap at div. \\\\\n\\midrule\n"
    + "\n".join(reg_rows) + "\n\\bottomrule\n\\end{tabular}\n")
nums = {"KillPasses": S["kill_passes"], "KillCells": len(S["kill_cells"]), "KillNeeded": S["kill_needed"],
        "RoneRho": f3(S["R1_spearman"]), "RoneCells": S["R1_cells"],
        "ClaimSurvives": {True: "survives", False: "does not survive", None: "is not decided"}[S["claim_survives"]],
        "RoneVerdict": {True: "holds", False: "does not hold", None: "is not decided"}[S["R1_holds"]]}
if N:
    nums.update(NoSmokeKill=N["summary"]["kill_passes"], NoSmokeRho=f3(N["summary"]["R1_spearman"]))
models = [m for m in MODELS if any(k.startswith(m + "/") for k in C)]
nums["NModels"] = len(models)
nums["ModelList"] = ", ".join(MODELS[m] for m in models)
sanity = S["sanity_head_only_share"].values()
nums["SanityPasses"] = "passes" if sanity and all(x == 1.0 for x in sanity) else "fails"


def crossing(m, with_control):
    pts = sorted((C[k]["regime"]["screening_gap"], C[k]["regime"]["head_fixable_share"]) for k in keys
                 if k.startswith(m + "/") and C[k]["regime"]["head_fixable_share"] is not None
                 and (with_control or C[k]["cell"] != "head-int4"))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 - 0.5) * (y1 - 0.5) <= 0 and y0 != y1:
            return f"$\\Delta_h \\approx {x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0):.3f}$"
    return "not crossed"


nums["CrossNoControl"] = "; ".join(f"{MODELS[m]}: {crossing(m, False)}" for m in models)
nums["CrossWithControl"] = "; ".join(f"{MODELS[m]}: {crossing(m, True)}" for m in models)
small = [k for k in keys if C[k]["cell"] in ("int8", "int8-lastq", "int8-lasth") and C[k]["M2"]]
nums["SmallGapCells"] = len(small)
nums["SmallGapBelow"] = sum(C[k]["M2"]["C2"] <= 0.67 * C[k]["S_k"]["C2"] and C[k]["M2"]["C1"] <= C[k]["S_k"]["C1"]
                            and C[k]["M2"]["identical"] >= 0.95 for k in small)
orows, opass = [], 0
for k in keys:
    m, c = k.split("/")
    f = f"kt_{m}_test_{c}.npz"
    if not os.path.exists(f):
        continue
    z = np.load(f)
    p = float((z["arg"] != z["ref"]).mean())
    v = C[k]
    sk = v["S_k"]["C2"]
    if "kill" in v:
        opass += p <= 0.67 * sk
    m2 = v["M2"]["C2"] if v["M2"] else None
    orows.append(f"{MODELS[m]} & {CELLS[c]} & {p:.4f} & {f3(m2)} & {sk:.3f} & {p / sk:.2f} & "
                 + ("--" if m2 is None else f"{m2 / p:.1f}") + " \\\\")
open(os.path.join(out, "tab_oracle.tex"), "w").write(
    "\\begin{tabular}{llrrrrr}\n\\toprule\n"
    "Model & Cell & oracle C2 & M2 C2 & best $S_k$ C2 & oracle/$S_k$ & M2/oracle \\\\\n\\midrule\n"
    + "\n".join(orows) + "\n\\bottomrule\n\\end{tabular}\n")
nums["OracleKillPass"] = opass
gates = [g for k in keys for g in (C[k]["gates"]["hp_test"], C[k]["gates"]["lp_test"])]
nums["GatesAll"] = ("All HP and LP gates are 100\\,\\% in every cell." if all(g == 1.0 for g in gates) else
                    "Not every gate is 100\\,\\%; see the gate columns of RESULTS.md.")
rc = {f: json.load(open(f))["all_ok"] for f in sorted(glob.glob("kt_*_test_*_realcheck.json"))}
nums["RealcheckSentence"] = (f"The real-implementation check matched the simulation in all {len(rc)} kill cells."
                             if rc and all(rc.values()) else
                             "The real-implementation check failed in: "
                             + ", ".join(f.replace("_", "\\_") for f, ok in rc.items() if not ok)
                             + "; those cells are scored from real runs.")
out_tex = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items())
out_tex += "\\newif\\iffinal\\final" + ("true" if len(models) == 3 else "false") + "\n"
open(os.path.join(out, "numbers.tex"), "w").write(out_tex)
print("\n".join(md))
