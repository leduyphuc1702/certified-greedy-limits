"""Print the calibration choices of one or more cells (reads/creates kt_{tag}_calib_{cell}_params.json)."""
import sys

import score


def r(x, n=3):
    return None if x is None else round(x, n)


tag = sys.argv[1]
for cell in sys.argv[2:]:
    p = score.calib_params(tag, cell)
    m2 = p["M2"]
    sk = p["S_k"]
    print(f"{tag} {cell}: gates HP {p['gates']['hp']:.6f} LP {p['gates']['lp']:.6f}, screening Delta_h {p['screening_gap']:.4f}")
    if m2:
        print(f"  M2 certified: {score.kt.SIGNALS[m2['pair'][0]]} q={m2['q']}, identical {r(m2['identical'])}, C1 {r(m2['C1'])}, C2 {r(m2['C2'])}")
    else:
        print("  M2: no certified threshold")
    for s, v in p["M2_by_signal"].items():
        c = v["certified"]
        print(f"    {s}: " + (f"q={c['q']} C2 {r(c['C2'])} fails {c['fails']}" if c else f"none (fails at q=0.60: {v['sweep'][0]['fails']})"))
    m1 = p["M1"]
    print("  M1: " + (f"certified {m1}" if m1 else "no certified threshold; non-identical at q=0.60: "
                      + str({s: v['tested'][0]['fails'] for s, v in p['M1_by_signal'].items() if v['tested']})))
    print(f"  best S_k: k={sk['k']} C1 {r(sk['calib']['C1'])} C2 {r(sk['calib']['C2'])}; "
          f"K q={p['K']['q']} C2 {r(p['K']['calib']['C2'])}; M2x {p['M2x']['signal']} q={p['M2x']['q']} C2 {r(p['M2x']['calib']['C2'])}")
    if m2:
        print(f"  kill criteria on calibration: C2 ratio {m2['C2'] / sk['calib']['C2']:.2f} (need <= 0.67), "
              f"C1 ratio {m2['C1'] / sk['calib']['C1']:.2f} (need <= 1)")
