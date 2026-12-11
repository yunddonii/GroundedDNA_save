"""Addendum PDSQ-R (2026-10-29, pre-registered ~19:40 KST before qot_pds2 had any summary): is "PDS training + Deploy-time Sparse OT (γ 10)"
a replacement for PDS as the COCO final? PDS + Q10 vs the v6 base D, seed-paired, with the addendum-PDS rule item for item plus the retrieval
guard (나). Reads the same scorer outputs as summarize_cwm_pds.py through read() of summarize_cwm_score.py; P1-P3 carry over from
stageV6/SUMMARY_PDS_COCO.md (caption-routed checks; a deployment-only patch does not change them). n = 3, descriptive, no test."""
import os, re, sys

import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(RA); V6 = os.path.join(TD, "stageV6")
sys.path.insert(0, RA)
from summarize_cwm_score import read  # noqa: E402

AX = ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]
SEEDS = (42, 43, 44)
T_HALF = 0.09                       # COCO axis rule (b): T .18 / 2
ANCHOR_B0 = 0.6356                  # anchor recipe 3-seed val mAP@R (COCO)
pn = lambda s: f"mscoco_setting1_td1_coco_V6c1fK64apG0PSPDTS_N44_s{s}__e044"
bn = lambda s: f"mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s{s}__e044"


def main():
    P = {s: read(os.path.join(RA, "cwm_Q10_cocopds"), pn(s), AX) for s in SEEDS}
    B = {s: read(os.path.join(RA, "cwm_D_coco"), bn(s), AX) for s in SEEDS}
    d = lambda k: [P[s][k] - B[s][k] for s in SEEDS]
    p13 = open(os.path.join(V6, "SUMMARY_PDS_COCO.md")).read()
    p13_ok = bool(re.search(r"P1 \+ P2 \+ P3: True", p13))
    mAP_q = float(np.mean([P[s]["mAP"] for s in SEEDS]))
    items = {
        "mechanism: mean Δ deployed slots per patch < 0": np.mean(d("slots_per_patch")) < 0,
        "claim: mean Δ codon S4 >= 0": np.mean(d("S4")) >= 0,
        "claim: P1 + P2 + P3 3/3 (carried from PDS)": p13_ok,
        "guard: mean Δ val mAP@R >= -.008": np.mean(d("mAP")) >= -0.008,
        "guard: mean Δ unique >= -.05": np.mean(d("unique")) >= -0.05,
        "guard: mean Δ slot cosine <= +.05": np.mean(d("cos")) <= 0.05,
        f"guard (나): mean val mAP@R >= {ANCHOR_B0 - 0.008:.4f}": mAP_q >= ANCHOR_B0 - 0.008,
    }
    for a in AX:
        items[f"axis rule (b) {a}: fewer than 2 of 3 seeds < -{T_HALF}"] = sum(x < -T_HALF for x in d(f"R_{a}")) < 2
    L = ["# Addendum PDSQ-R: PDS + Deploy-time Sparse OT (γ 10) vs the v6 base D (COCO N44 e044, seed-paired)", "",
         "| reading | base D (42 / 43 / 44) | PDS + Q10 (42 / 43 / 44) | Δ per seed | mean Δ |", "|---|---|---|---|---|"]
    f = lambda v: " / ".join(f"{x:.3f}" for x in v)
    for k in ["mAP", "unique", "S4", "cos", "slots_per_patch"] + [f"R_{a}" for a in AX]:
        bv = [B[s][k] for s in SEEDS]; pv = [P[s][k] for s in SEEDS]; dv = d(k)
        L.append(f"| {k} | {f(bv)} | {f(pv)} | {' / '.join(f'{x:+.3f}' for x in dv)} | {np.mean(dv):+.4f} |")
    L += ["", f"PDS + Q10 mean val mAP@R {mAP_q:.4f} (anchor recipe {ANCHOR_B0}: {mAP_q - ANCHOR_B0:+.4f})", ""]
    L += [f"- {k}: {'✓' if v else '✗'}" for k, v in items.items()]
    failed = [k for k, v in items.items() if not v]
    L += ["", "Reading (pre-registered): " + ("EVERY ITEM HOLDS — PDS + Q10 replaces PDS as the COCO final (user decision 1)" if not failed
                                             else "PDS stays — failed: " + "; ".join(failed))]
    out = "\n".join(L); print(out)
    open(os.path.join(RA, "SUMMARY_PDSQ_R.md"), "w").write(out + "\n")


if __name__ == "__main__":
    main()
