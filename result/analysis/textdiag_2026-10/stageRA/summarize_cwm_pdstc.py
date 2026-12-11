"""Addendum PDSTC reported reading (2026-10-29; copy of summarize_cwm_pds.py with the PDSTC names). Addendum PDS, reported reading (2026-10-29; copy of summarize_cwm_pdt.py with the PDS names; run dir found by glob): PDS finals
(Plan Detach + Selective Plan Distillation) with Deploy-time Sparse OT. Original header of summarize_cwm_pdt.py:
Addendum PDQ (2026-10-29, plan v4 §000 step 1): Plan Detach finals (COCO N44 e044, seeds 42-44) under Deploy-time Sparse OT (cwm_score.py
modes Q10 / Q40) vs the same finals as trained (mode D). Reuses read() / logged() of summarize_cwm_score.py. Prints: the D control against the
existing Plan Detach scores (stageV6/vpdt_coco) and the logged e044 eval mAP@R; the seed-paired deltas on the Plan Detach finals next to the same
deltas on the base finals (step 3b, cwm_*_coco); Plan Detach + Q10 vs the v6 base D; the pre-registered reading for Q10. n = 3, descriptive, no test."""
import glob, os, sys

import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(RA); V6 = os.path.join(TD, "stageV6")
sys.path.insert(0, RA)
from summarize_cwm_score import read, logged  # noqa: E402

R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"
AX = ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]
SEEDS = (42, 43, 44)
KEYS = ["mAP", "unique", "S4", "xS4", "c2w", "cos", "slots_per_patch"] + [f"R_{a}" for a in AX]
pn = lambda s: f"mscoco_setting1_td1_coco_V6c1fK64apG0PSPDTSTC_N44_s{s}__e044"
bn = lambda s: f"mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s{s}__e044"


def main():
    P = {m: {s: read(os.path.join(RA, f"cwm_{m}_cocopdstc"), pn(s), AX) for s in SEEDS} for m in ("D", "Q10", "Q40")}
    B = {m: {s: read(os.path.join(RA, f"cwm_{m}_coco"), bn(s), AX) for s in SEEDS} for m in ("D", "Q10", "Q40")}
    # D control: wrapper D == existing Plan Detach scores and the logged eval mAP@R
    bad = []
    for s in SEEDS:
        g = glob.glob(f"{R}/*+mscoco_setting1_td1_coco_V6c1fK64apG0PSPDTSTC_N44_s{s}{SUF}"); assert len(g) == 1, g
        ed = f"{g[0]}/epoch_ckpt/e044"
        ex = read(os.path.join(V6, "vpdstc_coco"), pn(s), AX, mid=logged(ed, 44))
        for k in ("mAP", "unique", "S4", "cos", "c2w"):
            a, b = P["D"][s].get(k), ex.get(k)
            if b is not None and (a is None or abs(a - b) > 1e-6):
                bad.append((s, k, a, b))
    L = ["# Addendum PDSTC (reported): PDSTC finals with Deploy-time Sparse OT (no training)", "",
         "COCO N44 e044, seeds 42–44; unchanged post scorers through `cwm_score.py`. D = as trained; Q10 / Q40 = deployed plan replaced by the "
         "quadratic UOT plan at γ 10 / 40. Δ = mean of seed-paired differences (seeds with the same sign). Base columns = the same deltas on the v6 "
         "base finals (Stage SOT step 3b). n = 3, descriptive, no test.", "",
         f"D control vs existing PDSTC scores and logged e044 mAP@R: {'PASS' if not bad else 'FAIL ' + str(bad[:4])}", "",
         "| reading | PDSTC D | PDSTC + Q10 | PDSTC + Q40 | Δ Q10 − D (PDSTC) | Δ Q40 − D (PDSTC) | Δ Q10 − D (base) | Δ Q40 − D (base) | PDSTC + Q10 − base D | PDSTC D − base D |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def vals(T, m, k):
        v = [T[m][s].get(k) for s in SEEDS]
        return v if all(x is not None for x in v) else None

    def dl(A, ma, Bt, mb, k):
        a, b = vals(A, ma, k), vals(Bt, mb, k)
        if a is None or b is None:
            return None, "—"
        d = [x - y for x, y in zip(a, b)]; sg = np.sign(np.mean(d))
        return d, f"{np.mean(d):+.4f} ({sum(np.sign(x) == sg for x in d)}/3)"

    mean = lambda v: f"{np.mean(v):.4f}" if v else "—"
    for k in KEYS:
        L.append(f"| {k} | {mean(vals(P, 'D', k))} | {mean(vals(P, 'Q10', k))} | {mean(vals(P, 'Q40', k))} | {dl(P, 'Q10', P, 'D', k)[1]} | "
                 f"{dl(P, 'Q40', P, 'D', k)[1]} | {dl(B, 'Q10', B, 'D', k)[1]} | {dl(B, 'Q40', B, 'D', k)[1]} | {dl(P, 'Q10', B, 'D', k)[1]} | "
                 f"{dl(P, 'D', B, 'D', k)[1]} |")
    L += ["", "Per seed, PDSTC D → Q10:", "", "| seed | mAP@R | S4 | unique | slot cos | R primary / other / action / scene, D | same, Q10 |", "|---|---|---|---|---|---|---|"]
    f = lambda x: "—" if x is None else f"{x:.3f}"
    for s in SEEDS:
        d, q = P["D"][s], P["Q10"][s]
        L.append(f"| {s} | {f(d.get('mAP'))} → {f(q.get('mAP'))} | {f(d.get('S4'))} → {f(q.get('S4'))} | {f(d.get('unique'))} → {f(q.get('unique'))} | "
                 f"{f(d.get('cos'))} → {f(q.get('cos'))} | {' / '.join(f(d.get('R_' + a)) for a in AX)} | {' / '.join(f(q.get('R_' + a)) for a in AX)} |")
    # pre-registered reading (Q10 primary)
    dS, _ = dl(P, "Q10", P, "D", "S4"); dM, _ = dl(P, "Q10", P, "D", "mAP"); dU, _ = dl(P, "Q10", P, "D", "unique"); dC, _ = dl(P, "Q10", P, "D", "cos")
    dR = {a: dl(P, "Q10", P, "D", f"R_{a}")[0] for a in AX}
    if None in (dS, dM, dU, dC) or any(v is None for v in dR.values()):
        L += ["", "Reading (Q10): INCOMPLETE — a reading is missing."]
    else:
        items = {"S4 > 0 on mean and >= 2/3 seeds": np.mean(dS) > 0 and sum(x > 0 for x in dS) >= 2,
                 "mAP@R >= -.008": np.mean(dM) >= -0.008, "unique >= -.05": np.mean(dU) >= -0.05, "slot cos <= +.05": np.mean(dC) <= 0.05}
        items.update({f"R {a} >= -.09": np.mean(dR[a]) >= -0.09 for a in AX})
        failed = [k for k, v in items.items() if not v]
        L += ["", f"Reading (Q10, PDQ items applied descriptively): {'ADDS ON TOP' if not failed else 'does NOT add on top — failed: ' + '; '.join(failed)}"]
        L += ["  " + "; ".join(f"{k}: {'✓' if v else '✗'}" for k, v in items.items())]
    print("\n".join(L))
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
