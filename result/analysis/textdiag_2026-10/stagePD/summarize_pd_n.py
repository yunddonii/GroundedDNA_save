"""Stage PD addendum N summary (declared before the endpoint results): A = codon -> word decoding of the deployed codes (text model vs
matched text-OFF); C = axis-permutation control (K64apG0P, captions cyclically shifted over the slots: slot 1 <- secondary object, slot 2 <-
activity, slot 3 <- scene, slot 4 <- primary object). Readings exactly as in PREREGISTRATION addendum N. Writes summary_pd_n.json and
SUMMARY_N.md. Descriptive, n = 3, no test."""
import csv, glob, json, os
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stagePD"); O = os.path.join(HERE, "n")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
SEEDS = (42, 43, 44); AXN = ["primary", "secondary", "activity", "scene"]
OBJ = {"coco": [0, 1], "nus": [0]}; T = {"coco": 0.18, "nus": 0.15}
A_GROUPS = [("coco", "N44", "S2cK64apG0_N44", "e044", "S2cK64G0OFF_N44", "e044", True),
            ("nus", "N9", "S2cK64apG0_N9", "e009", "S2cK64G0OFF_N9", "e009", True),
            ("nus", "N14", "S2cK64apG0_N14", "e014", "S2cK64G0OFF_N14", "e014", False),
            ("coco", "N39", "S2cK64apG0_N39", "e039", "S2cK64G0OFF_N44", "e039", False)]
C_GROUPS = [("coco", "S2cK64apG0P_N44", "S2cK64apG0_N44", "e044"), ("nus", "S2cK64apG0P_N9", "S2cK64apG0_N9", "e009")]


def jl(p):
    return json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def runname(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def load_runs():
    runs = {}
    for line in open(B):
        p = line.split()
        if len(p) == 4:
            runs.setdefault((p[0], p[1]), {})[int(p[2])] = p[3]
    return runs


def f3(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.3f}"


def main():
    runs = load_runs(); out = {"A": {}, "C": {}}
    L = ["# Stage PD addendum N: plan step 2 (codon → word decoding) and the axis-permutation control", "",
         "Deployed codes. Seeds 42 / 43 / 44. Descriptive, n = 3, no test.", "",
         "## A. Codon → caption-word decoding (concept mAP on held-out rows; codon level unless stated)", "",
         "| dataset | length | object-axis own-slot: text / OFF / Δ per seed | A1 (Δ ≥ .010) | own-slot advantage text per seed | Δ advantage per seed | A2 | reading |",
         "|---|---|---|---|---|---|---|---|"]
    for ds, ln, arm, ea, off, eo, primary in A_GROUPS:
        Dt = {s: jl(os.path.join(O, "decoding", runname(runs[(ds, arm)][s]) + f"__{ea}.json")) for s in SEEDS if s in runs.get((ds, arm), {})}
        Do = {s: jl(os.path.join(O, "decoding", runname(runs[(ds, off)][s]) + f"__{eo}.json")) for s in SEEDS if s in runs.get((ds, off), {})}
        ss = [s for s in SEEDS if Dt.get(s) and Do.get(s)]
        if not ss:
            continue
        own = lambda d, lev="codon": float(np.mean([d[lev]["own_slot"][j] for j in OBJ[ds]]))
        adv = lambda d, lev="codon": float(np.mean([d[lev]["own_slot_advantage"][j] for j in OBJ[ds]]))
        ot, oo = [own(Dt[s]) for s in ss], [own(Do[s]) for s in ss]
        d1 = [a - b for a, b in zip(ot, oo)]
        at, ao = [adv(Dt[s]) for s in ss], [adv(Do[s]) for s in ss]
        d2 = [a - b for a, b in zip(at, ao)]
        a1 = sum(x >= 0.010 for x in d1); a2 = sum(x > 0 for x in at) == len(ss) and sum(x >= 0.010 for x in d2) == len(ss)
        rd = ("(a) step 2 passes" if a1 == len(ss) and a2 else "(b) axis placement without more readable content" if a2 else "(c) step 2 fails")
        out["A"][f"{ds} {ln}"] = {"own_text": ot, "own_off": oo, "delta_own": d1, "adv_text": at, "adv_off": ao, "delta_adv": d2,
                                  "A1_pass": a1, "A2_pass": bool(a2), "reading": rd, "primary_reading": primary,
                                  "scene": {"own_text": [Dt[s]["codon"]["own_slot"][3] for s in ss], "own_off": [Do[s]["codon"]["own_slot"][3] for s in ss],
                                            "adv_text": [Dt[s]["codon"]["own_slot_advantage"][3] for s in ss], "adv_off": [Do[s]["codon"]["own_slot_advantage"][3] for s in ss]},
                                  "codeword": {"delta_own": [own(Dt[s], "codeword") - own(Do[s], "codeword") for s in ss],
                                               "delta_adv": [adv(Dt[s], "codeword") - adv(Do[s], "codeword") for s in ss]},
                                  "D_text_mean": np.mean([Dt[s]["codon"]["D_slot_by_axis"] for s in ss], 0).round(4).tolist(),
                                  "D_off_mean": np.mean([Do[s]["codon"]["D_slot_by_axis"] for s in ss], 0).round(4).tolist(),
                                  "floor_text_mean": np.mean([Dt[s]["codon"]["D_shuffled"] for s in ss], 0).round(4).tolist()}
        L.append(f"| {ds} | {ln}{' (pre-registered)' if primary else ' (reported)'} | " + "; ".join(f"{a:.3f}/{b:.3f}/{c:+.3f}" for a, b, c in zip(ot, oo, d1))
                 + f" | {a1}/{len(ss)} | {' / '.join(f'{x:+.3f}' for x in at)} | {' / '.join(f'{x:+.3f}' for x in d2)} | {'pass' if a2 else 'fail'} | {rd} |")
    L += ["", "Decoding matrices (codon, seed means; rows = slots 1–4, columns = primary / secondary / activity / scene):", ""]
    for k, v in out["A"].items():
        L.append(f"- {k} text: " + " | ".join(" ".join(f"{x:.3f}" for x in r) for r in v["D_text_mean"]))
        L.append(f"- {k} OFF:  " + " | ".join(" ".join(f"{x:.3f}" for x in r) for r in v["D_off_mean"]))
        L.append(f"- {k} shuffled floor (text): " + " | ".join(" ".join(f"{x:.3f}" for x in r) for r in v["floor_text_mean"]))
        L.append(f"- {k} scene axis own-slot text/OFF: " + "; ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(v['scene']['own_text'], v['scene']['own_off']))
                 + f"; codeword-level Δ own (object): {' / '.join(f'{x:+.3f}' for x in v['codeword']['delta_own'])}")
    # C
    L += ["", "## C. Axis-permutation control (codon-level slot × axis R; slot 4 now receives the primary-object caption, slot 3 the scene caption)", "",
          "| dataset | R[slot 4, primary] permuted | R[slot 1, primary] permuted | R[slot 1, primary] unpermuted | FOLLOWS / STAYS | scene: R[slot 3] vs R[slot 4] permuted | mAP@R permuted vs unpermuted |",
          "|---|---|---|---|---|---|---|"]
    for ds, parm, uarm, e in C_GROUPS:
        P = {s: jl(os.path.join(O, "matrix", runname(runs[(ds, parm)][s]) + f"__{e}.json")) for s in SEEDS if s in runs.get((ds, parm), {})}
        U = {s: jl(os.path.join(O, "matrix", runname(runs[(ds, uarm)][s]) + f"__{e}.json")) for s in SEEDS if s in runs.get((ds, uarm), {})}
        ss = [s for s in SEEDS if P.get(s)]
        if not ss:
            continue
        Rm = lambda d: np.array(d["codon"]["lexical"]["matrix"]["R_slot_by_axis"], dtype=float)
        p40 = [Rm(P[s])[3, 0] for s in ss]; p10 = [Rm(P[s])[0, 0] for s in ss]
        u10 = [Rm(U[s])[0, 0] for s in ss if U.get(s)]
        p33 = [Rm(P[s])[2, 3] for s in ss]; p43 = [Rm(P[s])[3, 3] for s in ss]
        follows = sum(x >= T[ds] for x in p40) == len(ss) and all(a > b for a, b in zip(p40, p10))
        stays = sum(x >= T[ds] for x in p10) >= 2 and sum(x < T[ds] for x in p40) >= 2
        verdict = "FOLLOWS" if follows else ("STAYS" if stays else "PARTIAL")
        scene_follow = all(a > b for a, b in zip(p33, p43))

        def mapr(arm):
            vals = []
            for s in SEEDS:
                rd = runs.get((ds, arm), {}).get(s)
                if rd:
                    rr = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if r.get("eval_mAP_at_R", "")]
                    vals.append(float(rr[-1]["eval_mAP_at_R"]))
            return vals
        mp, mu = mapr(parm), mapr(uarm)
        diag_ok = all(P[s]["codon"]["lexical"]["matrix"]["diagonal_equals_A3_R"] for s in ss)
        out["C"][ds] = {"R_slot4_primary": p40, "R_slot1_primary": p10, "R_slot1_primary_unpermuted": u10, "verdict": verdict,
                        "scene_slot3": p33, "scene_slot4": p43, "scene_follows": scene_follow, "mAP_perm": mp, "mAP_unperm": mu,
                        "matrix_perm_mean": np.mean([Rm(P[s]) for s in ss], 0).round(4).tolist(),
                        "matrix_unperm_mean": np.mean([Rm(U[s]) for s in ss if U.get(s)], 0).round(4).tolist() if u10 else None,
                        "diagonal_check": diag_ok}
        L.append(f"| {ds} | {' / '.join(f'{x:+.3f}' for x in p40)} | {' / '.join(f'{x:+.3f}' for x in p10)} | {' / '.join(f'{x:+.3f}' for x in u10)} | "
                 f"**{verdict}** | {' / '.join(f'{a:+.3f}>{b:+.3f}' for a, b in zip(p33, p43))} ({'follows' if scene_follow else 'no'}) | "
                 f"{np.mean(mp):.4f} vs {np.mean(mu):.4f} |")
    L += ["", "Slot × axis matrices (codon R, seed means; rows = slots 1–4, columns = primary / secondary / activity / scene):", ""]
    for ds, v in out["C"].items():
        L.append(f"- {ds} permuted:   " + " | ".join(" ".join(f"{x:+.3f}" for x in r) for r in v["matrix_perm_mean"]))
        if v["matrix_unperm_mean"]:
            L.append(f"- {ds} unpermuted: " + " | ".join(" ".join(f"{x:+.3f}" for x in r) for r in v["matrix_unperm_mean"]))
    # decoding of the permuted finals and epoch curves
    L += ["", "Decoding of the permuted finals (codon; best slot per axis, 1-based; own-slot D under the SUPERVISED map slot4←primary, slot1←secondary, slot2←activity, slot3←scene):", ""]
    sup = {0: 3, 1: 0, 2: 1, 3: 2}
    for ds, parm, uarm, e in C_GROUPS:
        for s in SEEDS:
            rd = runs.get((ds, parm), {}).get(s)
            d = jl(os.path.join(O, "decoding", runname(rd) + f"__{e}.json")) if rd else None
            if d:
                D = np.array(d["codon"]["D_slot_by_axis"])
                L.append(f"- {ds} s{s}: best slot per axis {[b + 1 for b in d['codon']['best_slot_per_axis']]}; D[supervised slot] "
                         + ", ".join(f"{AXN[j]} {D[sup[j], j]:.3f} (slot 1: {D[0, j]:.3f})" for j in range(4)))
    L += ["", "Epoch curves of the permuted runs (seed means): R[slot 4, primary] / R[slot 1, primary] / R[slot 3, scene] / R[slot 4, scene]", ""]
    for ds, parm, uarm, e in C_GROUPS:
        rd0 = list(runs.get((ds, parm), {}).values())
        if not rd0:
            continue
        eps = sorted(os.path.basename(x) for x in glob.glob(os.path.join(rd0[0], "epoch_ckpt", "e[0-9][0-9][0-9]")))
        row = []
        for ep in eps:
            M = [jl(os.path.join(O, "matrix", runname(rd) + f"__{ep}.json")) for rd in runs[(ds, parm)].values()]
            M = [np.array(m["codon"]["lexical"]["matrix"]["R_slot_by_axis"], dtype=float) for m in M if m]
            if M:
                mm = np.mean(M, 0); row.append(f"{ep}: {mm[3, 0]:+.2f}/{mm[0, 0]:+.2f}/{mm[2, 3]:+.2f}/{mm[3, 3]:+.2f}")
        L.append(f"- {ds}: " + "; ".join(row))
    json.dump(out, open(os.path.join(HERE, "summary_pd_n.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_N.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
