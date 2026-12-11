"""(2026-11-19, supervision audit_CIR_launch item 2; PREREGISTRATION_R4_CIR.md 4.5 / 4.6) 12 dataset x axis table, CIR vs CURRENT s42 (and RLA s42
for reference): E1 = p_d_given_share at distance 0, precision = p_share_given_d at distance 0 (declared near JSONs, all pairs), decoding AP /
coverage (compare.json). Cross-check: E1 read from the near JSON must equal compare.json's E1. Then the pre-registered 4.6 rule. No model
forward. Writes out/CIR/TABLE12_CIR.md + .json once."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
G = ("coco_T10W15", "nus_base", "flickr25k_base"); AX = ("C_primary_object", None, "C_action", "C_scene_type"); AXN = ("primary", "slot 2", "action", "scene")
NEAR = {"CIR": os.path.join(HERE, "out", "CIR", "near"), "RLA": os.path.join(HERE, "out", "RLA", "near"), "CURRENT": os.path.join(TD, "stageV7", "out_v4", "CURRENT", "near")}


def near(arm, g):
    d = json.load(open(os.path.join(NEAR[arm], f"{g}_s42.json")))["per_axis"]; keys = list(d)
    assert len(keys) == 4, keys
    out = []
    for k in keys:
        b = d[k]["all_pairs"]["by_distance"]["0"]; out.append((b["p_d_given_share"], b["p_share_given_d"]))
    return keys, out


def main():
    mp = os.path.join(HERE, "out", "CIR", "TABLE12_CIR.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    C = json.load(open(os.path.join(HERE, "out", "CIR", "compare.json")))["readings"]
    L = ["# CIR vs CURRENT (seed 42): E1, precision, decoding per dataset x axis (audit item 2; one seed, validation rows, not a test)", "",
         "E1 = P(same codon | shared element), precision = P(shared element | same codon), both at codon distance 0 over all held-out element pairs "
         "(near JSON); decoding AP / coverage from compare.json. RLA s42 shown for reference (position + similarity change, not RLA plus a term).", "",
         "| dataset | axis | E1 CURRENT → CIR (RLA) | precision CURRENT → CIR (RLA) | decoding AP CURRENT → CIR | coverage CURRENT → CIR |", "|---|---|---|---|---|---|"]
    J = {}; rule = {}
    for g in G:
        keys, cur = near("CURRENT", g); _, cir = near("CIR", g); _, rla = near("RLA", g)
        Rc, Rr = C[g]["CURRENT"]["42"], C[g]["CIR"]
        e_up = p_ok = 0; J[g] = []
        for i in range(4):
            for arm_near, arm_cmp in ((cur, Rc), (cir, Rr)):
                assert abs(arm_near[i][0] - arm_cmp["near"][str(i)]["E1"]) < 1e-9 and abs(arm_near[i][1] - arm_cmp["near"][str(i)]["bd"]["0"]["p_share_given_d"]) < 1e-9, (g, i)
            row = {"axis": keys[i], "E1": [cur[i][0], cir[i][0], rla[i][0]], "precision": [cur[i][1], cir[i][1], rla[i][1]],
                   "decAP": [Rc["dec"]["AP"][i], Rr["dec"]["AP"][i]], "cov": [Rc["dec"]["cov"][i], Rr["dec"]["cov"][i]]}
            J[g].append(row); e_up += cir[i][0] > cur[i][0]; p_ok += cir[i][1] >= cur[i][1]
            L.append(f"| {g} | {AXN[i]} | {cur[i][0]:.3f} → {cir[i][0]:.3f} ({rla[i][0]:.3f}) | {cur[i][1]:.3f} → {cir[i][1]:.3f} ({rla[i][1]:.3f}) | "
                     f"{row['decAP'][0]:.3f} → {row['decAP'][1]:.3f} | {row['cov'][0]:.3f} → {row['cov'][1]:.3f} |")
        dec_ok = sum(Rr["dec"]["AP"]) / 4 >= sum(Rc["dec"]["AP"]) / 4 - 0.01
        col_ok = Rr["coll"]["unrelated_pair_collision"] <= Rc["coll"]["unrelated_pair_collision"]
        rule[g] = {"E1_up_axes": e_up, "precision_not_down_axes": p_ok, "mean_decAP_ok": dec_ok, "nolabel_collision_ok": col_ok,
                   "all4": e_up >= 3 and p_ok >= 3 and dec_ok and col_ok,
                   "mean_decAP": [sum(Rc["dec"]["AP"]) / 4, sum(Rr["dec"]["AP"]) / 4], "mAP": [Rc["mAP"], Rr["mAP"]]}
    both_down = sum(1 for g in G for r in J[g] if r["E1"][1] < r["E1"][0] and r["precision"][1] < r["precision"][0])
    n_ok = sum(rule[g]["all4"] for g in G)
    L += ["", "## Pre-registered 4.6 rule (seed 43 / 44 candidacy; the screen verdict is unchanged)", "",
          "| dataset | E1 up (of 4) | precision not down (of 4) | mean decoding AP ≥ CURRENT − .01 | no-label collision ≤ CURRENT | all four | mAP CURRENT → CIR |", "|---|---|---|---|---|---|---|"]
    for g in G:
        r = rule[g]
        L.append(f"| {g} | {r['E1_up_axes']} | {r['precision_not_down_axes']} | {r['mean_decAP_ok']} ({r['mean_decAP'][0]:.3f} → {r['mean_decAP'][1]:.3f}) | "
                 f"{r['nolabel_collision_ok']} | {r['all4']} | {r['mAP'][0]:.4f} → {r['mAP'][1]:.4f} |")
    L += ["", f"- datasets meeting all four: {n_ok} / 3 (candidate needs >= 2); E1 and precision both down on {both_down} / 12 cells (no-expansion rule: >= 7).",
          f"- 4.6 outcome: {'reproduction candidate (goes to supervision review)' if n_ok >= 2 else 'NOT a reproduction candidate'}"
          + ("" if both_down < 7 else "; clear semantic worsening")]
    json.dump({"cells": J, "rule": rule, "both_down": both_down, "datasets_all4": n_ok}, open(jp, "w"), indent=1)
    open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
