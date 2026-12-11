"""(2026-11-19, PREREGISTRATION_R5_TXDS.md 5.6; supervision audit_TXDS_launch item 4) TXD / TXS tables, seed 42: for each dataset x axis,
E1 (p_d_given_share at distance 0), precision (p_share_given_d at distance 0), decoding AP, coverage, U1 for CURRENT, TXD, TXS; dataset rows
mAP@R, U/N, P(collision | no shared label), K -> RAW -> BIOG unique codes and the codon-stage share of lost uniques; then the pre-registered
5.6 condition (TXS vs TXD, plus decoding vs CURRENT). Values come from out/<ARM>/compare.json (the checked compare); the E1 / precision of
each arm are cross-checked against its declared near JSON. No model forward. Writes out/TXDS/TABLE12_TXDS.md + .json once."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
G = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene")
NEAR = {"CURRENT": os.path.join(TD, "stageV7", "out_v4", "CURRENT", "near"), "TXD": os.path.join(HERE, "out", "TXD", "near"),
        "TXS": os.path.join(HERE, "out", "TXS", "near")}


def arm_view(C, arm, g):
    r = C[arm]["readings"][g]; R = r[arm]; cs = r["collision_stages"][arm]; cs = cs.get("42", cs)
    return R, cs


def cur_view(C, g):
    r = C["TXD"]["readings"][g]; R = r["CURRENT"]["42"]; cs = r["collision_stages"]["CURRENT"]["42"]
    rs = C["TXS"]["readings"][g]["CURRENT"]["42"]
    assert json.dumps(R, sort_keys=True) == json.dumps(rs, sort_keys=True), f"{g}: CURRENT differs between the two compares"
    return R, cs


def cell(R, i):
    n = R["near"][str(i)]; b = n["bd"]["0"]
    return {"E1": n["E1"], "prec": b["p_share_given_d"], "U1": n["U1"], "dec": R["dec"]["AP"][i], "cov": R["dec"]["cov"][i]}


def near_check(arm, g, R):
    d = json.load(open(os.path.join(NEAR[arm], f"{g}_s42.json")))["per_axis"]
    for i, k in enumerate(d):
        b = d[k]["all_pairs"]["by_distance"]["0"]
        assert abs(b["p_d_given_share"] - R["near"][str(i)]["E1"]) < 1e-9 and abs(b["p_share_given_d"] - R["near"][str(i)]["bd"]["0"]["p_share_given_d"]) < 1e-9, (arm, g, i)


def stage(cs):
    lost = cs["N"] - cs["BIOG"]["U"]
    return cs["K"]["U"], cs["RAW"]["U"], cs["BIOG"]["U"], ((cs["K"]["U"] - cs["RAW"]["U"]) / lost if lost > 0 else None)


def main():
    od = os.path.join(HERE, "out", "TXDS"); os.makedirs(od, exist_ok=True)
    mp = os.path.join(od, "TABLE12_TXDS.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    C = {a: json.load(open(os.path.join(HERE, "out", a, "compare.json"))) for a in ("TXD", "TXS")}
    L = ["# TXD / TXS vs CURRENT, seed 42 (PREREGISTRATION_R5_TXDS.md 5.6; one seed, validation rows, not a test)", "",
         "E1 = P(same codon | shared element), precision = P(shared element | same codon), U1 = P(same codon | no shared element): held-out "
         "element pairs (Flickr incl. non-training caption-file rows, 2,000). Decoding: held-out rows (Flickr 500). Collisions and K / RAW / BIOG: "
         "opt_train DB. CURRENT -> TXD = input change + validity rule; TXD -> TXS = target + candidate-mask change (not attraction alone).", "",
         "| dataset | axis | E1 CUR / TXD / TXS | precision CUR / TXD / TXS | U1 CUR / TXD / TXS | decoding AP CUR / TXD / TXS | coverage CUR / TXD / TXS |",
         "|---|---|---|---|---|---|---|"]
    J = {"cells": {}, "datasets": {}, "rule": {}}
    for g in G:
        Rc, csc = cur_view(C, g); Rd, csd = arm_view(C, "TXD", g); Rs, css = arm_view(C, "TXS", g)
        near_check("TXD", g, Rd); near_check("TXS", g, Rs); near_check("CURRENT", g, Rc)
        J["cells"][g] = []
        for i in range(4):
            c, d, s = cell(Rc, i), cell(Rd, i), cell(Rs, i); J["cells"][g].append({"CURRENT": c, "TXD": d, "TXS": s})
            f = lambda k, p=3: f"{c[k]:.{p}f} / {d[k]:.{p}f} / {s[k]:.{p}f}"
            L.append(f"| {g} | {AXN[i]} | {f('E1')} | {f('prec')} | {c['U1']:.4f} / {d['U1']:.4f} / {s['U1']:.4f} | {f('dec')} | {f('cov')} |")
        J["datasets"][g] = {a: {"mAP": R["mAP"], "U_over_N": R["coll"]["U_over_N"], "nolabel": R["coll"]["unrelated_pair_collision"], "S4": R["S4"],
                                "K_RAW_BIOG_share": stage(cs)} for a, R, cs in (("CURRENT", Rc, csc), ("TXD", Rd, csd), ("TXS", Rs, css))}
    L += ["", "## Differences per cell: TXD − CURRENT | TXS − CURRENT | TXS − TXD", "",
          "| dataset | axis | E1 | precision | U1 | decoding AP | coverage |", "|---|---|---|---|---|---|---|"]
    for g in G:
        for i, x in enumerate(J["cells"][g]):
            c, d, s = x["CURRENT"], x["TXD"], x["TXS"]
            f = lambda k, p=3: f"{d[k] - c[k]:+.{p}f} \\| {s[k] - c[k]:+.{p}f} \\| {s[k] - d[k]:+.{p}f}"
            L.append(f"| {g} | {AXN[i]} | {f('E1')} | {f('prec')} | {f('U1', 4)} | {f('dec')} | {f('cov')} |")
    L += ["", "| dataset | arm | mAP@R | U/N | P(collision \\| no shared label) | S4 | K -> RAW -> BIOG (codon-stage share of lost) |", "|---|---|---|---|---|---|---|"]
    for g in G:
        for a in ("CURRENT", "TXD", "TXS"):
            x = J["datasets"][g][a]; k, r, b, sh = x["K_RAW_BIOG_share"]
            L.append(f"| {g} | {a} | {x['mAP']:.4f} | {x['U_over_N']:.4f} | {x['nolabel']:.3e} | {x['S4']:.3f} | {k} -> {r} -> {b} ({sh:.3f}) |")
    n_ok = 0
    L += ["", "## Pre-registered 5.6 condition (TXS seed 43 / 44 candidacy; the reference screen verdicts are separate)", "",
          "| dataset | precision up vs TXD (of 4) | E1 not down vs TXD (of 4) | mean dec AP ≥ TXD − .01 | no-label ≤ TXD | mean dec AP ≥ CURRENT − .01 | all |",
          "|---|---|---|---|---|---|---|"]
    for g in G:
        cl = J["cells"][g]; md = lambda a: sum(x[a]["dec"] for x in cl) / 4
        r = {"prec_up": sum(x["TXS"]["prec"] > x["TXD"]["prec"] for x in cl), "E1_not_down": sum(x["TXS"]["E1"] >= x["TXD"]["E1"] for x in cl),
             "dec_vs_TXD": md("TXS") >= md("TXD") - 0.01, "nolabel": J["datasets"][g]["TXS"]["nolabel"] <= J["datasets"][g]["TXD"]["nolabel"],
             "dec_vs_CUR": md("TXS") >= md("CURRENT") - 0.01, "mean_dec": [md("CURRENT"), md("TXD"), md("TXS")]}
        r["all"] = r["prec_up"] >= 3 and r["E1_not_down"] >= 3 and r["dec_vs_TXD"] and r["nolabel"] and r["dec_vs_CUR"]; n_ok += r["all"]; J["rule"][g] = r
        L.append(f"| {g} | {r['prec_up']} | {r['E1_not_down']} | {r['dec_vs_TXD']} ({r['mean_dec'][1]:.4f} → {r['mean_dec'][2]:.4f}) | {r['nolabel']} | "
                 f"{r['dec_vs_CUR']} (CUR {r['mean_dec'][0]:.4f}) | {r['all']} |")
    J["datasets_meeting"] = n_ok
    L += ["", f"- datasets meeting every 5.6 item: {n_ok} / 3 (needs >= 2) -> {'TXS is a seed 43 / 44 candidate (supervision review)' if n_ok >= 2 else 'TXS is NOT a seed 43 / 44 candidate'}.",
          "- mAP falls larger than .02 against CURRENT are reported with their size (5.6); TXD never expands."]
    json.dump(J, open(jp, "w"), indent=1); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
