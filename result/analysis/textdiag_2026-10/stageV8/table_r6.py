"""(2026-11-19, PREREGISTRATION_R6_NULL.md 6.3 + Amendment 1) NUL / NULG tables, seed 42: per dataset x axis E1 / precision / U1 / decoding
AP / coverage for CURRENT, NUL, NULG and the differences NUL-CUR | NULG-CUR | NULG-NUL; dataset rows (mAP, U/N, no-label proxy, S4,
K -> RAW -> BIOG + codon-stage share); deployment null diagnostics (out/<ARM>_nullstats, CURRENT baseline); the axis guard (renormalised
local share down vs CURRENT together with decoding AP or coverage down); the 6.3 candidacy rules. Values from out/<ARM>/compare.json
(checked compares), E1 / precision cross-checked to the near JSONs. No model forward. Writes out/R6/TABLE_R6.md + .json once."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
G = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene"); ARMS = ("NUL", "NULG")
NEAR = {"CURRENT": os.path.join(TD, "stageV7", "out_v4", "CURRENT", "near"), "NUL": os.path.join(HERE, "out", "NUL", "near"),
        "NULG": os.path.join(HERE, "out", "NULG", "near")}


def cell(R, i):
    n = R["near"][str(i)]
    return {"E1": n["E1"], "prec": n["bd"]["0"]["p_share_given_d"], "U1": n["U1"], "dec": R["dec"]["AP"][i], "cov": R["dec"]["cov"][i]}


def near_check(arm, g, R):
    d = json.load(open(os.path.join(NEAR[arm], f"{g}_s42.json")))["per_axis"]
    for i, k in enumerate(d):
        b = d[k]["all_pairs"]["by_distance"]["0"]
        assert abs(b["p_d_given_share"] - R["near"][str(i)]["E1"]) < 1e-9 and abs(b["p_share_given_d"] - R["near"][str(i)]["bd"]["0"]["p_share_given_d"]) < 1e-9, (arm, g, i)


def stage(cs):
    lost = cs["N"] - cs["BIOG"]["U"]
    return cs["K"]["U"], cs["RAW"]["U"], cs["BIOG"]["U"], ((cs["K"]["U"] - cs["RAW"]["U"]) / lost if lost > 0 else None)


def ns(arm, g):
    return json.load(open(os.path.join(HERE, "out", f"{arm}_nullstats", f"{g}.json")))


def main():
    od = os.path.join(HERE, "out", "R6"); os.makedirs(od, exist_ok=True)
    mp = os.path.join(od, "TABLE_R6.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    C = {a: json.load(open(os.path.join(HERE, "out", a, "compare.json")))["readings"] for a in ARMS}
    J = {"cells": {}, "datasets": {}, "null": {}, "guard": {}, "rule": {}}
    L = ["# NUL / NULG vs CURRENT, seed 42 (PREREGISTRATION_R6_NULL.md 6.3; one seed, validation rows, not a test)", "",
         "E1 / precision / U1: held-out element pairs (Flickr 2,000 rows incl. non-training caption-file rows). Decoding: held-out rows. "
         "Collisions and K / RAW / BIOG: opt_train DB. Null diagnostics: caption-free deployment forward on the held-out rows (null_stats.py). "
         "NULG - NUL reaches the locals through shared gradients (not a global-only effect).", "",
         "| dataset | axis | E1 CUR / NUL / NULG | precision CUR / NUL / NULG | U1 CUR / NUL / NULG | decoding AP CUR / NUL / NULG | coverage CUR / NUL / NULG |",
         "|---|---|---|---|---|---|---|"]
    for g in G:
        Rc = C["NUL"][g]["CURRENT"]["42"]
        assert json.dumps(Rc, sort_keys=True) == json.dumps(C["NULG"][g]["CURRENT"]["42"], sort_keys=True), g
        R = {"CURRENT": Rc, "NUL": C["NUL"][g]["NUL"], "NULG": C["NULG"][g]["NULG"]}
        cs = {"CURRENT": C["NUL"][g]["collision_stages"]["CURRENT"]["42"]}
        for a in ARMS:
            x = C[a][g]["collision_stages"][a]; cs[a] = x.get("42", x)
        for a in R:
            near_check(a, g, R[a])
        J["cells"][g] = [{a: cell(R[a], i) for a in R} for i in range(4)]
        for i, x in enumerate(J["cells"][g]):
            f = lambda k, p=3: " / ".join(f"{x[a][k]:.{p}f}" for a in ("CURRENT", "NUL", "NULG"))
            L.append(f"| {g} | {AXN[i]} | {f('E1')} | {f('prec')} | {f('U1', 4)} | {f('dec')} | {f('cov')} |")
        J["datasets"][g] = {a: {"mAP": R[a]["mAP"], "U_over_N": R[a]["coll"]["U_over_N"], "nolabel": R[a]["coll"]["unrelated_pair_collision"],
                                "S4": R[a]["S4"], "K_RAW_BIOG_share": stage(cs[a])} for a in R}
        cn = ns("CURRENT", g); J["null"][g] = {"CURRENT": cn, **{a: ns(a, g) for a in ARMS}}
    L += ["", "## Differences per cell: NUL − CUR | NULG − CUR | NULG − NUL", "", "| dataset | axis | E1 | precision | U1 | decoding AP | coverage |", "|---|---|---|---|---|---|---|"]
    for g in G:
        for i, x in enumerate(J["cells"][g]):
            c, n, s = x["CURRENT"], x["NUL"], x["NULG"]
            f = lambda k, p=3: f"{n[k] - c[k]:+.{p}f} \\| {s[k] - c[k]:+.{p}f} \\| {s[k] - n[k]:+.{p}f}"
            L.append(f"| {g} | {AXN[i]} | {f('E1')} | {f('prec')} | {f('U1', 4)} | {f('dec')} | {f('cov')} |")
    L += ["", "| dataset | arm | mAP@R | U/N | P(collision \\| no shared label) | S4 | K -> RAW -> BIOG (codon-stage share of lost) |", "|---|---|---|---|---|---|---|"]
    for g in G:
        for a in ("CURRENT", "NUL", "NULG"):
            x = J["datasets"][g][a]; k, r, b, sh = x["K_RAW_BIOG_share"]
            L.append(f"| {g} | {a} | {x['mAP']:.4f} | {x['U_over_N']:.4f} | {x['nolabel']:.3e} | {x['S4']:.3f} | {k} -> {r} -> {b} ({sh:.3f}) |")
    L += ["", "## Deployment null diagnostics (null_stats.py; CURRENT = baseline mode, local-4 total; arms = local-4 + null total)", "",
          "| dataset | arm | mechanism | null mean / median / q10 / q90 | images > .01 | near-empty local (<1e-3) | share of total per axis | renormalised over locals | NULG w |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g in G:
        for a in ("CURRENT", "NUL", "NULG"):
            d = J["null"][g][a]; s = d["null_share"]
            L.append(f"| {g} | {a} | {d['mechanism'].split(' ')[0] if a != 'CURRENT' else 'baseline'} | {s['mean']:.3f} / {s['median']:.3f} / {s['q10']:.3f} / {s['q90']:.3f} | "
                     f"{s['frac_images_gt_0.01']:.2f} | {d['near_empty_local_rate']:.3f} | {' / '.join(f'{v:.3f}' for v in d['local_share_of_total_per_axis'])} | "
                     f"{' / '.join(f'{v:.3f}' for v in d['local_share_renormalised_per_axis'])} | {d.get('null_global_weight_mean', '—') if a == 'NULG' else '—'} |")
    # axis guard: renormalised local share down vs CURRENT together with decoding AP or coverage down
    L += ["", "## Axis guard (renormalised local share down vs CURRENT AND decoding AP or coverage down vs CURRENT)", ""]
    for a in ARMS:
        for g in G:
            hit = []
            for i in range(4):
                sh_d = J["null"][g][a]["local_share_renormalised_per_axis"][i] - J["null"][g]["CURRENT"]["local_share_renormalised_per_axis"][i]
                c, x = J["cells"][g][i]["CURRENT"], J["cells"][g][i][a]
                if sh_d < 0 and (x["dec"] < c["dec"] or x["cov"] < c["cov"]):
                    hit.append(f"{AXN[i]} (share {sh_d:+.3f}, dec {x['dec'] - c['dec']:+.3f}, cov {x['cov'] - c['cov']:+.3f})")
            J["guard"].setdefault(a, {})[g] = hit
            L.append(f"- {a} {g}: " + ("; ".join(hit) if hit else "none"))

    def vs(arm, ref, g):
        cl = J["cells"][g]; md = lambda a: sum(x[a]["dec"] for x in cl) / 4
        d = J["datasets"][g]; nul = J["null"][g][arm]
        return {"prec_up": sum(x[arm]["prec"] > x[ref]["prec"] for x in cl), "E1_not_down": sum(x[arm]["E1"] >= x[ref]["E1"] for x in cl),
                "dec_ok": md(arm) >= md(ref) - 0.01, "nolabel_ok": d[arm]["nolabel"] <= d[ref]["nolabel"], "mAP_ok": d[arm]["mAP"] >= d[ref]["mAP"],
                "mech_ok": nul["mechanism"] == "active", "mean_dec": [md(ref), md(arm)]}
    L += ["", "## Pre-registered 6.3 candidacy", "", "| arm | dataset | precision up vs CUR | E1 not down vs CUR | mean dec ≥ CUR − .01 | no-label ≤ CUR | mechanism active | "
          "vs NUL: mAP ≥ | vs NUL: no-label ≤ | vs NUL: dec ≥ NUL − .01 | axis guard | all |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        n_ok = 0
        for g in G:
            r = vs(a, "CURRENT", g)
            base = r["prec_up"] >= 3 and r["E1_not_down"] >= 3 and r["dec_ok"] and r["nolabel_ok"] and r["mech_ok"]
            extra = vs(a, "NUL", g) if a == "NULG" else None
            ok = base and (extra is None or (extra["mAP_ok"] and extra["nolabel_ok"] and extra["dec_ok"]))
            guard = bool(J["guard"][a][g])
            J["rule"].setdefault(a, {})[g] = {"vs_CURRENT": r, "vs_NUL": extra, "all": ok, "guard_hit": guard}
            n_ok += ok
            e = (lambda k: str(extra[k]) if extra else "—")
            L.append(f"| {a} | {g} | {r['prec_up']} | {r['E1_not_down']} | {r['dec_ok']} ({r['mean_dec'][0]:.4f} → {r['mean_dec'][1]:.4f}) | {r['nolabel_ok']} | "
                     f"{r['mech_ok']} | {e('mAP_ok')} | {e('nolabel_ok')} | {e('dec_ok')} | {'hit' if guard else 'none'} | {ok} |")
        J["rule"][a]["datasets_meeting"] = n_ok
        L.append(f"| {a} | datasets meeting all | {n_ok} / 3 (needs ≥ 2; a guard hit blocks automatic expansion) | | | | | | | | | |")
    L += ["", "Candidacy is not adoption. val_routing_null_share_student in the training logs is not measured (no student call in validation "
          "forwards), not a deployment null of 0."]
    json.dump(J, open(jp, "w"), indent=1, default=str); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
