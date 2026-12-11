"""(2026-11-24, stage V8 R8; PREREGISTRATION_R8_HPSD.md section 3) HPSD table, seed 42: CURRENT / HPL / SDC / HPSD. No model forward; report only.
Reads out/<ARM>/compare.json (complete comparisons), out/<ARM>/usage and out/CURRENT/usage (first 1,000 opt_train rows), out/<ARM>_redundancy,
and each cell's own log.csv. Nothing of round 7 is rewritten. Writes out/R8/TABLE_R8.md + .json once.   table_r8.py [--dry DIR]"""
import importlib.machinery, importlib.util, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
G = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene"); ARMS = ("HPL", "SDC", "HPSD"); ALL = ("CURRENT",) + ARMS; NEW = "HPSD"
NEAR = {a: os.path.join(HERE, "out", a, "near") for a in ARMS}; NEAR["CURRENT"] = os.path.join(TD, "stageV7", "out_v4", "CURRENT", "near")
MAP_TOL, DEC_TOL, FALLBACK_MAX = 0.008, 0.01, 0.05


def _load(name):
    ld = importlib.machinery.SourceFileLoader(name, os.path.join(HERE, name + ".py")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, ld)); ld.exec_module(m); return m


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
    return [cs["K"]["U"], cs["RAW"]["U"], cs["BIOG"]["U"]], ((cs["K"]["U"] - cs["RAW"]["U"]) / lost if lost > 0 else None)


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mech(rows, arm):
    """final-epoch mechanism readings of one cell's log (validation columns; training beside). Missing columns -> None."""
    last = rows[-1]; g = lambda k: fnum(last.get(k))
    m = {"epoch": int(last["epoch"]), "val_slots_per_patch": g("val_routing_mean_effective_k"), "train_slots_per_patch": g("train_routing_mean_effective_k"),
         "train_premask_agreement": g("train_free_plan_agree")}
    if arm in ("HPL", "HPSD"):
        fb = [g(f"val_routing_pool_empty_frac_s{i}") for i in (1, 2, 3, 4)]
        m.update({"val_fallback_per_axis": fb, "val_patch_share": [g(f"val_routing_pool_slot_share_s{i}") for i in (1, 2, 3, 4)], "val_moved_mass": g("val_routing_pool_moved_mass"),
                  "train_moved_mass": g("train_routing_pool_moved_mass"),
                  "val_patch_share_range_over_epochs": [max(fnum(r.get(f"val_routing_pool_slot_share_s{i}")) or 0.0 for r in rows) - min(fnum(r.get(f"val_routing_pool_slot_share_s{i}")) or 0.0 for r in rows) for i in (1, 2, 3, 4)],
                  "pool": "NA" if any(x is None for x in fb) else ("degenerate: " + ", ".join(AXN[i] for i in range(4) if fb[i] > FALLBACK_MAX)) if any(x > FALLBACK_MAX for x in fb) else "ok"})
    if arm in ("SDC", "HPSD"):
        rec, l0, sh, act = g("val_loss_slot_recon"), g("val_slot_recon_l0"), g("val_slot_recon_shuffled"), g("val_slot_recon_active")
        ok_in = None not in (rec, l0, sh, act) and act == 1.0 and l0 > 1e-6
        m.update({"val_Lrec": rec, "val_L0": l0, "val_Lshuf": sh, "val_active": act, "val_Lrec_over_L0": (rec / l0) if ok_in else None, "val_Lshuf_minus_Lrec": (sh - rec) if ok_in else None,
                  "recon": "NA" if not ok_in else ("ok" if (rec < l0 and sh > rec) else "not shown")})
    return m


def main(od=None):
    od = od or os.path.join(HERE, "out", "R8"); mp = os.path.join(od, "TABLE_R8.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    cj = {a: json.load(open(os.path.join(HERE, "out", a, "compare.json"))) for a in ARMS}
    for a in ARMS:
        if cj[a].get("state") != "COMPLETE":
            print(f"refused: the {a} comparison is {cj[a].get('state')}"); return 1
    C = {a: cj[a]["readings"] for a in ARMS}; CS = _load("compare_step"); B = CS.B
    RD = {a: {g: json.load(open(os.path.join(HERE, "out", f"{a}_redundancy", f"{g}.json"))) for g in G} for a in ALL}
    US = {a: {g: json.load(open(os.path.join(HERE, "out", a, "usage", f"{g}_s42.json")))["slots"] for g in G} for a in ALL}
    J = {"screen": {a: {"state": cj[a]["screen"]["state"], "a_datasets": cj[a]["screen"]["a_datasets"]} for a in ARMS}, "cells": {}, "datasets": {}, "mechanism": {}, "redundancy": {}, "rule": {}, "h_r8": {}}
    f4 = lambda v: "NA" if v is None else f"{v:.4f}"; f3 = lambda v: "NA" if v is None else f"{v:.3f}"; e3 = lambda v: "NA" if v is None else f"{v:.3e}"; d4 = lambda v: "NA" if v is None else f"{v:+.4f}"
    hdr = " / ".join(ALL)
    L = ["# Stage V8 R8 — HPSD (hard pooling + slot decoder together), seed 42, beside CURRENT, HPL and SDC", "",
         "PREREGISTRATION_R8_HPSD.md section 3. Final global-first DNA, existing scorers, validation rows only; one seed per arm; a before / after measurement, not a test and "
         "not an adoption. E1 / precision / U1: held-out element pairs (Flickr incl. non-training caption-file rows). Decoding: fitted on opt_train, read on held-out rows. "
         "Collisions and code counts: opt_train DB. HPL and SDC are the stored round-7 results (FAIL, not adopted); they are shown for comparison and are not re-judged. "
         "Every difference is a whole-arm difference at one seed.", "",
         "## Reference screen (unchanged PREREGISTRATION_U2 rule)", ""]
    L += [f"- {a}: (a) met on {J['screen'][a]['a_datasets']} / 3 datasets; screen {J['screen'][a]['state']}" + (" (round 7, stored)" if a != NEW else "") for a in ARMS]
    L += ["", f"## Per dataset x axis ({hdr})", "", "| dataset | axis | E1 | precision | U1 | decoding AP | coverage |", "|---|---|---|---|---|---|---|"]
    for g in G:
        cur = C[NEW][g]["CURRENT"]["42"]
        R = {"CURRENT": cur}; R.update({a: C[a][g][a] for a in ARMS})
        for a in ALL:
            near_check(a, g, R[a])
        J["cells"][g] = [{a: cell(R[a], i) for a in ALL} for i in range(4)]
        for i in range(4):
            x = J["cells"][g][i]
            L.append(f"| {g} | {AXN[i]} | " + " | ".join(" / ".join((e3 if k == "U1" else f4)(x[a][k]) for a in ALL) for k in ("E1", "prec", "U1", "dec", "cov")) + " |")
        cs = {"CURRENT": C[NEW][g]["collision_stages"]["CURRENT"]["42"]}; cs.update({a: C[a][g]["collision_stages"][a] for a in ARMS})
        J["datasets"][g] = {a: {"mAP": R[a]["mAP"], "U_over_N": R[a]["coll"]["U_over_N"], "pair": R[a]["coll"]["pair_collision"], "nolabel": R[a]["coll"]["unrelated_pair_collision"],
                                "S4": R[a]["S4"], "K_RAW_BIOG": stage(cs[a])[0], "codon_stage_share": stage(cs[a])[1], "N": cs[a]["N"],
                                "codewords_used_full_db": [cs[a]["slots"][str(m)]["codewords_used"] for m in (1, 2, 3, 4)], "codons_used_full_db": [cs[a]["slots"][str(m)]["codons_used"] for m in (1, 2, 3, 4)],
                                "codewords_used_first_1000": [US[a][g][str(m)]["used"] for m in (1, 2, 3, 4)]} for a in ALL}
    for ref in ("CURRENT", "HPL", "SDC"):
        L += ["", f"## HPSD − {ref}, per cell" + (" (the verdict side)" if ref == "CURRENT" else " (reported: which part moved what)"), "",
              f"| dataset | axis | E1 HPSD − {ref} | precision HPSD − {ref} | U1 ratio HPSD / {ref} | decoding AP HPSD − {ref} | coverage HPSD − {ref} |", "|---|---|---|---|---|---|---|"]
        for g in G:
            for i in range(4):
                x = J["cells"][g][i]; dd = lambda k: d4(x[NEW][k] - x[ref][k])
                L.append(f"| {g} | {AXN[i]} | {dd('E1')} | {dd('prec')} | " + ("NA" if not x[ref]["U1"] else f"x{x[NEW]['U1'] / x[ref]['U1']:.3f}") + f" | {dd('dec')} | {dd('cov')} |")
    L += ["", f"## Per dataset ({hdr})", "", "| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 | unique K → RAW → final (N) | codon-stage share | codons used, slots 1-4 (full DB) |", "|---|---|---|---|---|---|---|---|---|"]
    for g in G:
        d = J["datasets"][g]
        L.append(f"| {g} | " + " / ".join(f4(d[a]["mAP"]) for a in ALL) + " | " + " / ".join(f4(d[a]["U_over_N"]) for a in ALL) + " | " + " / ".join(e3(d[a]["pair"]) for a in ALL) + " | "
                 + " / ".join(e3(d[a]["nolabel"]) for a in ALL) + " | " + " / ".join(f4(d[a]["S4"]) for a in ALL) + " | " + " ; ".join("→".join(str(v) for v in d[a]["K_RAW_BIOG"]) for a in ALL)
                 + f" ({d['CURRENT']['N']}) | " + " / ".join(f4(d[a]["codon_stage_share"]) for a in ALL) + " | " + " ; ".join(",".join(str(v) for v in d[a]["codons_used_full_db"]) for a in ALL) + " |")
    L += ["", "| dataset | HPSD − CURRENT: mAP@R | mean decoding AP | no-label ratio | U/N | S4 |", "|---|---|---|---|---|---|"]
    for g in G:
        d = J["datasets"][g]; cl = J["cells"][g]; md = lambda a: sum(c[a]["dec"] for c in cl) / 4
        L.append(f"| {g} | {d4(d[NEW]['mAP'] - d['CURRENT']['mAP'])} | {d4(md(NEW) - md('CURRENT'))} | x{d[NEW]['nolabel'] / d['CURRENT']['nolabel']:.3f} | {d4(d[NEW]['U_over_N'] - d['CURRENT']['U_over_N'])} | {d4(d[NEW]['S4'] - d['CURRENT']['S4'])} |")
    # ---- mechanism
    L += ["", "## Mechanism, final epoch of each cell's own log (validation pass)", "",
          "Slots per patch = number of slots that keep positive plan weight for a patch (4 = every slot); it does not by itself show a uniform plan, equal pooled content or a "
          "small argmax margin, and moved mass does not either. Patches are exclusive only among slots that won a patch; a fallback slot re-reads patches, and the teacher's "
          "and the student's winners can differ. A slot with its own patches is not thereby correctly grounded. Agreement = pre-mask teacher / student top-1 (training).", "",
          "| dataset | arm | slots per patch val (train) | pre-mask agreement | val fallback per axis | val patch share | range of val patch share over the epochs | val moved mass | val L_rec / L0 | val L_shuf − L_rec | readings |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    sl = lambda xs: "NA" if xs is None else " / ".join(f3(x) for x in xs)
    for g in G:
        for a in ALL:
            m = mech(B.rows(B.rdir(B.tag(g, a, 42))), a); J["mechanism"].setdefault(a, {})[g] = m
            L.append(f"| {g} | {a} | {f3(m['val_slots_per_patch'])} ({f3(m['train_slots_per_patch'])}) | {f3(m['train_premask_agreement'])} | {sl(m.get('val_fallback_per_axis'))} | {sl(m.get('val_patch_share'))} | "
                     f"{sl(m.get('val_patch_share_range_over_epochs'))} | {f3(m.get('val_moved_mass'))} | {f4(m.get('val_Lrec_over_L0'))} | {d4(m.get('val_Lshuf_minus_Lrec'))} | "
                     + "; ".join(f"{k} {m[k]}" for k in ("pool", "recon") if k in m) + " |")
    # ---- redundancy and H-R8
    L += ["", "## Slot dependence: mean AMI between the four local slots' codeword IDs (reported; a lower value alone is not a separation of meanings)", "",
          "AMI is a chance-adjusted, normalised dependence between two assignments over images; it is not a share of information. db = opt_train rows, val = held-out rows.", "",
          "Pairs defined = how many of the six local-slot pairs entered the mean (a pair with a constant slot is left out by the scorer). Means over different pair sets are "
          "not compared: unless every compared arm has 6 of 6 pairs and a finite mean, the comparison is marked partial / NA.", "",
          f"| dataset | rows | mean AMI {hdr} | pairs defined {hdr} | mean NMI {hdr} | entropy / log2 64, slots 1-4, HPSD |", "|---|---|---|---|---|---|"]
    for g in G:
        J["redundancy"][g] = {}
        for rs in ("db", "val"):
            r = {a: RD[a][g][rs] for a in ALL}
            J["redundancy"][g][rs] = {a: {"N": r[a]["N"], "mean_ami": r[a]["mean_ami"], "mean_nmi": r[a]["mean_nmi"], "pairs_defined": r[a]["pairs_defined"], "pairs": r[a]["pairs"],
                                          "entropy_norm": [r[a]["slots"][str(m)]["entropy_norm"] for m in (1, 2, 3, 4)], "used": [r[a]["slots"][str(m)]["used"] for m in (1, 2, 3, 4)]} for a in ALL}
            L.append(f"| {g} | {rs} (N {r['CURRENT']['N']}) | " + " / ".join(f4(r[a]["mean_ami"]) for a in ALL) + " | " + " / ".join(f"{r[a]['pairs_defined']} of 6" for a in ALL) + " | "
                     + " / ".join(f4(r[a]["mean_nmi"]) for a in ALL) + " | " + ", ".join(f"{r[NEW]['slots'][str(m)]['entropy_norm']:.3f}" for m in (1, 2, 3, 4)) + " |")
    # ---- candidacy
    L += ["", "## Candidacy of HPSD for a later seed decision (pre-registered; ≥ 2 of 3 datasets; not an adoption)", "",
          "Axis guard as fixed before the run: an axis is blocked when the stage's usage scorer (first 1,000 opt_train rows) gives fewer codewords used than CURRENT on that slot AND "
          "that axis's decoding AP or coverage is below CURRENT. The full-DB count is printed and decides nothing.", "",
          "| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ CUR − .01 | no-label ≤ CUR | mAP@R ≥ CUR − .008 | mechanism | aggregate items | used, first 1,000: CUR → HPSD | guard axes | (full DB used: CUR → HPSD) | candidacy items |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_ok = n_agg = n_h = 0
    for g in G:
        cl = J["cells"][g]; d = J["datasets"][g]; md = lambda a: sum(c[a]["dec"] for c in cl) / 4; m = J["mechanism"][NEW][g]
        r = {"prec_up": sum(c[NEW]["prec"] > c["CURRENT"]["prec"] for c in cl), "E1_not_down": sum(c[NEW]["E1"] >= c["CURRENT"]["E1"] for c in cl), "prec_up_axes": [AXN[i] for i in range(4) if cl[i][NEW]["prec"] > cl[i]["CURRENT"]["prec"]],
             "E1_down_axes": [AXN[i] for i in range(4) if cl[i][NEW]["E1"] < cl[i]["CURRENT"]["E1"]], "mean_dec": [md("CURRENT"), md(NEW)], "dec_ok": md(NEW) >= md("CURRENT") - DEC_TOL,
             "nolabel_ok": d[NEW]["nolabel"] <= d["CURRENT"]["nolabel"], "mAP_delta": d[NEW]["mAP"] - d["CURRENT"]["mAP"], "mAP_ok": d[NEW]["mAP"] >= d["CURRENT"]["mAP"] - MAP_TOL,
             "mechanism_ok": m.get("pool") == "ok" and m.get("recon") == "ok", "mechanism": f"pool {m.get('pool')}; recon {m.get('recon')}"}
        worse = lambda i: cl[i][NEW]["dec"] < cl[i]["CURRENT"]["dec"] or cl[i][NEW]["cov"] < cl[i]["CURRENT"]["cov"]
        r["guard_axes"] = [AXN[i] for i in range(4) if d[NEW]["codewords_used_first_1000"][i] < d["CURRENT"]["codewords_used_first_1000"][i] and worse(i)]
        r["aggregate_items"] = bool(r["prec_up"] >= 3 and r["E1_not_down"] >= 3 and r["dec_ok"] and r["nolabel_ok"] and r["mAP_ok"] and r["mechanism_ok"])
        r["candidacy_items"] = bool(r["aggregate_items"] and not r["guard_axes"])
        # (2026-11-24, supervision note on the running-cell audit) the AMI comparison is made only when all three arms have the full pair set and a
        # finite mean; otherwise it is partial / NA and never counted as support for H-R8.
        ami = J["redundancy"][g]["db"]; trio = ("CURRENT", "SDC", NEW)
        r["ami_comparable"] = all(ami[a]["pairs_defined"] == 6 and isinstance(ami[a]["mean_ami"], float) and math.isfinite(ami[a]["mean_ami"]) for a in trio)
        r["ami_pairs_defined"] = {a: ami[a]["pairs_defined"] for a in trio}
        r["ami_below_current_and_sdc"] = bool(ami[NEW]["mean_ami"] < ami["CURRENT"]["mean_ami"] and ami[NEW]["mean_ami"] < ami["SDC"]["mean_ami"]) if r["ami_comparable"] else None
        r["h_r8_supported_here"] = bool(r["ami_below_current_and_sdc"] and r["aggregate_items"]) if r["ami_comparable"] else None
        J["rule"][g] = r; n_agg += r["aggregate_items"]; n_ok += r["candidacy_items"]; n_h += (r["h_r8_supported_here"] is True)
        s = lambda xs: ",".join(str(x) for x in xs)
        L.append(f"| {g} | {r['prec_up']} | {r['E1_not_down']} | {r['dec_ok']} ({r['mean_dec'][0]:.4f} → {r['mean_dec'][1]:.4f}) | {r['nolabel_ok']} | {r['mAP_ok']} ({r['mAP_delta']:+.4f}) | {r['mechanism']} | "
                 f"{'met' if r['aggregate_items'] else 'not met'} | {s(d['CURRENT']['codewords_used_first_1000'])} → {s(d[NEW]['codewords_used_first_1000'])} | {', '.join(r['guard_axes']) or 'none'} | "
                 f"({s(d['CURRENT']['codewords_used_full_db'])} → {s(d[NEW]['codewords_used_full_db'])}) | {'met' if r['candidacy_items'] else 'not met'} |")
    J["summary"] = {"datasets_aggregate": n_agg, "datasets_candidacy": n_ok, "candidate": n_ok >= 2, "h_r8_datasets": n_h, "h_r8_supported": n_h >= 2}
    L += ["", f"- Aggregate items met on {n_agg} / 3 datasets; with the axis guard {n_ok} / 3 → {'candidate for a seed decision (the user decides)' if n_ok >= 2 else 'not a candidate'}.",
          f"- H-R8 (DB AMI below both CURRENT and SDC AND the aggregate items) holds on {n_h} / 3 datasets → {'supported in this setting' if n_h >= 2 else 'not supported in this setting'}. "
          "DB AMI below both: " + ", ".join(f"{g} {'partial / NA (pairs defined ' + str(J['rule'][g]['ami_pairs_defined']) + ')' if J['rule'][g]['ami_below_current_and_sdc'] is None else 'yes' if J['rule'][g]['ami_below_current_and_sdc'] else 'no'}" for g in G) + ".",
          "- Axes that fell, per dataset (not hidden in the means): " + "; ".join(f"{g}: E1 down on {', '.join(J['rule'][g]['E1_down_axes']) or 'none'}; precision up on {', '.join(J['rule'][g]['prec_up_axes']) or 'none'}" for g in G) + ".",
          "- These readings concern this one fixed setting at seed 42. They are not a general statement that feature reconstruction needs hard pooling, and not a tested interaction.", ""]
    os.makedirs(od, exist_ok=True)
    json.dump(J, open(jp, "w"), indent=1, default=str); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(a[1]) if len(a) == 2 and a[0] == "--dry" else main() if not a else 2)
