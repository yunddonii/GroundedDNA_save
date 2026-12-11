"""(2026-11-23, stage V8 R7; DESIGN_R7_HARDPOOL_SLOTDEC.md section 5 + Amendments 1-4) HPL / SDC tables, seed 42. No model forward.
Per dataset x axis: E1 / precision / U1 / decoding AP / coverage for CURRENT, HPL, SDC and the differences; dataset rows (mAP@R, U/N,
pair collision, no-label proxy, S4, K -> RAW -> BIOG, codon-stage share, codewords used); mechanism from the cells' own log.csv (final
epoch, validation columns; training columns beside); slot redundancy from out/<ARM>_redundancy; the section-5 candidacy.
Values from out/<ARM>/compare.json (complete comparisons only), E1 / precision cross-checked to the near JSONs.
Writes out/R7/TABLE_R7.md + .json once.   table_r7.py"""
import importlib.machinery, importlib.util, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
G = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene"); ARMS = ("HPL", "SDC"); ALL = ("CURRENT",) + ARMS
NEAR = {"CURRENT": os.path.join(TD, "stageV7", "out_v4", "CURRENT", "near"), "HPL": os.path.join(HERE, "out", "HPL", "near"), "SDC": os.path.join(HERE, "out", "SDC", "near")}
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
    return cs["K"]["U"], cs["RAW"]["U"], cs["BIOG"]["U"], ((cs["K"]["U"] - cs["RAW"]["U"]) / lost if lost > 0 else None)


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mech_hpl(rows):
    last = rows[-1]; f = lambda p: [fnum(last.get(f"{p}_routing_pool_{k}_s{m}")) for k in ("empty_frac", "slot_share") for m in (1, 2, 3, 4)]
    v, t = f("val"), f("train")
    fb = v[:4]; valid = all(x is not None for x in v)
    return {"epoch": int(last["epoch"]), "val_fallback_per_axis": fb, "val_patch_share": v[4:], "val_moved_mass": fnum(last.get("val_routing_pool_moved_mass")),
            "train_fallback_per_axis": t[:4], "train_patch_share": t[4:], "train_moved_mass": fnum(last.get("train_routing_pool_moved_mass")),
            "val_fallback_max_over_epochs": [max(fnum(r.get(f"val_routing_pool_empty_frac_s{m}")) or 0.0 for r in rows) for m in (1, 2, 3, 4)],
            "degenerate_axes": [AXN[i] for i in range(4) if fb[i] is not None and fb[i] > FALLBACK_MAX] if valid else None,
            "mechanism": ("NA" if not valid else "degenerate" if any(x > FALLBACK_MAX for x in fb) else "ok")}


def mech_sdc(rows):
    last = rows[-1]; g = lambda k: fnum(last.get(k))
    rec, l0, sh, act = g("val_loss_slot_recon"), g("val_slot_recon_l0"), g("val_slot_recon_shuffled"), g("val_slot_recon_active")
    ok_in = None not in (rec, l0, sh, act) and act == 1.0 and l0 > 1e-6
    return {"epoch": int(last["epoch"]), "val_Lrec": rec, "val_L0": l0, "val_Lshuf": sh, "val_active": act,
            "val_Lrec_over_L0": (rec / l0) if ok_in else None, "val_Lshuf_minus_Lrec": (sh - rec) if ok_in else None,
            "train_Lrec": g("train_loss_slot_recon"), "train_L0": g("train_slot_recon_l0"), "train_Lshuf": g("train_slot_recon_shuffled"), "train_active": g("train_slot_recon_active"),
            "val_Lrec_over_L0_first_epoch": (fnum(rows[0].get("val_loss_slot_recon")) / fnum(rows[0].get("val_slot_recon_l0"))) if fnum(rows[0].get("val_slot_recon_l0")) else None,
            "mechanism": ("NA" if not ok_in else "ok" if (rec < l0 and sh > rec) else "not shown")}


def main():
    od = os.path.join(HERE, "out", "R7"); mp = os.path.join(od, "TABLE_R7.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    cj = {a: json.load(open(os.path.join(HERE, "out", a, "compare.json"))) for a in ARMS}
    for a in ARMS:
        if cj[a].get("state") != "COMPLETE":
            print(f"refused: the {a} comparison is {cj[a].get('state')}"); return 1
    C = {a: cj[a]["readings"] for a in ARMS}
    CS = _load("compare_step"); B = CS.B
    RD = {a: {g: json.load(open(os.path.join(HERE, "out", f"{a}_redundancy", f"{g}.json"))) for g in G} for a in ALL}
    J = {"screen": {a: {"state": cj[a]["screen"]["state"], "a_datasets": cj[a]["screen"]["a_datasets"]} for a in ARMS}, "cells": {}, "datasets": {}, "mechanism": {}, "redundancy": {}, "rule": {}}
    f4 = lambda v: "NA" if v is None else f"{v:.4f}"; e3 = lambda v: "NA" if v is None else f"{v:.3e}"; d4 = lambda v: "NA" if v is None else f"{v:+.4f}"
    L = ["# Stage V8 R7 — HPL (hard pooling + empty-slot soft fallback) / SDC (per-slot patch-feature decoder in place of the local instance NT-Xent), seed 42", "",
         "DESIGN_R7_HARDPOOL_SLOTDEC.md section 5 + Amendments 1-4. Final global-first DNA, existing scorers, validation rows only; one seed per arm; "
         "a before / after measurement against CURRENT seed 42, not a test and not an adoption. E1 / precision / U1: held-out element pairs "
         "(Flickr incl. non-training caption-file rows). Decoding: fitted on opt_train, read on held-out rows. Collisions and code counts: opt_train DB. "
         "Each arm − CURRENT is a whole-arm difference.", "",
         "## Reference screen (unchanged PREREGISTRATION_U2 rule, from the checked comparisons)", ""]
    L += [f"- {a}: (a) met on {J['screen'][a]['a_datasets']} / 3 datasets; screen {J['screen'][a]['state']}" for a in ARMS]
    L += ["", "## Per dataset x axis", "", "| dataset | axis | E1 CUR / HPL / SDC | precision CUR / HPL / SDC | U1 CUR / HPL / SDC | decoding AP CUR / HPL / SDC | coverage CUR / HPL / SDC |", "|---|---|---|---|---|---|---|"]
    for g in G:
        cur = C["HPL"][g]["CURRENT"]["42"]; assert C["SDC"][g]["CURRENT"]["42"] == cur, g
        R = {"CURRENT": cur, "HPL": C["HPL"][g]["HPL"], "SDC": C["SDC"][g]["SDC"]}
        for a in ALL:
            near_check(a, g, R[a])
        J["cells"][g] = [{a: cell(R[a], i) for a in ALL} for i in range(4)]
        for i in range(4):
            x = J["cells"][g][i]
            L.append(f"| {g} | {AXN[i]} | " + " | ".join(" / ".join((e3 if k == "U1" else f4)(x[a][k]) for a in ALL) for k in ("E1", "prec", "U1", "dec", "cov")) + " |")
        cs = {"CURRENT": C["HPL"][g]["collision_stages"]["CURRENT"]["42"], "HPL": C["HPL"][g]["collision_stages"]["HPL"], "SDC": C["SDC"][g]["collision_stages"]["SDC"]}
        J["datasets"][g] = {a: {"mAP": R[a]["mAP"], "U_over_N": R[a]["coll"]["U_over_N"], "pair": R[a]["coll"]["pair_collision"], "nolabel": R[a]["coll"]["unrelated_pair_collision"],
                                "S4": R[a]["S4"], "K_RAW_BIOG": list(stage(cs[a])[:3]), "codon_stage_share": stage(cs[a])[3], "N": cs[a]["N"],
                                "codewords_used_slots_0_4": [cs[a]["slots"][str(m)]["codewords_used"] for m in range(5)]} for a in ALL}
    # (2026-11-23, TABLE_R7_AMEND1) one HPL column and one SDC column per quantity
    L += ["", "## Differences per cell: HPL − CUR | SDC − CUR", "", "| dataset | axis | E1 HPL | E1 SDC | precision HPL | precision SDC | U1 ratio HPL | U1 ratio SDC | decoding AP HPL | decoding AP SDC | coverage HPL | coverage SDC |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in G:
        for i in range(4):
            x = J["cells"][g][i]
            dd = lambda k: " | ".join(d4(x[a][k] - x["CURRENT"][k]) for a in ARMS)
            ur = " | ".join(("NA" if not x["CURRENT"]["U1"] else f"x{x[a]['U1'] / x['CURRENT']['U1']:.3f}") for a in ARMS)
            L.append(f"| {g} | {AXN[i]} | {dd('E1')} | {dd('prec')} | {ur} | {dd('dec')} | {dd('cov')} |")
    L += ["", "## Per dataset (CURRENT / HPL / SDC)", "", "| dataset | mAP@R | U/N final DNA | pair collision | P(collision | no shared label) | S4 | unique K → RAW → final (N) | codon-stage share | codewords used, slots 0-4 |", "|---|---|---|---|---|---|---|---|---|"]
    for g in G:
        d = J["datasets"][g]
        L.append(f"| {g} | " + " / ".join(f4(d[a]["mAP"]) for a in ALL) + " | " + " / ".join(f4(d[a]["U_over_N"]) for a in ALL) + " | " + " / ".join(e3(d[a]["pair"]) for a in ALL)
                 + " | " + " / ".join(e3(d[a]["nolabel"]) for a in ALL) + " | " + " / ".join(f4(d[a]["S4"]) for a in ALL) + " | "
                 + " ; ".join("→".join(str(v) for v in d[a]["K_RAW_BIOG"]) for a in ALL) + f" ({d['CURRENT']['N']}) | " + " / ".join(f4(d[a]["codon_stage_share"]) for a in ALL)
                 + " | " + " ; ".join(",".join(str(v) for v in d[a]["codewords_used_slots_0_4"]) for a in ALL) + " |")
    # ---- mechanism (the cells' own logs)
    L += ["", "## Mechanism, final epoch of each cell (validation pass; training beside)", "",
          "HPL: fallback = share of images whose slot received no patch and kept the soft token (per axis: primary / slot 2 / action / scene); patch share = share "
          "of non-zero plan rows won by the slot; moved mass = plan mass that changed slot by hardening. Pre-registered: a final validation fallback > .05 on an axis "
          "= degenerate for that axis. An axis that is not empty is not thereby correct evidence.", "",
          "| dataset | epoch | val fallback per axis | max val fallback over epochs | val patch share | val moved mass | train fallback per axis | train patch share | reading |", "|---|---|---|---|---|---|---|---|---|"]
    for g in G:
        m = mech_hpl(B.rows(B.rdir(B.tag(g, "HPL", 42)))); J["mechanism"].setdefault("HPL", {})[g] = m; sl = lambda xs: " / ".join(f4(x) for x in xs)
        L.append(f"| {g} | {m['epoch']} | {sl(m['val_fallback_per_axis'])} | {sl(m['val_fallback_max_over_epochs'])} | {sl(m['val_patch_share'])} | {f4(m['val_moved_mass'])} | "
                 f"{sl(m['train_fallback_per_axis'])} | {sl(m['train_patch_share'])} | {m['mechanism']} |")
    L += ["", "SDC: L_rec = reconstruction error; L0 = the same reduction for a zero output (not the best constant predictor); L_shuf = slots taken from another image. "
          "Pre-registered mechanism condition on the final validation pass, with a valid L0 and active share 1: L_rec < L0 and L_shuf > L_rec. It shows dependence on "
          "image content before quantisation, not axis separation and not information in the discrete code.", "",
          "| dataset | epoch | val L_rec | val L0 | val L_rec / L0 (first epoch) | val L_shuf − L_rec | val active | train L_rec / L0 / L_shuf / active | reading |", "|---|---|---|---|---|---|---|---|---|"]
    for g in G:
        m = mech_sdc(B.rows(B.rdir(B.tag(g, "SDC", 42)))); J["mechanism"].setdefault("SDC", {})[g] = m
        L.append(f"| {g} | {m['epoch']} | {f4(m['val_Lrec'])} | {f4(m['val_L0'])} | {f4(m['val_Lrec_over_L0'])} ({f4(m['val_Lrec_over_L0_first_epoch'])}) | {d4(m['val_Lshuf_minus_Lrec'])} | "
                 f"{f4(m['val_active'])} | {f4(m['train_Lrec'])} / {f4(m['train_L0'])} / {f4(m['train_Lshuf'])} / {f4(m['train_active'])} | {m['mechanism']} |")
    # ---- redundancy
    L += ["", "## Slot redundancy between the four local slots' codeword indices (reported only; not a success criterion)", "",
          "db = opt_train rows (the collision scorer's rows), val = held-out validation rows. AMI is chance-corrected; on the small validation sets NMI is biased upward "
          "(independent 64-way slots give NMI ~.5 at N 500). A lower value can also come from a noisier or starved slot; read with entropy and the axis table.", "",
          "| dataset | rows | mean AMI of 6 pairs CUR / HPL / SDC | mean NMI CUR / HPL / SDC | entropy / log2 64 per slot 1-4: CUR ; HPL ; SDC | pairs defined |", "|---|---|---|---|---|---|"]
    for g in G:
        J["redundancy"][g] = {}
        for rs in ("db", "val"):
            r = {a: RD[a][g][rs] for a in ALL}
            J["redundancy"][g][rs] = {a: {"N": r[a]["N"], "mean_ami": r[a]["mean_ami"], "mean_nmi": r[a]["mean_nmi"], "pairs_defined": r[a]["pairs_defined"], "pairs": r[a]["pairs"],
                                          "entropy_norm": [r[a]["slots"][str(m)]["entropy_norm"] for m in (1, 2, 3, 4)], "used": [r[a]["slots"][str(m)]["used"] for m in (1, 2, 3, 4)]} for a in ALL}
            L.append(f"| {g} | {rs} (N {r['CURRENT']['N']}) | " + " / ".join(f4(r[a]["mean_ami"]) for a in ALL) + " | " + " / ".join(f4(r[a]["mean_nmi"]) for a in ALL) + " | "
                     + " ; ".join(",".join(f"{r[a]['slots'][str(m)]['entropy_norm']:.3f}" for m in (1, 2, 3, 4)) for a in ALL) + " | " + " / ".join(str(r[a]["pairs_defined"]) for a in ALL) + " |")
    # ---- candidacy (section 5). (2026-11-23, TABLE_R7_AMEND2, supervision completed-result audit) The axis guard is shown apart from the aggregate
    # necessary items: for HPL the pre-registered guard (patch share falling) is NA because CURRENT has no patch-share reading; for SDC the usage
    # statistic / cohort was not fixed in advance, so both stored readings are printed (full opt_train DB; first 1,000 rows of the usage scorer) and
    # no unconditional "all items met" is stated.
    L += ["", "## Section-5 candidacy for a later seed decision (aggregate items needed on ≥ 2 of 3 datasets, and no guard hit; not an adoption)", "",
          "| arm | dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ CUR − .01 | no-label ≤ CUR | mAP@R ≥ CUR − .008 | mechanism | aggregate items | axis guard |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARMS:
        n_agg = n_db = n_1k = 0
        for g in G:
            cl = J["cells"][g]; d = J["datasets"][g]; md = lambda x: sum(c[x]["dec"] for c in cl) / 4
            r = {"prec_up": sum(c[a]["prec"] > c["CURRENT"]["prec"] for c in cl), "E1_not_down": sum(c[a]["E1"] >= c["CURRENT"]["E1"] for c in cl),
                 "mean_dec": [md("CURRENT"), md(a)], "dec_ok": md(a) >= md("CURRENT") - DEC_TOL, "nolabel_ok": d[a]["nolabel"] <= d["CURRENT"]["nolabel"],
                 "mAP_delta": d[a]["mAP"] - d["CURRENT"]["mAP"], "mAP_ok": d[a]["mAP"] >= d["CURRENT"]["mAP"] - MAP_TOL, "mechanism": J["mechanism"][a][g]["mechanism"]}
            worse = lambda i: cl[i][a]["dec"] < cl[i]["CURRENT"]["dec"] or cl[i][a]["cov"] < cl[i]["CURRENT"]["cov"]
            uc = json.load(open(os.path.join(HERE, "out", "CURRENT", "usage", f"{g}_s42.json")))["slots"]; ua = json.load(open(os.path.join(HERE, "out", a, "usage", f"{g}_s42.json")))["slots"]
            r["usage_guard_full_db"] = [AXN[i] for i in range(4) if d[a]["codewords_used_slots_0_4"][i + 1] < d["CURRENT"]["codewords_used_slots_0_4"][i + 1] and worse(i)]
            r["usage_guard_first_1000"] = [AXN[i] for i in range(4) if ua[str(i + 1)]["used"] < uc[str(i + 1)]["used"] and worse(i)]
            r["aggregate_items"] = bool(r["prec_up"] >= 3 and r["E1_not_down"] >= 3 and r["dec_ok"] and r["nolabel_ok"] and r["mAP_ok"] and r["mechanism"] == "ok")
            r["guard"] = "NA" if a == "HPL" else "definition not fixed in advance"
            J["rule"].setdefault(a, {})[g] = r; n_agg += r["aggregate_items"]
            n_db += r["aggregate_items"] and not r["usage_guard_full_db"]; n_1k += r["aggregate_items"] and not r["usage_guard_first_1000"]
            gd = ("NA (CURRENT has no patch share); exploratory usage: " if a == "HPL" else "usage, definition not fixed: ") \
                + f"full DB {', '.join(r['usage_guard_full_db']) or 'no hit'}; first 1,000 {', '.join(r['usage_guard_first_1000']) or 'no hit'}"
            L.append(f"| {a} | {g} | {r['prec_up']} | {r['E1_not_down']} | {r['dec_ok']} ({r['mean_dec'][0]:.4f} → {r['mean_dec'][1]:.4f}) | {r['nolabel_ok']} | "
                     f"{r['mAP_ok']} ({r['mAP_delta']:+.4f}) | {r['mechanism']} | {'met' if r['aggregate_items'] else 'not met'} | {gd} |")
        J["rule"][a].update({"datasets_aggregate": n_agg, "datasets_with_full_db_guard": n_db, "datasets_with_first_1000_guard": n_1k, "candidate": False if a == "HPL" else (n_db >= 2 and n_1k >= 2)})
        L.append(f"| {a} | datasets | aggregate items on {n_agg} / 3" + ("; guard NA" if a == "HPL" else f"; with the guard {n_db} / 3 (full DB) or {n_1k} / 3 (first 1,000)") + " → needs ≥ 2 | | | | | | | |")
    L += [""]
    os.makedirs(od, exist_ok=True)
    json.dump(J, open(jp, "w"), indent=1, default=str); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
