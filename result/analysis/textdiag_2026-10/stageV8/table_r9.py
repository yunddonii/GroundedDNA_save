"""(2026-11-24, stage V8 R9; PREREGISTRATION_R9_CPD.md section 3) CPD = CURRENT + Plan Detach, seed 42, beside CURRENT seed 42. No model forward; report only.
Reads out/CPD/compare.json (COMPLETE), the decoding matrices, out/{CURRENT,CPD}_redundancy and each cell's log.csv. Writes out/R9/TABLE_R9.md + .json once."""
import csv, json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
G = ("coco_T10W15", "nus_base", "flickr25k_base"); GN = {"coco_T10W15": "COCO", "nus_base": "NUS", "flickr25k_base": "Flickr"}; AXN = ("primary", "slot 2", "action", "scene")


def dec(path):
    import numpy as np
    d = json.load(open(path)); D = np.array(d["codon"]["D_slot_by_axis"]); own = np.diag(D); oth = (D.sum(0) - own) / 3
    return own.tolist(), oth.tolist()


def lastrow(run):
    rows = list(csv.DictReader(open(os.path.join(run, "log.csv")))); r = rows[-1]
    def g(k):
        try:
            v = float(r.get(k)); return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    return {"epoch": int(float(r["epoch"])), "val_slots_per_patch": g("val_routing_mean_effective_k"), "train_slots_per_patch": g("train_routing_mean_effective_k"),
            "train_premask_agreement": g("train_free_plan_agree"), "train_loss_wasserstein": g("train_loss_wasserstein"), "train_loss_plan_distill": g("train_loss_plan_distill")}


def main():
    od = os.path.join(HERE, "out", "R9"); mp = os.path.join(od, "TABLE_R9.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    cj = json.load(open(os.path.join(HERE, "out", "CPD", "compare.json")))
    if cj.get("state") != "COMPLETE":
        print("refused: comparison is", cj.get("state")); return 1
    R = cj["readings"]; J = {"screen": cj["screen"]["state"], "a_datasets": cj["screen"]["a_datasets"], "datasets": {}}
    f3 = lambda v: "NA" if v is None else f"{v:.3f}"; d3 = lambda v: "NA" if v is None else f"{v:+.3f}"
    L = ["# Stage V8 R9 — CPD (CURRENT + Plan Detach), the user's new default control, seed 42, beside CURRENT seed 42", "",
         "PREREGISTRATION_R9_CPD.md (+ AMEND1). Final global-first DNA, existing scorers, validation rows only; one seed; a before / after measurement, not a test. The reference screen is "
         "printed but is not an adoption gate in this round (adopting Plan Detach as the default is the user's decision). CURRENT's 42-44 range is an aid for reading, not CPD's variance.", "",
         f"**Reference screen (unchanged PREREGISTRATION_U2 rule, against CURRENT seed 42): {cj['screen']['state']}** — item (a) met on {cj['screen']['a_datasets']} / 3 datasets.", "",
         "## Per dataset", "", "| reading | " + " | ".join(f"{GN[g]} CURRENT → CPD (change; CURRENT 42-44 range)" for g in G) + " |", "|---|---|---|---|"]
    rows = {k: [] for k in ("mAP@R", "U/N final DNA", "unique K → RAW → final", "P(collision | no shared label), ratio", "Mean Slot Specificity (S4)", "mean decoding AP, own slot (4 axes)",
                            "mean decoding AP, other slots", "own-slot advantage (mean)", "slot AMI, DB (pairs defined)", "slot AMI, validation rows", "slots per patch, validation pass (final epoch)",
                            "pre-mask teacher / student agreement, training (final epoch)", "screen items")}
    AX = ["", "## Per dataset × axis (CPD − CURRENT seed 42; U1 as a ratio)", "", "| dataset | axis | E1 | precision | U1 ratio | decoding AP own | decoding AP other slots | own-slot advantage |", "|---|---|---|---|---|---|---|---|"]
    for g in G:
        c, p = R[g]["CURRENT"]["42"], R[g]["CPD"]; seeds = [R[g]["CURRENT"][s] for s in ("42", "43", "44")]
        rng = lambda fn: f"{min(fn(s) for s in seeds):.3f}–{max(fn(s) for s in seeds):.3f}"
        cs_c, cs_p = R[g]["collision_stages"]["CURRENT"]["42"], R[g]["collision_stages"]["CPD"]
        oc, tc = dec(os.path.join(TD, "stageV7", "out_v4", "CURRENT", "decoding", f"{g}_s42.json")); op, tp = dec(os.path.join(HERE, "out", "CPD", "decoding", f"{g}_s42.json"))
        assert all(abs(a - b) < 1e-4 for a, b in zip(op, p["dec"]["AP"])) and all(abs(a - b) < 1e-4 for a, b in zip(oc, c["dec"]["AP"])), g
        rc = json.load(open(os.path.join(HERE, "out", "CURRENT_redundancy", f"{g}.json"))); rp = json.load(open(os.path.join(HERE, "out", "CPD_redundancy", f"{g}.json")))
        mc, mpn = lastrow(R[g]["usage"]["CURRENT"]["run"]), lastrow(R[g]["usage"]["CPD"]["run"])
        m = lambda v: sum(v) / len(v)
        nl = cs_p["BIOG"]["unrelated_pair_collision"] / cs_c["BIOG"]["unrelated_pair_collision"]
        sc = cj["screen"]["per_dataset"][g]
        rows["mAP@R"].append(f"{c['mAP']:.4f} → {p['mAP']:.4f} ({p['mAP'] - c['mAP']:+.4f}; {rng(lambda s: s['mAP'])})")
        rows["U/N final DNA"].append(f"{c['coll']['U_over_N']:.3f} → {p['coll']['U_over_N']:.3f} ({p['coll']['U_over_N'] - c['coll']['U_over_N']:+.3f}; {rng(lambda s: s['coll']['U_over_N'])})")
        rows["unique K → RAW → final"].append(f"{cs_c['K']['U']} → {cs_c['RAW']['U']} → {cs_c['BIOG']['U']}  ⇒  {cs_p['K']['U']} → {cs_p['RAW']['U']} → {cs_p['BIOG']['U']}")
        rows["P(collision | no shared label), ratio"].append(f"×{nl:.2f}")
        rows["Mean Slot Specificity (S4)"].append(f"{c['S4']:.3f} → {p['S4']:.3f} ({p['S4'] - c['S4']:+.3f}; {rng(lambda s: s['S4'])})")
        rows["mean decoding AP, own slot (4 axes)"].append(f"{m(oc):.3f} → {m(op):.3f} ({m(op) - m(oc):+.3f})")
        rows["mean decoding AP, other slots"].append(f"{m(tc):.3f} → {m(tp):.3f} ({m(tp) - m(tc):+.3f})")
        rows["own-slot advantage (mean)"].append(f"{m(oc) - m(tc):+.3f} → {m(op) - m(tp):+.3f} ({(m(op) - m(tp)) - (m(oc) - m(tc)):+.3f})")
        rows["slot AMI, DB (pairs defined)"].append(f"{rc['db']['mean_ami']:.3f} → {rp['db']['mean_ami']:.3f} ({rc['db']['pairs_defined']} / {rp['db']['pairs_defined']} of 6)")
        rows["slot AMI, validation rows"].append(f"{rc['val']['mean_ami']:.3f} → {rp['val']['mean_ami']:.3f} ({rc['val']['pairs_defined']} / {rp['val']['pairs_defined']} of 6)")
        rows["slots per patch, validation pass (final epoch)"].append(f"{f3(mc['val_slots_per_patch'])} → {f3(mpn['val_slots_per_patch'])}")
        rows["pre-mask teacher / student agreement, training (final epoch)"].append(f"{f3(mc['train_premask_agreement'])} → {f3(mpn['train_premask_agreement'])}")
        rows["screen items"].append(f"(a) E1 up on {sc['a_E1_up_axes']} / 4; (b) N1 {'ok' if sc['b_N1_ok'] else 'FAIL'}; (c) decoding {'ok' if sc['c_dec_ok'] else 'FAIL'}; (d) harm {sc['d_harm_state']}; (e) floors {'ok' if sc['e_floor_ok'] else 'FAIL'}")
        ax = []
        for i in range(4):
            nc, npn = c["near"][str(i)], p["near"][str(i)]
            e = {"E1": npn["E1"] - nc["E1"], "prec": npn["bd"]["0"]["p_share_given_d"] - nc["bd"]["0"]["p_share_given_d"], "U1r": npn["U1"] / nc["U1"], "own": op[i] - oc[i], "oth": tp[i] - tc[i],
                 "adv": (op[i] - tp[i]) - (oc[i] - tc[i]), "E1_cur": nc["E1"], "prec_cur": nc["bd"]["0"]["p_share_given_d"], "E1_range": [min(s["near"][str(i)]["E1"] for s in seeds), max(s["near"][str(i)]["E1"] for s in seeds)]}
            ax.append(e)
            AX.append(f"| {GN[g]} | {AXN[i]} | {e['E1']:+.3f} | {e['prec']:+.3f} | ×{e['U1r']:.2f} | {e['own']:+.3f} | {e['oth']:+.3f} | {e['adv']:+.3f} |")
        J["datasets"][g] = {"mAP": [c["mAP"], p["mAP"]], "U_over_N": [c["coll"]["U_over_N"], p["coll"]["U_over_N"]], "stages": [[cs_c[k]["U"] for k in ("K", "RAW", "BIOG")], [cs_p[k]["U"] for k in ("K", "RAW", "BIOG")]],
                            "nolabel_ratio": nl, "S4": [c["S4"], p["S4"]], "dec_own": [oc, op], "dec_other": [tc, tp], "ami_db": [rc["db"]["mean_ami"], rp["db"]["mean_ami"]], "ami_val": [rc["val"]["mean_ami"], rp["val"]["mean_ami"]],
                            "pairs_defined": [rc["db"]["pairs_defined"], rp["db"]["pairs_defined"], rc["val"]["pairs_defined"], rp["val"]["pairs_defined"]], "log": {"CURRENT": mc, "CPD": mpn}, "axes": ax, "screen": sc,
                            "E1_up_axes": sum(1 for e in ax if e["E1"] > 0), "prec_up_axes": sum(1 for e in ax if e["prec"] > 0)}
    for k, v in rows.items():
        L.append(f"| {k} | " + " | ".join(v) + " |")
    L += AX
    L += ["", "## Counts (descriptive)", ""] + [f"- {GN[g]}: E1 up on {J['datasets'][g]['E1_up_axes']} / 4 axes, precision up on {J['datasets'][g]['prec_up_axes']} / 4 axes." for g in G]
    L += ["", "## Limits", "", "- One seed, validation rows, descriptive. CURRENT's seed range is not CPD's variance; the differences are not shown to reproduce.",
          "- On NUS the CURRENT seed-42 action E1 (.387) is the top of CURRENT's seed range (.249–.387).",
          "- Per-axis Slot Specificity is not produced by this chain; only the mean (S4) is reported.",
          "- The 2026-10-29 Plan Detach results were on the v6 base (COCO without T10W15) with three seeds; they are not this recipe and are not merged with this table.",
          "- Adoption of Plan Detach as the default is the user's decision; this table states what the default changes on the present recipe at seed 42.", ""]
    os.makedirs(od, exist_ok=True); open(mp, "w").write("\n".join(L) + "\n"); json.dump(J, open(jp, "w"), indent=1); print("\n".join(L)); return 0


if __name__ == "__main__":
    sys.exit(main())
