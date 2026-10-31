"""Addendum W summary (2026-10-22): the adopted v6 recipe (V6fK64apG0PS) on the FILLED caches, readings P1-P5 as addendum T; the unfilled
addendum-U arm runs (V6K64apG0PS, scored in stageV6/u_<ds>) are the descriptive comparison. Derived from the addendum-T summary:
axes_v6 base summary (addendum T, 2026-10-22; written before the cells finish). Copy of stagePD/summarize_pd_p.py with the v6 names:
slot 3 = C_action, arms V6K64apG0 at two lengths + V6K64apG0P, the reused matched OFF (bit-identical OFF smokes on the v6 caches), and the
old S2cond K64apG0 runs (mixed-version v3 + v5d captions) for retrieval and per-axis comparison, paired by seed. Runs are read from the v6
bundle and the PD bundle. Readings P1-P5 as addendum T. Writes summary_v6_<ds>.json and SUMMARY_V6_<DS>.md. Descriptive, n = 3, no test."""
import argparse, csv, json, os
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stageV6")
BS = ["/home/yschoi/GroundedDNA/result/analysis/textdiag_stageV6_axes_20261021/eval_runs.txt",
      "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"]
SEEDS = (42, 43, 44)
CFG = {
    "nus": dict(new_axis="C_condition", obj=["C_primary_object"], T=0.15, labels=["sky", "clouds", "sunset"], perm="V6fK64apG0PSP_N9", perm_N=9,
                arms=[("V6fK64apG0PS_N9", 9, "S2cK64G0OFF_N9", 9, "matched (reused; OFF smoke on the v6f cache checked)", "V6K64apG0PS_N9"),
                      ("V6fK64apG0PS_N14", 14, "S2cK64G0OFF_N14", 14, "matched (reused; OFF smoke on the v6f cache checked)", "V6K64apG0PS_N14")]),
    "flickr25k": dict(new_axis="C_condition", obj=["C_primary_object"], T=0.10, labels=["sky", "clouds", "sunset", "night"], perm="V6fK64apG0PSP_N4",
                      perm_N=4, arms=[("V6fK64apG0PS_N4", 4, "S2condK64G0OFF_N4", 4, "matched (reused; OFF smoke on the v6f cache checked)", "V6K64apG0PS_N4"),
                                      ("V6fK64apG0PS_N9", 9, "S2condK64G0OFF_N9", 9, "matched (reused; OFF smoke on the v6f cache checked)", "V6K64apG0PS_N9")])}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def runname(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def load_runs(ds):
    runs = {}
    for line in (l for b in BS for l in open(b)):
        p = line.split()
        if len(p) == 4 and p[0] == ds and p[2].isdigit() and int(p[2]) in SEEDS:
            runs.setdefault(p[1], {})[int(p[2])] = p[3]
    return runs


def logrow(rd, e):
    rows = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if int(r["epoch"]) == e]
    if rows and rows[0].get("eval_mAP_at_R", ""):
        r = rows[0]; return dict(mAP=float(r["eval_mAP_at_R"]), unique=float(r["eval_unique_code_ratio"]), dead=float(r["eval_dead_code_ratio_mean"]))
    return {}


def metrics(O, cfg, rd, e, routing):
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    n = runname(rd) + f"__e{e:03d}" + ("_cb" if routing == "cb" else ""); o = {}
    if routing == "own":
        o.update(logrow(rd, e))
    else:
        m = jl(os.path.join(O, "mideval", n + ".json"))
        if m:
            o.update(mAP=m["eval_mAP_at_R"], unique=m["eval_unique_code_ratio"], dead=m["eval_dead_code_ratio_mean"])
    g = jl(os.path.join(O, "gstrat", n + ".json"))
    if g:
        for lev in ("codon", "codeword"):
            lx = g[lev]["lexical"]; pa = lx["per_axis"]
            o[f"{lev}_Sobj"] = float(np.mean([pa[a]["R"] for a in cfg["obj"]])); o[f"{lev}_S4"] = lx["S"]["value"]
            o[f"{lev}_S4ci"] = lx["S"].get("ci95"); o[f"{lev}_axes_pos"] = sum(pa[a]["R"] > 0 for a in AX if a in pa and pa[a] is not None)
            for a in AX:
                if a in pa and pa[a] is not None:
                    o[f"{lev}_R_{a}"] = pa[a]["R"]
    sl = jl(os.path.join(O, "slot", n + ".json"))
    if sl:
        v = list(sl.values())[0]["deployed"]; o.update(cos=v["slot_token_cos_mean"], overlap=v["slot_overlap_mean"], nmi=v["nmi_mean"])
    return o


def SP_metrics_old(O, cfg, rd, e):
    """The old S2cond runs as scored in stagePD/p_<ds> with the s2c tables (slot 3 = C_activity_or_relation, verb rule): different captions
    and action rule, so only the primary / condition / scene R, S_obj and retrieval are shown, as descriptions."""
    o = {}
    g = jl(os.path.join(O, "gstrat", runname(rd) + f"__e{e:03d}.json"))
    if g:
        pa = g["codon"]["lexical"]["per_axis"]
        o = {f"codon_R_{a}": pa[a]["R"] for a in ("C_primary_object", cfg["new_axis"], "C_action", "C_scene_type") if a in pa and pa[a] is not None}
        o["codon_Sobj"] = float(np.mean([pa[a]["R"] for a in cfg["obj"]]))
    o.update(logrow(rd, e)); return o


def f(x, sign=True):
    return "—" if x is None else (f"{x:+.3f}" if sign else f"{x:.3f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(CFG)); a = ap.parse_args()
    ds = a.dataset; cfg = CFG[ds]; O = os.path.join(HERE, f"v6f_{ds}"); runs = load_runs(ds); T = cfg["T"]; NA = cfg["new_axis"]
    AXN = ["primary", NA.split("_", 1)[1], "action", "scene"]
    out = {"dataset": ds, "T": T, "new_axis": NA, "lengths": {}}
    L = [f"# Addendum W — {ds.upper()}: v6 recipe on the filled cache (primary / {NA} / action / scene)", "",
         f"Readings pre-registered in addendum W (as T) (n = 3 seeds, descriptive, no test; T = {T}). Deployed codes, codon level unless stated; OFF = "
         "the reused matched text-OFF re-scored with the new axis.", ""]
    for arm, N, off, Noff, offlabel, old in cfg["arms"]:
        ka, ko, kold = runs.get(arm, {}), runs.get(off, {}), runs.get(old, {})
        ss = [s for s in SEEDS if s in ka and s in ko]
        A = {s: metrics(O, cfg, ka[s], N, "own") for s in ss}; Acb = {s: metrics(O, cfg, ka[s], N, "cb") for s in ss}
        Fo = {s: metrics(O, cfg, ko[s], Noff, "own") for s in ss}
        R_old = {s: logrow(kold[s], N) for s in ss if s in kold}
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        d_obj = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
        d_obj_cw = {s: A[s].get("codeword_Sobj", np.nan) - Fo[s].get("codeword_Sobj", np.nan) for s in ss}
        rk = f"codon_R_{NA}"
        p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
        e = {"seeds": ss, "off_label": offlabel,
             "P1_pass_per_seed": p1, "P1": len(ss) == 3 and all(p1.values()),
             "P2_dSobj_codon": {s: round(float(v), 4) for s, v in d_obj.items()}, "P2_dSobj_codeword": {s: round(float(v), 4) for s, v in d_obj_cw.items()},
             "P2": len(ss) == 3 and all(v >= T for v in d_obj.values()),
             "P3_R_new_axis": {s: (A[s].get(rk), Fo[s].get(rk)) for s in ss}, "P3": len(ss) == 3 and all(p3.values()),
             "arm": A, "arm_codebook_mean": Acb, "off": Fo, "old_S2cond_retrieval": R_old}
        out["lengths"][f"N{N}"] = e
        e["old_S2cond_axes"] = {s: SP_metrics_old(os.path.join(HERE, f"u_{ds}"), cfg, kold[s], N) for s in ss if s in kold}
        L += ["Unfilled v6 arm V6K64apG0PS (addendum U; 11 caption rows fewer; descriptive) per seed: S_obj / R primary / condition / scene / mAP@R: "
              + "; ".join(f"{s} {f(v.get('codon_Sobj'))} / {f(v.get('codon_R_C_primary_object'))} / {f(v.get('codon_R_' + NA))} / "
                          f"{f(v.get('codon_R_C_scene_type'))} / {f(v.get('mAP'), False)}" for s, v in e["old_S2cond_axes"].items()), ""]
        L += [f"## N{N} ({arm} vs {off}; {offlabel})", "",
              "| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(" + AXN[1] + ") text / OFF | R primary / " + AXN[1] + " / action / scene | mAP@R text / OFF / unfilled PS | unique text / OFF | slot cos text / OFF |",
              "|---|---|---|---|---|---|---|---|---|"]
        for s in ss:
            x, o_, r_o = A[s], Fo[s], R_old.get(s, {})
            ci = x.get("codon_S4ci") or [None, None]
            L.append(f"| {s} | {f(x.get('codon_S4'))} [{f(ci[0])}, {f(ci[1])}] | {x.get('codon_axes_pos')} | {f(x.get('codon_Sobj'))} / {f(o_.get('codon_Sobj'))} / "
                     f"{f(d_obj[s])} | {f(x.get(rk))} / {f(o_.get(rk))} | "
                     + " / ".join(f(x.get(f"codon_R_{ax}")) for ax in ["C_primary_object", NA, "C_action", "C_scene_type"])
                     + f" | {f(x.get('mAP'), False)} / {f(o_.get('mAP'), False)} / {f(r_o.get('mAP'), False)} | {f(x.get('unique'), False)} / {f(o_.get('unique'), False)} | "
                     f"{f(x.get('cos'), False)} / {f(o_.get('cos'), False)} |")
        L += ["", f"- P1 (P-A3): {'PASS' if e['P1'] else 'fail'} {p1}", f"- P2 (P-TXT, Δ S_obj ≥ {T}): {'PASS' if e['P2'] else 'fail'} — Δ codon "
              + ", ".join(f"{v:+.3f}" for v in d_obj.values()) + "; Δ codeword " + ", ".join(f"{v:+.3f}" for v in d_obj_cw.values()),
              f"- P3 (R({AXN[1]}) > 0 and > OFF): {'PASS' if e['P3'] else 'fail'}",
              "- retrieval Δ mAP@R text − OFF: " + ", ".join(f"{A[s].get('mAP', np.nan) - Fo[s].get('mAP', np.nan):+.4f}" for s in ss)
              + "; text − unfilled PS (addendum U): " + ", ".join(f"{A[s].get('mAP', np.nan) - R_old.get(s, {}).get('mAP', np.nan):+.4f}" for s in ss),
              "- codebook-mean sibling S_obj: " + ", ".join(f(Acb[s].get("codon_Sobj")) for s in ss) + "; S4: " + ", ".join(f(Acb[s].get("codon_S4")) for s in ss), ""]
        # decoding (finals)
        Dt = {s: jl(os.path.join(O, "decoding", runname(ka[s]) + f"__e{N:03d}.json")) for s in ss}
        Do = {s: jl(os.path.join(O, "decoding", runname(ko[s]) + f"__e{Noff:03d}.json")) for s in ss}
        if all(Dt.values()) and all(Do.values()):
            own_t = np.array([Dt[s]["codon"]["own_slot"] for s in ss]); own_o = np.array([Do[s]["codon"]["own_slot"] for s in ss])
            adv_t = np.array([Dt[s]["codon"]["own_slot_advantage"] for s in ss]); adv_o = np.array([Do[s]["codon"]["own_slot_advantage"] for s in ss])
            e["decoding"] = {"own_text": own_t.round(4).tolist(), "own_off": own_o.round(4).tolist(), "adv_text": adv_t.round(4).tolist(), "adv_off": adv_o.round(4).tolist()}
            L += ["Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; "
                  "seeds with text > OFF", ""]
            for j, an in enumerate(AXN):
                L.append(f"- {an}: own {own_t[:, j].mean():.3f} / {own_o[:, j].mean():.3f}; advantage {adv_t[:, j].mean():+.3f} / {adv_o[:, j].mean():+.3f}; "
                         f"text > OFF (own) {int((own_t[:, j] > own_o[:, j]).sum())}/{len(ss)}")
            L.append("")
        # matrices (finals)
        Mt = [jl(os.path.join(O, "matrix", runname(ka[s]) + f"__e{N:03d}.json")) for s in ss]
        Mo = [jl(os.path.join(O, "matrix", runname(ko[s]) + f"__e{Noff:03d}.json")) for s in ss]
        if all(Mt) and all(Mo):
            mt = np.mean([m["codon"]["lexical"]["matrix"]["R_slot_by_axis"] for m in Mt], 0); mo = np.mean([m["codon"]["lexical"]["matrix"]["R_slot_by_axis"] for m in Mo], 0)
            e["matrix_text_mean"] = mt.round(4).tolist(); e["matrix_off_mean"] = mo.round(4).tolist()
            L += ["Slot × axis matrix R[slot, axis] (rows slots 1–4, columns " + " / ".join(AXN) + "), mean over seeds:", ""]
            L += [f"- text slot {i + 1}: " + " ".join(f"{v:+.3f}" for v in mt[i]) for i in range(4)]
            L += [f"- OFF  slot {i + 1}: " + " ".join(f"{v:+.3f}" for v in mo[i]) for i in range(4)] + [""]
        # epoch curves
        eps = sorted({int(os.path.basename(d)[1:]) for s in ss for d in [os.path.join(ka[s], "epoch_ckpt", x) for x in os.listdir(os.path.join(ka[s], "epoch_ckpt"))]
                      if os.path.basename(d).startswith("e") and not d.endswith("_cb")})
        curve = {}
        L += ["Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(" + AXN[1] + "), slot cos", ""]
        for ep in eps:
            at = [metrics(O, cfg, ka[s], ep, "own") for s in ss]; ot = [metrics(O, cfg, ko[s], ep, "own") for s in ss] if ep <= Noff else []
            mm = lambda lst, k: float(np.nanmean([x.get(k, np.nan) for x in lst])) if lst else None
            curve[ep] = {k: (mm(at, k), mm(ot, k)) for k in ("mAP", "codon_S4", "codon_Sobj", rk, "cos")}
            L.append(f"- e{ep:03d}: " + "; ".join(f"{k} {f(v[0], k != 'mAP' and k != 'cos')} / {f(v[1], k != 'mAP' and k != 'cos')}" for k, v in curve[ep].items()))
        e["epoch_curve"] = curve; L.append("")
    # P4 label nMI of the slot-2 codon
    ln = jl(os.path.join(O, "labelnmi", "labelnmi.json"))
    if ln:
        names = ln["labels"]; byrun = {runname(os.path.dirname(os.path.dirname(rd))) + "__" + os.path.basename(rd): v["nmi_corrected_per_slot"] for rd, v in ln["runs"].items()}
        L += ["## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)", ""]
        out["P4"] = {}
        for arm, N, off, Noff, offlabel, old in cfg["arms"]:
            ka, ko = runs.get(arm, {}), runs.get(off, {}); ss = [s for s in SEEDS if s in ka and s in ko]
            gt = lambda rd, e_, lab, m: byrun.get(runname(rd) + f"__e{e_:03d}", {}).get(lab, [None] * 5)[m]
            labs = cfg["labels"] or names
            res = {}
            for lab in labs:
                t = [gt(ka[s], N, lab, 2) for s in ss]; o_ = [gt(ko[s], Noff, lab, 2) for s in ss]
                res[lab] = {"text_slot2": t, "off_slot2": o_, "text_gt_off": sum(1 for x, y in zip(t, o_) if x is not None and y is not None and x > y)}
            if cfg["labels"]:
                p4 = all(res[l]["text_gt_off"] == len(ss) for l in labs)
                L.append(f"- N{N}: " + "; ".join(f"{l} slot 2 text {np.mean([x for x in res[l]['text_slot2'] if x is not None]):.3f} / OFF "
                                                f"{np.mean([x for x in res[l]['off_slot2'] if x is not None]):.3f} ({res[l]['text_gt_off']}/{len(ss)})" for l in labs)
                         + f" → P4 {'PASS' if p4 else 'fail'}")
            else:
                mt = [np.nanmean([gt(ka[s], N, l, 2) if gt(ka[s], N, l, 2) is not None else np.nan for l in labs]) for s in ss]
                mo = [np.nanmean([gt(ko[s], Noff, l, 2) if gt(ko[s], Noff, l, 2) is not None else np.nan for l in labs]) for s in ss]
                p4 = all(x > y for x, y in zip(mt, mo)) and len(ss) == 3
                res = {"mean_text_slot2": mt, "mean_off_slot2": mo}
                L.append(f"- N{N}: mean over {len(labs)} categories, slot 2 text " + ", ".join(f"{x:.4f}" for x in mt) + " / OFF " + ", ".join(f"{x:.4f}" for x in mo)
                         + f" → P4 {'PASS' if p4 else 'fail'}")
            out["P4"][f"N{N}"] = {"pass": p4, "per_label": res}
        L.append("")
    # P5 permutation
    pr = runs.get(cfg["perm"], {}); ss = [s for s in SEEDS if s in pr]; N = cfg["perm_N"]
    M = {s: jl(os.path.join(O, "matrix", runname(pr[s]) + f"__e{N:03d}.json")) for s in ss}
    if ss and all(M.values()):
        Rm = {s: np.array(M[s]["codon"]["lexical"]["matrix"]["R_slot_by_axis"], dtype=float) for s in ss}
        r41 = [Rm[s][3, 0] for s in ss]; r11 = [Rm[s][0, 0] for s in ss]; rn1 = [Rm[s][0, 1] for s in ss]; rn2 = [Rm[s][1, 1] for s in ss]
        follows = len(ss) == 3 and all(x >= T for x in r41) and all(x > y for x, y in zip(r41, r11))
        stays = sum(y >= T for y in r11) >= 2 and sum(x < T for x in r41) >= 2
        newax = len(ss) == 3 and all(x > y for x, y in zip(rn1, rn2))
        out["P5"] = {"R_slot4_primary": r41, "R_slot1_primary": r11, "R_slot1_newaxis": rn1, "R_slot2_newaxis": rn2,
                     "primary_reading": "FOLLOWS" if follows else ("STAYS" if stays else "PARTIAL"), "new_axis_moves": newax,
                     "matrix_perm_mean": np.mean([Rm[s] for s in ss], 0).round(4).tolist(), "perm_mAP": [logrow(pr[s], N).get("mAP") for s in ss]}
        L += [f"## P5 axis permutation (1,2,3,0) at N{N}", "",
              f"- R[slot 4, primary] {', '.join(f'{x:+.3f}' for x in r41)}; R[slot 1, primary] {', '.join(f'{x:+.3f}' for x in r11)} → {out['P5']['primary_reading']}",
              f"- R[slot 1, {AXN[1]}] {', '.join(f'{x:+.3f}' for x in rn1)} vs R[slot 2, {AXN[1]}] {', '.join(f'{x:+.3f}' for x in rn2)} → new axis moves: {newax}",
              "- permuted matrix (mean): " + " | ".join(" ".join(f"{v:+.3f}" for v in r) for r in out["P5"]["matrix_perm_mean"]),
              "- permuted val mAP@R: " + ", ".join(f(x, False) for x in out["P5"]["perm_mAP"]), ""]
    json.dump(out, open(os.path.join(HERE, f"summary_v6f_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_V6F_{ds.upper()}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
