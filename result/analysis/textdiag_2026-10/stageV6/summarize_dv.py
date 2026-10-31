"""Addendum DV summary (2026-10-28; from summarize_aa2.py; written before the arm cells finish; rule fixed in addendum DV = the AA / AB / AA2 rule):
dense slot values on the v6 COCO recipe, N44, each arm vs its comparator, paired by seed.
  DV     (V6c1fK64apG0PSDV)     vs the base V6c1fK64apG0PS      — mechanism: mean Δ deployed top-1 of the plan > 0
  AA2-DV (V6c1fK64apG0PSAe15DV) vs AA2-015 V6c1fK64apG0PSAe15  — mechanism: mean Δ deployed slot-token cosine < 0 (base reported alongside)
  DV-TV  (V6c1fK64apG0PSDVTV)   vs DV                           — mechanism: mean Δ deployed top-1 > 0 (summarised once its runs exist)
Claim: mean Δ deployed codon S4 >= 0 and P1 + P2 + P3 3/3 (vs the matched text-OFF S2cK64G0OFF N44). Guards: mean Δ val mAP@R >= -.008,
Δ unique >= -.05, Δ deployed slot-token cosine <= +.05 (top-1-mechanism arms), every axis Δ R >= -T/2. ADOPT-CANDIDATE if all hold.
Scores: arms from stageV6/vdv_coco/ (DV-TV: vdvtv_coco/), base and OFF from v6c1f_coco/, AA2-015 from vaa2_coco/ (same scorers, cache, captions).
Router readings: stageRA/out/dv_{t1,gr,rp}_<eval_runs arm label>_s<seed>.json (router_dv.sh, snapshot ra_20261028; comparators re-measured alike).
Reported: caption-routed top-1, entries, slots per patch, codeword agreement, plan agreement, Code-to-Word AP (own slot, codon), axis-exclusive R,
and for AA2-DV the deltas against the base. n = 3, descriptive, no test."""
import argparse, csv, json, os

import numpy as np

import summarize_c1f as C1

HERE = C1.HERE; RA = os.path.join(os.path.dirname(HERE), "stageRA", "out")
f = C1.f
N, OFF, BASE = 44, "S2cK64G0OFF_N44", "V6c1fK64apG0PS_N44"
RP = "dv"                                                      # router-output prefix (router_dv.sh)
ARMS = [("V6c1fK64apG0PSDV", "DV (dense keys + dense values through the visual adapter)", BASE, "vdv", "v6c1f", "top1"),
        ("V6c1fK64apG0PSAe15DV", "AA2-DV (frozen CLIP-space routing, epsilon .15 -> .015, + dense values)", "V6c1fK64apG0PSAe15_N44", "vdv", "vaa2", "cos"),
        ("V6c1fK64apG0PSDVTV", "DV-TV (DV + per-slot text<->visual contrastive)", "V6c1fK64apG0PSDV_N44", "vdvtv", "vdv", "top1")]


def d4(O, rd, AX):
    d = C1.jl(os.path.join(O, "d4d6", C1.runname(rd) + f"__e{N:03d}.json"))
    if not d:
        return None
    v = [d["D4_pairwise"][a]["p_same_codeword_train_vs_deploy"] for a in AX if a in d["D4_pairwise"]]
    assert len(v) == 4, (rd, list(d["D4_pairwise"]))
    return float(np.mean(v))


def lastlog(rd):
    rows = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if int(r["epoch"]) == N]
    r = rows[0] if rows else {}
    g = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
    return {"plan_agree": g("train_free_plan_agree"), "tv": g("train_loss_text_preq_contrastive")}


def router(arm, seed):
    pre = next((q for q in (RP, "dvtv") if os.path.exists(os.path.join(RA, f"{q}_t1_{arm}_s{seed}.json"))), RP)   # DV-TV runs: prefix dvtv
    t1 = C1.jl(os.path.join(RA, f"{pre}_t1_{arm}_s{seed}.json")); gr = C1.jl(os.path.join(RA, f"{pre}_gr_{arm}_s{seed}.json"))
    rp = C1.jl(os.path.join(RA, f"{pre}_rp_{arm}_s{seed}.json")); o = {}
    if t1:
        D, T = t1["spaces"]["adapted_D"], t1["spaces"]["adapted_T"]
        o["top1_D"] = float(np.mean([D["primary_top1_plan_premask"]["mean"], D["other_top1_plan_premask"]["mean"]]))
        o["top1_T"] = float(np.mean([T["primary_top1_plan_premask"]["mean"], T["other_top1_plan_premask"]["mean"]]))
    if gr:
        D = gr["modes"]["D"]
        o.update(entry_p=D["primary"]["entry"][0]["mean"], entry_o=D["other"]["entry"][1]["mean"], entry_bg=D["background"]["entry"][3]["mean"])
    if rp:
        o["k_mean"] = rp["modes"]["D"]["k_mean"]["mean"]
    return o


def scs(arm, seed):
    """Slot CLIPScore (deployment plans) from stageRA/out_scs: the arm's dv_ file, else the validation run's val_ file (same code and snapshot)."""
    for pre in ("dv", "dvtv", "val"):
        j = C1.jl(os.path.join(os.path.dirname(RA), "out_scs", f"{pre}_{arm}_s{seed}.json"))
        if j:
            D = j["modes"]["D"]["slots"]
            return {"scs_obj": D["C_primary_object"]["slot_clipscore"], "scs_oth": D["C_other_object"]["slot_clipscore"],
                    "scs_scene": D["C_scene_type"]["slot_clipscore"], "scs_action_gap": D["C_action"]["gap_minus_random"]["mean"]}
    return {}


def extra(O, rd, AX):
    """Code-to-Word AP (codon, own slot, per axis + mean) and axis-exclusive R (codon) of the final checkpoint."""
    n = C1.runname(rd) + f"__e{N:03d}"; o = {}
    dec = C1.jl(os.path.join(O, "decoding", n + ".json"))
    if dec:
        own = dec["codon"]["own_slot"]; o["c2w_mean"] = float(np.mean(own)); o.update({f"c2w_{a}": float(v) for a, v in zip(AX, own)})
    g = C1.jl(os.path.join(O, "gstrat", n + ".json"))
    if g and g["codon"].get("lexical_axis_exclusive"):
        ex = g["codon"]["lexical_axis_exclusive"]; o["xS4"] = ex["S"]["value"]
        o.update({f"xR_{a}": ex["per_axis"][a]["R"] for a in AX if ex["per_axis"].get(a) is not None})
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="coco", choices=["coco"]); a = ap.parse_args()
    ds = a.dataset; cfg = C1.CFG[ds]; T = cfg["T"]; runs = C1.load_runs(ds)
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    Obase = os.path.join(HERE, f"v6c1f_{ds}"); kb, ko = runs.get(BASE, {}), runs.get(OFF, {})
    out = {"dataset": ds, "T": T, "arms": {}}
    L = [f"# Addendum DV — {ds.upper()} N44: dense slot values on the v6 recipe", "",
         f"Paired by seed with each arm's comparator; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. Rule fixed in addendum DV.", ""]
    for arm_name, label, comp, odir, cdir, mech in ARMS:
        arm = f"{arm_name}_N{N}"; ka, kc = runs.get(arm, {}), runs.get(comp, {})
        ss = [s for s in C1.SEEDS if s in ka and s in kc and s in ko and s in kb]
        if not ss:
            L += [f"## {label}: {arm} — no runs yet", ""]; continue
        Oa, Oc = os.path.join(HERE, f"{odir}_{ds}"), os.path.join(HERE, f"{cdir}_{ds}")
        A = {s: {**C1.metrics(Oa, cfg, ka[s], N, "own"), **extra(Oa, ka[s], AX)} for s in ss}
        Cm = {s: {**C1.metrics(Oc, cfg, kc[s], N, "own"), **extra(Oc, kc[s], AX)} for s in ss}
        Bm = {s: C1.metrics(Obase, cfg, kb[s], N, "own") for s in ss}
        for s in ss:
            A[s].update(scs(arm, s)); Cm[s].update(scs(comp, s))
        Fo = {s: C1.metrics(Obase, cfg, ko[s], N, "own") for s in ss}
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
        rk = f"codon_R_{cfg['new_axis']}"; p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
        okp = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()) and all(p3.values())
        RA_, RC_, RB_ = {s: router(arm, s) for s in ss}, {s: router(comp, s) for s in ss}, {s: router(BASE, s) for s in ss}
        DA, DC = {s: d4(Oa, ka[s], AX) for s in ss}, {s: d4(Oc, kc[s], AX) for s in ss}
        LG, LC = {s: lastlog(ka[s]) for s in ss}, {s: lastlog(kc[s]) for s in ss}
        RK = ("top1_D", "top1_T", "entry_p", "entry_o", "entry_bg", "k_mean")
        MK = (("S4", "codon_S4"), ("mAP", "mAP"), ("unique", "unique"), ("cos", "cos"), ("c2w", "c2w_mean"), ("xS4", "xS4"),
              ("scs_obj", "scs_obj"), ("scs_oth", "scs_oth"), ("scs_scene", "scs_scene"), ("scs_action_gap", "scs_action_gap"))
        pool = {k: [] for k in list(RK) + [k for k, _ in MK] + ["agree"] + AX + [f"x_{x}" for x in AX]}
        pool_b = {k: [] for k in ("top1_D", "S4", "mAP", "unique", "cos") + tuple(AX)}
        for s in ss:
            for k in RK:
                pool[k].append(RA_[s].get(k, np.nan) - RC_[s].get(k, np.nan))
            pool["agree"].append((DA[s] if DA[s] is not None else np.nan) - (DC[s] if DC[s] is not None else np.nan))
            for k, mk in MK:
                pool[k].append(A[s].get(mk, np.nan) - Cm[s].get(mk, np.nan))
            for x in AX:
                pool[x].append(A[s].get(f"codon_R_{x}", np.nan) - Cm[s].get(f"codon_R_{x}", np.nan))
                pool[f"x_{x}"].append(A[s].get(f"xR_{x}", np.nan) - Cm[s].get(f"xR_{x}", np.nan))
            pool_b["top1_D"].append(RA_[s].get("top1_D", np.nan) - RB_[s].get("top1_D", np.nan))
            for k, mk in (("S4", "codon_S4"), ("mAP", "mAP"), ("unique", "unique"), ("cos", "cos")):
                pool_b[k].append(A[s].get(mk, np.nan) - Bm[s].get(mk, np.nan))
            for x in AX:
                pool_b[x].append(A[s].get(f"codon_R_{x}", np.nan) - Bm[s].get(f"codon_R_{x}", np.nan))
        mean = lambda v: float(np.nanmean(v)) if np.isfinite(np.asarray(v, float)).any() else float("nan")
        m = {k: mean(v) for k, v in pool.items()}; mb = {k: mean(v) for k, v in pool_b.items()}
        npairs = {k: int(np.isfinite(np.asarray(v, float)).sum()) for k, v in pool.items()}
        mech_ok = (m["top1_D"] > 0) if mech == "top1" else (m["cos"] < 0)
        rule = {f"mechanism_{'top1_D' if mech == 'top1' else 'cos'}": mech_ok, "claim_S4": m["S4"] >= 0, "claim_P123": okp,
                "guard_mAP": m["mAP"] >= -.008, "guard_unique": m["unique"] >= -.05, "guard_axes": all(m[x] >= -T / 2 for x in AX),
                "complete": npairs["S4"] == 3 and (npairs["top1_D"] == 3 if mech == "top1" else npairs["cos"] == 3)}
        if mech == "top1":
            rule["guard_cos"] = m["cos"] <= .05
        verdict = "ADOPT-CANDIDATE" if all(rule.values()) else "NOT carried forward"
        out["arms"][arm] = {"comparator": comp, "seeds": ss, "P1": p1, "P2": p2, "P3": p3, "arm": A, "comparator_scores": Cm, "base": Bm,
                            "router_arm": RA_, "router_comparator": RC_, "router_base": RB_, "d4d6_arm": DA, "d4d6_comparator": DC,
                            "log_arm": LG, "log_comparator": LC, "pooled_deltas": m, "pooled_deltas_vs_base": mb, "n_pairs": npairs,
                            "rule": rule, "verdict": verdict}
        L += [f"## {label}: {arm} vs {comp}", "",
              "| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in ss:
            x, y, ra, rc = A[s], Cm[s], RA_[s], RC_[s]
            L.append(f"| {s} | {f(ra.get('top1_D'), False)} / {f(rc.get('top1_D'), False)} | {f(ra.get('top1_T'), False)} / {f(rc.get('top1_T'), False)} | "
                     + " / ".join(f(ra.get(k), False) for k in ("entry_p", "entry_o", "entry_bg")) + " | " + " / ".join(f(rc.get(k), False) for k in ("entry_p", "entry_o", "entry_bg"))
                     + f" | {f(ra.get('k_mean'), False)} / {f(rc.get('k_mean'), False)} | {f(x.get('codon_S4'))} / {f(y.get('codon_S4'))} | "
                     + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX) + " | " + " / ".join(f(y.get(f'codon_R_{z}')) for z in AX)
                     + f" | {f(x.get('c2w_mean'), False)} / {f(y.get('c2w_mean'), False)} | {f(x.get('mAP'), False)} / {f(y.get('mAP'), False)} | "
                     f"{f(x.get('unique'), False)} / {f(y.get('unique'), False)} | {f(x.get('cos'), False)} / {f(y.get('cos'), False)} | "
                     f"{f(DA[s], False)} / {f(DC[s], False)} | {f(LG[s]['plan_agree'], False)} / {f(LC[s]['plan_agree'], False)} | {f(LG[s]['tv'], False)} |")
        mk_line = (f"- mechanism: mean Δ deployed top-1 {m['top1_D']:+.3f} (> 0): {mech_ok}" if mech == "top1"
                   else f"- mechanism: mean Δ deployed slot-token cosine {m['cos']:+.3f} (< 0): {mech_ok}")
        L += ["", f"- P1 {p1}; P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]}; P3 {p3} → {'hold' if okp else 'FAIL'}", mk_line,
              f"- claim: mean Δ codon S4 {m['S4']:+.3f} (≥ 0): {rule['claim_S4']}; P1 + P2 + P3: {okp}",
              f"- guards: Δ mAP@R {m['mAP']:+.4f} (≥ −.008) {rule['guard_mAP']}; Δ unique {m['unique']:+.3f} (≥ −.05) {rule['guard_unique']}; "
              + (f"Δ slot cos {m['cos']:+.3f} (≤ +.05) {rule['guard_cos']}; " if mech == "top1" else "")
              + "Δ R per axis " + " / ".join(f"{m[x]:+.3f}" for x in AX) + f" (≥ −{T / 2:.3f}) {rule['guard_axes']}; complete {rule['complete']}",
              f"- reported: Δ caption-routed top-1 {m['top1_T']:+.3f}; Δ entries {m['entry_p']:+.3f} / {m['entry_o']:+.3f} / {m['entry_bg']:+.3f}; "
              f"Δ slots per patch {m['k_mean']:+.3f}; Δ codeword agreement {m['agree']:+.4f}; Δ Code-to-Word AP {m['c2w']:+.3f}; "
              f"Δ exclusive S4 {m['xS4']:+.3f}, per axis " + " / ".join(f"{m['x_' + x]:+.3f}" for x in AX),
              "- Slot CLIPScore (deployment; reported only) object / other / scene, arm: " + " ; ".join(
                  f"s{s} " + " / ".join(f(A[s].get(k), False) for k in ("scs_obj", "scs_oth", "scs_scene")) for s in ss)
              + f"; Δ vs comparator {m['scs_obj']:+.3f} / {m['scs_oth']:+.3f} / {m['scs_scene']:+.3f}; Δ action gap {m['scs_action_gap']:+.4f}",
              (f"- vs the base: Δ top-1 {mb['top1_D']:+.3f}; Δ S4 {mb['S4']:+.3f}; Δ mAP@R {mb['mAP']:+.4f}; Δ unique {mb['unique']:+.3f}; Δ slot cos {mb['cos']:+.3f}; "
               "Δ R per axis " + " / ".join(f"{mb[x]:+.3f}" for x in AX)) if comp != BASE else "- (comparator is the base)",
              f"- **{verdict}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_dv_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_DV_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
