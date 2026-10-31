"""Addendum PDSTC summary (2026-10-29; copy of summarize_pds.py: router prefix "pdstc" added first). Original header follows.
Addendum PDS summary (2026-10-29; copy of summarize_sot.py: router prefix "pds" added and each router file looked up by its own prefix
(so the Z-C readings of D3, which have no top-1 file, are found); axis guard = rule (b) of the 2026-10-29 user decision (fails if >= 2 of 3
seeds have seed-paired ΔR < -T/2; the mean ΔR is reported); --rule_b 0 keeps the old mean rule for replay; alongside (out_tag pds): PDS − PDT,
PDS − D3 and (PDT − base) + (D3 − base); Δ vs the anchor recipe B0 (.6356, reported); titles changed; replayed on PDT and SOT before any PDS
run is scored). Original header of summarize_sot.py:
Addendum SOT summary (2026-10-29; copy of summarize_pdt.py: router prefix "sot" added, mechanism "kD" (deployed slots per patch,
router_probe mode D k_mean, < 0) added, caption-routed slots per patch (mode T k_mean) reported, titles changed; replayed on PDT before any
SOT run is scored). Original header of summarize_pdt.py:
Addendum PDT summary (2026-10-28; copy of summarize_sntc.py: router prefix "pdt" added, mechanism "top1T" (caption-routed top-1 > 0)
added, title changed; replayed on TC before any PDT run is scored). Original header of summarize_sntc.py:
Addenda SN / TC summary (2026-10-28; copy of summarize_tv.py: router prefix "sntc" added, mechanism "tcos" (T-mode slot-token cosine
of the model output < 0) added, titles changed; replayed on TV before any SN / TC run is scored). Original header of summarize_tv.py:
Addendum TV summary (2026-10-28; from summarize_dv.py; written before any TV run is scored; rule fixed in addendum TV = the addendum-DV rule
with the mechanism endpoint chosen for this arm): the per-slot t<->v term on the residual-value COCO base, N44, paired by seed with the base.
  TV (V6c1fK64apG0PSTV) vs the base V6c1fK64apG0PS — mechanism: mean Δ Code-to-Word AP (codon, own slot, 4-axis mean) > 0
Claim: mean Δ deployed codon S4 >= 0 and P1 + P2 + P3 3/3 (vs the matched text-OFF S2cK64G0OFF N44). Guards: mean Δ val mAP@R >= -.008,
Δ unique >= -.05, Δ deployed slot-token cosine <= +.05, every axis Δ R >= -T/2. ADOPT-CANDIDATE if all hold.
Reported alongside (not gates): TV − DV-TV per seed, and the per-axis Δ R of TV − base next to DV-TV − DV.
Scores: TV from stageV6/vtv_coco/, base and OFF from v6c1f_coco/, DV from vdv_coco/, DV-TV from vdvtv_coco/ (same scorers, cache, captions).
Router readings: stageRA/out/<prefix>_{t1,gr,rp}_<arm>_s<seed>.json, prefix tv (router_tv.sh), dv (base, DV), dvtv (DV-TV).
--arm/--comp/--odir/--cdir/--mech/--out_tag replay the reducer on another arm (pre-launch check: DV-TV vs DV must reproduce summary_dv_coco.json).
n = 3, descriptive, no test."""
import argparse, json, os

import numpy as np

import summarize_c1f as C1
import summarize_dv as D

HERE = C1.HERE; RA = D.RA
f = C1.f
N, OFF, BASE = 44, "S2cK64G0OFF_N44", "V6c1fK64apG0PS_N44"
PREFIXES = ("pdstc", "pds", "sot", "pdt", "sntc", "tv", "dv", "dvtv", "zc")
ANCHOR_B0 = {"coco": 0.6356}   # anchor recipe B0, 3-seed val mAP@R (MODI 2026-10-07 Stage 1)


def router(arm, seed):
    pick = lambda kind: next((os.path.join(RA, f"{q}_{kind}_{arm}_s{seed}.json") for q in PREFIXES
                              if os.path.exists(os.path.join(RA, f"{q}_{kind}_{arm}_s{seed}.json"))), os.path.join(RA, f"{PREFIXES[0]}_{kind}_{arm}_s{seed}.json"))
    t1 = C1.jl(pick("t1")); gr = C1.jl(pick("gr")); rp = C1.jl(pick("rp")); o = {}
    if t1:
        Dd, T = t1["spaces"]["adapted_D"], t1["spaces"]["adapted_T"]
        o["top1_D"] = float(np.mean([Dd["primary_top1_plan_premask"]["mean"], Dd["other_top1_plan_premask"]["mean"]]))
        o["top1_T"] = float(np.mean([T["primary_top1_plan_premask"]["mean"], T["other_top1_plan_premask"]["mean"]]))
    if gr:
        Dd = gr["modes"]["D"]
        o.update(entry_p=Dd["primary"]["entry"][0]["mean"], entry_o=Dd["other"]["entry"][1]["mean"], entry_bg=Dd["background"]["entry"][3]["mean"])
    if rp:
        o["k_mean"] = rp["modes"]["D"]["k_mean"]["mean"]
        o["tcos_D"] = rp["modes"]["D"]["slot_token_cos_model_out"]["mean"]
        if "T" in rp["modes"]:
            o["tcos_T"] = rp["modes"]["T"]["slot_token_cos_model_out"]["mean"]
            o["k_mean_T"] = rp["modes"]["T"]["k_mean"]["mean"]
    return o


def scs(arm, seed):
    """Slot CLIPScore (deployment plans) from stageRA/out_scs: the arm's tv_/dv_/dvtv_ file, else the validation run's val_ file."""
    for pre in PREFIXES + ("val",):
        j = C1.jl(os.path.join(os.path.dirname(RA), "out_scs", f"{pre}_{arm}_s{seed}.json"))
        if j:
            Dd = j["modes"]["D"]["slots"]
            return {"scs_obj": Dd["C_primary_object"]["slot_clipscore"], "scs_oth": Dd["C_other_object"]["slot_clipscore"],
                    "scs_scene": Dd["C_scene_type"]["slot_clipscore"], "scs_action_gap": Dd["C_action"]["gap_minus_random"]["mean"]}
    return {}


def scores(O, cfg, rd, AX):
    return {**C1.metrics(O, cfg, rd, N, "own"), **D.extra(O, rd, AX)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="coco", choices=["coco"])
    ap.add_argument("--arm", default="V6c1fK64apG0PSTV"); ap.add_argument("--comp", default=BASE)
    ap.add_argument("--odir", default="vtv"); ap.add_argument("--cdir", default="v6c1f"); ap.add_argument("--mech", default="c2w", choices=["c2w", "top1", "tcos", "top1T", "kD"])
    ap.add_argument("--out_tag", default="tv"); ap.add_argument("--rule_b", type=int, default=1); a = ap.parse_args()
    ds = a.dataset; cfg = C1.CFG[ds]; T = cfg["T"]; runs = C1.load_runs(ds)
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    Obase = os.path.join(HERE, f"v6c1f_{ds}"); kb, ko = runs.get(BASE, {}), runs.get(OFF, {})
    arm, comp, mech = f"{a.arm}_N{N}", a.comp, a.mech
    out = {"dataset": ds, "T": T, "arms": {}}
    L = [f"# Addendum PDS(TC) — {ds.upper()} N44: {a.arm} vs {a.comp} (mechanism {mech}; tag {a.out_tag})", "",
         f"Paired by seed with the comparator; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).", ""]
    ka, kc = runs.get(arm, {}), runs.get(comp, {})
    ss = [s for s in C1.SEEDS if s in ka and s in kc and s in ko and s in kb]
    if not ss:
        L += [f"## {arm} — no runs yet", ""]; print("\n".join(L)); return
    Oa, Oc = os.path.join(HERE, f"{a.odir}_{ds}"), os.path.join(HERE, f"{a.cdir}_{ds}")
    A = {s: scores(Oa, cfg, ka[s], AX) for s in ss}; Cm = {s: scores(Oc, cfg, kc[s], AX) for s in ss}
    Bm = {s: C1.metrics(Obase, cfg, kb[s], N, "own") for s in ss}
    for s in ss:
        A[s].update(scs(arm, s)); Cm[s].update(scs(comp, s))
    Fo = {s: C1.metrics(Obase, cfg, ko[s], N, "own") for s in ss}
    p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
    p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
    rk = f"codon_R_{cfg['new_axis']}"; p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
    okp = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()) and all(p3.values())
    RA_, RC_ = {s: router(arm, s) for s in ss}, {s: router(comp, s) for s in ss}
    DA, DC = {s: D.d4(Oa, ka[s], AX) for s in ss}, {s: D.d4(Oc, kc[s], AX) for s in ss}
    LG, LC = {s: D.lastlog(ka[s]) for s in ss}, {s: D.lastlog(kc[s]) for s in ss}
    RK = ("top1_D", "top1_T", "entry_p", "entry_o", "entry_bg", "k_mean", "k_mean_T", "tcos_T", "tcos_D")
    MK = (("S4", "codon_S4"), ("mAP", "mAP"), ("unique", "unique"), ("cos", "cos"), ("c2w", "c2w_mean"), ("xS4", "xS4"),
          ("scs_obj", "scs_obj"), ("scs_oth", "scs_oth"), ("scs_scene", "scs_scene"), ("scs_action_gap", "scs_action_gap"))
    pool = {k: [] for k in list(RK) + [k for k, _ in MK] + ["agree"] + AX + [f"x_{x}" for x in AX] + [f"c2w_{x}" for x in AX]}
    for s in ss:
        for k in RK:
            pool[k].append(RA_[s].get(k, np.nan) - RC_[s].get(k, np.nan))
        pool["agree"].append((DA[s] if DA[s] is not None else np.nan) - (DC[s] if DC[s] is not None else np.nan))
        for k, mk in MK:
            pool[k].append(A[s].get(mk, np.nan) - Cm[s].get(mk, np.nan))
        for x in AX:
            pool[x].append(A[s].get(f"codon_R_{x}", np.nan) - Cm[s].get(f"codon_R_{x}", np.nan))
            pool[f"x_{x}"].append(A[s].get(f"xR_{x}", np.nan) - Cm[s].get(f"xR_{x}", np.nan))
            pool[f"c2w_{x}"].append(A[s].get(f"c2w_{x}", np.nan) - Cm[s].get(f"c2w_{x}", np.nan))
    mean = lambda v: float(np.nanmean(v)) if np.isfinite(np.asarray(v, float)).any() else float("nan")
    m = {k: mean(v) for k, v in pool.items()}
    npairs = {k: int(np.isfinite(np.asarray(v, float)).sum()) for k, v in pool.items()}
    mech_ok = (m["k_mean"] < 0) if mech == "kD" else (m["c2w"] > 0) if mech == "c2w" else (m["tcos_T"] < 0) if mech == "tcos" else (m["top1_T"] > 0) if mech == "top1T" else (m["top1_D"] > 0)
    rule = {f"mechanism_{ {'c2w': 'c2w', 'tcos': 'tcos_T', 'top1T': 'top1_T', 'kD': 'k_mean'}.get(mech, 'top1_D') }": mech_ok, "claim_S4": m["S4"] >= 0, "claim_P123": okp,
            "guard_mAP": m["mAP"] >= -.008, "guard_unique": m["unique"] >= -.05, "guard_cos": m["cos"] <= .05,
            "guard_axes": (all(sum(v < -T / 2 for v in pool[x] if np.isfinite(v)) < 2 for x in AX) if a.rule_b else all(m[x] >= -T / 2 for x in AX)),
            "complete": npairs["S4"] == 3 and npairs["cos"] == 3 and npairs[{"c2w": "c2w", "tcos": "tcos_T", "top1T": "top1_T", "kD": "k_mean"}.get(mech, "top1_D")] == 3}
    verdict = "ADOPT-CANDIDATE" if all(rule.values()) else "NOT carried forward"
    rec = {"comparator": comp, "seeds": ss, "P1": p1, "P2": p2, "P3": p3, "arm": A, "comparator_scores": Cm, "base": Bm,
           "router_arm": RA_, "router_comparator": RC_, "d4d6_arm": DA, "d4d6_comparator": DC, "log_arm": LG, "log_comparator": LC,
           "pooled_deltas": m, "n_pairs": npairs, "rule": rule, "verdict": verdict}
    L += [f"## {arm} vs {comp}", "",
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
    mk_line = (f"- mechanism: mean Δ deployed slots per patch {m['k_mean']:+.3f} (< 0): {mech_ok}; caption-routed {m['k_mean_T']:+.3f} (reported)") if mech == "kD" else (f"- mechanism: mean Δ Code-to-Word AP {m['c2w']:+.3f} (> 0): {mech_ok}; per axis " + " / ".join(f"{m['c2w_' + x]:+.3f}" for x in AX)
               + f"; Δ deployed top-1 {m['top1_D']:+.3f} (reported)") if mech == "c2w" else (f"- mechanism: mean Δ caption-routed slot-token cosine {m['tcos_T']:+.4f} (< 0): {mech_ok}; deployed {m['tcos_D']:+.4f} (reported)" if mech == "tcos" else f"- mechanism: mean Δ caption-routed top-1 {m['top1_T']:+.3f} (> 0): {mech_ok}; Δ deployed top-1 {m['top1_D']:+.3f} (reported)" if mech == "top1T" else f"- mechanism: mean Δ deployed top-1 {m['top1_D']:+.3f} (> 0): {mech_ok}")
    L += ["", f"- P1 {p1}; P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]}; P3 {p3} → {'hold' if okp else 'FAIL'}", mk_line,
          f"- claim: mean Δ codon S4 {m['S4']:+.3f} (≥ 0): {rule['claim_S4']}; P1 + P2 + P3: {okp}",
          f"- guards: Δ mAP@R {m['mAP']:+.4f} (≥ −.008) {rule['guard_mAP']}; Δ unique {m['unique']:+.3f} (≥ −.05) {rule['guard_unique']}; "
          f"Δ slot cos {m['cos']:+.3f} (≤ +.05) {rule['guard_cos']}; Δ R per axis " + " / ".join(f"{m[x]:+.3f}" for x in AX)
          + (f" (rule (b): fails if >= 2 of 3 seeds < −{T / 2:.3f}; seeds below per axis " + " / ".join(str(sum(v < -T / 2 for v in pool[x] if np.isfinite(v))) for x in AX)
             if a.rule_b else f" (≥ −{T / 2:.3f})") + f" {rule['guard_axes']}; complete {rule['complete']}",
          "- per-seed Δ R primary / other / action / scene: " + " ; ".join(f"s{s} " + " / ".join(f"{pool[x][i]:+.3f}" for x in AX) for i, s in enumerate(ss)),
          f"- reported: Δ caption-routed top-1 {m['top1_T']:+.3f}; Δ entries {m['entry_p']:+.3f} / {m['entry_o']:+.3f} / {m['entry_bg']:+.3f}; "
          f"Δ slots per patch {m['k_mean']:+.3f} (caption-routed {m['k_mean_T']:+.3f}); Δ codeword agreement {m['agree']:+.4f}; Δ exclusive S4 {m['xS4']:+.3f}, per axis "
          + " / ".join(f"{m['x_' + x]:+.3f}" for x in AX),
          "- Slot CLIPScore (deployment; reported only) object / other / scene, arm: " + " ; ".join(
              f"s{s} " + " / ".join(f(A[s].get(k), False) for k in ("scs_obj", "scs_oth", "scs_scene")) for s in ss)
          + f"; Δ vs comparator {m['scs_obj']:+.3f} / {m['scs_oth']:+.3f} / {m['scs_scene']:+.3f}; Δ action gap {m['scs_action_gap']:+.4f}",
          f"- **{verdict}**", ""]
    if a.out_tag == "tv":   # alongside: TV − DV-TV, and the t<->v effect on residual (TV − base) next to that on dense values (DV-TV − DV)
        kv, kd = runs.get("V6c1fK64apG0PSDVTV_N44", {}), runs.get("V6c1fK64apG0PSDV_N44", {})
        s2 = [s for s in ss if s in kv and s in kd]
        V_ = {s: {**scores(os.path.join(HERE, f"vdvtv_{ds}"), cfg, kv[s], AX), **router("V6c1fK64apG0PSDVTV_N44", s)} for s in s2}
        Dv = {s: {**scores(os.path.join(HERE, f"vdv_{ds}"), cfg, kd[s], AX), **router("V6c1fK64apG0PSDV_N44", s)} for s in s2}
        Aa = {s: {**A[s], **RA_[s]} for s in s2}; Bb = {s: {**Cm[s], **RC_[s]} for s in s2}
        keys = [("S4", "codon_S4"), ("mAP", "mAP"), ("unique", "unique"), ("cos", "cos"), ("c2w", "c2w_mean"), ("xS4", "xS4"), ("top1_D", "top1_D")] \
            + [(x, f"codon_R_{x}") for x in AX]
        dd = lambda X, Y, mk: mean([X[s].get(mk, np.nan) - Y[s].get(mk, np.nan) for s in s2])
        alongside = {"seeds": s2, "TV_minus_DVTV": {k: dd(Aa, V_, mk) for k, mk in keys},
                     "TV_minus_base": {k: dd(Aa, Bb, mk) for k, mk in keys}, "DVTV_minus_DV": {k: dd(V_, Dv, mk) for k, mk in keys}}
        rec["alongside"] = alongside
        L += ["## Alongside (reported, not gates)", "", "| reading | TV − base | DV-TV − DV | TV − DV-TV |", "|---|---|---|---|"]
        for k, _ in keys:
            L.append(f"| {k} | {alongside['TV_minus_base'][k]:+.4f} | {alongside['DVTV_minus_DV'][k]:+.4f} | {alongside['TV_minus_DVTV'][k]:+.4f} |")
        L.append("")
    if a.out_tag == "pds":   # alongside (reported): PDS − PDT, PDS − D3, (PDT − base) + (D3 − base), and Δ vs the anchor recipe
        kp, kd = runs.get("V6c1fK64apG0PSPDT_N44", {}), runs.get("V6c1fK64apG0PSS_N44", {})
        s2 = [s for s in ss if s in kp and s in kd]
        P_ = {s: {**scores(os.path.join(HERE, f"vpdt_{ds}"), cfg, kp[s], AX), **router("V6c1fK64apG0PSPDT_N44", s)} for s in s2}
        D3 = {s: {**scores(os.path.join(HERE, f"vzc_{ds}"), cfg, kd[s], AX), **router("V6c1fK64apG0PSS_N44", s)} for s in s2}
        Aa = {s: {**A[s], **RA_[s]} for s in s2}; Bb = {s: {**Cm[s], **RC_[s]} for s in s2}
        keys = [("S4", "codon_S4"), ("mAP", "mAP"), ("unique", "unique"), ("cos", "cos"), ("c2w", "c2w_mean"), ("xS4", "xS4"), ("k_mean", "k_mean"),
                ("top1_D", "top1_D")] + [(x, f"codon_R_{x}") for x in AX]
        dd = lambda X, Y, mk: mean([X[s].get(mk, np.nan) - Y[s].get(mk, np.nan) for s in s2])
        alongside = {"seeds": s2, "PDS_minus_base": {k: dd(Aa, Bb, mk) for k, mk in keys}, "PDT_minus_base": {k: dd(P_, Bb, mk) for k, mk in keys},
                     "D3_minus_base": {k: dd(D3, Bb, mk) for k, mk in keys}, "PDS_minus_PDT": {k: dd(Aa, P_, mk) for k, mk in keys},
                     "PDS_minus_D3": {k: dd(Aa, D3, mk) for k, mk in keys}}
        alongside["sum_of_parts"] = {k: alongside["PDT_minus_base"][k] + alongside["D3_minus_base"][k] for k, _ in keys}
        b0 = ANCHOR_B0.get(ds); am = mean([A[s].get("mAP", np.nan) for s in ss])
        alongside["anchor_recipe"] = {"B0_mAP": b0, "arm_mAP_mean": am, "arm_minus_B0": (am - b0) if b0 is not None else None}
        rec["alongside"] = alongside
        L += ["## Alongside (reported, not gates)", "", "| reading | PDS − base | PDT − base | D3 − base | (PDT − base) + (D3 − base) | PDS − PDT | PDS − D3 |",
              "|---|---|---|---|---|---|---|"]
        for k, _ in keys:
            L.append(f"| {k} | " + " | ".join(f"{alongside[c][k]:+.4f}" for c in ("PDS_minus_base", "PDT_minus_base", "D3_minus_base", "sum_of_parts", "PDS_minus_PDT", "PDS_minus_D3")) + " |")
        L += ["", f"Anchor recipe B0 val mAP@R {b0:.4f}; arm mean {am:.4f}; arm − B0 {am - b0:+.4f} (reported; role per the user's decision)", ""]
    out["arms"][arm] = rec
    json.dump(out, open(os.path.join(HERE, f"summary_{a.out_tag}_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_{a.out_tag.upper()}_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
