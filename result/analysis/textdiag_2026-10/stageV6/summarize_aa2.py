"""Addendum AA2 summary (copy of summarize_ab.py; written before the arm cells finish; rule fixed in addendum AA2 = the AA / AB rule): grounded routing on MS-COCO N44, each arm vs the
addendum-X base V6c1fK64apG0PS N44, paired by seed. Arm scores from stageV6/vaa2_coco/, base and OFF scores from stageV6/v6c1f_coco/ (same scorers,
cache and caption file). Router readings from stageRA/out/aa2_{t1,gr,rp}_<eval_runs arm label>_s<seed>.json (router_aa2.sh, snapshot ra_20261025, arm and base re-measured alike).
Per arm, ADOPT-CANDIDATE if: mechanism mean Δ deployed top-1 of the plan (top1_diag adapted_D, mean of primary -> slot 1 and other -> slot 2) > 0;
claim mean Δ deployed codon S4 >= 0 and P1 + P2 + P3 3/3; guards mean Δ val mAP@R >= -.008, unique >= -.05, deployed slot-token cosine <= +.05,
every axis R >= -T/2. Reported: caption-routed top-1 (adapted_T), deployed entries, slots per patch, d4d6 agreement, plan agreement, the AB loss.
n = 3, descriptive, no test."""
import argparse, csv, json, os

import numpy as np

import summarize_c1f as C1

HERE = C1.HERE; RA = os.path.join(os.path.dirname(HERE), "stageRA", "out")
f = C1.f
ARMS = {"V6c1fK64apG0PSAe15": "AA2-015 (frozen CLIP-space routing, epsilon 0.15 -> 0.015)", "V6c1fK64apG0PSAe10": "AA2-010 (frozen CLIP-space routing, epsilon 0.1 -> 0.01)"}
BASE, N, OFF = "V6c1fK64apG0PS_N44", 44, "S2cK64G0OFF_N44"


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
    return {"plan_agree": g("train_free_plan_agree"), "anchor_cos": g("train_free_anchor_cos"), "ground": g("train_loss_ground_distill")}


def router(arm, seed):
    t1 = C1.jl(os.path.join(RA, f"aa2_t1_{arm}_s{seed}.json")); gr = C1.jl(os.path.join(RA, f"aa2_gr_{arm}_s{seed}.json"))
    rp = C1.jl(os.path.join(RA, f"aa2_rp_{arm}_s{seed}.json")); o = {}
    if t1:
        D, T = t1["spaces"]["adapted_D"], t1["spaces"]["adapted_T"]
        o["top1_D"] = float(np.mean([D["primary_top1_plan_premask"]["mean"], D["other_top1_plan_premask"]["mean"]]))
        o["top1_T"] = float(np.mean([T["primary_top1_plan_premask"]["mean"], T["other_top1_plan_premask"]["mean"]]))
        o["top1_D_bg"] = D["background_top1_plan_premask"]["mean"]; o["auc_D_primary"] = D["primary_auc_within"]["mean"]
    if gr:
        D = gr["modes"]["D"]
        o.update(entry_p=D["primary"]["entry"][0]["mean"], entry_o=D["other"]["entry"][1]["mean"], entry_bg=D["background"]["entry"][3]["mean"])
    if rp:
        o["k_mean"] = rp["modes"]["D"]["k_mean"]["mean"]
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="coco", choices=["coco"]); a = ap.parse_args()
    ds = a.dataset; cfg = C1.CFG[ds]; T = cfg["T"]; runs = C1.load_runs(ds)
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    Oa, Ob = os.path.join(HERE, f"vaa2_{ds}"), os.path.join(HERE, f"v6c1f_{ds}")
    kb, ko = runs.get(BASE, {}), runs.get(OFF, {})
    out = {"dataset": ds, "T": T, "arms": {}}
    L = [f"# Addendum AA2 — {ds.upper()} N44: frozen CLIP-space routing with a CLIP-scale epsilon vs the v6 recipe", "",
         f"Paired by seed; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. Rule fixed in addendum AA2 (= AA / AB).", ""]
    for arm_name, label in ARMS.items():
        arm = f"{arm_name}_N{N}"; ka = runs.get(arm, {})
        ss = [s for s in C1.SEEDS if s in ka and s in kb and s in ko]
        A = {s: C1.metrics(Oa, cfg, ka[s], N, "own") for s in ss}; B = {s: C1.metrics(Ob, cfg, kb[s], N, "own") for s in ss}
        Fo = {s: C1.metrics(Ob, cfg, ko[s], N, "own") for s in ss}
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
        rk = f"codon_R_{cfg['new_axis']}"; p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
        okp = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()) and all(p3.values())
        RA_, RB_ = {s: router(arm, s) for s in ss}, {s: router(BASE, s) for s in ss}       # files: ab_*_<arm>_N44_s<seed> (router_ab.sh)
        DA, DB = {s: d4(Oa, ka[s], AX) for s in ss}, {s: d4(Ob, kb[s], AX) for s in ss}
        LG, LB = {s: lastlog(ka[s]) for s in ss}, {s: lastlog(kb[s]) for s in ss}
        pool = {k: [] for k in ["top1_D", "top1_T", "top1_D_bg", "entry_p", "entry_o", "entry_bg", "k_mean", "S4", "mAP", "unique", "cos", "agree"] + AX}
        for s in ss:
            for k in ("top1_D", "top1_T", "top1_D_bg", "entry_p", "entry_o", "entry_bg", "k_mean"):
                pool[k].append(RA_[s].get(k, np.nan) - RB_[s].get(k, np.nan))
            pool["agree"].append((DA[s] if DA[s] is not None else np.nan) - (DB[s] if DB[s] is not None else np.nan))
            for k, mk in (("S4", "codon_S4"), ("mAP", "mAP"), ("unique", "unique"), ("cos", "cos")):
                pool[k].append(A[s].get(mk, np.nan) - B[s].get(mk, np.nan))
            for x in AX:
                pool[x].append(A[s].get(f"codon_R_{x}", np.nan) - B[s].get(f"codon_R_{x}", np.nan))
        m = {k: float(np.nanmean(v)) if v else float("nan") for k, v in pool.items()}
        npairs = {k: int(np.isfinite(np.asarray(v, float)).sum()) for k, v in pool.items()}
        rule = {"mechanism_top1_D": m["top1_D"] > 0, "claim_S4": m["S4"] >= 0, "claim_P123": okp, "guard_mAP": m["mAP"] >= -.008,
                "guard_unique": m["unique"] >= -.05, "guard_cos": m["cos"] <= .05, "guard_axes": all(m[x] >= -T / 2 for x in AX),
                "complete": npairs["top1_D"] == 3 and npairs["S4"] == 3}
        verdict = "ADOPT-CANDIDATE" if all(rule.values()) else "NOT carried forward"
        out["arms"][arm] = {"seeds": ss, "P1": p1, "P2": p2, "P3": p3, "arm": A, "base": B, "router_arm": RA_, "router_base": RB_, "d4d6_arm": DA,
                            "d4d6_base": DB, "log_arm": LG, "log_base": LB, "pooled_deltas": m, "n_pairs": npairs, "rule": rule, "verdict": verdict}
        L += [f"## {label}: {arm} vs {BASE}", "",
              "| seed | deployed top-1 arm / base | caption-routed top-1 arm / base | deployed entry primary→1 / other→2 / bg→4, arm | same, base | slots/patch arm / base | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | codeword agreement arm / base | plan agree arm / base | ground loss (last epoch) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in ss:
            x, y, ra, rb = A[s], B[s], RA_[s], RB_[s]
            L.append(f"| {s} | {f(ra.get('top1_D'), False)} / {f(rb.get('top1_D'), False)} | {f(ra.get('top1_T'), False)} / {f(rb.get('top1_T'), False)} | "
                     + " / ".join(f(ra.get(k), False) for k in ("entry_p", "entry_o", "entry_bg")) + " | " + " / ".join(f(rb.get(k), False) for k in ("entry_p", "entry_o", "entry_bg"))
                     + f" | {f(ra.get('k_mean'), False)} / {f(rb.get('k_mean'), False)} | {f(x.get('codon_S4'))} / {f(y.get('codon_S4'))} | "
                     + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX) + " | " + " / ".join(f(y.get(f'codon_R_{z}')) for z in AX)
                     + f" | {f(x.get('mAP'), False)} / {f(y.get('mAP'), False)} | {f(x.get('unique'), False)} / {f(y.get('unique'), False)} | {f(x.get('cos'), False)} / {f(y.get('cos'), False)} | "
                     f"{f(DA[s], False)} / {f(DB[s], False)} | {f(LG[s]['plan_agree'], False)} / {f(LB[s]['plan_agree'], False)} | {f(LG[s]['ground'], False)} |")
        L += ["", f"- P1 {p1}; P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]}; P3 {p3} → {'hold' if okp else 'FAIL'}",
              f"- mechanism: mean Δ deployed top-1 {m['top1_D']:+.3f} (> 0): {rule['mechanism_top1_D']}",
              f"- claim: mean Δ codon S4 {m['S4']:+.3f} (≥ 0): {rule['claim_S4']}; P1 + P2 + P3: {okp}",
              f"- guards: Δ mAP@R {m['mAP']:+.4f} (≥ −.008) {rule['guard_mAP']}; Δ unique {m['unique']:+.3f} (≥ −.05) {rule['guard_unique']}; Δ slot cos {m['cos']:+.3f} (≤ +.05) {rule['guard_cos']}; "
              "Δ R per axis " + " / ".join(f"{m[x]:+.3f}" for x in AX) + f" (≥ −{T / 2:.3f}) {rule['guard_axes']}; complete {rule['complete']}",
              f"- reported: Δ caption-routed top-1 {m['top1_T']:+.3f}; Δ deployed top-1 background {m['top1_D_bg']:+.3f}; Δ entries {m['entry_p']:+.3f} / {m['entry_o']:+.3f} / {m['entry_bg']:+.3f}; "
              f"Δ slots per patch {m['k_mean']:+.3f}; Δ codeword agreement {m['agree']:+.4f}",
              f"- **{verdict}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_aa2_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_AA2_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
