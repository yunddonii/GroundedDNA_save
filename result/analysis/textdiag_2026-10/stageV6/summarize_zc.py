"""Addendum Z-C summary (written before the COCO arm cells finish; rule fixed in addendum Z-C): D3 arm V6c1fK64apG0PSS vs the addendum-X base
V6c1fK64apG0PS on MS-COCO, paired by seed, N44 and N39 pooled. Arm scores from stageV6/vzc_coco/, base and OFF scores from stageV6/v6c1f_coco/
(same scorers, cache and caption file; N39 OFF = the OFF N44 run's e039, as addendum X). Router readings from stageRA/out/zc_{rp,gr}_*.json.
Mechanism endpoint: mean Δ deployed slots per patch (router_probe mode D k_mean) < 0. Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3 at
both lengths. Guards: mean Δ val mAP@R ≥ −.008, unique ≥ −.05, deployed slot-token cosine ≤ +.05, every axis R ≥ −T/2. CONFIRMED if all hold.
Reported: d4d6 train/deploy codeword agreement, deployed entry of primary → slot 1 and other object → slot 2 (router_grounding mode D), slot
overlap, plan agreement and kept fraction (log.csv). n = 3, descriptive, no test."""
import argparse, csv, json, os

import numpy as np

import summarize_c1f as C1

HERE = C1.HERE; RA = os.path.join(os.path.dirname(HERE), "stageRA", "out")
f = C1.f


def d4(O, rd, N, AX):
    d = C1.jl(os.path.join(O, "d4d6", C1.runname(rd) + f"__e{N:03d}.json"))
    if not d:
        return None, None
    v = [d["D4_pairwise"][a]["p_same_codeword_train_vs_deploy"] for a in AX if a in d["D4_pairwise"]]
    assert len(v) == 4, (rd, list(d["D4_pairwise"]))
    return float(np.mean(v)), d.get("D4_cross_slot_cos_mean")


def lastlog(rd, N):
    rows = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if int(r["epoch"]) == N]
    r = rows[0] if rows else {}
    g = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
    return {"plan_agree": g("train_free_plan_agree"), "anchor_cos": g("train_free_anchor_cos"), "kept_frac": g("train_plan_distill_kept_frac")}


def router(arm, seed):
    rp = C1.jl(os.path.join(RA, f"zc_rp_{arm}_s{seed}.json")); gr = C1.jl(os.path.join(RA, f"zc_gr_{arm}_s{seed}.json"))
    o = {}
    if rp:
        D = rp["modes"]["D"]; o.update(k_mean=D["k_mean"]["mean"], HI=D["HI_pairs_mean"]["mean"], zcos=D["slot_token_cos"]["mean"])
    if gr:
        D = gr["modes"]["D"]; o.update(entry_primary_s1=D["primary"]["entry"][0]["mean"], entry_other_s2=D["other"]["entry"][1]["mean"])
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="coco", choices=["coco"]); a = ap.parse_args()
    ds = a.dataset; cfg = C1.CFG[ds]; T = cfg["T"]; runs = C1.load_runs(ds)
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    Oa, Ob = os.path.join(HERE, f"vzc_{ds}"), os.path.join(HERE, f"v6c1f_{ds}")
    out = {"dataset": ds, "T": T, "lengths": {}}
    L = [f"# Addendum Z-C — {ds.upper()}: D3 (selective plan distillation, keep the lowest-KL half) vs the v6 recipe, confirmation", "",
         f"Paired by seed; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. Rule fixed in addendum Z-C (mechanism = deployed slots per patch).", ""]
    pool = {k: [] for k in ["k_mean", "S4", "mAP", "unique", "cos", "agree", "HI", "entry_primary_s1", "entry_other_s2"] + AX}; ok_a = True
    for base, N, off, Noff, _lab, _old in cfg["arms"]:
        arm = base.replace("V6c1fK64apG0PS_", "V6c1fK64apG0PSS_")
        ka, kb, ko = runs.get(arm, {}), runs.get(base, {}), runs.get(off, {})
        ss = [s for s in C1.SEEDS if s in ka and s in kb and s in ko]
        A = {s: C1.metrics(Oa, cfg, ka[s], N, "own") for s in ss}; B = {s: C1.metrics(Ob, cfg, kb[s], N, "own") for s in ss}
        Fo = {s: C1.metrics(Ob, cfg, ko[s], Noff, "own") for s in ss}
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
        rk = f"codon_R_{cfg['new_axis']}"; p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
        okl = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()) and all(p3.values()); ok_a = ok_a and okl
        DA = {s: d4(Oa, ka[s], N, AX) for s in ss}; DB = {s: d4(Ob, kb[s], N, AX) for s in ss}
        LG = {s: lastlog(ka[s], N) for s in ss}; LB = {s: lastlog(kb[s], N) for s in ss}
        RA_, RB_ = {s: router(arm, s) for s in ss}, {s: router(base, s) for s in ss}
        for s in ss:
            for k in ("k_mean", "HI", "entry_primary_s1", "entry_other_s2"):
                pool[k].append(RA_[s].get(k, np.nan) - RB_[s].get(k, np.nan))
            if DA[s][0] is not None and DB[s][0] is not None:
                pool["agree"].append(DA[s][0] - DB[s][0])
            pool["S4"].append(A[s].get("codon_S4", np.nan) - B[s].get("codon_S4", np.nan))
            pool["mAP"].append(A[s].get("mAP", np.nan) - B[s].get("mAP", np.nan))
            pool["unique"].append(A[s].get("unique", np.nan) - B[s].get("unique", np.nan))
            pool["cos"].append(A[s].get("cos", np.nan) - B[s].get("cos", np.nan))
            for x in AX:
                pool[x].append(A[s].get(f"codon_R_{x}", np.nan) - B[s].get(f"codon_R_{x}", np.nan))
        out["lengths"][f"N{N}"] = {"seeds": ss, "P1": p1, "P2": p2, "P3": p3, "ok": okl, "arm": A, "base": B, "d4d6_arm": DA, "d4d6_base": DB,
                                   "log_arm": LG, "log_base": LB, "router_arm": RA_, "router_base": RB_}
        L += [f"## N{N} ({arm} vs {base})", "",
              "| seed | slots/patch deployed arm / base | overlap HI arm / base | entry primary→s1 / other→s2, arm | same, base | train/deploy codeword agreement arm / base | plan agree arm / base | kept frac | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos deployed arm / base |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s in ss:
            x, y, ra, rb = A[s], B[s], RA_[s], RB_[s]
            L.append(f"| {s} | {f(ra.get('k_mean'), False)} / {f(rb.get('k_mean'), False)} | {f(ra.get('HI'), False)} / {f(rb.get('HI'), False)} | "
                     f"{f(ra.get('entry_primary_s1'), False)} / {f(ra.get('entry_other_s2'), False)} | {f(rb.get('entry_primary_s1'), False)} / {f(rb.get('entry_other_s2'), False)} | "
                     f"{f(DA[s][0], False)} / {f(DB[s][0], False)} | {f(LG[s]['plan_agree'], False)} / {f(LB[s]['plan_agree'], False)} | {f(LG[s]['kept_frac'], False)} | "
                     f"{f(x.get('codon_S4'))} / {f(y.get('codon_S4'))} | " + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX) + " | "
                     + " / ".join(f(y.get(f'codon_R_{z}')) for z in AX) + f" | {f(x.get('mAP'), False)} / {f(y.get('mAP'), False)} | "
                     f"{f(x.get('unique'), False)} / {f(y.get('unique'), False)} | {f(x.get('cos'), False)} / {f(y.get('cos'), False)} |")
        L += ["", f"- P1 {p1}; P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]}; P3 {p3} → {'hold' if okl else 'FAIL'}", ""]
    m = {k: float(np.nanmean(v)) if v else float("nan") for k, v in pool.items()}
    n_pairs = {k: int(np.isfinite(np.asarray(v, float)).sum()) for k, v in pool.items()}
    rule = {"mechanism_slots_per_patch": m["k_mean"] < 0, "claim_S4": m["S4"] >= 0, "claim_P123": ok_a, "guard_mAP": m["mAP"] >= -.008,
            "guard_unique": m["unique"] >= -.05, "guard_cos": m["cos"] <= .05, "guard_axes": all(m[x] >= -T / 2 for x in AX),
            "complete": n_pairs["k_mean"] == 6 and n_pairs["S4"] == 6}
    out["pooled_deltas"] = m; out["n_pairs"] = n_pairs; out["rule"] = rule; out["confirmed"] = all(rule.values())
    L += [f"## Rule ({ds}, both lengths pooled, {n_pairs['S4']} pairs)", "",
          f"- mechanism: mean Δ deployed slots per patch {m['k_mean']:+.3f} (< 0): {rule['mechanism_slots_per_patch']}",
          f"- claim: mean Δ codon S4 {m['S4']:+.3f} (≥ 0): {rule['claim_S4']}; P1 + P2 + P3 at both lengths: {ok_a}",
          f"- guards: Δ mAP@R {m['mAP']:+.4f} (≥ −.008) {rule['guard_mAP']}; Δ unique {m['unique']:+.3f} (≥ −.05) {rule['guard_unique']}; Δ slot cos {m['cos']:+.3f} (≤ +.05) {rule['guard_cos']}; "
          "Δ R per axis " + " / ".join(f"{m[x]:+.3f}" for x in AX) + f" (≥ −{T / 2:.3f}) {rule['guard_axes']}",
          f"- complete (6 router pairs and 6 score pairs): {rule['complete']}",
          f"- reported: Δ train/deploy codeword agreement {m['agree']:+.4f}; Δ overlap HI {m['HI']:+.3f}; Δ deployed entry primary→s1 {m['entry_primary_s1']:+.3f}, other→s2 {m['entry_other_s2']:+.3f}",
          f"- **{'CONFIRMED' if out['confirmed'] else 'NOT CONFIRMED'}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_zc_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_ZC_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
