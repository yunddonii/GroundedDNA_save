"""Addendum PDF summary (2026-10-29; copy of summarize_pdn.py with the Flickr anchor-recipe value; the reading is reported only). Original header:
Addendum PDN summary (2026-10-29; copy of summarize_z.py: N9 only; arm = base + --arm_suffix (default PDT, Plan Detach) scored in
stageV6/<odir>_<ds>/ (default vpdn); axis guard = rule (b) of the 2026-10-29 user decision (fails if >= 2 of 3 seeds have seed-paired
ΔR < -T/2; mean ΔR reported; --rule_b 0 keeps the mean rule for replay); Δ vs the anchor recipe B0 reported; the cross-dataset verdict
block removed; replayed on D3 N9 before any PDN run is scored). Original header of summarize_z.py:
Addendum Z summary (written before the arm cells finish; rule fixed in addendum Z = the addendum-Y rule): D3 arm V6fK64apG0PSS vs the addendum-W base V6fK64apG0PS,
paired by seed, both lengths pooled per dataset. Arm scores from stageV6/vz_<ds>/, base and OFF scores from stageV6/v6f_<ds>/ (same scorers and cache).
Mechanism endpoint: train/deploy codeword agreement (d4d6 p_same_codeword_train_vs_deploy, mean of the four slots), mean delta > 0.
Claim endpoint: mean delta deployed codon S4 >= 0, and P1 + P2 + P3 3/3 at both lengths. Guards: mean delta val mAP@R >= -.008, unique >= -.05,
deployed slot-token cosine <= +.05, every axis R >= -T/2. ADOPT if every item holds on both datasets. Also reported: plan agreement and anchor cosine
on caption-routed rows and the realised student-routed fraction (log.csv, last epoch), train/deploy slot cosine (d4d6). n = 3, no test."""
import argparse, csv, json, os

import numpy as np

import summarize_v6 as S6
import summarize_v6f as F6

HERE = S6.HERE
AX = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]
ANCHOR_B0 = {"nus": 0.7255, "flickr25k": 0.7479}   # anchor recipe B0, 3-seed val mAP@R (MODI 2026-10-07 Stage 1)


def d4(O, rd, N):
    d = S6.jl(os.path.join(O, "d4d6", S6.runname(rd) + f"__e{N:03d}.json"))
    if not d:
        return None, None
    agr = float(np.mean([d["D4_pairwise"][a]["p_same_codeword_train_vs_deploy"] for a in AX if a in d["D4_pairwise"]]))
    return agr, d.get("D4_cross_slot_cos_mean")


def lastlog(rd, N):
    rows = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if int(r["epoch"]) == N]
    r = rows[0] if rows else {}
    g = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
    return {"plan_agree": g("train_free_plan_agree"), "anchor_cos": g("train_free_anchor_cos"), "ss_p": g("train_anchor_ss_p"),
            "student_frac": g("train_student_routed_frac"), "kept_frac": g("train_plan_distill_kept_frac")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="flickr25k", choices=sorted(F6.CFG)); ap.add_argument("--arm_suffix", default="PDT")
    ap.add_argument("--odir", default="vpdf"); ap.add_argument("--out_tag", default="pdf"); ap.add_argument("--rule_b", type=int, default=1); a = ap.parse_args()
    ds = a.dataset; cfg = F6.CFG[ds]; T = cfg["T"]; runs = S6.load_runs(ds); f = S6.f
    Oa, Ob = os.path.join(HERE, f"{a.odir}_{ds}"), os.path.join(HERE, f"v6f_{ds}")
    out = {"dataset": ds, "T": T, "lengths": {}}
    L = [f"# Addendum PDF (reported) — {ds.upper()} N9: base + {a.arm_suffix} vs the v6 recipe (tag {a.out_tag})", "",
         f"Paired by seed; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. Items of addendum PDN computed for Flickr (addendum PDF, reported only).", ""]
    pool = {k: [] for k in ["agree", "S4", "mAP", "unique", "cos"] + AX}; ok_a = True
    for base, N, off, Noff, _lab, _old in [x for x in cfg["arms"] if x[1] == 9]:
        arm = base.replace("V6fK64apG0PS_", f"V6fK64apG0PS{a.arm_suffix}_")
        ka, kb, ko = runs.get(arm, {}), runs.get(base, {}), runs.get(off, {})
        ss = [s for s in S6.SEEDS if s in ka and s in kb and s in ko]
        A = {s: S6.metrics(Oa, cfg, ka[s], N, "own") for s in ss}; B = {s: S6.metrics(Ob, cfg, kb[s], N, "own") for s in ss}
        Fo = {s: S6.metrics(Ob, cfg, ko[s], Noff, "own") for s in ss}
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
        rk = f"codon_R_{cfg['new_axis']}"; p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
        okl = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()) and all(p3.values()); ok_a = ok_a and okl
        DA = {s: d4(Oa, ka[s], N) for s in ss}; DB = {s: d4(Ob, kb[s], N) for s in ss}; LG = {s: lastlog(ka[s], N) for s in ss}; LB = {s: lastlog(kb[s], N) for s in ss}
        for s in ss:
            if DA[s][0] is not None and DB[s][0] is not None:
                pool["agree"].append(DA[s][0] - DB[s][0])
            pool["S4"].append(A[s].get("codon_S4", np.nan) - B[s].get("codon_S4", np.nan))
            pool["mAP"].append(A[s].get("mAP", np.nan) - B[s].get("mAP", np.nan))
            pool["unique"].append(A[s].get("unique", np.nan) - B[s].get("unique", np.nan))
            pool["cos"].append(A[s].get("cos", np.nan) - B[s].get("cos", np.nan))
            for x in AX:
                pool[x].append(A[s].get(f"codon_R_{x}", np.nan) - B[s].get(f"codon_R_{x}", np.nan))
        out["lengths"][f"N{N}"] = {"seeds": ss, "P1": p1, "P2": p2, "P3": p3, "ok": okl, "arm": A, "base": B, "d4d6_arm": DA, "d4d6_base": DB, "log_arm": LG, "log_base": LB}
        L += [f"## N{N} ({arm} vs {base})", "",
              "| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in ss:
            x, y = A[s], B[s]; ca, cb = DA[s][1] or {}, DB[s][1] or {}
            L.append(f"| {s} | {f(DA[s][0], False)} / {f(DB[s][0], False)} | {f(ca.get('train'), False)} → {f(ca.get('deploy'), False)} / {f(cb.get('train'), False)} → {f(cb.get('deploy'), False)} | "
                     f"{f(LG[s]['plan_agree'], False)} / {f(LB[s]['plan_agree'], False)} | {f(LG[s]['kept_frac'], False)} | {f(x.get('codon_S4'))} / {f(y.get('codon_S4'))} | "
                     + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX) + " | " + " / ".join(f(y.get(f'codon_R_{z}')) for z in AX)
                     + f" | {f(x.get('mAP'), False)} / {f(y.get('mAP'), False)} | {f(x.get('unique'), False)} / {f(y.get('unique'), False)} |")
        L += ["", f"- P1 {p1}; P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]}; P3 {p3} → {'hold' if okl else 'FAIL'}", ""]
    m = {k: float(np.nanmean(v)) if v else float("nan") for k, v in pool.items()}
    rule = {"mechanism_agree": m["agree"] > 0, "claim_S4": m["S4"] >= 0, "claim_P123": ok_a, "guard_mAP": m["mAP"] >= -.008,
            "guard_unique": m["unique"] >= -.05, "guard_cos": m["cos"] <= .05,
            "guard_axes": (all(sum(v < -T / 2 for v in pool[x] if np.isfinite(v)) < 2 for x in AX) if a.rule_b else all(m[x] >= -T / 2 for x in AX)),
            "complete": len(pool["agree"]) == 3 and len(pool["S4"]) == 3}
    out["pooled_deltas"] = m; out["rule"] = rule; out["dataset_pass"] = all(rule.values())
    L += [f"## Rule ({ds}, N9)", "",
          f"- mechanism: mean Δ train/deploy codeword agreement {m['agree']:+.4f} (> 0): {rule['mechanism_agree']}",
          f"- claim: mean Δ codon S4 {m['S4']:+.3f} (≥ 0): {rule['claim_S4']}; P1 + P2 + P3 (N9): {ok_a}",
          f"- guards: Δ mAP@R {m['mAP']:+.4f} (≥ −.008) {rule['guard_mAP']}; Δ unique {m['unique']:+.3f} (≥ −.05) {rule['guard_unique']}; Δ slot cos {m['cos']:+.3f} (≤ +.05) {rule['guard_cos']}; "
          "Δ R per axis " + " / ".join(f"{m[x]:+.3f}" for x in AX)
          + (f" (rule (b): fails if >= 2 of 3 seeds < −{T / 2:.3f}; seeds below per axis " + " / ".join(str(sum(v < -T / 2 for v in pool[x] if np.isfinite(v))) for x in AX)
             if a.rule_b else f" (≥ −{T / 2:.3f})") + f" {rule['guard_axes']}; complete {rule['complete']}",
          "- per-seed Δ R primary / condition / action / scene: " + " ; ".join(" / ".join(f"{pool[x][i]:+.3f}" for x in AX) for i in range(len(pool["S4"]))),
          f"- anchor recipe B0 val mAP@R {ANCHOR_B0.get(ds, float('nan')):.4f}; arm mean {np.nanmean([v['mAP'] for v in A.values()]):.4f}; "
          f"arm − B0 {np.nanmean([v['mAP'] for v in A.values()]) - ANCHOR_B0.get(ds, float('nan')):+.4f} (reported; role per the user's decision)",
          f"- **{'ADOPT-CANDIDATE' if out['dataset_pass'] else 'NOT carried forward'}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_{a.out_tag}_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_{a.out_tag.upper()}_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
