"""Addendum LR2 summary (written before the arm cells finish; rule fixed in addendum LR2 = the LR1 rule): cosine LR horizon 2(N+1) = 20 vs 60 on
the adopted v6 recipe, NUS / Flickr N9, paired by seed. Arm V6fK64apG0PSL2_N9 (scores stageV6/vlr2_<ds>/) vs base V6fK64apG0PS_N9 and the reused
OFF (scores stageV6/v6f_<ds>/, metric functions of summarize_v6). Per dataset: P1 + P2 + P3 3/3, mean Δ mAP@R >= -.008, mean Δ codon S4 >= 0,
Δ unique >= -.05, Δ deployed slot-token cosine <= +.05, every axis R >= -T/2. ADOPT-CANDIDATE (horizon 20) if both datasets pass. Reported: dead
codes, axis-exclusive R, the realised LR at the last epoch, and the LR1 arm (horizon 10, stageV6/vlr_<ds>/) as a third column, descriptive only.
n = 3, no test. Usage: summarize_lr2.py --dataset nus|flickr25k"""
import argparse, json, os

import numpy as np

import summarize_c1f as C1
import summarize_lr as L1
import summarize_v6 as S6
import summarize_v6f as F6

HERE = S6.HERE; H = 20
SPEC = {"nus": dict(base="V6fK64apG0PS_N9", arm="V6fK64apG0PSL2_N9", lr1="V6fK64apG0PSL_N9", off="S2cK64G0OFF_N9", N=9, O="v6f_nus"),
        "flickr25k": dict(base="V6fK64apG0PS_N9", arm="V6fK64apG0PSL2_N9", lr1="V6fK64apG0PSL_N9", off="S2condK64G0OFF_N9", N=9, O="v6f_flickr25k")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(SPEC)); a = ap.parse_args()
    ds = a.dataset; sp = SPEC[ds]; cfg = F6.CFG[ds]; T = cfg["T"]; N = sp["N"]
    runs = S6.load_runs(ds)
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    Oa, Ob, O1 = os.path.join(HERE, f"vlr2_{ds}"), os.path.join(HERE, sp["O"]), os.path.join(HERE, f"vlr_{ds}")
    ka, kb, ko, k1 = runs.get(sp["arm"], {}), runs.get(sp["base"], {}), runs.get(sp["off"], {}), runs.get(sp["lr1"], {})
    ss = [s for s in S6.SEEDS if s in ka and s in kb and s in ko]
    A = {s: S6.metrics(Oa, cfg, ka[s], N, "own") for s in ss}; B = {s: S6.metrics(Ob, cfg, kb[s], N, "own") for s in ss}
    Fo = {s: S6.metrics(Ob, cfg, ko[s], N, "own") for s in ss}
    R1 = {s: S6.metrics(O1, cfg, k1[s], N, "own") for s in ss if s in k1}
    p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
    p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
    rk = f"codon_R_{cfg['new_axis']}"; p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > Fo[s].get(rk, 9)) for s in ss}
    okp = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()) and all(p3.values())
    pool = {k: [] for k in ["mAP", "S4", "unique", "cos", "dead"] + AX + [f"x_{x}" for x in AX]}
    for s in ss:
        for k, mk in (("mAP", "mAP"), ("S4", "codon_S4"), ("unique", "unique"), ("cos", "cos"), ("dead", "dead")):
            pool[k].append(A[s].get(mk, np.nan) - B[s].get(mk, np.nan))
        for x in AX:
            pool[x].append(A[s].get(f"codon_R_{x}", np.nan) - B[s].get(f"codon_R_{x}", np.nan))
            ea, eb = L1.excl(Oa, ka[s], N, x), L1.excl(Ob, kb[s], N, x)
            pool[f"x_{x}"].append((ea if ea is not None else np.nan) - (eb if eb is not None else np.nan))
    m = {k: float(np.nanmean(v)) if v else float("nan") for k, v in pool.items()}
    rule = {"P123": okp, "mAP": m["mAP"] >= -.008, "S4": m["S4"] >= 0, "unique": m["unique"] >= -.05, "cos": m["cos"] <= .05,
            "axes": all(m[x] >= -T / 2 for x in AX), "complete": len(ss) == 3}
    mean = lambda D, k: float(np.nanmean([D[s].get(k, np.nan) for s in D])) if D else float("nan")
    three = {k: {"h60": mean(B, k), "h20": mean(A, k), "h10": mean(R1, k)} for k in ["mAP", "codon_S4", "unique", "cos", "dead"] + [f"codon_R_{x}" for x in AX]}
    out = {"dataset": ds, "T": T, "N": N, "seeds": ss, "P1": p1, "P2": p2, "P3": p3, "arm": A, "base": B, "lr1_arm": R1, "pooled_deltas": m, "rule": rule,
           "dataset_pass": all(rule.values()), "three_horizons_mean": three,
           "lr_last_epoch": {"h60": L1.lr_at(N, 60), "h20": L1.lr_at(N, H), "h10": L1.lr_at(N, N + 1)}}
    f = C1.f
    L = [f"# Addendum LR2 — {ds.upper()} N{N}: cosine LR horizon {H} vs 60", "",
         f"Paired by seed; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. LR at the last epoch: horizon 60 {L1.lr_at(N, 60):.2e}, "
         f"horizon {H} {L1.lr_at(N, H):.2e}, horizon {N + 1} (LR1) {L1.lr_at(N, N + 1):.2e} (max 1e-3).", "",
         "| seed | mAP@R arm / base | unique arm / base | dead arm / base | slot cos arm / base | S4 arm / base | R primary / slot2 / action / scene, arm | same, base |",
         "|---|---|---|---|---|---|---|---|"]
    for s in ss:
        x, y = A[s], B[s]
        L.append(f"| {s} | {f(x.get('mAP'), False)} / {f(y.get('mAP'), False)} | {f(x.get('unique'), False)} / {f(y.get('unique'), False)} | "
                 f"{f(x.get('dead'), False)} / {f(y.get('dead'), False)} | {f(x.get('cos'), False)} / {f(y.get('cos'), False)} | {f(x.get('codon_S4'))} / {f(y.get('codon_S4'))} | "
                 + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX) + " | " + " / ".join(f(y.get(f'codon_R_{z}')) for z in AX) + " |")
    L += ["", f"- P1 {p1}; P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]}; P3 {p3} → {'hold' if okp else 'FAIL'}",
          f"- Δ mAP@R {m['mAP']:+.4f} (≥ −.008) {rule['mAP']}; Δ S4 {m['S4']:+.3f} (≥ 0) {rule['S4']}; Δ unique {m['unique']:+.3f} (≥ −.05) {rule['unique']}; "
          f"Δ slot cos {m['cos']:+.3f} (≤ +.05) {rule['cos']}; Δ R per axis " + " / ".join(f"{m[x]:+.3f}" for x in AX) + f" (≥ −{T / 2:.3f}) {rule['axes']}",
          f"- reported: Δ dead {m['dead']:+.3f}; Δ axis-exclusive R " + " / ".join(f"{m['x_' + x]:+.3f}" for x in AX),
          f"- dataset passes: **{out['dataset_pass']}**", "",
          "Three horizons, 3-seed means (descriptive; horizon 10 = LR1 arm):", "", "| reading | h60 (base) | h20 (LR2) | h10 (LR1) |", "|---|---|---|---|"]
    for k, v in three.items():
        L.append(f"| {k} | {v['h60']:.3f} | {v['h20']:.3f} | {v['h10']:.3f} |")
    json.dump(out, open(os.path.join(HERE, f"summary_lr2_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_LR2_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    done = {d: json.load(open(os.path.join(HERE, f"summary_lr2_{d}.json")))["dataset_pass"] for d in SPEC if os.path.exists(os.path.join(HERE, f"summary_lr2_{d}.json"))}
    if len(done) == len(SPEC):
        v = {"per_dataset": done, "verdict": "ADOPT-CANDIDATE: horizon 20 (NUS / Flickr)" if all(done.values()) else "KEEP horizon 60"}
        json.dump(v, open(os.path.join(HERE, "summary_lr2_verdict.json"), "w"), indent=1); print("VERDICT:", v)


if __name__ == "__main__":
    main()
