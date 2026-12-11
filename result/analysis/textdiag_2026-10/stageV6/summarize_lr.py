"""Addendum LR1 summary (written before the arm cells finish; rule fixed in addendum LR1): cosine LR horizon N+1 vs 60 on the adopted v6 recipe,
paired by seed. NUS / Flickr: arm V6fK64apG0PSL_N9 (scores stageV6/vlr_<ds>/) vs base V6fK64apG0PS_N9 and the reused OFF (scores stageV6/v6f_<ds>/,
metric functions of summarize_v6); COCO: arm V6c1fK64apG0PSL_N44 (stageV6/vlr_coco/) vs base V6c1fK64apG0PS_N44 and OFF S2cK64G0OFF_N44
(stageV6/v6c1f_coco/, metric functions of summarize_c1f). Per dataset: P1 + P2 + P3 3/3, mean Δ mAP@R >= -.008, mean Δ codon S4 >= 0, Δ unique
>= -.05, Δ deployed slot-token cosine <= +.05, every axis R >= -T/2. ADOPT-CANDIDATE if every dataset passes. Reported: dead codes, axis-exclusive
R, the realised LR at the last epoch (cosine formula). n = 3, descriptive, no test. Usage: summarize_lr.py --dataset nus|flickr25k|coco"""
import argparse, json, math, os

import numpy as np

import summarize_c1f as C1
import summarize_v6 as S6
import summarize_v6f as F6

HERE = S6.HERE
SPEC = {"nus": dict(mod="S6", cfg=lambda: F6.CFG["nus"], base="V6fK64apG0PS_N9", arm="V6fK64apG0PSL_N9", off="S2cK64G0OFF_N9", N=9, O="v6f_nus"),
        "flickr25k": dict(mod="S6", cfg=lambda: F6.CFG["flickr25k"], base="V6fK64apG0PS_N9", arm="V6fK64apG0PSL_N9", off="S2condK64G0OFF_N9", N=9, O="v6f_flickr25k"),
        "coco": dict(mod="C1", cfg=lambda: C1.CFG["coco"], base="V6c1fK64apG0PS_N44", arm="V6c1fK64apG0PSL_N44", off="S2cK64G0OFF_N44", N=44, O="v6c1f_coco")}


def lr_at(e, T, lr_max=1e-3, eta=1e-5):
    return eta + (lr_max - eta) * (1 + math.cos(math.pi * e / T)) / 2


def excl(O, rd, N, ax):
    g = C1.jl(os.path.join(O, "gstrat", C1.runname(rd) + f"__e{N:03d}.json"))
    if not g:
        return None
    pa = g["codon"]["lexical_axis_exclusive"]["per_axis"].get(ax)
    return pa["R"] if pa else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(SPEC)); a = ap.parse_args()
    ds = a.dataset; sp = SPEC[ds]; cfg = sp["cfg"](); T = cfg["T"]; N = sp["N"]
    M = S6 if sp["mod"] == "S6" else C1
    runs = M.load_runs("coco" if ds == "coco" else ds)
    AX = ["C_primary_object", cfg["new_axis"], "C_action", "C_scene_type"]
    Oa, Ob = os.path.join(HERE, f"vlr_{ds}"), os.path.join(HERE, sp["O"])
    ka, kb, ko = runs.get(sp["arm"], {}), runs.get(sp["base"], {}), runs.get(sp["off"], {})
    ss = [s for s in S6.SEEDS if s in ka and s in kb and s in ko]
    A = {s: M.metrics(Oa, cfg, ka[s], N, "own") for s in ss}; B = {s: M.metrics(Ob, cfg, kb[s], N, "own") for s in ss}
    Fo = {s: M.metrics(Ob, cfg, ko[s], N, "own") for s in ss}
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
            ea, eb = excl(Oa, ka[s], N, x), excl(Ob, kb[s], N, x)
            pool[f"x_{x}"].append((ea if ea is not None else np.nan) - (eb if eb is not None else np.nan))
    m = {k: float(np.nanmean(v)) if v else float("nan") for k, v in pool.items()}
    rule = {"P123": okp, "mAP": m["mAP"] >= -.008, "S4": m["S4"] >= 0, "unique": m["unique"] >= -.05, "cos": m["cos"] <= .05,
            "axes": all(m[x] >= -T / 2 for x in AX), "complete": len(ss) == 3}
    out = {"dataset": ds, "T": T, "N": N, "seeds": ss, "P1": p1, "P2": p2, "P3": p3, "arm": A, "base": B, "pooled_deltas": m, "rule": rule,
           "dataset_pass": all(rule.values()), "lr_last_epoch": {"base_h60": lr_at(N, 60), "arm_hN+1": lr_at(N, N + 1)}}
    f = C1.f
    L = [f"# Addendum LR1 — {ds.upper()} N{N}: cosine LR horizon N+1 ({N + 1}) vs 60", "",
         f"Paired by seed; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. LR at the last epoch: horizon 60 {lr_at(N, 60):.2e}, "
         f"horizon {N + 1} {lr_at(N, N + 1):.2e} (max 1e-3).", "",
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
          f"- dataset passes: **{out['dataset_pass']}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_lr_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_LR_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    done = {d: json.load(open(os.path.join(HERE, f"summary_lr_{d}.json")))["dataset_pass"] for d in SPEC if os.path.exists(os.path.join(HERE, f"summary_lr_{d}.json"))}
    if len(done) == len(SPEC):
        v = {"per_dataset": done, "verdict": "ADOPT-CANDIDATE: horizon N+1" if all(done.values()) else "KEEP horizon 60"}
        json.dump(v, open(os.path.join(HERE, "summary_lr_verdict.json"), "w"), indent=1); print("VERDICT:", v)


if __name__ == "__main__":
    main()
