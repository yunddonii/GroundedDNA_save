"""Addendum U summary (written before the arm cells finish; rule fixed in addendum U): per-slot fixed-statistic centering (V6K64apG0PS:
--text_whiten_per_slot + --axis_center none) vs the addendum-T base (V6K64apG0, --axis_center anchors), paired by seed, with the reused matched
OFF. Arm scores from stageV6/u_<ds>/, base and OFF scores from stageV6/v6_<ds>/ (same scorers and reference cache). Rule per dataset, both
lengths pooled: (a) P1 and P2 3/3 at both lengths; (b) mean d mAP@R >= -.008; (c) mean d codon R >= -T/2 on each axis. ADOPT if (a)(b)(c) hold
on both datasets. Writes summary_u_<ds>.json, SUMMARY_U_<DS>.md and (after both datasets) summary_u_verdict.json. n = 3, no test."""
import argparse, json, os

import numpy as np

import summarize_v6 as S6

HERE = S6.HERE
AX = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(S6.CFG)); a = ap.parse_args()
    ds = a.dataset; cfg = S6.CFG[ds]; T = cfg["T"]; runs = S6.load_runs(ds)
    Ou, Ob = os.path.join(HERE, f"u_{ds}"), os.path.join(HERE, f"v6_{ds}")
    out = {"dataset": ds, "T": T, "lengths": {}}; f = S6.f
    L = [f"# Addendum U — {ds.upper()}: per-slot fixed-statistic centering (arm) vs per-image axis centering (v6 base)", "",
         f"Paired by seed; deployed codes, codon level; T = {T}; n = 3, descriptive, no test. Rule fixed in addendum U.", ""]
    dm, dR, a_ok = [], {x: [] for x in AX}, True
    for base, N, off, Noff, _lab, _old in cfg["arms"]:
        arm = base.replace("V6K64apG0_", "V6K64apG0PS_")
        ka, kb, ko = runs.get(arm, {}), runs.get(base, {}), runs.get(off, {})
        ss = [s for s in S6.SEEDS if s in ka and s in kb and s in ko]
        A = {s: S6.metrics(Ou, cfg, ka[s], N, "own") for s in ss}; B = {s: S6.metrics(Ob, cfg, kb[s], N, "own") for s in ss}
        F = {s: S6.metrics(Ob, cfg, ko[s], Noff, "own") for s in ss}
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        p2 = {s: A[s].get("codon_Sobj", np.nan) - F[s].get("codon_Sobj", np.nan) for s in ss}
        ok = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values()); a_ok = a_ok and ok
        d = {k: [A[s].get(k, np.nan) - B[s].get(k, np.nan) for s in ss] for k in ["mAP", "unique", "cos"] + [f"codon_R_{x}" for x in AX]}
        dm += d["mAP"]; [dR[x].extend(d[f"codon_R_{x}"]) for x in AX]
        out["lengths"][f"N{N}"] = {"seeds": ss, "P1": p1, "P2_vs_off": p2, "a": ok, "delta": d, "arm": A, "base": B}
        L += [f"## N{N} ({arm} vs {base})", "",
              "| seed | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | P2 arm vs OFF |",
              "|---|---|---|---|---|---|---|---|"]
        for s in ss:
            x, y = A[s], B[s]
            L.append(f"| {s} | {f(x.get('codon_S4'))} / {f(y.get('codon_S4'))} | " + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX) + " | "
                     + " / ".join(f(y.get(f'codon_R_{z}')) for z in AX) + f" | {f(x.get('mAP'), False)} / {f(y.get('mAP'), False)} | "
                     f"{f(x.get('unique'), False)} / {f(y.get('unique'), False)} | {f(x.get('cos'), False)} / {f(y.get('cos'), False)} | {f(p2[s])} |")
        L += ["", f"- (a) P1 {p1}, P2 Δ vs OFF {[round(float(v), 3) for v in p2.values()]} → {'holds' if ok else 'FAILS'}", ""]
    b_ok = bool(np.nanmean(dm) >= -.008); c_ok = {x: bool(np.nanmean(dR[x]) >= -T / 2) for x in AX}
    out["rule"] = {"a": a_ok, "b": b_ok, "b_mean_dmAP": float(np.nanmean(dm)), "c": c_ok, "c_mean_dR": {x: float(np.nanmean(dR[x])) for x in AX},
                   "dataset_pass": bool(a_ok and b_ok and all(c_ok.values()))}
    L += [f"## Rule ({ds})", "", f"- (a) P1 + P2 at both lengths: {a_ok}", f"- (b) mean Δ mAP@R {np.nanmean(dm):+.4f} (≥ −.008): {b_ok}",
          "- (c) mean Δ R ≥ −T/2 per axis: " + "; ".join(f"{x.split('_', 1)[1]} {np.nanmean(dR[x]):+.3f} {'ok' if c_ok[x] else 'worse'}" for x in AX),
          f"- dataset passes: **{out['rule']['dataset_pass']}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_u_{ds}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_U_{ds.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    done = {d_: json.load(open(os.path.join(HERE, f"summary_u_{d_}.json")))["rule"]["dataset_pass"]
            for d_ in S6.CFG if os.path.exists(os.path.join(HERE, f"summary_u_{d_}.json"))}
    if len(done) == len(S6.CFG):
        v = {"per_dataset": done, "verdict": "ADOPT per-slot centering" if all(done.values()) else "KEEP --axis_center anchors"}
        json.dump(v, open(os.path.join(HERE, "summary_u_verdict.json"), "w"), indent=1); print("VERDICT:", v)


if __name__ == "__main__":
    main()
