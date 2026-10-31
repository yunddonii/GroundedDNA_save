"""Addendum R2 summary (written before the cells finish; rule fixed in addendum R2): per-slot projection (CAS) and shared projection (CA,
addendum R) vs the MLP base, paired by seed, with readings (a) P1 / P2 3/3, (b) mean Δ mAP@R >= -.008, (c) mean Δ S_obj and Δ R(slot-2 axis)
>= -T/2, (d) mean Δ R(scene) >= -T/2. Writes summary_pd_r2.json and SUMMARY_R2.md. n = 3, no test."""
import json, os
import numpy as np

import summarize_pd_p as SP

HERE = SP.HERE
DS = {"nus": ("S2condK64apG0_N9", 9, "S2cK64G0OFF_N9", .15, "C_condition", "p_nus"),
      "flickr25k": ("S2condK64apG0_N9", 9, "S2condK64G0OFF_N9", .10, "C_condition", "p_flickr25k"),
      "coco": ("S2listK64apG0_N44", 44, "S2cK64G0OFF_N44", .18, "C_other_things", "p_coco")}
ARMS = {"CAS": ("CAS", "r2_"), "CA": ("CA", "r_")}


def main():
    out, L = {"datasets": {}}, ["# Addendum R2 — text adapter form: per-slot projection (CAS), shared projection (CA), MLP base", "",
                                "Paired by seed; deployed codes, codon level; n = 3, no test. Rule fixed in addendum R2.", ""]
    ok_count = {a: 0 for a in ARMS}; a_all = {a: True for a in ARMS}
    for ds, (base, N, off, T, ax2, pdir) in DS.items():
        cfg = SP.CFG[ds]; runs = SP.load_runs(ds); kb, ko = runs.get(base, {}), runs.get(off, {})
        B = {s: SP.metrics(os.path.join(HERE, pdir), cfg, kb[s], N, "own") for s in SP.SEEDS if s in kb}
        F = {s: SP.metrics(os.path.join(HERE, pdir), cfg, ko[s], N, "own") for s in SP.SEEDS if s in ko}
        rows, M = {}, {}
        for an, (suf, rdir) in ARMS.items():
            arm = base.replace("_N", f"{suf}_N"); ka = runs.get(arm, {})
            ss = [s for s in SP.SEEDS if s in ka and s in B and s in F]
            A = {s: SP.metrics(os.path.join(HERE, f"{rdir}{ds}"), cfg, ka[s], N, "own") for s in ss}
            M[an] = A
            d = lambda k: [A[s].get(k, np.nan) - B[s].get(k, np.nan) for s in ss]
            p1 = [bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss]
            p2 = [A[s].get("codon_Sobj", np.nan) - F[s].get("codon_Sobj", np.nan) for s in ss]
            dm, dso, dr2, dsc = d("mAP"), d("codon_Sobj"), d(f"codon_R_{ax2}"), d("codon_R_C_scene_type")
            ra = len(ss) == 3 and all(p1) and all(v >= T for v in p2)
            rb = np.nanmean(dm) >= -.008; rc = np.nanmean(dso) >= -T / 2 and np.nanmean(dr2) >= -T / 2; rd = np.nanmean(dsc) >= -T / 2
            a_all[an] = a_all[an] and ra; ok_count[an] += int(rb and rc and rd)
            rows[an] = {"seeds": ss, "a": ra, "b": bool(rb), "c": bool(rc), "d": bool(rd), "d_mAP": dm, "d_Sobj": dso, "d_R_slot2": dr2, "d_R_scene": dsc,
                        "P1": p1, "P2_vs_off": p2,
                        "R_axes_mean": {k.split("_R_")[1]: float(np.nanmean([A[s].get(k, np.nan) for s in ss])) for k in sorted({k for s in ss for k in A[s] if k.startswith("codon_R_")})},
                        "mAP_mean": float(np.nanmean([A[s].get("mAP", np.nan) for s in ss])), "unique_mean": float(np.nanmean([A[s].get("unique", np.nan) for s in ss])),
                        "cos_mean": float(np.nanmean([A[s].get("cos", np.nan) for s in ss]))}
        base_axes = {k.split("_R_")[1]: float(np.nanmean([B[s].get(k, np.nan) for s in B])) for k in sorted({k for s in B for k in B[s] if k.startswith("codon_R_")})}
        out["datasets"][ds] = {"T": T, "arms": rows, "base_R_axes_mean": base_axes, "base_mAP_mean": float(np.nanmean([B[s].get("mAP", np.nan) for s in B]))}
        L += [f"## {ds} (T = {T}; base {base})", "",
              "| arm | (a) P1/P2 | Δ mAP@R (b) | Δ S_obj | Δ R slot-2 (c) | Δ R scene (d) | R primary / slot-2 / activity / scene | mAP@R | unique | slot cos |", "|---|---|---|---|---|---|---|---|---|---|"]
        for an, r in rows.items():
            ax = r["R_axes_mean"]; keys = ["C_primary_object", ax2, "C_activity_or_relation", "C_scene_type"]
            L.append(f"| {an} | {'ok' if r['a'] else 'FAIL'} | {np.nanmean(r['d_mAP']):+.4f} {'ok' if r['b'] else 'worse'} | {np.nanmean(r['d_Sobj']):+.3f} | "
                     f"{np.nanmean(r['d_R_slot2']):+.3f} {'ok' if r['c'] else 'worse'} | {np.nanmean(r['d_R_scene']):+.3f} {'ok' if r['d'] else 'worse'} | "
                     + " / ".join(f"{ax.get(k, np.nan):+.3f}" for k in keys) + f" | {r['mAP_mean']:.4f} | {r['unique_mean']:.3f} | {r['cos_mean']:.3f} |")
        bk = ["C_primary_object", ax2, "C_activity_or_relation", "C_scene_type"]
        L.append(f"| MLP base | — | — | — | — | — | " + " / ".join(f"{base_axes.get(k, np.nan):+.3f}" for k in bk) + f" | {out['datasets'][ds]['base_mAP_mean']:.4f} | | |")
        if "CAS" in M and "CA" in M:
            ss = [s for s in SP.SEEDS if s in M["CAS"] and s in M["CA"]]
            dd = {k: [M["CAS"][s].get(k, np.nan) - M["CA"][s].get(k, np.nan) for s in ss] for k in ("mAP", "codon_Sobj", "codon_R_C_scene_type", f"codon_R_{ax2}")}
            out["datasets"][ds]["CAS_minus_CA"] = dd
            L += ["", "- CAS − CA per seed: " + "; ".join(f"{k.replace('codon_', '')} {[round(x, 3) for x in v]}" for k, v in dd.items())]
        L.append("")
    if a_all["CAS"] and ok_count["CAS"] >= 2:
        choice = "per-slot projection (CAS)"
    elif a_all["CA"] and ok_count["CA"] >= 2:
        choice = "shared projection (CA)"
    else:
        choice = "MLP adapters"
    out["choice"] = {"CAS": {"a_all": a_all["CAS"], "bcd_count": ok_count["CAS"]}, "CA": {"a_all": a_all["CA"], "bcd_count": ok_count["CA"]}, "choice": choice}
    L.append(f"## Choice for the rebuild: **{choice}** — CAS: (a) all {a_all['CAS']}, (b)(c)(d) on {ok_count['CAS']} / 3; CA: (a) all {a_all['CA']}, (b)(c)(d) on {ok_count['CA']} / 3")
    json.dump(out, open(os.path.join(HERE, "summary_pd_r2.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, "SUMMARY_R2.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
