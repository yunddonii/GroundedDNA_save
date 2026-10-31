"""Addendum R summary (written before the cells finish; readings as pre-registered): CLIP-style text adapter arm vs the same-seed K64apG0
base (addendum P / Q, same cache and length) and vs the matched text-OFF. Writes summary_pd_r.json and SUMMARY_R.md. n = 3, no test."""
import csv, json, os
import numpy as np

import summarize_pd_p as SP

HERE = SP.HERE
DS = {  # dataset: (arm, base, N, OFF arm, N_off, T, slot-2 axis, base score dir)
    "nus": ("S2condK64apG0CA_N9", "S2condK64apG0_N9", 9, "S2cK64G0OFF_N9", 9, .15, "C_condition", "p_nus"),
    "flickr25k": ("S2condK64apG0CA_N9", "S2condK64apG0_N9", 9, "S2condK64G0OFF_N9", 9, .10, "C_condition", "p_flickr25k"),
    "coco": ("S2listK64apG0CA_N44", "S2listK64apG0_N44", 44, "S2cK64G0OFF_N44", 44, .18, "C_other_things", "p_coco")}
TEXT_COLS = ("train_loss_text_hash_ntxent_add", "train_loss_xmodal_commit", "train_loss_text_code_kl", "train_loss_anchor_distill", "train_loss_plan_distill")


def lastrow(rd, e):
    rows = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if int(r["epoch"]) == e]
    return rows[0] if rows else {}


def main():
    out, L = {}, ["# Addendum R — CLIP-style text adapters (arm) vs the MLP adapters (base)", "",
                  "Paired by seed; deployed codes, codon level; n = 3, no test. Verdict rule fixed in addendum R.", ""]
    flags = {}
    for ds, (arm, base, N, off, Noff, T, ax2, pdir) in DS.items():
        cfg = SP.CFG[ds]; runs = SP.load_runs(ds)
        ka, kb, ko = runs.get(arm, {}), runs.get(base, {}), runs.get(off, {})
        ss = [s for s in SP.SEEDS if s in ka and s in kb and s in ko]
        A = {s: SP.metrics(os.path.join(HERE, f"r_{ds}"), cfg, ka[s], N, "own") for s in ss}
        Bm = {s: SP.metrics(os.path.join(HERE, pdir), cfg, kb[s], N, "own") for s in ss}
        Fo = {s: SP.metrics(os.path.join(HERE, pdir), cfg, ko[s], Noff, "own") for s in ss}
        rk = f"codon_R_{ax2}"
        p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
        p2 = {s: A[s].get("codon_Sobj", np.nan) - Fo[s].get("codon_Sobj", np.nan) for s in ss}
        d = lambda k: {s: A[s].get(k, np.nan) - Bm[s].get(k, np.nan) for s in ss}
        dmap, dsobj, dr2 = d("mAP"), d("codon_Sobj"), d(rk)
        mean = lambda x: float(np.nanmean(list(x.values()))) if x else float("nan")
        a_ok = len(ss) == 3 and all(p1.values()) and all(v >= T for v in p2.values())
        b_ok = mean(dmap) >= -.008; c_ok = mean(dsobj) >= -T / 2 and mean(dr2) >= -T / 2
        flags[ds] = (a_ok, b_ok, c_ok)
        tcols = {s: {c: (lastrow(ka[s], N).get(c), lastrow(kb[s], N).get(c)) for c in TEXT_COLS} for s in ss}
        out[ds] = {"seeds": ss, "P1_arm": p1, "P2_arm_dSobj_vs_off": p2, "d_mAP": dmap, "d_Sobj": dsobj, f"d_R_{ax2}": dr2,
                   "a_P1_P2": a_ok, "b_retrieval": b_ok, "c_interpretability": c_ok, "arm": A, "base": Bm, "off": Fo, "text_terms_final": tcols}
        f = SP.f
        L += [f"## {ds} ({arm} vs {base}; T = {T})", "",
              "| seed | mAP@R arm / base / Δ | S4 arm / base | S_obj arm / base / Δ | R(slot-2 axis) arm / base / Δ | Δ S_obj vs OFF (P2) | unique arm / base | slot cos arm / base |",
              "|---|---|---|---|---|---|---|---|"]
        for s in ss:
            a, b = A[s], Bm[s]
            L.append(f"| {s} | {f(a.get('mAP'), False)} / {f(b.get('mAP'), False)} / {f(dmap[s])} | {f(a.get('codon_S4'))} / {f(b.get('codon_S4'))} | "
                     f"{f(a.get('codon_Sobj'))} / {f(b.get('codon_Sobj'))} / {f(dsobj[s])} | {f(a.get(rk))} / {f(b.get(rk))} / {f(dr2[s])} | {f(p2[s])} | "
                     f"{f(a.get('unique'), False)} / {f(b.get('unique'), False)} | {f(a.get('cos'), False)} / {f(b.get('cos'), False)} |")
        L += ["", f"- (a) P1 arm {p1}; P2 arm Δ vs OFF {[round(v, 3) for v in p2.values()]} → {'holds' if a_ok else 'FAILS'}",
              f"- (b) mean Δ mAP@R {mean(dmap):+.4f} → {'not worse' if b_ok else 'worse'}",
              f"- (c) mean Δ S_obj {mean(dsobj):+.3f}, mean Δ R(slot 2) {mean(dr2):+.3f} (−T/2 = {-T / 2:+.3f}) → {'not worse' if c_ok else 'worse'}",
              "- per-axis R arm / base: " + "; ".join(f"{k.split('_R_')[1]} {np.nanmean([A[s].get(k, np.nan) for s in ss]):+.3f} / {np.nanmean([Bm[s].get(k, np.nan) for s in ss]):+.3f}"
                                                for k in sorted({k for s in ss for k in A[s] if k.startswith('codon_R_')})),
              "- final training values arm / base (seed means): " + "; ".join(
                  f"{c.replace('train_loss_', '')} {np.nanmean([float(tcols[s][c][0]) for s in ss if tcols[s][c][0] not in (None, '')]):.3f} / "
                  f"{np.nanmean([float(tcols[s][c][1]) for s in ss if tcols[s][c][1] not in (None, '')]):.3f}" for c in TEXT_COLS), ""]
        dec = [SP.jl(os.path.join(HERE, f"r_{ds}", "decoding", SP.runname(ka[s]) + f"__e{N:03d}.json")) for s in ss]
        decb = [SP.jl(os.path.join(HERE, pdir, "decoding", SP.runname(kb[s]) + f"__e{N:03d}.json")) for s in ss]
        if all(dec) and all(decb):
            ot = np.array([x["codon"]["own_slot"] for x in dec]); ob = np.array([x["codon"]["own_slot"] for x in decb])
            L += ["- decoding own slot arm / base (primary, slot 2, activity, scene): " + ", ".join(f"{ot[:, j].mean():.3f} / {ob[:, j].mean():.3f}" for j in range(4)), ""]
    n_bc = sum(1 for v in flags.values() if v[1] and v[2]); all_a = all(v[0] for v in flags.values())
    verdict = "ADOPT" if (all_a and n_bc >= 2) else "KEEP the MLP adapters"
    out["verdict"] = {"rule": "(a) on all three datasets and (b)+(c) on >= 2 of 3", "a_all": all_a, "b_and_c_count": n_bc, "verdict": verdict}
    L += [f"## Verdict: **{verdict}** — (a) on all datasets: {all_a}; (b) and (c) together on {n_bc} of 3 datasets"]
    json.dump(out, open(os.path.join(HERE, "summary_pd_r.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, "SUMMARY_R.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
