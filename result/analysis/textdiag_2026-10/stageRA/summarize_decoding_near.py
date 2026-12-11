"""Addenda PB-DEC / PB-NEAR summary (2026-10-31). (1) Codon-only decoding on the adopted global-first DNA (BIOG) vs the RAW bases, for the v6
base, matched OFF and the CB / CB2 arms: per-slot codon AP (own slot), the decoder's shuffled-label AP (prior control), coverage, ON − OFF.
(2) Element sharing by codon base-Hamming distance (BIOG), base vs matched OFF, with the pre-registered PB-NEAR reading. 3 seeds; descriptive, no test."""
import glob, json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); V6 = os.path.join(os.path.dirname(RA), "stageV6"); PB = os.path.join(RA, "postbio")
DS = {"coco": ("mscoco_setting1_td1_coco", 44, ["C_primary_object", "C_other_object", "C_action", "C_scene_type"],
               {"base": "V6c1fK64apG0PS", "OFF": "S2cK64G0OFF", "SG": "V6c1fK64apG0PSAe15LA02", "P": "V6c1fK64apG0PSKN", "SGP": "V6c1fK64apG0PSAe15LA02KN"}),
      "nus": ("nuswide_setting1_td1_nus", 9, ["C_primary_object", "C_condition", "C_action", "C_scene_type"],
              {"base": "V6fK64apG0PS", "OFF": "S2cK64G0OFF", "SG": "V6fK64apG0PSAe15LA02", "P": "V6fK64apG0PSKN", "SGP": "V6fK64apG0PSAe15LA02KN"}),
      "flickr25k": ("flickr25k_setting1_td1_flickr", 9, ["C_primary_object", "C_condition", "C_action", "C_scene_type"],
                    {"base": "V6fK64apG0PS", "OFF": "S2condK64G0OFF", "SG": "V6fK64apG0PSAe15LA02", "P": "V6fK64apG0PSKN", "SGP": "V6fK64apG0PSAe15LA02KN"})}
RAWDIRS = [os.path.join(RA, "cwm_D_{ds}", "decoding"), os.path.join(V6, "vcb_coco", "decoding"), os.path.join(V6, "vcb2_{ds}", "decoding"),
           os.path.join(V6, "v6c1f_coco", "decoding"), os.path.join(V6, "v6f_{ds}", "decoding")]
SEEDS = (42, 43, 44)


def find_raw(ds, n):
    for d in RAWDIRS:
        p = os.path.join(d.format(ds=ds), n + ".json")
        if os.path.exists(p):
            return p
    return None


L = ["# Codon-only decoding and codon-distance sharing on the adopted global-first DNA (validation, 3 seeds)", "",
     "Decoder: dictionary fitted on opt_train captions, evaluated on held-out train rows, input = one slot's codon only; the dictionary is refitted",
     "separately for RAW and for BIOG (each on its own train codons). AP = own-slot codon AP, averaged over the held-out queries that have at least one",
     "positive word in the train-selected vocabulary. Shuffled-codon control = the same fitted dictionary applied to held-out codons permuted across",
     "images (breaks the image-codon link; it is not a prior-only or label-shuffle baseline). Codon support coverage = share of held-out queries whose",
     "codon has train support >= min_support (heldout_codon_decoding.py:168); a different denominator from the AP's. Descriptive, no test.", ""]
out = {"decoding": {}, "near": {}}
for ds, (pre, N, AX, arms) in DS.items():
    L += [f"## {ds} — decoding (codon own-slot AP per axis: {' / '.join(a[2:] for a in AX)})", "",
          "| model | BIOG AP (mean ± SD per axis) | RAW AP (own refit) | BIOG − RAW | shuffled-codon control (BIOG) | codon support coverage (min) | ON − OFF (BIOG) |", "|---|---|---|---|---|---|---|"]
    vals = {}
    for lab, arm in arms.items():
        B, Rw, Pr, Cv = [], [], [], []
        for s in SEEDS:
            n = f"{pre}_{arm}_N{N}_s{s}__e{N:03d}"; p = os.path.join(PB, "decoding_BIOG", ds, n + ".json")
            if not os.path.exists(p) and ds == "coco" and lab == "base" and s == 42:
                p = os.path.join(PB, "decoding_BIOG", n + ".json")          # the control cell
            if not os.path.exists(p):
                continue
            b = json.load(open(p))["codon"]; B.append(b["own_slot"]); Pr.append([b["D_shuffled"][m][m] for m in range(4)])
            Cv.append(min(min(r) for r in b["coverage"]))
            rp = find_raw(ds, n)
            if rp:
                Rw.append(json.load(open(rp))["codon"]["own_slot"])
        if len(B) != 3:
            L.append(f"| {lab} | missing ({len(B)} of 3) | | | | | |"); continue
        B, Pr = np.array(B), np.array(Pr); vals[lab] = B
        f = lambda X: " / ".join(f"{x:.3f}" for x in X.mean(0))
        raw = np.array(Rw) if len(Rw) == 3 else None
        oo = (B - vals["OFF"]).mean(0) if "OFF" in vals and lab != "OFF" else None
        L.append(f"| {lab} | " + " / ".join(f"{m:.3f}±{sd:.3f}" for m, sd in zip(B.mean(0), B.std(0, ddof=1))) + f" | {f(raw) if raw is not None else '—'}"
                 + f" | {' / '.join(f'{x:+.3f}' for x in (B - raw).mean(0)) if raw is not None else '—'} | {f(Pr)} | {min(Cv):.3f}"
                 + f" | {' / '.join(f'{x:+.3f}' for x in oo) if oo is not None else '—'} |")
        out["decoding"].setdefault(ds, {})[lab] = {"biog": B.mean(0).tolist(), "raw": raw.mean(0).tolist() if raw is not None else None, "prior": Pr.mean(0).tolist()}
    # base vs OFF is computed after OFF is read: recompute the base line's ON − OFF now that OFF is known
    if "base" in vals and "OFF" in vals:
        L.append(f"| base − OFF (BIOG, per seed mean) | " + " / ".join(f"{x:+.3f}" for x in (vals["base"] - vals["OFF"]).mean(0)) + " | | | | | |")
    L.append("")
    # near
    L += [f"## {ds} — sharing by codon base-Hamming distance (BIOG, all pairs; P(share|d) and lift_d, seed means)", "",
          "| model | axis | P(share) | d=0 P / lift | d=1 P / lift | d=2 P / lift | d=3 P / lift | monotone d0>d1>d2 (seeds) | global-differs lift d0 / d1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    near = {}
    for lab in ("base", "OFF"):
        arm = arms[lab]; rows = []
        for s in SEEDS:
            p = os.path.join(PB, "near", f"{pre}_{arm}_N{N}_s{s}__e{N:03d}.json")
            if os.path.exists(p):
                rows.append(json.load(open(p))["per_axis"])
        if len(rows) != 3:
            L.append(f"| {lab} | missing ({len(rows)} of 3) | | | | | | | |"); continue
        near[lab] = rows
        for ax in AX:
            P = np.array([[r[ax]["all_pairs"]["by_distance"][str(d)]["p_share_given_d"] or 0 for d in range(4)] for r in rows])
            Lf = np.array([[r[ax]["all_pairs"]["by_distance"][str(d)]["lift"] or 0 for d in range(4)] for r in rows])
            G = np.array([[r[ax]["global_differs"]["by_distance"][str(d)]["lift"] or 0 for d in range(2)] for r in rows])
            ps = np.mean([r[ax]["all_pairs"]["p_share"] for r in rows]); mono = sum(bool(P[i, 0] > P[i, 1] > P[i, 2]) for i in range(3))
            L.append(f"| {lab} | {ax[2:]} | {ps:.4f} | " + " | ".join(f"{P[:, d].mean():.3f} / {Lf[:, d].mean():.2f}" for d in range(4))
                     + f" | {mono}/3 | {G[:, 0].mean():.2f} / {G[:, 1].mean():.2f} |")
            out["near"].setdefault(ds, {}).setdefault(lab, {})[ax] = {"p_share": ps, "p_d": P.mean(0).tolist(), "lift_d": Lf.mean(0).tolist(),
                                                                      "lift_d_per_seed": Lf.tolist(), "monotone_seeds": mono, "global_differs_lift_d01": G.mean(0).tolist()}
    if "base" in near and "OFF" in near:
        L += ["", "Pre-registered PB-NEAR reading (per axis): close codons carry meaning iff base P(share|d) monotone d0>d1>d2 on 3/3 seeds AND mean lift_1 > 1 AND mean(base − OFF) lift_1 > 0:"]
        for ax in AX:
            b = out["near"][ds]["base"][ax]; o = out["near"][ds]["OFF"][ax]
            ok = b["monotone_seeds"] == 3 and b["lift_d"][1] > 1 and (b["lift_d"][1] - o["lift_d"][1]) > 0
            L.append(f"- {ax}: monotone {b['monotone_seeds']}/3, lift_1 {b['lift_d'][1]:.2f} (OFF {o['lift_d'][1]:.2f}) -> {'SUPPORTED' if ok else 'not supported (exact-match association only)'}")
            out["near"][ds]["base"][ax]["reading"] = ok
    L.append("")
json.dump(out, open(os.path.join(RA, "summary_decoding_near.json"), "w"), indent=1, default=float)
open(os.path.join(RA, "SUMMARY_DECODING_NEAR.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
