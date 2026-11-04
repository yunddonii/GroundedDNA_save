"""Addendum G6c summary (2026-11-01): HQ (alpha 1) and HQ0 (alpha 0) on frozen v6 base tokens with the model's own codon heads, global-first DNA,
validation, per-dataset means over seeds 42-44. Gate (pre-registered): pass iff on the same >= 2 of 3 datasets HQ Δ BIOG val mAP@R >= -.008, HQ Δ mean
decoding AP >= +.02 and HQ - HQ0 mean decoding AP >= +.01; any missing / non-finite input -> no reading. Reported: per-axis decoding, own lift, S4, unique,
codewords per codon, fit diagnostics. Descriptive, no test."""
import json, math, os
import numpy as np
import torch

RA = os.path.dirname(os.path.abspath(__file__)); PB = os.path.join(RA, "postbio"); G = os.path.join(RA, "g6c")
DS = {"coco": ("mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]),
      "nus": ("nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"]),
      "flickr25k": ("flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"])}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None
fin = lambda xs: all(x is not None and math.isfinite(float(x)) for x in np.ravel(np.asarray(xs, dtype=object)))


def load(ds, lab, s):
    pre, e, AX = DS[ds]; n = f"{pre}_s{s}__{e}"; k = f"{ds}_base_s{s}"
    if lab == "CURRENT":
        mi, de, gs = jl(os.path.join(PB, "mideval", f"{k}_BIOG.json")), jl(os.path.join(PB, "decoding_BIOG", ds, n + ".json")), jl(os.path.join(PB, "BIOG", ds, n + ".json"))
        mg = jl(os.path.join(G, "out", "current", "mideval", k + ".merge.json")) if s == 42 else None
    else:
        mi, de, gs = (jl(os.path.join(G, "out", lab, x, k + ".json")) for x in ("mideval", "decoding", "gstrat"))
        mg = jl(os.path.join(G, "out", lab, "mideval", k + ".merge.json"))
    if not (mi and de and gs):
        return None
    lx = gs["codon"]["lexical"]
    return {"mAP": mi["eval_mAP_at_R"], "unique": mi["eval_unique_code_ratio"], "dec": de["codon"]["own_slot"], "S4": lx["S"]["value"],
            "own": [lx["per_axis"][a]["lift_own"] for a in AX],
            "cpc": None if mg is None else [mg["merge"][str(m)]["codewords_per_codon"] for m in range(1, 5)]}


def main():
    L = ["# Addendum G6c — HQ r1.1 metric on frozen v6 base tokens, model's own codon heads (global-first DNA, validation, per-dataset seed means)", "",
         "HQ = alpha 1 (standardised visual + zero-shot word-score block); HQ0 = alpha 0 (standardised visual only). Centres: 10 fixed mean-update steps",
         "from the trained codewords on opt_train rows. Router unchanged; global slot keeps the model's assignment. Descriptive, no test.", ""]
    res, valid = {}, True
    for ds, (pre, e, AX) in DS.items():
        L += [f"## {ds}", "", "| variant | val mAP@R (Δ) | unique | decoding AP per axis (mean Δ) | own lift | S4 | codewords per codon |", "|---|---|---|---|---|---|---|"]
        for lab in ("CURRENT", "hq", "hq0"):
            rows = [load(ds, lab, s) for s in (42, 43, 44)]
            if any(r is None for r in rows) or not fin([[r["mAP"], r["unique"], r["S4"]] + list(r["dec"]) + list(r["own"]) for r in rows]):
                L.append(f"| {lab} | incomplete or non-finite | | | | | |"); valid = False; continue
            v = {k: np.mean([r[k] for r in rows], 0) for k in ("mAP", "unique", "dec", "S4", "own")}
            cp = [r["cpc"] for r in rows if r["cpc"] is not None]; v["cpc"] = np.mean(cp, 0) if cp else None
            res.setdefault(ds, {})[lab] = v; c = res[ds].get("CURRENT")
            dm = "" if lab == "CURRENT" or c is None else f" ({v['mAP'] - c['mAP']:+.4f})"
            dd = "" if lab == "CURRENT" or c is None else f" ({np.mean(v['dec']) - np.mean(c['dec']):+.3f})"
            L.append(f"| {lab} | {v['mAP']:.4f}{dm} | {v['unique']:.3f} | " + " / ".join(f"{x:.3f}" for x in v["dec"]) + dd + " | "
                     + " / ".join(f"{x:.2f}" for x in v["own"]) + f" | {v['S4']:.3f} | "
                     + ("—" if v["cpc"] is None else " / ".join(f"{x:.2f}" for x in v["cpc"]) + (" (s42)" if lab == "CURRENT" else "")) + " |")
        fits = []
        for lab in ("hq", "hq0"):
            for s in (42, 43, 44):
                p = os.path.join(G, f"{lab}_{ds}_base_s{s}.pt")
                if os.path.exists(p):
                    f = torch.load(p, weights_only=False)
                    fits.append((lab, s, {m: (v["n_active"], v["cells_used_final"], v["V"], v["fallback_steps"], v["empty_cell_steps"]) for m, v in f["slots"].items()}))
        L += ["", "fit diagnostics (slot: active, cells used at the end, vocabulary, fallback steps, empty-cell steps): "
              + "; ".join(f"{lab} s{s} " + ", ".join(f"{m}:{t}" for m, t in d.items()) for lab, s, d in fits), ""]
    passed = []
    if valid:
        for ds in DS:
            r = res[ds]; dm = r["hq"]["mAP"] - r["CURRENT"]["mAP"]; dd = np.mean(r["hq"]["dec"]) - np.mean(r["CURRENT"]["dec"])
            hh = np.mean(r["hq"]["dec"]) - np.mean(r["hq0"]["dec"]); ok = dm >= -.008 and dd >= .02 and hh >= .01
            L.append(f"- {ds}: HQ Δ val mAP@R {dm:+.4f} (>= -.008 {'✓' if dm >= -.008 else '✗'}), Δ decoding {dd:+.3f} (>= +.02 {'✓' if dd >= .02 else '✗'}), "
                     f"HQ - HQ0 decoding {hh:+.3f} (>= +.01 {'✓' if hh >= .01 else '✗'}) -> {'all three' if ok else 'not all'}")
            if ok:
                passed.append(ds)
        L += ["", f"Gate (pre-registered): {len(passed)} of 3 datasets meet all three conditions ({', '.join(passed) or 'none'}) -> "
              + ("PASS: HQ / HQ0 implementation and training proceed (HQT)" if len(passed) >= 2 else "FAIL: the HQ r1.1 path ends (no new loss, alpha grid, MAJ / BIJ or cutoff change)")]
    else:
        L += ["", "Gate: NO READING — a required input is missing or non-finite"]
    json.dump({ds: {k: {kk: (np.asarray(vv).tolist() if vv is not None else None) for kk, vv in v.items()} for k, v in d.items()} for ds, d in res.items()},
              open(os.path.join(RA, "summary_g6c.json"), "w"), indent=1)
    open(os.path.join(RA, "SUMMARY_G6C.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
