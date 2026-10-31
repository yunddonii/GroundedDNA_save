"""Addendum GATE G6 summary: deploy-time re-quantisation in the word-score space (MAJ / BIJ codon tables) vs CURRENT, global-first DNA, v6 base,
validation, seed means. Reading (prereg G6): viable iff one variant keeps mean BIOG val mAP@R within −.008 of CURRENT on all three datasets AND
raises mean BIOG codon decoding AP by >= .02 on >= 2 datasets. Descriptive, no test."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); PB = os.path.join(RA, "postbio"); RQ = os.path.join(RA, "requant", "out")
DS = {"coco": ("mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]),
      "nus": ("nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"]),
      "flickr25k": ("flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"])}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None
L = ["# Addendum GATE G6 — deploy-time re-quantisation in the word-score space (v6 base, global-first DNA, validation, seed means)", "",
     "MAJ = each new cell takes its members' most frequent current codon (merges allowed); BIJ = one-to-one codons arranged by cell-centre similarity.",
     "Global slot unchanged. Fits use opt_train rows only. Decoding AP denominator: held-out queries with a positive train-vocabulary word. Descriptive, no test.", ""]
res = {}; ok = {"MAJ": [0, 0], "BIJ": [0, 0]}
for ds, (pre, e, AX) in DS.items():
    L += [f"## {ds}", "", "| variant | val mAP@R | unique | decoding AP | own lift | S4 |", "|---|---|---|---|---|---|"]
    for lab in ("CURRENT", "MAJ", "BIJ"):
        rows = []
        for s in (42, 43, 44):
            n = f"{pre}_s{s}__{e}"; k = f"{ds}_base_s{s}"
            if lab == "CURRENT":
                mi, de, gs = jl(os.path.join(PB, "mideval", f"{k}_BIOG.json")), jl(os.path.join(PB, "decoding_BIOG", ds, n + ".json")), jl(os.path.join(PB, "BIOG", ds, n + ".json"))
            else:
                mi, de, gs = (jl(os.path.join(RQ, lab, x, k + ".json")) for x in ("mideval", "decoding", "gstrat"))
            if not (mi and de and gs):
                rows = None; break
            lx = gs["codon"]["lexical"]
            rows.append({"mAP": mi["eval_mAP_at_R"], "unique": mi["eval_unique_code_ratio"], "dec": de["codon"]["own_slot"], "S4": lx["S"]["value"],
                         "own": [lx["per_axis"][a]["lift_own"] for a in AX]})
        if rows is None:
            L.append(f"| {lab} | incomplete | | | | |"); continue
        v = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}; res.setdefault(ds, {})[lab] = {k: np.atleast_1d(x).tolist() for k, x in v.items()}
        L.append(f"| {lab} | {v['mAP']:.4f} | {v['unique']:.3f} | " + " / ".join(f"{x:.3f}" for x in v["dec"]) + " | " + " / ".join(f"{x:.2f}" for x in v["own"]) + f" | {v['S4']:.3f} |")
    for lab in ("MAJ", "BIJ"):
        if lab in res.get(ds, {}) and "CURRENT" in res[ds]:
            dm = res[ds][lab]["mAP"][0] - res[ds]["CURRENT"]["mAP"][0]; dd = np.mean(res[ds][lab]["dec"]) - np.mean(res[ds]["CURRENT"]["dec"])
            L.append(f"| {lab} − CURRENT | {dm:+.4f} | | mean {dd:+.3f} | | |"); ok[lab][0] += dm >= -.008; ok[lab][1] += dd >= .02
    L.append("")
L += [f"Pre-registered reading: " + "; ".join(f"{lab}: retrieval within −.008 on {a} of 3, decoding +.02 on {b} of 3 -> {'VIABLE' if a == 3 and b >= 2 else 'not viable'}" for lab, (a, b) in ok.items())]
json.dump(res, open(os.path.join(RA, "summary_g6.json"), "w"), indent=1)
open(os.path.join(RA, "SUMMARY_G6.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
