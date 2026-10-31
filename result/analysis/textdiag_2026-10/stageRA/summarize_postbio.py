"""Addendum PB summary: codon-level readings of the v6 base finals before the bio projection (stageRA/cwm_D_<ds>/gstrat), after the current
DP projection (postbio/BIO) and after the global-first tie-break (postbio/BIOG); per axis own lift / other-slot lift / R (all pairs), S4,
and the fraction of local-slot codons the projection changed (from the wrapper's log). Seed means over 42-44; descriptive, no test."""
import json, os, re
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__))
DS = {"coco": ("mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]),
      "nus": ("nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"]),
      "flickr25k": ("flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"])}
L = ["# Addendum PB — interpretability of the bio-projected DNA (v6 base finals, deployed codes, codon level)", "",
     "pre = raw bases (all earlier readings); BIO = current DP projection (the evaluator's); BIOG = same constraints and edit count, ties to the global slot.",
     "Seed means (42-44); own / other-slot lift / R on all pairs; descriptive, no test.", ""]
out = {}
for ds, (pre, e, AX) in DS.items():
    rows = {}
    for v, path in (("pre", f"cwm_D_{ds}/gstrat"), ("BIO", f"postbio/BIO/{ds}"), ("BIOG", f"postbio/BIOG/{ds}")):
        S, ax, ch, ed = [], {a: [] for a in AX}, [], []
        for s in (42, 43, 44):
            n = f"{pre}_s{s}__{e}"; g = json.load(open(os.path.join(RA, path, n + ".json")))["codon"]["lexical"]
            S.append(g["S"]["value"])
            for a in AX:
                p = g["per_axis"][a]; ax[a].append((p["lift_own"], p["lift_other_mean"], p["R"]))
            if v != "pre":
                t = open(os.path.join(RA, path, n + ".log")).read()
                m = re.search(r"rows changed ([\d.]+), mean edit ([\d.]+); local-slot codons changed per slot ([\d. /]+)", t)
                ed.append(float(m.group(2))); ch.append([float(x) for x in m.group(3).split(" / ")])
        rows[v] = {"S4": float(np.mean(S)), "axes": {a: [float(x) for x in np.mean(ax[a], 0)] for a in AX},
                   "codon_changed": [float(x) for x in np.mean(ch, 0)] if ch else None, "mean_edit": float(np.mean(ed)) if ed else 0.0}
    out[ds] = rows
    L += [f"## {ds}", "", "| reading | pre | BIO (current DP) | BIOG (global-first) |", "|---|---|---|---|"]
    L.append("| codon S4 | " + " | ".join(f"{rows[v]['S4']:.3f}" for v in ("pre", "BIO", "BIOG")) + " |")
    for a in AX:
        L.append(f"| {a} own / other / R | " + " | ".join("{:.2f} / {:.2f} / {:+.3f}".format(*rows[v]["axes"][a]) for v in ("pre", "BIO", "BIOG")) + " |")
    L.append("| local codons changed (slots 1-4) | 0 | " + " | ".join(" / ".join(f"{x:.3f}" for x in rows[v]["codon_changed"]) for v in ("BIO", "BIOG")) + " |")
    L.append("| mean bases edited (of 15) | 0 | " + " | ".join(f"{rows[v]['mean_edit']:.3f}" for v in ("BIO", "BIOG")) + " |")
    L.append("")
json.dump(out, open(os.path.join(RA, "summary_postbio.json"), "w"), indent=1)
open(os.path.join(RA, "SUMMARY_POSTBIO.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
