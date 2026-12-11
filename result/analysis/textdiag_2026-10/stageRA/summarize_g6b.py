"""Addendum G6b summary: re-quantisation of the frozen v6 base slot tokens in three partition spaces (word = G6, vis = standardised-token k-means,
hyb = equal-weight concatenation), codon tables MAJ / BIJ, global-first DNA, validation, per-dataset means over seeds 42-44. Each variant is a joint
intervention (partition + codon assignment + projection). Readings (prereg G6b + note): (a) vis+MAJ val mAP@R >= CURRENT - .008 on all three datasets;
(b) a hyb variant (MAJ or BIJ, the same variant) with Δ val mAP@R >= -.008 and Δ mean decoding AP >= +.02 on >= 2 of 3 datasets = a design may be
proposed (not adopted). Descriptive, no test."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); PB = os.path.join(RA, "postbio")
SRC = {"word": os.path.join(RA, "requant", "out"), "vis": os.path.join(RA, "requant2", "out"), "hyb": os.path.join(RA, "requant2", "out")}
DS = {"coco": ("mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]),
      "nus": ("nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"]),
      "flickr25k": ("flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"])}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None
L = ["# Addendum G6b — partition space x codon table on frozen v6 base tokens (global-first DNA, validation, per-dataset seed means)", "",
     "word = G6 (ridge-predicted axis-word scores); vis = k-means on the standardised slot token (not the learned VQ); hyb = [token ; word scores], equal block",
     "weight. MAJ = members' most frequent current codon; BIJ = one-to-one codons arranged by cell-centre cosine in that space. Router unchanged in every",
     "variant; the global codon is unchanged before the projection only. Each row is a joint intervention. Descriptive, no test.", ""]
res = {}
for ds, (pre, e, AX) in DS.items():
    L += [f"## {ds}", "", "| variant | val mAP@R (Δ) | unique | decoding AP per axis (mean Δ) | own lift | S4 |", "|---|---|---|---|---|---|"]
    for lab in ("CURRENT", "word_MAJ", "word_BIJ", "vis_MAJ", "vis_BIJ", "hyb_MAJ", "hyb_BIJ"):
        rows = []
        for s in (42, 43, 44):
            n = f"{pre}_s{s}__{e}"; k = f"{ds}_base_s{s}"
            if lab == "CURRENT":
                mi, de, gs = jl(os.path.join(PB, "mideval", f"{k}_BIOG.json")), jl(os.path.join(PB, "decoding_BIOG", ds, n + ".json")), jl(os.path.join(PB, "BIOG", ds, n + ".json"))
            else:
                sp, v = lab.split("_"); base = SRC[sp]
                sub = (lambda x: os.path.join(base, v, x)) if sp == "word" else (lambda x: os.path.join(base, lab, x))
                mi, de, gs = (jl(os.path.join(sub(x), k + ".json")) for x in ("mideval", "decoding", "gstrat"))
            if not (mi and de and gs):
                rows = None; break
            lx = gs["codon"]["lexical"]
            rows.append({"mAP": mi["eval_mAP_at_R"], "unique": mi["eval_unique_code_ratio"], "dec": de["codon"]["own_slot"], "S4": lx["S"]["value"],
                         "own": [lx["per_axis"][a]["lift_own"] for a in AX]})
        if rows is None:
            L.append(f"| {lab} | incomplete | | | | |"); continue
        v = {k: np.mean([r[k] for r in rows], 0) for k in rows[0]}; res.setdefault(ds, {})[lab] = {k: np.atleast_1d(x).tolist() for k, x in v.items()}
        c = res[ds].get("CURRENT"); dm = "" if lab == "CURRENT" or not c else f" ({v['mAP'] - c['mAP'][0]:+.4f})"
        dd = "" if lab == "CURRENT" or not c else f" ({np.mean(v['dec']) - np.mean(c['dec']):+.3f})"
        L.append(f"| {lab} | {v['mAP']:.4f}{dm} | {v['unique']:.3f} | " + " / ".join(f"{x:.3f}" for x in v["dec"]) + dd + " | "
                 + " / ".join(f"{x:.2f}" for x in v["own"]) + f" | {v['S4']:.3f} |")
    L.append("")
def delta(ds, lab, k):
    r = res.get(ds, {}); return None if lab not in r or "CURRENT" not in r else (np.mean(r[lab][k]) - np.mean(r["CURRENT"][k]))
a_cnt = sum(1 for ds in DS if delta(ds, "vis_MAJ", "mAP") is not None and delta(ds, "vis_MAJ", "mAP") >= -.008)
b = {v: sum(1 for ds in DS if delta(ds, f"hyb_{v}", "mAP") is not None and delta(ds, f"hyb_{v}", "mAP") >= -.008 and delta(ds, f"hyb_{v}", "dec") >= .02) for v in ("MAJ", "BIJ")}
L += [f"Reading (a): vis+MAJ within −.008 of CURRENT on {a_cnt} of 3 datasets -> " + ("the re-quantisation procedure with a visual partition keeps retrieval (joint intervention; not proof that word partition alone causes G6's loss)"
      if a_cnt == 3 else "the re-quantisation procedure itself loses retrieval on at least one dataset even with a visual partition (joint intervention)"),
      "Reading (b): hyb datasets passing both (Δ mAP@R >= −.008 and Δ decoding >= +.02): " + ", ".join(f"{v} {n} of 3" for v, n in b.items())
      + (" -> a trained semantic-hybrid codebook may be PROPOSED (user decision; not adopted, no grid / training starts)" if max(b.values()) >= 2 else " -> no viable hyb region in this fixed design")]
json.dump(res, open(os.path.join(RA, "summary_g6b.json"), "w"), indent=1)
open(os.path.join(RA, "SUMMARY_G6B.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
