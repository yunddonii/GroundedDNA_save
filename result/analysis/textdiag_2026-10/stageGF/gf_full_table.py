"""(2026-12-01, supervision fb item 2) FORMATTER ONLY: reads the three stored GF score JSONs (no scorer is run, the gf_rescore rc stays 1,
no control is bypassed) and writes every model row, every code mode (ours: final BIOG; baselines: bits / pack / packbio), every A-layer
axis that was computed, graded nDCG, label legacy / tie-aware mAP@R and gallery unique ratio. Representative comparison = baseline
packbio (pair packing + the SAME global-first projection as ours) vs OURS final BIOG. Axes not present in a JSON are NOT evaluated here.
Usage: gf_full_table.py OUT.md   (exclusive)"""
import hashlib, json, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; out = sys.argv[1]; assert not os.path.exists(out)
SRC = {"COCO": f"{TD}/stageGF/out/SRB_DNA_s42_GF.json", "NUS": f"{TD}/stageGF/out/nf_score/NF_DNA_nus_s42.json",
       "Flickr": f"{TD}/stageGF/out/nf_score/NF_DNA_flickr_s42.json"}
f = lambda x: "NA" if x is None else f"{x:.4f}"
L = ["# GF full result table, validation baseline comparisons (2026-12-01) — formatter of stored results", "",
     "Source = the stored JSONs below (sha256 listed); nothing was re-scored. gf_rescore_20261201 ended rc 1 (only nf_table: missing COCO",
     "control file) and stays so. Representative comparison: baseline `packbio` (pair packing -> SAME global-first projection) vs ours",
     "(final BIOG). `bits` = native bit Hamming (historical control), `pack` = packed bases without projection. Baselines: one seed (42),",
     "substitute features. The default-DP reports (stageSR/baseline/dna/out_20261129, dna_nf/out_20261129) are kept unchanged.", ""]
for ds, p in SRC.items():
    d = json.load(open(p)); M = d["models"]
    first = next(iter(M.values())); fa = first if "A" in first else first["packbio"]; axes = list(fa["A"].keys())
    L += [f"## {ds}", "", f"- source: {os.path.relpath(p, TD)} sha256 {hashlib.sha256(open(p, 'rb').read()).hexdigest()}",
          f"- A-layer axes computed in this file: {', '.join(axes)}" + (" (Flickr scene = merged scene+condition group of SR v2.1; no separate condition / people axis)" if ds == "Flickr" else ""),
          "- NOT evaluated here: any other axis (e.g. per-slot B-layer, Flickr condition or people as separate axes); this is not a 5-slot-axis evaluation.", ""]
    hdr = ["model", "code"] + [f"AP {a}" for a in axes] + ["nDCG@10", "nDCG@100", "mAP@R legacy", "mAP@R tie", "unique"]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for m, v in M.items():
        modes = [("final BIOG (ours)", v)] if "A" in v else [(k, v[k]) for k in ("packbio", "pack", "bits") if k in v]
        for name, x in modes:
            g = x.get("graded", {}); lab = x.get("label", {})
            row = [m + (" **[rep]**" if name in ("final BIOG (ours)", "packbio") else ""), name] + [f(x["A"][a]["ap"]) if a in x["A"] else "NA" for a in axes]
            row += [f(g.get("ndcg10")), f(g.get("ndcg100")), f(lab.get("legacy_mAP_at_R")), f(lab.get("tie_mAP_at_R")), f(x.get("gallery_unique_code_ratio"))]
            L.append("| " + " | ".join(row) + " |")
    L.append("")
open(out, "x").write("\n".join(L) + "\n"); print(f"rows written; {out}")
