"""(2026-12-01) Side-by-side of the validation baseline comparisons before (baselines default-DP projection) and after (the SAME
global-first function as ours), from the stored score files; ours are unchanged by construction. Writes OUT.md (exclusive).
SRB-DNA COCO: A-layer AP O / A / L + legacy mAP@R; NF NUS / Flickr: A-layer AP object / scene + legacy mAP@R; LDC: C_disjoint rank.
Usage: gf_compare.py OUT.md"""
import json, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; out = sys.argv[1]; assert not os.path.exists(out)
L = ["# Validation baseline comparisons: default-DP vs same global-first projection (2026-12-01)", "",
     "Ours (final BIOG, global-first) identical in both; only the baseline projection differs. Baselines: seed-42 code files on substitute features.", ""]
def row(m, x, axes):
    return [x["A"][a]["ap"] for a in axes] + [x["label"]["legacy_mAP_at_R"]]
o = json.load(open(f"{TD}/stageSR/baseline/dna/out_20261129/SRB_DNA_s42.json"))["models"]; g = json.load(open(f"{TD}/stageGF/out/SRB_DNA_s42_GF.json"))["models"]
ax = ("O", "A", "L"); L += ["## COCO (SRB-DNA, E* rows)", "", "| code | AP O (DP -> GF) | AP A | AP L | mAP@R legacy |", "|---|---|---|---|---|"]
c = row("CURRENT_s42", o["CURRENT_s42"], ax); L.append("| CURRENT_s42 | " + " | ".join(f"{v:.4f}" for v in c) + " |")
for m in o:
    if m.endswith("_estar"):
        a, b = row(m, o[m]["packbio"], ax), row(m, g[m]["packbio"], ax)
        L.append(f"| {m} | " + " | ".join(f"{x:.4f} -> {y:.4f}" for x, y in zip(a, b)) + " |")
for ds in ("nus", "flickr"):
    o = json.load(open(f"{TD}/stageSR/baseline/dna_nf/out_20261129/score/NF_DNA_{ds}_s42.json"))["models"]
    g = json.load(open(f"{TD}/stageGF/out/nf_score/NF_DNA_{ds}_s42.json"))["models"]
    ax = ("object", "scene"); L += ["", f"## {ds.upper()} (NF, E* rows)", "", "| code | AP object (DP -> GF) | AP scene | mAP@R legacy |", "|---|---|---|---|"]
    cur = [k for k in o if k.startswith("CURRENT")][0]
    L.append(f"| {cur} | " + " | ".join(f"{v:.4f}" for v in row(cur, o[cur], ax)) + " |")
    for m in o:
        if m.endswith("_estar"):
            x = o[m].get("packbio", o[m]); y = g[m].get("packbio", g[m])
            L.append(f"| {m} | " + " | ".join(f"{p:.4f} -> {q:.4f}" for p, q in zip(row(m, x, ax), row(m, y, ax))) + " |")
open(out, "x").write("\n".join(L) + "\n"); print("\n".join(L))
