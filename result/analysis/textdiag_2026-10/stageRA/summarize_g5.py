"""Addendum GATE G5 summary: decoding AP of three 64-cell partitions of the pre-quantisation slot token (P0 trained codeword, P1 k-means on the token,
P2 k-means on ridge-predicted word scores), seed means; pre-registered reading: mean-over-axes AP(P2) − AP(P0) >= .03 on >= 2 of 3 datasets ->
a semantics-aligned quantiser is a candidate; P1 and P2 both within .01 of P0 -> the loss is the cost of 64 states. Descriptive, no test."""
import glob, json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); P = ("P0_codeword", "P1_kmeans_token", "P2_kmeans_wordscores")
L = ["# Addendum GATE G5 — same 64 states, different partitions of the pre-quantisation slot token (v6 base, held-out decoding AP, seed means)", "",
     "All partitions fitted on opt_train rows only; scored with the decoder's own dictionary procedure. Retrieval is not measured here. Descriptive, no test.", ""]
hits, out = 0, {}
for ds in ("coco", "nus", "flickr25k"):
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RA, "g5", f"{ds}_base_s4[234].json")))]
    axes = list(rs[0]["axes"])
    m = {p: np.array([[r["axes"][a][p]["AP"] for a in axes] for r in rs]).mean(0) for p in P}
    d2 = float((m[P[2]] - m[P[0]]).mean()); d1 = float((m[P[1]] - m[P[0]]).mean()); hits += d2 >= .03
    out[ds] = {p: m[p].tolist() for p in P}; out[ds]["mean_P2_minus_P0"] = d2; out[ds]["mean_P1_minus_P0"] = d1
    L += [f"## {ds} (axes {' / '.join(a[2:] for a in axes)})", "", "| partition | AP per axis | mean − P0 |", "|---|---|---|"]
    for p in P:
        L.append(f"| {p} | " + " / ".join(f"{x:.3f}" for x in m[p]) + f" | {float((m[p] - m[P[0]]).mean()):+.3f} |")
    L.append("")
L.append(f"Pre-registered reading: mean AP(P2) − AP(P0) >= .03 on {hits} of 3 datasets -> "
         + ("a semantics-aligned 64-state quantiser is a candidate direction (retrieval untested)" if hits >= 2 else "no quantiser direction from this gate"))
json.dump(out, open(os.path.join(RA, "summary_g5.json"), "w"), indent=1)
open(os.path.join(RA, "SUMMARY_G5.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
