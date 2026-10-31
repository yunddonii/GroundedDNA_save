"""Addendum GATE G1 summary: probe AP per axis (OWN / OTHERS / CONTEXT / CODEWORD), seed means, and the pre-registered reading on the action axis:
the uniform context reader is pursued iff AP(CONTEXT) − max(AP(OWN), AP(OTHERS)) >= .02 on >= 2 of 3 datasets. Descriptive, no test."""
import glob, json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); L = ["# Addendum GATE G1 — linear probes of axis words from deployed pre-quantisation slot tokens (v6 base, held-out, seed means)", "",
     "OWN = the axis's slot token; OTHERS = the other local tokens + global; CONTEXT = all five; CODEWORD = the slot's quantised token. AP = per-image AP over the",
     "decoder's train-selected vocabulary (queries with >= 1 positive); ridge (alpha 10) fitted on opt_train rows only. Descriptive, no test.", ""]
out = {}; hits = 0
for ds in ("coco", "nus", "flickr25k"):
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RA, "g1", f"{ds}_base_s4[234].json")))]
    if len(rs) != 3:
        L.append(f"{ds}: {len(rs)} of 3"); continue
    L += [f"## {ds}", "", "| axis | OWN | OTHERS | CONTEXT | CODEWORD | CONTEXT − max(OWN, OTHERS) | OWN − CODEWORD |", "|---|---|---|---|---|---|---|"]
    for ax in rs[0]["axes"]:
        v = {k: np.mean([r["axes"][ax][k] for r in rs]) for k in ("OWN", "OTHERS", "CONTEXT", "CODEWORD")}
        gain = v["CONTEXT"] - max(v["OWN"], v["OTHERS"]); out.setdefault(ds, {})[ax] = {**v, "context_gain": gain}
        L.append(f"| {ax[2:]} | {v['OWN']:.3f} | {v['OTHERS']:.3f} | {v['CONTEXT']:.3f} | {v['CODEWORD']:.3f} | {gain:+.3f} | {v['OWN'] - v['CODEWORD']:+.3f} |")
        if ax == "C_action" and gain >= .02:
            hits += 1
    L.append("")
L += [f"Pre-registered reading: action-axis context gain >= .02 on {hits} of 3 datasets -> " + ("pursue the uniform context reader" if hits >= 2 else "do NOT pursue the context reader this week")]
json.dump(out, open(os.path.join(RA, "summary_g1.json"), "w"), indent=1, default=float)
open(os.path.join(RA, "SUMMARY_G1.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
