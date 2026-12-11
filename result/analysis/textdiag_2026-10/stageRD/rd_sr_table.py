"""Canonical SR re-aggregation of the harness codes (sr_score.py contract: judged gallery, tie-aware AP@R, its denominators):
T (teacher anchors, privileged) vs S (deployed student) per seed; sr_score image-bootstrap diff [lo, hi] (uncorrected)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
AX = {"coco": [("A/O/ap", "A-layer O"), ("A/A/ap", "A-layer A"), ("A/L/ap", "A-layer L"), ("B/slot1/O/ap", "own slot1/O"), ("B/slot3/A/ap", "own slot3/A"), ("B/slot4/L/ap", "own slot4/L")],
      "nus": [("A/object/ap", "A-layer object"), ("A/scene/ap", "A-layer scene"), ("B/slot1/object/ap", "own slot1/object"), ("B/slot4/scene/ap", "own slot4/scene")]}
print("# Router diagnostics: canonical SR re-aggregation of the S / T codes (2026-12-01)\n")
print("sr_score.py on the harness final BIOG codes (S = deployed student anchors = the stored codes except 1 COCO s42 gallery codon; T = caption teacher anchors injected, privileged). Validation; SR contract denominators; uncorrected image-bootstrap intervals of T - S. Not mixed with earlier SR improvement figures.\n")
for ds, mets in AX.items():
    print(f"\n## {ds.upper()}\n\n| metric | " + " | ".join(f"s{s}: S / T / T-S [lo, hi]" for s in (42, 43, 44)) + " |\n|---|---|---|---|")
    J = {s: json.load(open(f"{H}/out/sr_score/{ds}_T_vs_S_s{s}.json")) for s in (42, 43, 44)}
    for k, nm in mets:
        cells = []
        for s in (42, 43, 44):
            d = J[s]; b = d[f"bootstrap_vs_S_s{s}"][f"T_s{s}"][k]; sec, ax = k.split("/")[0], "/".join(k.split("/")[1:-1])
            cells.append(f"{d['models'][f'S_s{s}'][sec][ax]['ap']:.4f} / {d['models'][f'T_s{s}'][sec][ax]['ap']:.4f} / {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
        print(f"| {nm} | " + " | ".join(cells) + " |")
