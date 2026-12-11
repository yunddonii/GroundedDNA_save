"""Q2 table: Flickr BU0 vs BU0TW under the closed-definition grouping, from q2_flickr_rescore.json (no recomputation).
Usage: q2_table.py IN_JSON OUT_MD"""
import json, sys
import numpy as np

r = json.load(open(sys.argv[1]))
assert r["positive_control_pass"] is True
OWN = r["own_slot"]
EPS, SEEDS = ("e009", "e059"), (42, 43, 44)
L = []
w = L.append


def sym(b):
    return "▲" if b["lo"] > 0 else ("▼" if b["hi"] < 0 else "○")


w("# Flickr interpretability, BU0 vs BU0TW, confirmed label columns (stage TW follow-up Q2, 2026-12-10)")
w("")
w("Post hoc, descriptive. Validation query 500 x opt_train gallery 4,500; final BIOG 15-nt codes of stage TW (no re-extraction). "
  "Grouping (closed definition 11-30 / 12-01): object 13 labels -> slot 1, condition {sky, clouds, sunset, night} -> slot 2, "
  "scene {indoor, sea, lake, river, water} -> slot 4; portrait, plant_life excluded. Provisional flag off. Scorer sr_score.score_model "
  "unchanged; positive control: the old grouping reproduced all 6 stored TW Flickr score files exactly (models + bootstrap). "
  "Symbols per seed s42/s43/s44: ▲ / ▼ paired-bootstrap interval (1,000, uncorrected) above / below 0, ○ contains 0. "
  "P = e009, L = e059. Nothing pooled; no verdict.")
w("")
for ep in EPS:
    w(f"## {ep} ({'P' if ep == 'e009' else 'L'})")
    w("")
    w("| axis (own slot) | n query | chance AP | BU0 own AP s42/43/44 | BU0TW own AP | Δ own AP (mean) | signs | BU0 own−other | BU0TW own−other | Δ A-layer AP signs |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for ax, m in OWN.items():
        rowB, rowT, ds, sg, ooB, ooT, sa = [], [], [], [], [], [], []
        for s in SEEDS:
            R = r["results"][f"{ep}_s{s}"]
            mB, mT = R["models"][f"BU0_s{s}"], R["models"][f"BU0TW_s{s}"]
            bt = R[f"bootstrap_vs_BU0_s{s}"][f"BU0TW_s{s}"]
            k = f"slot{m}/{ax}"
            rowB.append(mB["B"][k]["ap"]); rowT.append(mT["B"][k]["ap"])
            ds.append(bt[f"B/{k}/ap"]["diff"]); sg.append(sym(bt[f"B/{k}/ap"]))
            oth = [j for j in range(1, 5) if j != m]
            ooB.append(mB["B"][k]["ap"] - np.mean([mB["B"][f"slot{j}/{ax}"]["ap"] for j in oth]))
            ooT.append(mT["B"][k]["ap"] - np.mean([mT["B"][f"slot{j}/{ax}"]["ap"] for j in oth]))
            sa.append(sym(bt[f"A/{ax}/ap"]))
            n, ch = mB["B"][k]["ap_n"], mB["B"][k]["ap_chance"]
        w(f"| {ax} (slot{m}) | {n} | {ch:.4f} | {' / '.join(f'{x:.4f}' for x in rowB)} | {' / '.join(f'{x:.4f}' for x in rowT)} | "
          f"{np.mean(ds):+.4f} | {''.join(sg)} | {' / '.join(f'{x:+.4f}' for x in ooB)} | {' / '.join(f'{x:+.4f}' for x in ooT)} | {''.join(sa)} |")
    w("")
    w("B-layer AP of each axis on every local slot (mean of 3 seeds; BU0 → BU0TW):")
    w("")
    w("| axis | slot1 | slot2 | slot3 | slot4 | slot0 (global) |")
    w("|---|---|---|---|---|---|")
    for ax in OWN:
        cells = []
        for j in (1, 2, 3, 4, 0):
            b = np.mean([r["results"][f"{ep}_s{s}"]["models"][f"BU0_s{s}"]["B"][f"slot{j}/{ax}"]["ap"] for s in SEEDS])
            t = np.mean([r["results"][f"{ep}_s{s}"]["models"][f"BU0TW_s{s}"]["B"][f"slot{j}/{ax}"]["ap"] for s in SEEDS])
            sg = "".join(sym(r["results"][f"{ep}_s{s}"][f"bootstrap_vs_BU0_s{s}"][f"BU0TW_s{s}"][f"B/slot{j}/{ax}/ap"]) for s in SEEDS)
            cells.append(f"{b:.4f} → {t:.4f} {sg}")
        w(f"| {ax} | " + " | ".join(cells) + " |")
    w("")
    w("Own-slot codon sharing (pair counts recomputed on the same masks; E1 = P(same codon | share), U1 = P(same codon | judged, no "
      "shared label), precision = P(share | same codon, judged)); per seed BU0 → BU0TW:")
    w("")
    w("| axis (own slot) | E1 | U1 | precision |")
    w("|---|---|---|---|")
    for ax, m in OWN.items():
        cols = []
        for q in ("E1", "U1", "precision"):
            cols.append(" / ".join(f"{r['results'][f'{ep}_s{s}']['own_pairs_recount'][f'BU0_s{s}'][ax][q]:.4f}→"
                                   f"{r['results'][f'{ep}_s{s}']['own_pairs_recount'][f'BU0TW_s{s}'][ax][q]:.4f}" for s in SEEDS))
        w(f"| {ax} (slot{m}) | " + " | ".join(cols) + " |")
    w("")
    w("Whole-DNA graded nDCG (mean Jaccard over object / condition / scene observed in both images), per seed BU0 → BU0TW:")
    w("")
    w("| k | s42 | s43 | s44 | signs |")
    w("|---|---|---|---|---|")
    for k in (10, 100, 1000):
        cells, sg = [], []
        for s in SEEDS:
            R = r["results"][f"{ep}_s{s}"]
            cells.append(f"{R['models'][f'BU0_s{s}']['A']['graded'][f'ndcg{k}']:.4f}→{R['models'][f'BU0TW_s{s}']['A']['graded'][f'ndcg{k}']:.4f}")
            sg.append(sym(R[f"bootstrap_vs_BU0_s{s}"][f"BU0TW_s{s}"][f"A/graded/ndcg{k}"]))
        w(f"| {k} | " + " | ".join(cells) + f" | {''.join(sg)} |")
    w("")
open(sys.argv[2], "x").write("\n".join(L) + "\n")
print("\n".join(L))
