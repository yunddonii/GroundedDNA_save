"""CC0 report amendment 1 (supervision f7, 2026-12-06): from the existing 18 output JSONs only (no rerun): arm - RAW next to arm - GF,
explicit validity / zero-GF-edit counts, per-state sign counts, collisions per arm. Writes out/CC0_REPORT_AMEND1.md."""
import glob, json, os
import numpy as np
R = {}
for p in sorted(glob.glob("out/cc0_*_s4?_?.json")):
    _, ds, s, e = os.path.basename(p)[:-5].split("_"); R.setdefault((ds, e), {})[s] = json.load(open(p))
L = ["# CC0 report amendment 1 (2026-12-06; existing 18 JSONs only; the original TABLE_CC0.md / tools are unchanged)", "",
     "Mean of 3 seeds, percentage points (x100). Validity and GF-edit counts are checked here explicitly; gates_pass / table status do not",
     "enforce them.", "",
     "| ds | ep | F1-GF mAP / uniq | F2-GF mAP / uniq | GF-RAW mAP / uniq | F1-RAW mAP / uniq | F2-RAW mAP / uniq | F2-GF > 0 (states) | valid GF/F1/F2 | GF edits on F1/F2 |",
     "|---|---|---|---|---|---|---|---|---|---|"]
pos = 0; below_raw = 0
for ds in ("coco", "nus", "flickr"):
    for e in ("P", "L"):
        S = R[(ds, e)]; assert sorted(S) == ["s42", "s43", "s44"]
        g = lambda a, k: np.array([S[s]["arms"][a][k] for s in sorted(S)])
        d = lambda a, b, k: 100 * (g(a, k) - g(b, k)).mean()
        f2p = int(((g("F2", "mAP_at_R") - g("GF", "mAP_at_R")) > 0).sum()); pos += f2p
        below_raw += int(g("F2", "mAP_at_R").mean() < g("RAW", "mAP_at_R").mean())
        v = [sum(S[s]["arms"][a]["valid"][0] for s in S) for a in ("GF", "F1", "F2")]; n = sum(S[s]["arms"]["GF"]["valid"][1] for s in S)
        ge = [sum(S[s]["arms"][a]["gf_edits_on_this_arm"] for s in S) for a in ("F1", "F2")]
        L.append(f"| {ds} | {e} | {d('F1','GF','mAP_at_R'):+.3f} / {d('F1','GF','unique_db'):+.3f} | {d('F2','GF','mAP_at_R'):+.3f} / {d('F2','GF','unique_db'):+.3f} | "
                 f"{d('GF','RAW','mAP_at_R'):+.3f} / {d('GF','RAW','unique_db'):+.3f} | {d('F1','RAW','mAP_at_R'):+.3f} / {d('F1','RAW','unique_db'):+.3f} | "
                 f"{d('F2','RAW','mAP_at_R'):+.3f} / {d('F2','RAW','unique_db'):+.3f} | {f2p}/3 | {v[0]}/{n}, {v[1]}/{n}, {v[2]}/{n} | {ge[0]}, {ge[1]} |")
L += ["", f"F2 - GF mAP@R > 0 in {pos}/18 states; F2 mean mAP@R below RAW in {below_raw}/6 groups.", "",
      "Label-disjoint code collisions on the DB (sum of 3 seeds; same denominators across arms within a group):", "",
      "| ds | ep | RAW | GF | F1 | F2 | label-disjoint pairs (denominator) |", "|---|---|---|---|---|---|---|"]
for ds in ("coco", "nus", "flickr"):
    for e in ("P", "L"):
        S = R[(ds, e)]; c = {a: sum(S[s]["arms"][a]["collisions_db"]["collisions_label_disjoint"] for s in S) for a in ("RAW", "GF", "F1", "F2")}
        dj = sum(S[s]["arms"]["GF"]["collisions_db"]["pairs_label_disjoint"] for s in S)
        L.append(f"| {ds} | {e} | {c['RAW']} | {c['GF']} | {c['F1']} | {c['F2']} | {dj} |")
L += ["", "Disclosures: row correspondence was verified functionally (same split code and counts as SI, every row's hard codon reproduced, RAW",
      "mAP@R / unique replayed exactly), not by a saved immutable row-ID / input manifest. The smoke-reuse guard in run_cc0.sh compares the",
      "tool / core / sets hashes only, not the whole imported or input closure. cc0_table.py divides by the label-disjoint pair count without an",
      "NA guard; all 18 actual denominators are positive, so no value is affected; a future version needs the guard. F2 is the exact DP for",
      "the declared additive head-table log-probability score with lexicographic ties, not a retrieval-optimal decoder. Label-disjoint is an",
      "observed-label property, not proof of semantic incompatibility. P and L reuse each seed's training run (18 states, 9 trainings)."]
open("out/CC0_REPORT_AMEND1.md", "w").write("\n".join(L) + "\n"); print("\n".join(L[5:25]))
