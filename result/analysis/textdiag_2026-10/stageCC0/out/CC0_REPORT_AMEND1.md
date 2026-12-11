# CC0 report amendment 1 (2026-12-06; existing 18 JSONs only; the original TABLE_CC0.md / tools are unchanged)

Mean of 3 seeds, percentage points (x100). Validity and GF-edit counts are checked here explicitly; gates_pass / table status do not
enforce them.

| ds | ep | F1-GF mAP / uniq | F2-GF mAP / uniq | GF-RAW mAP / uniq | F1-RAW mAP / uniq | F2-RAW mAP / uniq | F2-GF > 0 (states) | valid GF/F1/F2 | GF edits on F1/F2 |
|---|---|---|---|---|---|---|---|---|---|
| coco | P | -0.839 / -1.822 | +0.873 / +1.330 | -1.482 / -1.459 | -2.321 / -3.281 | -0.609 / -0.130 | 3/3 | 30000/30000, 30000/30000, 30000/30000 | 0, 0 |
| coco | L | -0.444 / -2.211 | +0.845 / +0.637 | -1.434 / -1.148 | -1.878 / -3.359 | -0.588 / -0.511 | 3/3 | 30000/30000, 30000/30000, 30000/30000 | 0, 0 |
| nus | P | +0.328 / -2.653 | +0.658 / +0.727 | -1.001 / -1.185 | -0.673 / -3.838 | -0.343 / -0.459 | 3/3 | 31500/31500, 31500/31500, 31500/31500 | 0, 0 |
| nus | L | -0.467 / -2.201 | +0.920 / +1.231 | -1.081 / -1.358 | -1.547 / -3.559 | -0.161 / -0.127 | 3/3 | 31500/31500, 31500/31500, 31500/31500 | 0, 0 |
| flickr | P | -1.918 / -1.022 | +0.303 / +0.963 | -0.672 / -1.222 | -2.591 / -2.244 | -0.370 / -0.259 | 2/3 | 15000/15000, 15000/15000, 15000/15000 | 0, 0 |
| flickr | L | -1.502 / -1.133 | +0.503 / +1.363 | -0.680 / -1.437 | -2.182 / -2.570 | -0.177 / -0.074 | 3/3 | 15000/15000, 15000/15000, 15000/15000 | 0, 0 |

F2 - GF mAP@R > 0 in 17/18 states; F2 mean mAP@R below RAW in 6/6 groups.

Label-disjoint code collisions on the DB (sum of 3 seeds; same denominators across arms within a group):

| ds | ep | RAW | GF | F1 | F2 | label-disjoint pairs (denominator) |
|---|---|---|---|---|---|---|
| coco | P | 8978 | 10054 | 10248 | 9000 | 78716037 |
| coco | L | 7990 | 8790 | 9833 | 9010 | 78716037 |
| nus | P | 13610 | 14351 | 17012 | 14228 | 70984935 |
| nus | L | 6636 | 6914 | 7279 | 6706 | 70984935 |
| flickr | P | 1588 | 1639 | 1519 | 1560 | 12915210 |
| flickr | L | 387 | 468 | 423 | 376 | 12915210 |

Disclosures: row correspondence was verified functionally (same split code and counts as SI, every row's hard codon reproduced, RAW
mAP@R / unique replayed exactly), not by a saved immutable row-ID / input manifest. The smoke-reuse guard in run_cc0.sh compares the
tool / core / sets hashes only, not the whole imported or input closure. cc0_table.py divides by the label-disjoint pair count without an
NA guard; all 18 actual denominators are positive, so no value is affected; a future version needs the guard. F2 is the exact DP for
the declared additive head-table log-probability score with lexicographic ties, not a retrieval-optimal decoder. Label-disjoint is an
observed-label property, not proof of semantic incompatibility. P and L reuse each seed's training run (18 states, 9 trainings).
