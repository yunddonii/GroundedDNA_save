# Addendum GATE G5 — same 64 states, different partitions of the pre-quantisation slot token (v6 base, held-out decoding AP, seed means)

All partitions fitted on opt_train rows only; scored with the decoder's own dictionary procedure. Retrieval is not measured here. Descriptive, no test.

## coco (axes primary_object / other_object / action / scene_type)

| partition | AP per axis | mean − P0 |
|---|---|---|
| P0_codeword | 0.576 / 0.668 / 0.592 / 0.613 | +0.000 |
| P1_kmeans_token | 0.581 / 0.665 / 0.578 / 0.627 | +0.000 |
| P2_kmeans_wordscores | 0.627 / 0.711 / 0.634 / 0.676 | +0.049 |

## nus (axes primary_object / condition / action / scene_type)

| partition | AP per axis | mean − P0 |
|---|---|---|
| P0_codeword | 0.450 / 0.757 / 0.651 / 0.552 | +0.000 |
| P1_kmeans_token | 0.459 / 0.755 / 0.654 / 0.556 | +0.003 |
| P2_kmeans_wordscores | 0.537 / 0.824 / 0.691 / 0.609 | +0.063 |

## flickr25k (axes primary_object / condition / action / scene_type)

| partition | AP per axis | mean − P0 |
|---|---|---|
| P0_codeword | 0.422 / 0.704 / 0.547 / 0.558 | +0.000 |
| P1_kmeans_token | 0.420 / 0.719 / 0.543 / 0.554 | +0.001 |
| P2_kmeans_wordscores | 0.488 / 0.782 / 0.565 / 0.626 | +0.058 |

Pre-registered reading: mean AP(P2) − AP(P0) >= .03 on 3 of 3 datasets -> a semantics-aligned 64-state quantiser is a candidate direction (retrieval untested)
