# Flickr interpretability, BU0 vs BU0TW, confirmed label columns (stage TW follow-up Q2, 2026-12-10)

Post hoc, descriptive. Validation query 500 x opt_train gallery 4,500; final BIOG 15-nt codes of stage TW (no re-extraction). Grouping (closed definition 11-30 / 12-01): object 13 labels -> slot 1, condition {sky, clouds, sunset, night} -> slot 2, scene {indoor, sea, lake, river, water} -> slot 4; portrait, plant_life excluded. Provisional flag off. Scorer sr_score.score_model unchanged; positive control: the old grouping reproduced all 6 stored TW Flickr score files exactly (models + bootstrap). Symbols per seed s42/s43/s44: ▲ / ▼ paired-bootstrap interval (1,000, uncorrected) above / below 0, ○ contains 0. P = e009, L = e059. Nothing pooled; no verdict.

## e009 (P)

| axis (own slot) | n query | chance AP | BU0 own AP s42/43/44 | BU0TW own AP | Δ own AP (mean) | signs | BU0 own−other | BU0TW own−other | Δ A-layer AP signs |
|---|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.6067 / 0.6295 / 0.6188 | 0.6302 / 0.6238 / 0.6308 | +0.0099 | ▲○▲ | +0.0304 / +0.0519 / +0.0398 | +0.0584 / +0.0489 / +0.0623 | ▼▼○ |
| condition (slot2) | 206 | 0.7762 | 0.8544 / 0.8686 / 0.8808 | 0.8716 / 0.8641 / 0.8635 | -0.0015 | ▲○▼ | +0.0332 / +0.0518 / +0.0571 | +0.0514 / +0.0469 / +0.0492 | ○○▼ |
| scene (slot4) | 225 | 0.5999 | 0.8305 / 0.7735 / 0.7817 | 0.8198 / 0.8135 / 0.7568 | +0.0015 | ○▲▼ | +0.0899 / +0.0308 / +0.0157 | +0.0632 / +0.0769 / +0.0125 | ○○▼ |

B-layer AP of each axis on every local slot (mean of 3 seeds; BU0 → BU0TW):

| axis | slot1 | slot2 | slot3 | slot4 | slot0 (global) |
|---|---|---|---|---|---|
| object | 0.6184 → 0.6283 ▲○▲ | 0.5565 → 0.5532 ○○○ | 0.5941 → 0.5853 ○○▼ | 0.5824 → 0.5767 ▼○○ | 0.5808 → 0.5682 ▼○○ |
| condition | 0.8114 → 0.8059 ○▼▼ | 0.8679 → 0.8664 ▲○▼ | 0.8157 → 0.8143 ○○▼ | 0.8344 → 0.8314 ○○▼ | 0.8024 → 0.7968 ▼○▼ |
| scene | 0.7199 → 0.7004 ▼○▼ | 0.8013 → 0.8255 ▲○○ | 0.7281 → 0.7117 ○○▼ | 0.7952 → 0.7967 ○▲▼ | 0.6992 → 0.6866 ▼▼○ |

Own-slot codon sharing (pair counts recomputed on the same masks; E1 = P(same codon | share), U1 = P(same codon | judged, no shared label), precision = P(share | same codon, judged)); per seed BU0 → BU0TW:

| axis (own slot) | E1 | U1 | precision |
|---|---|---|---|
| object (slot1) | 0.0509→0.0561 / 0.0679→0.0627 / 0.0540→0.0534 | 0.0104→0.0083 / 0.0090→0.0074 / 0.0091→0.0065 | 0.8203→0.8633 / 0.8767→0.8879 / 0.8475→0.8842 |
| condition (slot2) | 0.1769→0.2585 / 0.2576→0.1391 / 0.2259→0.1342 | 0.0177→0.0131 / 0.0220→0.0132 / 0.0120→0.0179 | 0.9718→0.9855 / 0.9758→0.9732 / 0.9849→0.9627 |
| scene (slot4) | 0.1020→0.0818 / 0.0622→0.0881 / 0.0771→0.0639 | 0.0043→0.0057 / 0.0039→0.0057 / 0.0050→0.0078 | 0.9722→0.9556 / 0.9597→0.9582 / 0.9583→0.9241 |

Whole-DNA graded nDCG (mean Jaccard over object / condition / scene observed in both images), per seed BU0 → BU0TW:

| k | s42 | s43 | s44 | signs |
|---|---|---|---|---|
| 10 | 0.6587→0.6609 | 0.6652→0.6610 | 0.6653→0.6634 | ○○○ |
| 100 | 0.6348→0.6274 | 0.6380→0.6380 | 0.6397→0.6372 | ○○○ |
| 1000 | 0.6492→0.6438 | 0.6560→0.6579 | 0.6605→0.6480 | ○○▼ |

## e059 (L)

| axis (own slot) | n query | chance AP | BU0 own AP s42/43/44 | BU0TW own AP | Δ own AP (mean) | signs | BU0 own−other | BU0TW own−other | Δ A-layer AP signs |
|---|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.5926 / 0.5879 / 0.6092 | 0.6169 / 0.6137 / 0.6159 | +0.0190 | ▲▲○ | +0.0352 / +0.0342 / +0.0627 | +0.0675 / +0.0583 / +0.0562 | ○▲▲ |
| condition (slot2) | 206 | 0.7762 | 0.8629 / 0.8453 / 0.8457 | 0.8543 / 0.8273 / 0.8571 | -0.0051 | ○▼○ | +0.0564 / +0.0382 / +0.0386 | +0.0510 / +0.0205 / +0.0541 | ▼▼○ |
| scene (slot4) | 225 | 0.5999 | 0.7596 / 0.7630 / 0.7518 | 0.7653 / 0.7761 / 0.7126 | -0.0068 | ○○▼ | +0.0448 / +0.0606 / +0.0491 | +0.0249 / +0.0725 / -0.0147 | ▲○○ |

B-layer AP of each axis on every local slot (mean of 3 seeds; BU0 → BU0TW):

| axis | slot1 | slot2 | slot3 | slot4 | slot0 (global) |
|---|---|---|---|---|---|
| object | 0.5965 → 0.6155 ▲▲○ | 0.5363 → 0.5377 ▼▼▲ | 0.5708 → 0.5753 ▼○▲ | 0.5504 → 0.5514 ○▲○ | 0.5661 → 0.5583 ▼○○ |
| condition | 0.8030 → 0.7997 ○○▼ | 0.8513 → 0.8462 ○▼○ | 0.8012 → 0.7993 ○○○ | 0.8165 → 0.8141 ○○○ | 0.7997 → 0.7966 ○○▼ |
| scene | 0.6900 → 0.6832 ○▼○ | 0.7707 → 0.7917 ▲○▲ | 0.6593 → 0.6964 ▲▲▲ | 0.7582 → 0.7513 ○○▼ | 0.6866 → 0.6713 ○▼○ |

Own-slot codon sharing (pair counts recomputed on the same masks; E1 = P(same codon | share), U1 = P(same codon | judged, no shared label), precision = P(share | same codon, judged)); per seed BU0 → BU0TW:

| axis (own slot) | E1 | U1 | precision |
|---|---|---|---|
| object (slot1) | 0.0451→0.0459 / 0.0445→0.0427 / 0.0492→0.0496 | 0.0066→0.0045 / 0.0077→0.0064 / 0.0069→0.0054 | 0.8650→0.9058 / 0.8445→0.8617 / 0.8696→0.8963 |
| condition (slot2) | 0.0974→0.1075 / 0.0994→0.1099 / 0.0854→0.1201 | 0.0169→0.0146 / 0.0145→0.0162 / 0.0159→0.0172 | 0.9521→0.9621 / 0.9594→0.9591 / 0.9489→0.9600 |
| scene (slot4) | 0.0808→0.0893 / 0.0690→0.0853 / 0.1220→0.0973 | 0.0069→0.0223 / 0.0105→0.0142 / 0.0154→0.0253 | 0.9460→0.8564 / 0.9072→0.8998 / 0.9219→0.8513 |

Whole-DNA graded nDCG (mean Jaccard over object / condition / scene observed in both images), per seed BU0 → BU0TW:

| k | s42 | s43 | s44 | signs |
|---|---|---|---|---|
| 10 | 0.6642→0.6617 | 0.6659→0.6652 | 0.6680→0.6733 | ○○○ |
| 100 | 0.6283→0.6209 | 0.6245→0.6233 | 0.6228→0.6275 | ○○○ |
| 1000 | 0.6266→0.6337 | 0.6247→0.6285 | 0.6268→0.6304 | ○○○ |

