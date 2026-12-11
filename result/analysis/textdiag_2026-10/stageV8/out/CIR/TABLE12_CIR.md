# CIR vs CURRENT (seed 42): E1, precision, decoding per dataset x axis (audit item 2; one seed, validation rows, not a test)

E1 = P(same codon | shared element), precision = P(shared element | same codon), both at codon distance 0 over all held-out element pairs (near JSON); decoding AP / coverage from compare.json. RLA s42 shown for reference (position + similarity change, not RLA plus a term).

| dataset | axis | E1 CURRENT → CIR (RLA) | precision CURRENT → CIR (RLA) | decoding AP CURRENT → CIR | coverage CURRENT → CIR |
|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.204 → 0.402 (0.237) | 0.249 → 0.265 (0.278) | 0.556 → 0.499 | 1.000 → 1.000 |
| coco_T10W15 | slot 2 | 0.215 → 0.192 (0.167) | 0.118 → 0.092 (0.087) | 0.658 → 0.615 | 0.999 → 0.996 |
| coco_T10W15 | action | 0.267 → 0.305 (0.301) | 0.059 → 0.072 (0.064) | 0.580 → 0.509 | 1.000 → 0.998 |
| coco_T10W15 | scene | 0.187 → 0.417 (0.291) | 0.384 → 0.422 (0.476) | 0.584 → 0.574 | 0.999 → 0.997 |
| nus_base | primary | 0.201 → 0.563 (0.402) | 0.162 → 0.178 (0.292) | 0.425 → 0.410 | 1.000 → 0.997 |
| nus_base | slot 2 | 0.170 → 0.422 (0.281) | 0.472 → 0.429 (0.532) | 0.748 → 0.756 | 1.000 → 0.999 |
| nus_base | action | 0.387 → 0.504 (0.386) | 0.194 → 0.139 (0.189) | 0.643 → 0.586 | 0.996 → 0.998 |
| nus_base | scene | 0.197 → 0.387 (0.276) | 0.317 → 0.355 (0.380) | 0.513 → 0.535 | 0.999 → 0.997 |
| flickr25k_base | primary | 0.183 → 0.685 (0.363) | 0.170 → 0.168 (0.174) | 0.408 → 0.352 | 1.000 → 0.992 |
| flickr25k_base | slot 2 | 0.158 → 0.480 (0.368) | 0.201 → 0.190 (0.239) | 0.680 → 0.661 | 1.000 → 0.994 |
| flickr25k_base | action | 0.198 → 0.230 (0.211) | 0.075 → 0.043 (0.077) | 0.535 → 0.504 | 0.998 → 0.992 |
| flickr25k_base | scene | 0.100 → 0.358 (0.199) | 0.147 → 0.135 (0.186) | 0.543 → 0.492 | 0.994 → 0.998 |

## Pre-registered 4.6 rule (seed 43 / 44 candidacy; the screen verdict is unchanged)

| dataset | E1 up (of 4) | precision not down (of 4) | mean decoding AP ≥ CURRENT − .01 | no-label collision ≤ CURRENT | all four | mAP CURRENT → CIR |
|---|---|---|---|---|---|---|
| coco_T10W15 | 3 | 3 | False (0.594 → 0.549) | False | False | 0.6260 → 0.6104 |
| nus_base | 4 | 2 | False (0.582 → 0.572) | True | False | 0.6929 → 0.7129 |
| flickr25k_base | 4 | 0 | False (0.541 → 0.502) | True | False | 0.7425 → 0.7872 |

- datasets meeting all four: 0 / 3 (candidate needs >= 2); E1 and precision both down on 1 / 12 cells (no-expansion rule: >= 7).
- 4.6 outcome: NOT a reproduction candidate
