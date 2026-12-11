# DGH — direct global head on the frozen parent (seeds 42)

Fixed: 200 steps, batch 64, Adam 1e-4, wd 0, tau .3, delta .01, temp 1, H 816-128-64 (last layer 0); fit = opt_train half A. Readings: validation
queries -> DB = half B (out-of-fit for the head; the parent saw both halves); full DB reference only. Final local 12 nt = the parent's final BIOG
(checked). The parent's 5-codeword tuple is a diagnostic. Semantic readings from the existing scorers through dgh_score.py. Descriptive; no test.

## coco_T10W15

### seed 42

| reading | CURRENT -> DGH |
|---|---|
| val mAP@R, DB = half B | 0.5887 -> 0.5735 (Δ -0.0152) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.6260 -> 0.6092 (Δ -0.0168) |
| final-DNA U/N, half B | 0.547 -> 0.571 (Δ +0.024) |
| final-DNA pair collision, half B | 1.43e-03 -> 1.28e-03 |
| final-DNA singleton fraction, half B | 0.425 -> 0.450 (Δ +0.025) |
| final-DNA U/N, all opt_train (reference) | 0.464 -> 0.481 (Δ +0.018) |
| validity / length (DGH, half B) | 1.0000 / 15 |
| rows whose global codon changed, half B | 0.838 |
| parent same-5-tuple pairs separated by DGH (diagnostic; parent U_K/N 0.594) | 0.247 of 12404 |
| CURRENT exact-DNA collision pairs separated / new collision pairs | 0.250 of 14486 / 2071 |
| S4 | 0.594 -> 0.594 (Δ +0.000) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 6.156 / 5.035 / 3.708 / 5.187 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.556 / 0.658 / 0.580 / 0.584 |
| P(share | d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.077 / 0.036 / 0.032 / 0.134 |

criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL

## nus_base

### seed 42

| reading | CURRENT -> DGH |
|---|---|
| val mAP@R, DB = half B | 0.6470 -> 0.6666 (Δ +0.0196) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.6929 -> 0.7132 (Δ +0.0204) |
| final-DNA U/N, half B | 0.623 -> 0.606 (Δ -0.018) |
| final-DNA pair collision, half B | 1.50e-03 -> 1.08e-03 |
| final-DNA singleton fraction, half B | 0.513 -> 0.487 (Δ -0.026) |
| final-DNA U/N, all opt_train (reference) | 0.548 -> 0.524 (Δ -0.024) |
| validity / length (DGH, half B) | 1.0000 / 15 |
| rows whose global codon changed, half B | 0.849 |
| parent same-5-tuple pairs separated by DGH (diagnostic; parent U_K/N 0.685) | 0.386 of 8569 |
| CURRENT exact-DNA collision pairs separated / new collision pairs | 0.458 of 16735 / 2942 |
| S4 | 0.700 -> 0.700 (Δ +0.000) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 6.444 / 3.308 / 7.979 / 5.073 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.425 / 0.748 / 0.643 / 0.513 |
| P(share | d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.051 / 0.251 / 0.026 / 0.145 |

criteria: mAP_B up ✓; U_B up ✗; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL

## flickr25k_base

### seed 42

| reading | CURRENT -> DGH |
|---|---|
| val mAP@R, DB = half B | 0.7417 -> 0.7521 (Δ +0.0104) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.7425 -> 0.7523 (Δ +0.0098) |
| final-DNA U/N, half B | 0.612 -> 0.646 (Δ +0.034) |
| final-DNA pair collision, half B | 1.92e-03 -> 1.63e-03 |
| final-DNA singleton fraction, half B | 0.502 -> 0.536 (Δ +0.034) |
| final-DNA U/N, all opt_train (reference) | 0.536 -> 0.562 (Δ +0.025) |
| validity / length (DGH, half B) | 1.0000 / 15 |
| rows whose global codon changed, half B | 0.725 |
| parent same-5-tuple pairs separated by DGH (diagnostic; parent U_K/N 0.704) | 0.284 of 3133 |
| CURRENT exact-DNA collision pairs separated / new collision pairs | 0.292 of 4865 / 683 |
| S4 | 0.447 -> 0.447 (Δ +0.000) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 5.944 / 2.257 / 4.537 / 3.514 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.408 / 0.680 / 0.535 / 0.543 |
| P(share | d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.053 / 0.128 / 0.031 / 0.061 |

criteria: mAP_B up ✓; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> PASS

Seed-42 expansion gate: FAIL (1 / 3). A pass is a screen for seeds 43 / 44, not an adoption.
Nothing here touches the official test; the fixed setting was not changed after any result.
