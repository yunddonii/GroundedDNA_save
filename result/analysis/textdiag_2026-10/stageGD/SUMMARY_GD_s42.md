# GLOBAL-DNA — global_adapter + codon_heads[0] only, full-DNA NT-Xent on final BIOG (seeds 42)

Fixed setting: 200 steps, batch 64, Adam 1e-4, wd 0, tau .3, last step. Fit = opt_train half A. Retrieval / U / pair = validation queries -> DB
= half B (out-of-fit for this stage only; the parent saw both halves). Full-DB values are reference only. Semantic readings: the existing scorers
(global-first BIOG; own lift / S4 from codon lexical, decoding = codon-only AP, near = P(share | d = 1)). Descriptive; no test.

## coco_T10W15

### seed 42

| reading | CURRENT -> GD |
|---|---|
| val mAP@R, DB = half B | 0.5887 -> 0.5887 (Δ +0.0000) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.6260 -> 0.6256 (Δ -0.0004) |
| BIOG U/N, half B | 0.547 -> 0.548 (Δ +0.001) |
| BIOG pair collision, half B | 1.43e-03 -> 1.41e-03 |
| tuple U_K/N, half B | 0.594 -> 0.595 (Δ +0.000) |
| tuple pair collision, half B | 1.23e-03 -> 1.23e-03 |
| RAW U/N, half B | 0.553 -> 0.555 (Δ +0.002) |
| BIOG singleton fraction, half B | 0.425 -> 0.429 (Δ +0.004) |
| BIOG U/N, all opt_train (reference) | 0.464 -> 0.465 (Δ +0.002) |
| validity / length (GD, half B) | 1.0000 / 15 |
| rows changed, half B: global codeword / global RAW codon / local RAW / local BIOG | 0.084 / 0.081 / 0.000 / 0.000 |
| local BIOG codon changed per slot (half B) | 0.000 / 0.000 / 0.000 / 0.000 |
| S4 | 0.594 -> 0.594 (Δ +0.000) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 6.156 / 5.035 / 3.708 / 5.187 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.556 / 0.658 / 0.580 / 0.584 |
| shuffled-codon control | 0.205 / 0.302 / 0.212 / 0.130 -> 0.205 / 0.302 / 0.212 / 0.130 |
| P(share | d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.077 / 0.036 / 0.032 / 0.134 |

criteria: mAP_B up ✓; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> PASS; tuple-collision claim: no

## nus_base

### seed 42

| reading | CURRENT -> GD |
|---|---|
| val mAP@R, DB = half B | 0.6470 -> 0.6479 (Δ +0.0010) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.6929 -> 0.6940 (Δ +0.0011) |
| BIOG U/N, half B | 0.623 -> 0.621 (Δ -0.002) |
| BIOG pair collision, half B | 1.50e-03 -> 1.50e-03 |
| tuple U_K/N, half B | 0.685 -> 0.684 (Δ -0.001) |
| tuple pair collision, half B | 7.68e-04 -> 7.76e-04 |
| RAW U/N, half B | 0.637 -> 0.635 (Δ -0.002) |
| BIOG singleton fraction, half B | 0.513 -> 0.506 (Δ -0.006) |
| BIOG U/N, all opt_train (reference) | 0.548 -> 0.549 (Δ +0.001) |
| validity / length (GD, half B) | 1.0000 / 15 |
| rows changed, half B: global codeword / global RAW codon / local RAW / local BIOG | 0.109 / 0.108 / 0.000 / 0.002 |
| local BIOG codon changed per slot (half B) | 0.000 / 0.001 / 0.001 / 0.000 |
| S4 | 0.700 -> 0.700 (Δ +0.000) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 6.444 / 3.308 / 7.985 / 5.073 (rel +0.0% / +0.0% / +0.1% / +0.0%) |
| decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.425 / 0.747 / 0.644 / 0.513 |
| shuffled-codon control | 0.125 / 0.444 / 0.300 / 0.155 -> 0.125 / 0.444 / 0.300 / 0.155 |
| P(share | d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.051 / 0.251 / 0.027 / 0.145 |

criteria: mAP_B up ✓; U_B up ✗; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL; tuple-collision claim: no

## flickr25k_base

### seed 42

| reading | CURRENT -> GD |
|---|---|
| val mAP@R, DB = half B | 0.7417 -> 0.7414 (Δ -0.0003) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.7425 -> 0.7420 (Δ -0.0005) |
| BIOG U/N, half B | 0.612 -> 0.629 (Δ +0.017) |
| BIOG pair collision, half B | 1.92e-03 -> 1.84e-03 |
| tuple U_K/N, half B | 0.704 -> 0.718 (Δ +0.015) |
| tuple pair collision, half B | 1.24e-03 -> 1.18e-03 |
| RAW U/N, half B | 0.631 -> 0.650 (Δ +0.019) |
| BIOG singleton fraction, half B | 0.502 -> 0.518 (Δ +0.016) |
| BIOG U/N, all opt_train (reference) | 0.536 -> 0.552 (Δ +0.015) |
| validity / length (GD, half B) | 1.0000 / 15 |
| rows changed, half B: global codeword / global RAW codon / local RAW / local BIOG | 0.290 / 0.274 / 0.000 / 0.003 |
| local BIOG codon changed per slot (half B) | 0.002 / 0.002 / 0.000 / 0.000 |
| S4 | 0.447 -> 0.446 (Δ -0.001) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 5.947 / 2.246 / 4.537 / 3.514 (rel +0.1% / -0.5% / +0.0% / +0.0%) |
| decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.409 / 0.681 / 0.535 / 0.543 |
| shuffled-codon control | 0.194 / 0.377 / 0.260 / 0.214 -> 0.194 / 0.378 / 0.260 / 0.214 |
| P(share | d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.053 / 0.128 / 0.031 / 0.061 |

criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✗; validity 1.0 / 15 ✓ -> FAIL; tuple-collision claim: yes

Seed-42 expansion gate: FAIL (1 / 3). A pass is a screen for seeds 43 / 44, not an adoption; a fail stops the automatic expansion.
Nothing here touches the official test; the fixed setting was not changed after any result.
