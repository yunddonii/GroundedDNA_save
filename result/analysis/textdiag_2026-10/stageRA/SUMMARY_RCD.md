# Addendum RCD — one-step deployment-path recentring (RC-D) vs its own CURRENT (global-first DNA, validation, seed-paired 42-44)

Axes: primary / slot 2 / action / scene. Decoding = codon-only AP (dictionary fitted on each variant's own opt_train BIOG codes); shuffled =
decoder's shuffled-codon control; P(share | d) = element-sharing probability at codon base distance d (all pairs); base = P(share).
INCOMPLETE = a required value is missing or non-finite in at least one seed (never filled with 0). Validity is computed on the DB rows.

## coco_base

| reading | CURRENT | RC-D | Δ |
|---|---|---|---|
| val mAP@R (per seed Δ) | 0.5935 | 0.6223 | +0.0289 (+0.0311 / +0.0378 / +0.0176) |
| validity fraction / length (DB rows) | not recorded for the earlier CURRENT outputs | 1.0000 / 15 | |
| unique U/N (val DB) | 0.491 | 0.433 | -0.058 |
| pair collision (BIOG) | 1.26e-03 | 2.12e-03 | +8.57e-04 |
| U_K / U_R / U_B (÷N) | 0.546 / 0.504 / 0.491 | 0.495 / 0.443 / 0.433 | |
| S4 | 0.555 | 0.516 | -0.039 |
| own lift per axis | 5.28 / 3.37 / 3.70 / 4.97 | 6.26 / 3.73 / 5.95 / 5.22 | rel +19.1% / +13.5% / +64.2% / +6.4% |
| decoding AP per axis | 0.560 / 0.660 / 0.569 / 0.587 | 0.566 / 0.651 / 0.569 / 0.590 | 0.006 / -0.010 / -0.000 / 0.003 (mean -0.000) |
| shuffled-codon control per axis | 0.202 / 0.297 / 0.227 / 0.141 | 0.201 / 0.290 / 0.218 / 0.140 | |
| decoding coverage (min) | 0.997 | 0.996 | |
| P(share | d = 0) per axis | 0.213 / 0.079 / 0.059 / 0.368 | 0.253 / 0.087 / 0.094 / 0.387 | |
| P(share | d = 1) per axis | 0.066 / 0.028 / 0.025 / 0.147 | 0.080 / 0.033 / 0.029 / 0.160 | |
| lift at d = 1 per axis | 1.64 / 1.21 / 1.56 / 1.98 | 1.97 / 1.41 / 1.80 / 2.17 | |
| base rate P(share) per axis | 0.040 / 0.023 / 0.016 / 0.074 | 0.040 / 0.023 / 0.016 / 0.074 | |

Guard (eligibility only): own-lift rel >= -5 % on every axis ✓; ΔS4 >= 0 ✗; Δ unique >= -.05 ✗; Δ mAP >= -.008 ✓ -> not eligible; retrieval recovery (Δ mAP > 0): yes; collision improvement (unique up and pair down): no; semantic readings complete (near / shuffled / coverage / validity): yes

## coco_T10W15

| reading | CURRENT | RC-D | Δ |
|---|---|---|---|
| val mAP@R (per seed Δ) | 0.6145 | 0.6288 | +0.0143 (+0.0134 / +0.0174 / +0.0120) |
| validity fraction / length (DB rows) | not recorded for the earlier CURRENT outputs | 1.0000 / 15 | |
| unique U/N (val DB) | 0.459 | 0.413 | -0.046 |
| pair collision (BIOG) | 1.58e-03 | 2.31e-03 | +7.30e-04 |
| U_K / U_R / U_B (÷N) | 0.505 / 0.467 / 0.459 | 0.466 / 0.420 / 0.413 | |
| S4 | 0.563 | 0.517 | -0.047 |
| own lift per axis | 5.77 / 4.46 / 4.14 / 5.09 | 6.48 / 3.92 / 6.00 / 5.91 | rel +12.4% / -12.2% / +47.9% / +16.5% |
| decoding AP per axis | 0.562 / 0.664 / 0.575 / 0.601 | 0.555 / 0.654 / 0.564 / 0.605 | -0.007 / -0.010 / -0.011 / 0.004 (mean -0.006) |
| shuffled-codon control per axis | 0.202 / 0.300 / 0.214 / 0.139 | 0.199 / 0.287 / 0.220 / 0.137 | |
| decoding coverage (min) | 0.998 | 0.998 | |
| P(share | d = 0) per axis | 0.233 / 0.104 / 0.066 / 0.377 | 0.262 / 0.091 / 0.095 / 0.438 | |
| P(share | d = 1) per axis | 0.076 / 0.032 / 0.030 / 0.142 | 0.078 / 0.036 / 0.028 / 0.144 | |
| lift at d = 1 per axis | 1.88 / 1.35 / 1.88 / 1.92 | 1.92 / 1.55 / 1.76 / 1.95 | |
| base rate P(share) per axis | 0.040 / 0.023 / 0.016 / 0.074 | 0.040 / 0.023 / 0.016 / 0.074 | |

Guard (eligibility only): own-lift rel >= -5 % on every axis ✗; ΔS4 >= 0 ✗; Δ unique >= -.05 ✓; Δ mAP >= -.008 ✓ -> not eligible; retrieval recovery (Δ mAP > 0): yes; collision improvement (unique up and pair down): no; semantic readings complete (near / shuffled / coverage / validity): yes

## nus_base

| reading | CURRENT | RC-D | Δ |
|---|---|---|---|
| val mAP@R (per seed Δ) | 0.6930 | 0.7022 | +0.0093 (+0.0013 / +0.0142 / +0.0123) |
| validity fraction / length (DB rows) | not recorded for the earlier CURRENT outputs | 1.0000 / 15 | |
| unique U/N (val DB) | 0.546 | 0.517 | -0.029 |
| pair collision (BIOG) | 1.13e-03 | 1.24e-03 | +1.15e-04 |
| U_K / U_R / U_B (÷N) | 0.612 / 0.562 / 0.546 | 0.590 / 0.532 / 0.517 | |
| S4 | 0.722 | 0.707 | -0.016 |
| own lift per axis | 6.71 / 3.28 / 7.84 / 5.34 | 7.09 / 3.38 / 7.73 / 5.45 | rel +5.9% / +3.0% / -1.3% / +2.6% |
| decoding AP per axis | 0.427 / 0.746 / 0.633 / 0.518 | 0.425 / 0.742 / 0.629 / 0.524 | -0.002 / -0.003 / -0.004 / 0.006 (mean -0.001) |
| shuffled-codon control per axis | 0.131 / 0.443 / 0.300 / 0.159 | 0.129 / 0.444 / 0.299 / 0.156 | |
| decoding coverage (min) | 0.997 | 0.996 | |
| P(share | d = 0) per axis | 0.169 / 0.468 / 0.191 / 0.333 | 0.179 / 0.482 / 0.188 / 0.340 | |
| P(share | d = 1) per axis | 0.053 / 0.232 / 0.033 / 0.126 | 0.051 / 0.229 / 0.042 / 0.128 | |
| lift at d = 1 per axis | 2.10 / 1.63 / 1.36 / 2.02 | 2.01 / 1.60 / 1.73 / 2.05 | |
| base rate P(share) per axis | 0.025 / 0.143 / 0.024 / 0.062 | 0.025 / 0.143 / 0.024 / 0.062 | |

Guard (eligibility only): own-lift rel >= -5 % on every axis ✓; ΔS4 >= 0 ✗; Δ unique >= -.05 ✓; Δ mAP >= -.008 ✓ -> not eligible; retrieval recovery (Δ mAP > 0): yes; collision improvement (unique up and pair down): no; semantic readings complete (near / shuffled / coverage / validity): yes

## flickr25k_base

| reading | CURRENT | RC-D | Δ |
|---|---|---|---|
| val mAP@R (per seed Δ) | 0.7382 | 0.7523 | +0.0140 (+0.0208 / +0.0090 / +0.0123) |
| validity fraction / length (DB rows) | not recorded for the earlier CURRENT outputs | 1.0000 / 15 | |
| unique U/N (val DB) | 0.560 | 0.531 | -0.029 |
| pair collision (BIOG) | 1.86e-03 | 2.06e-03 | +2.03e-04 |
| U_K / U_R / U_B (÷N) | 0.647 / 0.574 / 0.560 | 0.641 / 0.546 / 0.531 | |
| S4 | 0.480 | 0.467 | -0.013 |
| own lift per axis | 5.41 / 2.39 / 4.97 / 3.50 | 5.67 / 2.27 / 4.69 / 3.25 | rel +5.1% / -4.2% / -5.3% / -7.1% |
| decoding AP per axis | 0.413 / 0.686 / 0.526 / 0.524 | 0.418 / 0.697 / 0.535 / 0.512 | 0.004 / 0.011 / 0.009 / -0.012 (mean +0.003) |
| shuffled-codon control per axis | 0.190 / 0.387 / 0.258 / 0.212 | 0.194 / 0.392 / 0.263 / 0.211 | |
| decoding coverage (min) | 0.995 | 0.995 | |
| P(share | d = 0) per axis | 0.155 / 0.212 / 0.082 / 0.146 | 0.162 / 0.202 / 0.077 / 0.136 | |
| P(share | d = 1) per axis | 0.061 / 0.147 / 0.029 / 0.067 | 0.059 / 0.147 / 0.029 / 0.071 | |
| lift at d = 1 per axis | 2.12 / 1.65 / 1.74 / 1.59 | 2.05 / 1.66 / 1.75 / 1.70 | |
| base rate P(share) per axis | 0.029 / 0.089 / 0.016 / 0.042 | 0.029 / 0.089 / 0.016 / 0.042 | |

Guard (eligibility only): own-lift rel >= -5 % on every axis ✗; ΔS4 >= 0 ✗; Δ unique >= -.05 ✓; Δ mAP >= -.008 ✓ -> not eligible; retrieval recovery (Δ mAP > 0): yes; collision improvement (unique up and pair down): no; semantic readings complete (near / shuffled / coverage / validity): yes

Not a final adoption; decoding / near / composition failures are not waived by the guard. No training, grid, test access or HQT restart.
