# NUL / NULG vs CURRENT, seed 42 (PREREGISTRATION_R6_NULL.md 6.3; one seed, validation rows, not a test)

E1 / precision / U1: held-out element pairs (Flickr 2,000 rows incl. non-training caption-file rows). Decoding: held-out rows. Collisions and K / RAW / BIOG: opt_train DB. Null diagnostics: caption-free deployment forward on the held-out rows (null_stats.py). NULG - NUL reaches the locals through shared gradients (not a global-only effect).

| dataset | axis | E1 CUR / NUL / NULG | precision CUR / NUL / NULG | U1 CUR / NUL / NULG | decoding AP CUR / NUL / NULG | coverage CUR / NUL / NULG |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.204 / 0.211 / 0.167 | 0.249 / 0.223 / 0.213 | 0.0259 / 0.0311 / 0.0260 | 0.556 / 0.559 / 0.557 | 1.000 / 1.000 / 0.998 |
| coco_T10W15 | slot 2 | 0.215 / 0.160 / 0.174 | 0.118 / 0.075 / 0.111 | 0.0385 / 0.0472 / 0.0331 | 0.658 / 0.652 / 0.607 | 0.999 / 0.999 / 1.000 |
| coco_T10W15 | action | 0.267 / 0.272 / 0.300 | 0.059 / 0.059 / 0.044 | 0.0687 / 0.0700 / 0.1044 | 0.580 / 0.566 / 0.568 | 1.000 / 0.999 / 0.998 |
| coco_T10W15 | scene | 0.187 / 0.197 / 0.166 | 0.384 / 0.390 / 0.375 | 0.0240 / 0.0246 / 0.0222 | 0.584 / 0.587 / 0.593 | 0.999 / 0.996 / 0.996 |
| nus_base | primary | 0.201 / 0.242 / 0.197 | 0.162 / 0.200 / 0.174 | 0.0267 / 0.0250 / 0.0243 | 0.425 / 0.426 / 0.441 | 1.000 / 1.000 / 0.998 |
| nus_base | slot 2 | 0.170 / 0.173 / 0.176 | 0.472 / 0.426 / 0.465 | 0.0316 / 0.0389 / 0.0337 | 0.748 / 0.734 / 0.733 | 1.000 / 1.000 / 0.999 |
| nus_base | action | 0.387 / 0.366 / 0.344 | 0.194 / 0.182 / 0.145 | 0.0400 / 0.0411 / 0.0506 | 0.643 / 0.638 / 0.632 | 0.996 / 0.999 / 0.996 |
| nus_base | scene | 0.197 / 0.184 / 0.146 | 0.317 / 0.369 / 0.296 | 0.0283 / 0.0210 / 0.0230 | 0.513 / 0.540 / 0.517 | 0.999 / 0.995 / 1.000 |
| flickr25k_base | primary | 0.183 / 0.173 / 0.131 | 0.170 / 0.170 / 0.150 | 0.0263 / 0.0250 / 0.0219 | 0.408 / 0.420 / 0.401 | 1.000 / 1.000 / 1.000 |
| flickr25k_base | slot 2 | 0.158 / 0.193 / 0.153 | 0.201 / 0.245 / 0.245 | 0.0613 / 0.0581 / 0.0459 | 0.680 / 0.707 / 0.725 | 1.000 / 1.000 / 0.996 |
| flickr25k_base | action | 0.198 / 0.191 / 0.220 | 0.075 / 0.085 / 0.073 | 0.0411 / 0.0344 / 0.0468 | 0.535 / 0.556 / 0.558 | 0.998 / 0.994 / 0.998 |
| flickr25k_base | scene | 0.100 / 0.142 / 0.130 | 0.147 / 0.148 / 0.153 | 0.0252 / 0.0358 / 0.0313 | 0.543 / 0.531 / 0.518 | 0.994 / 1.000 / 0.992 |

## Differences per cell: NUL − CUR | NULG − CUR | NULG − NUL

| dataset | axis | E1 | precision | U1 | decoding AP | coverage |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | +0.008 \| -0.036 \| -0.044 | -0.026 \| -0.035 \| -0.009 | +0.0052 \| +0.0001 \| -0.0051 | +0.003 \| +0.001 \| -0.002 | +0.000 \| -0.002 \| -0.002 |
| coco_T10W15 | slot 2 | -0.055 \| -0.041 \| +0.014 | -0.043 \| -0.006 \| +0.037 | +0.0087 \| -0.0054 \| -0.0140 | -0.006 \| -0.051 \| -0.045 | +0.000 \| +0.001 \| +0.001 |
| coco_T10W15 | action | +0.006 \| +0.034 \| +0.028 | +0.000 \| -0.015 \| -0.015 | +0.0013 \| +0.0356 \| +0.0343 | -0.014 \| -0.011 \| +0.002 | -0.001 \| -0.002 \| -0.001 |
| coco_T10W15 | scene | +0.010 \| -0.021 \| -0.030 | +0.006 \| -0.009 \| -0.015 | +0.0006 \| -0.0018 \| -0.0024 | +0.004 \| +0.009 \| +0.005 | -0.003 \| -0.003 \| +0.000 |
| nus_base | primary | +0.041 \| -0.003 \| -0.044 | +0.038 \| +0.011 \| -0.026 | -0.0018 \| -0.0025 \| -0.0007 | +0.001 \| +0.016 \| +0.015 | +0.000 \| -0.002 \| -0.002 |
| nus_base | slot 2 | +0.003 \| +0.006 \| +0.003 | -0.046 \| -0.007 \| +0.040 | +0.0072 \| +0.0020 \| -0.0052 | -0.013 \| -0.014 \| -0.001 | +0.000 \| -0.001 \| -0.001 |
| nus_base | action | -0.021 \| -0.043 \| -0.022 | -0.012 \| -0.049 \| -0.037 | +0.0010 \| +0.0106 \| +0.0095 | -0.005 \| -0.010 \| -0.005 | +0.003 \| +0.000 \| -0.003 |
| nus_base | scene | -0.013 \| -0.052 \| -0.039 | +0.053 \| -0.020 \| -0.073 | -0.0074 \| -0.0053 \| +0.0020 | +0.027 \| +0.004 \| -0.023 | -0.004 \| +0.001 \| +0.005 |
| flickr25k_base | primary | -0.010 \| -0.052 \| -0.042 | -0.001 \| -0.020 \| -0.020 | -0.0013 \| -0.0044 \| -0.0031 | +0.012 \| -0.007 \| -0.019 | +0.000 \| +0.000 \| +0.000 |
| flickr25k_base | slot 2 | +0.035 \| -0.005 \| -0.040 | +0.044 \| +0.045 \| +0.001 | -0.0032 \| -0.0154 \| -0.0122 | +0.027 \| +0.045 \| +0.018 | +0.000 \| -0.004 \| -0.004 |
| flickr25k_base | action | -0.007 \| +0.022 \| +0.029 | +0.010 \| -0.002 \| -0.012 | -0.0066 \| +0.0057 \| +0.0123 | +0.021 \| +0.023 \| +0.002 | -0.004 \| +0.000 \| +0.004 |
| flickr25k_base | scene | +0.043 \| +0.030 \| -0.013 | +0.001 \| +0.006 \| +0.005 | +0.0105 \| +0.0061 \| -0.0045 | -0.012 \| -0.025 \| -0.013 | +0.006 \| -0.002 \| -0.008 |

| dataset | arm | mAP@R | U/N | P(collision \| no shared label) | S4 | K -> RAW -> BIOG (codon-stage share of lost) |
|---|---|---|---|---|---|---|
| coco_T10W15 | CURRENT | 0.6260 | 0.4637 | 9.936e-05 | 0.594 | 4594 -> 4233 -> 4173 (0.075) |
| coco_T10W15 | NUL | 0.5821 | 0.4789 | 7.984e-05 | 0.526 | 4748 -> 4403 -> 4310 (0.074) |
| coco_T10W15 | NULG | 0.6185 | 0.4511 | 9.497e-05 | 0.447 | 4496 -> 4194 -> 4060 (0.061) |
| nus_base | CURRENT | 0.6929 | 0.5484 | 1.993e-04 | 0.700 | 5871 -> 5347 -> 5182 (0.123) |
| nus_base | NUL | 0.6879 | 0.5401 | 1.987e-04 | 0.737 | 5786 -> 5194 -> 5104 (0.136) |
| nus_base | NULG | 0.6907 | 0.5319 | 1.806e-04 | 0.674 | 5670 -> 5152 -> 5026 (0.117) |
| flickr25k_base | CURRENT | 0.7425 | 0.5364 | 1.503e-04 | 0.447 | 2850 -> 2509 -> 2414 (0.163) |
| flickr25k_base | NUL | 0.7381 | 0.5967 | 1.318e-04 | 0.572 | 3030 -> 2730 -> 2685 (0.165) |
| flickr25k_base | NULG | 0.7305 | 0.5780 | 1.247e-04 | 0.450 | 2999 -> 2699 -> 2601 (0.158) |

## Deployment null diagnostics (null_stats.py; CURRENT = baseline mode, local-4 total; arms = local-4 + null total)

| dataset | arm | mechanism | null mean / median / q10 / q90 | images > .01 | near-empty local (<1e-3) | share of total per axis | renormalised over locals | NULG w |
|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | CURRENT | baseline | 0.000 / 0.000 / 0.000 / 0.000 | 0.00 | 0.000 | 0.247 / 0.258 / 0.233 / 0.262 | 0.247 / 0.258 / 0.233 / 0.262 | — |
| coco_T10W15 | NUL | active | 0.086 / 0.085 / 0.055 / 0.118 | 1.00 | 0.000 | 0.226 / 0.236 / 0.212 / 0.240 | 0.248 / 0.259 / 0.232 / 0.262 | — |
| coco_T10W15 | NULG | active | 0.081 / 0.079 / 0.051 / 0.114 | 1.00 | 0.000 | 0.232 / 0.239 / 0.207 / 0.241 | 0.253 / 0.260 / 0.226 / 0.262 | 0.08095051758363843 |
| nus_base | CURRENT | baseline | 0.000 / 0.000 / 0.000 / 0.000 | 0.00 | 0.000 | 0.269 / 0.223 / 0.226 / 0.281 | 0.269 / 0.223 / 0.226 / 0.281 | — |
| nus_base | NUL | active | 0.081 / 0.080 / 0.053 / 0.113 | 1.00 | 0.000 | 0.244 / 0.213 / 0.215 / 0.248 | 0.266 / 0.231 / 0.234 / 0.270 | — |
| nus_base | NULG | active | 0.078 / 0.076 / 0.048 / 0.112 | 1.00 | 0.000 | 0.246 / 0.212 / 0.211 / 0.253 | 0.267 / 0.230 / 0.229 / 0.274 | 0.07786487851646684 |
| flickr25k_base | CURRENT | baseline | 0.000 / 0.000 / 0.000 / 0.000 | 0.00 | 0.000 | 0.258 / 0.235 / 0.260 / 0.248 | 0.258 / 0.235 / 0.260 / 0.248 | — |
| flickr25k_base | NUL | active | 0.079 / 0.079 / 0.055 / 0.103 | 1.00 | 0.000 | 0.245 / 0.214 / 0.222 / 0.239 | 0.266 / 0.233 / 0.241 / 0.260 | — |
| flickr25k_base | NULG | active | 0.084 / 0.084 / 0.056 / 0.113 | 1.00 | 0.000 | 0.241 / 0.213 / 0.233 / 0.229 | 0.263 / 0.233 / 0.254 / 0.250 | 0.08433547677844763 |

## Axis guard (renormalised local share down vs CURRENT AND decoding AP or coverage down vs CURRENT)

- NUL coco_T10W15: action (share -0.002, dec -0.014, cov -0.001)
- NUL nus_base: scene (share -0.012, dec +0.027, cov -0.004)
- NUL flickr25k_base: action (share -0.018, dec +0.021, cov -0.004)
- NULG coco_T10W15: action (share -0.008, dec -0.011, cov -0.002)
- NULG nus_base: primary (share -0.002, dec +0.016, cov -0.002)
- NULG flickr25k_base: slot 2 (share -0.002, dec +0.045, cov -0.004)

## Pre-registered 6.3 candidacy

| arm | dataset | precision up vs CUR | E1 not down vs CUR | mean dec ≥ CUR − .01 | no-label ≤ CUR | mechanism active | vs NUL: mAP ≥ | vs NUL: no-label ≤ | vs NUL: dec ≥ NUL − .01 | axis guard | all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| NUL | coco_T10W15 | 2 | 3 | True (0.5943 → 0.5910) | True | True | — | — | — | hit | False |
| NUL | nus_base | 2 | 2 | True (0.5822 → 0.5844) | True | True | — | — | — | hit | False |
| NUL | flickr25k_base | 3 | 2 | True (0.5415 → 0.5533) | True | True | — | — | — | hit | False |
| NUL | datasets meeting all | 0 / 3 (needs ≥ 2; a guard hit blocks automatic expansion) | | | | | | | | | |
| NULG | coco_T10W15 | 0 | 1 | False (0.5943 → 0.5812) | True | True | True | False | True | hit | False |
| NULG | nus_base | 1 | 1 | True (0.5822 → 0.5810) | True | True | True | True | True | hit | False |
| NULG | flickr25k_base | 2 | 2 | True (0.5415 → 0.5504) | True | True | False | True | True | hit | False |
| NULG | datasets meeting all | 0 / 3 (needs ≥ 2; a guard hit blocks automatic expansion) | | | | | | | | | |

Candidacy is not adoption. val_routing_null_share_student in the training logs is not measured (no student call in validation forwards), not a deployment null of 0.
