# GR — matched global heads on the frozen parent: G (normalised pre-VQ global y) vs GR (residual r = y - XW) (seeds 42)

Fixed: R = ridge (.001) regression of y on the 4 final local codons' one-hots (256), fit once on opt_train half A (clean + aug0 + aug1), frozen
before any head; G input y = (g - mu_g) / s_A, GR input r = y - XW (no re-normalisation). H 768-128-64 GELU (last layer 0), delta .01, temp 1;
both arms: same init, same batches, independent Adam 1e-4, 200 steps, batch 64, tau .3, full 15-nt NT-Xent with STE on the global 3 nt; last step.
Readings: validation queries -> DB = half B (out-of-fit for R and heads; the parent saw both halves); full DB reference only. Final local
12 nt = the parent's final BIOG (checked). Semantic readings from the existing scorers through gr_score.py. Descriptive; no test.

## coco_T10W15

### seed 42

| reading | CURRENT | G | GR |
|---|---|---|---|
| val mAP@R, DB = half B | 0.5887 | 0.5772 (Δ -0.0115) | 0.5401 (Δ -0.0486) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.6260 | 0.6138 (Δ -0.0122) | 0.5728 (Δ -0.0532) |
| final-DNA U/N, half B | 0.5467 | 0.5658 (Δ +0.0191) | 0.6949 (Δ +0.1482) |
| final-DNA pair collision, half B | 1.431e-03 | 1.353e-03 | 4.685e-04 |
| singleton fraction, half B | 0.4251 | 0.4416 (Δ +0.0164) | 0.5684 (Δ +0.1433) |
| largest bucket, half B | 55 | 50 | 27 |
| validity / length, half B | — | 1.0000 / 15 | 1.0000 / 15 |
| rows whose global codon changed, half B | — | 0.842 | 0.962 |
| parent same-5-tuple pairs separated (parent U_K/N 0.594) | — | 0.180 of 12404 | 0.721 of 12404 |
| CURRENT same-DNA pairs separated / new collision pairs | — | 0.194 of 14486 / 2023 | 0.719 of 14486 / 666 |
| aug0-aug1 global prefix agreement, half B (out-of-fit) | 0.766 | 0.784 | 0.559 |
| aug0-aug1 full 15-nt agreement, half B | 0.479 | 0.454 | 0.349 |
| S4 | 0.594 | 0.594 (Δ +0.000) | 0.594 (Δ +0.000) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 | 6.156 / 5.035 / 3.708 / 5.187 (rel +0.0% / +0.0% / +0.0% / +0.0%) | 6.156 / 5.035 / 3.708 / 5.187 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 | 0.556 / 0.658 / 0.580 / 0.584 | 0.556 / 0.658 / 0.580 / 0.584 |
| P(share given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 | 0.077 / 0.036 / 0.032 / 0.134 | 0.077 / 0.036 / 0.032 / 0.134 |

G criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL
GR criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL

G vs GR (half B): GR − G mAP_B -0.0370, U/N +0.1291, pair -8.85e-04; global codon differs on 0.872 of rows; G collision pairs separated by GR 0.716 of 13698, GR collision pairs separated by G 0.179 of 4743.
R (technical): s_A 0.4924; R² half A 0.515, half B (out-of-fit) 0.487; |r| / |y| 0.683 (B 0.703); aug0-aug1 cos y 0.937, r 0.812 (B); local 12 nt equal across aug0 / aug1 on 0.513 of B rows; unobserved categories 53.
Train hard loss mean, first 20 -> last 20 steps: G 2.9275 -> 2.9349; GR 2.9343 -> 3.0347.
Validity of the evidence: eval controls 13 / 13, training controls 15 / 15, gate inputs present and finite.

## nus_base

### seed 42

| reading | CURRENT | G | GR |
|---|---|---|---|
| val mAP@R, DB = half B | 0.6470 | 0.6521 (Δ +0.0051) | 0.6179 (Δ -0.0290) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.6929 | 0.6969 (Δ +0.0040) | 0.6604 (Δ -0.0325) |
| final-DNA U/N, half B | 0.6231 | 0.5886 (Δ -0.0345) | 0.6961 (Δ +0.0730) |
| final-DNA pair collision, half B | 1.499e-03 | 1.532e-03 | 5.186e-04 |
| singleton fraction, half B | 0.5128 | 0.4622 (Δ -0.0506) | 0.5697 (Δ +0.0569) |
| largest bucket, half B | 123 | 123 | 50 |
| validity / length, half B | — | 1.0000 / 15 | 1.0000 / 15 |
| rows whose global codon changed, half B | — | 0.833 | 0.945 |
| parent same-5-tuple pairs separated (parent U_K/N 0.685) | — | 0.222 of 8569 | 0.721 of 8569 |
| CURRENT same-DNA pairs separated / new collision pairs | — | 0.216 of 16735 / 3985 | 0.735 of 16735 / 1350 |
| aug0-aug1 global prefix agreement, half B (out-of-fit) | 0.687 | 0.752 | 0.534 |
| aug0-aug1 full 15-nt agreement, half B | 0.382 | 0.379 | 0.286 |
| S4 | 0.700 | 0.700 (Δ +0.000) | 0.700 (Δ +0.000) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 | 6.444 / 3.308 / 7.979 / 5.073 (rel +0.0% / +0.0% / +0.0% / +0.0%) | 6.444 / 3.308 / 7.979 / 5.073 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 | 0.425 / 0.748 / 0.643 / 0.513 | 0.425 / 0.748 / 0.643 / 0.513 |
| P(share given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 | 0.051 / 0.251 / 0.026 / 0.145 | 0.051 / 0.251 / 0.026 / 0.145 |

G criteria: mAP_B up ✓; U_B up ✗; pair_B down ✗; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL
GR criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL

G vs GR (half B): GR − G mAP_B -0.0341, U/N +0.1075, pair -1.01e-03; global codon differs on 0.894 of rows; G collision pairs separated by GR 0.746 of 17103, GR collision pairs separated by G 0.250 of 5788.
R (technical): s_A 0.4106; R² half A 0.426, half B (out-of-fit) 0.407; |r| / |y| 0.750 (B 0.763); aug0-aug1 cos y 0.924, r 0.812 (B); local 12 nt equal across aug0 / aug1 on 0.423 of B rows; unobserved categories 74.
Train hard loss mean, first 20 -> last 20 steps: G 3.1071 -> 3.1407; GR 3.1189 -> 3.2304.
Validity of the evidence: eval controls 13 / 13, training controls 15 / 15, gate inputs present and finite.

## flickr25k_base

### seed 42

| reading | CURRENT | G | GR |
|---|---|---|---|
| val mAP@R, DB = half B | 0.7417 | 0.7392 (Δ -0.0025) | 0.7126 (Δ -0.0291) |
| val mAP@R, DB = all opt_train (incl. fit half A; reference) | 0.7425 | 0.7398 (Δ -0.0027) | 0.7129 (Δ -0.0296) |
| final-DNA U/N, half B | 0.6120 | 0.6218 (Δ +0.0098) | 0.6231 (Δ +0.0111) |
| final-DNA pair collision, half B | 1.923e-03 | 1.664e-03 | 1.200e-03 |
| singleton fraction, half B | 0.5018 | 0.5040 (Δ +0.0022) | 0.4938 (Δ -0.0080) |
| largest bucket, half B | 36 | 35 | 22 |
| validity / length, half B | — | 1.0000 / 15 | 1.0000 / 15 |
| rows whose global codon changed, half B | — | 0.727 | 0.920 |
| parent same-5-tuple pairs separated (parent U_K/N 0.704) | — | 0.270 of 3133 | 0.526 of 3133 |
| CURRENT same-DNA pairs separated / new collision pairs | — | 0.295 of 4865 / 780 | 0.527 of 4865 / 736 |
| aug0-aug1 global prefix agreement, half B (out-of-fit) | 0.756 | 0.768 | 0.674 |
| aug0-aug1 full 15-nt agreement, half B | 0.452 | 0.424 | 0.405 |
| S4 | 0.447 | 0.447 (Δ +0.000) | 0.447 (Δ +0.000) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 | 5.944 / 2.257 / 4.537 / 3.514 (rel +0.0% / +0.0% / +0.0% / +0.0%) | 5.944 / 2.257 / 4.537 / 3.514 (rel +0.0% / +0.0% / +0.0% / +0.0%) |
| decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 | 0.408 / 0.680 / 0.535 / 0.543 | 0.409 / 0.680 / 0.535 / 0.543 |
| P(share given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 | 0.053 / 0.128 / 0.031 / 0.061 | 0.053 / 0.128 / 0.031 / 0.061 |

G criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL
GR criteria: mAP_B up ✗; U_B up ✓; pair_B down ✓; own rel >= -.05 every axis ✓; S4 not down ✓; validity 1.0 / 15 ✓ -> FAIL

G vs GR (half B): GR − G mAP_B -0.0267, U/N +0.0013, pair -4.64e-04; global codon differs on 0.817 of rows; G collision pairs separated by GR 0.526 of 4210, GR collision pairs separated by G 0.343 of 3036.
R (technical): s_A 0.3384; R² half A 0.384, half B (out-of-fit) 0.328; |r| / |y| 0.779 (B 0.814); aug0-aug1 cos y 0.931, r 0.846 (B); local 12 nt equal across aug0 / aug1 on 0.488 of B rows; unobserved categories 85.
Train hard loss mean, first 20 -> last 20 steps: G 3.0401 -> 3.0622; GR 3.0556 -> 3.1613.
Validity of the evidence: eval controls 13 / 13, training controls 15 / 15, gate inputs present and finite.

Seed-42 gate: GR FAIL (0 / 3 pass); G (matched control) FAIL (0 / 3 pass). 3 / 3 is the condition for an expansion review, not an adoption; no automatic
seeds 43 / 44. A GR effect that G shares is a generic-head effect. Nothing here touches the official test; the setting was not changed after any result.
