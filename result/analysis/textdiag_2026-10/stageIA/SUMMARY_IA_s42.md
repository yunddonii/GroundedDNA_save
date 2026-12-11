# IA — independent attention reader (dense CLIP keys, image-only 512-d query, adapter values) vs the working parent (seeds 42)

Same command as the parent with: entry ia_entry.py --ia 1; --routing_space clip_dense; --lambda_plan_distill 0; --lambda_wasserstein 0; no top-p
mask flags. From scratch, same seed / epochs / data order. Readings: validation queries -> full opt_train DB, final global-first BIOG 15 nt,
existing scorers (IA through ia_entry.py --ia 1). Guard = selection_policy final-BIOG screen guard. Descriptive; seed 42 = screening only; no test.

## coco_T10W15

### seed 42

| reading | CURRENT -> IA |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.6210 (Δ -0.0051) |
| U/N (BIOG) | 0.4637 -> 0.3038 (Δ -0.1599) |
| pair collision (BIOG) | 1.466e-03 -> 3.296e-03 |
| singleton fraction / largest bucket | 0.351 / 105 -> 0.210 / 140 |
| S4 | 0.5936 -> 0.2954 (Δ -0.2982) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 3.218 / 3.182 / 4.656 / 3.228 (rel -47.7% / -36.8% / +25.6% / -37.8%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.504 / 0.630 / 0.540 / 0.557 |
| near: absolute P(element shared given codon distance d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.056 / 0.040 / 0.034 / 0.152 |
| near: lift at d = 1 per axis | 1.893 / 1.523 / 2.032 / 1.807 -> 1.375 / 1.726 / 2.138 / 2.049 |
| element base rate P(share) per axis (caption property, model-independent) | 0.040 / 0.023 / 0.016 / 0.074 / 0.040 / 0.023 / 0.016 / 0.074 |
| validity / length (IA) | 1.0 / 15 |
| aug0-aug1 agreement: 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.438 / 0.484 / 0.457 -> 0.715 / 0.816 / 0.750 |
| IA attention over the run (all reader calls): effective patches / max weight / entropy | 108.9 / 0.0315 / 4.645 (uniform 5.278) |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

## nus_base

### seed 42

| reading | CURRENT -> IA |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6846 (Δ -0.0082) |
| U/N (BIOG) | 0.5484 -> 0.2965 (Δ -0.2519) |
| pair collision (BIOG) | 1.335e-03 -> 3.240e-03 |
| singleton fraction / largest bucket | 0.435 / 212 -> 0.202 / 135 |
| S4 | 0.7002 -> 0.3389 (Δ -0.3613) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 4.325 / 2.122 / 5.080 / 4.396 (rel -32.9% / -35.9% / -36.3% / -13.3%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.373 / 0.689 / 0.601 / 0.498 |
| near: absolute P(element shared given codon distance d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.050 / 0.235 / 0.051 / 0.108 |
| near: lift at d = 1 per axis | 2.009 / 1.758 / 1.087 / 2.329 -> 1.989 / 1.643 / 2.083 / 1.733 |
| element base rate P(share) per axis (caption property, model-independent) | 0.025 / 0.143 / 0.024 / 0.062 / 0.025 / 0.143 / 0.024 / 0.062 |
| validity / length (IA) | 1.0 / 15 |
| aug0-aug1 agreement: 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.336 / 0.402 / 0.371 -> 0.613 / 0.730 / 0.633 |
| IA attention over the run (all reader calls): effective patches / max weight / entropy | 107.2 / 0.0300 / 4.614 (uniform 5.278) |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

## flickr25k_base

### seed 42

| reading | CURRENT -> IA |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7329 (Δ -0.0096) |
| U/N (BIOG) | 0.5364 -> 0.4491 (Δ -0.0873) |
| pair collision (BIOG) | 1.959e-03 -> 2.823e-03 |
| singleton fraction / largest bucket | 0.428 / 72 -> 0.331 / 100 |
| S4 | 0.4470 -> 0.2448 (Δ -0.2022) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 3.364 / 2.279 / 4.179 / 3.199 (rel -43.4% / +1.0% / -7.9% / -9.0%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.340 / 0.651 / 0.503 / 0.491 |
| near: absolute P(element shared given codon distance d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.046 / 0.141 / 0.028 / 0.057 |
| near: lift at d = 1 per axis | 1.834 / 1.440 / 1.879 / 1.465 -> 1.615 / 1.585 / 1.708 / 1.368 |
| element base rate P(share) per axis (caption property, model-independent) | 0.029 / 0.089 / 0.016 / 0.042 / 0.029 / 0.089 / 0.016 / 0.042 |
| validity / length (IA) | 1.0 / 15 |
| aug0-aug1 agreement: 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.371 / 0.434 / 0.402 -> 0.531 / 0.629 / 0.559 |
| IA attention over the run (all reader calls): effective patches / max weight / entropy | 109.6 / 0.0307 / 4.651 (uniform 5.278) |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

Seed-42 screen guard: FAIL (0 / 3 pass). Screening material only (not adoption, not a 3-seed result). The IA effect is the whole structure's,
not the causal effect of removing OT; a matched UOT control on the same Q / K / V would be a separate review. No test / refit / terminal change.
