# RGS8 — fine-patch caption teacher + K8 region router for the image-only student / deployment, from scratch, vs the working parent (seeds 42)

Same command as the parent through rgs8_entry.py --student_regions 8 (overlay of model_siglip2.py with explicit router roles; pinned sources unchanged). Primary: validation queries -> full opt_train DB,
final global-first BIOG, existing scorers (RGS8 scored through the same entry: image-only = region router). Gate on unrounded values (decision_r4_rg8 section 4).
Axes primary / slot 2 / action / scene (COCO slot 2 = other object; NUS / Flickr slot 2 = condition). Descriptive; no test.

## coco_T10W15

### seed 42

| reading | parent -> RGS8 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.6203 (Δ -0.0057) |
| U/N (BIOG) | 0.4637 -> 0.4671 (Δ +0.0034) |
| pair collision (BIOG) | 1.466e-03 -> 1.423e-03 |
| tuple U_K/N | 0.510 -> 0.512 |
| S4 | 0.5936 -> 0.5451 (Δ -0.0485) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 5.455 / 4.637 / 3.850 / 4.653 (rel -11.4% / -7.9% / +3.8% / -10.3%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.539 / 0.637 / 0.567 / 0.576 (Δ -0.0163 / -0.0209 / -0.0125 / -0.0081) |
| near P(share | d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.074 / 0.036 / 0.032 / 0.132 (rel -2.9% / +0.4% / -0.6% / -1.7%) |
| validity / length (RGS8) | 1.0 / 15 |

criteria: mAP up ✗; U/N up ✓; pair down ✓; S4 not down ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓; decoding AP delta >= -.005 every axis ✗; near P(share|d=1) rel >= -.05 every axis ✓ -> FAIL

## nus_base

### seed 42

| reading | parent -> RGS8 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6897 (Δ -0.0032) |
| U/N (BIOG) | 0.5484 -> 0.5720 (Δ +0.0236) |
| pair collision (BIOG) | 1.335e-03 -> 1.201e-03 |
| tuple U_K/N | 0.621 -> 0.643 |
| S4 | 0.7002 -> 0.6819 (Δ -0.0183) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 6.265 / 3.080 / 8.529 / 4.987 (rel -2.8% / -6.9% / +6.9% / -1.7%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.414 / 0.731 / 0.637 / 0.508 (Δ -0.0107 / -0.0168 / -0.0062 / -0.0055) |
| near P(share | d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.050 / 0.233 / 0.027 / 0.141 (rel -1.3% / -7.3% / +2.0% / -3.0%) |
| validity / length (RGS8) | 1.0 / 15 |

criteria: mAP up ✗; U/N up ✓; pair down ✓; S4 not down ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓; decoding AP delta >= -.005 every axis ✗; near P(share|d=1) rel >= -.05 every axis ✗ -> FAIL

## flickr25k_base

### seed 42

| reading | parent -> RGS8 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7408 (Δ -0.0017) |
| U/N (BIOG) | 0.5364 -> 0.5398 (Δ +0.0033) |
| pair collision (BIOG) | 1.959e-03 -> 1.972e-03 |
| tuple U_K/N | 0.633 -> 0.636 |
| S4 | 0.4470 -> 0.4375 (Δ -0.0095) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 5.760 / 2.243 / 4.509 / 3.322 (rel -3.1% / -0.6% / -0.6% / -5.5%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.410 / 0.679 / 0.518 / 0.538 (Δ +0.0013 / -0.0013 / -0.0165 / -0.0051) |
| near P(share | d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.053 / 0.127 / 0.030 / 0.060 (rel +0.7% / -0.6% / -1.6% / -1.6%) |
| validity / length (RGS8) | 1.0 / 15 |

criteria: mAP up ✗; U/N up ✓; pair down ✗; S4 not down ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓; decoding AP delta >= -.005 every axis ✗; near P(share|d=1) rel >= -.05 every axis ✓ -> FAIL

## auxiliary: RGS8 - R4 (seed 42; R4 = no-fit K8 + top-p on the parent, existing readings; not a gate)

| dataset | mAP@R | U/N | pair collision | S4 |
|---|---|---|---|---|
| coco_T10W15 | -0.0002 | -0.0143 | +8.25e-05 | -0.0554 |
| nus_base | -0.0007 | -0.0120 | +1.52e-05 | -0.0210 |
| flickr25k_base | -0.0009 | -0.0138 | +1.75e-04 | -0.0112 |

Seed-42 gate: FAIL (0 / 3). A pass starts seeds 43 / 44 (same setting); final adoption is a separate review (matched OFF, weak axes,
composition). Nothing here touches the official test; the setting was not changed after any result.
