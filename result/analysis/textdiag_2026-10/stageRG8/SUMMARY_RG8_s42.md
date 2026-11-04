# RG8 — region-unit routing (K = 8 + the current top-p) trained from scratch vs the working parent (seeds 42)

Same command as the parent + --routing_regions 8 (rg8_entry.py; pinned sources unchanged). Primary: validation queries -> full opt_train DB,
final global-first BIOG, existing scorers (RG8 scored with the region router installed). Gate on unrounded values (decision_r4_rg8 section 4).
Axes primary / slot 2 / action / scene (COCO slot 2 = other object; NUS / Flickr slot 2 = condition). Descriptive; no test.

## coco_T10W15

### seed 42

| reading | parent -> RG8 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.6125 (Δ -0.0135) |
| U/N (BIOG) | 0.4637 -> 0.4184 (Δ -0.0452) |
| pair collision (BIOG) | 1.466e-03 -> 2.078e-03 |
| tuple U_K/N | 0.510 -> 0.469 |
| S4 | 0.5936 -> 0.4726 (Δ -0.1210) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 5.402 / 2.906 / 3.938 / 5.651 (rel -12.2% / -42.3% / +6.2% / +8.9%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.556 / 0.648 / 0.542 / 0.592 (Δ +0.0001 / -0.0096 / -0.0377 / +0.0084) |
| near P(share | d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.073 / 0.030 / 0.025 / 0.150 (rel -5.1% / -15.3% / -21.3% / +12.4%) |
| validity / length (RG8) | 1.0 / 15 |

criteria: mAP up ✗; U/N up ✗; pair down ✗; S4 not down ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓; decoding AP delta >= -.005 every axis ✗; near P(share|d=1) rel >= -.05 every axis ✗ -> FAIL

## nus_base

### seed 42

| reading | parent -> RG8 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6909 (Δ -0.0020) |
| U/N (BIOG) | 0.5484 -> 0.4948 (Δ -0.0535) |
| pair collision (BIOG) | 1.335e-03 -> 1.400e-03 |
| tuple U_K/N | 0.621 -> 0.554 |
| S4 | 0.7002 -> 0.5069 (Δ -0.1933) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 5.774 / 2.953 / 7.179 / 4.948 (rel -10.4% / -10.7% / -10.0% / -2.5%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.407 / 0.728 / 0.618 / 0.502 (Δ -0.0180 / -0.0194 / -0.0245 / -0.0114) |
| near P(share | d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.051 / 0.260 / 0.046 / 0.107 (rel +1.0% / +3.5% / +73.0% / -26.4%) |
| validity / length (RG8) | 1.0 / 15 |

criteria: mAP up ✗; U/N up ✗; pair down ✗; S4 not down ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓; decoding AP delta >= -.005 every axis ✗; near P(share|d=1) rel >= -.05 every axis ✗ -> FAIL

## flickr25k_base

### seed 42

| reading | parent -> RG8 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7338 (Δ -0.0087) |
| U/N (BIOG) | 0.5364 -> 0.5489 (Δ +0.0124) |
| pair collision (BIOG) | 1.959e-03 -> 1.954e-03 |
| tuple U_K/N | 0.633 -> 0.626 |
| S4 | 0.4470 -> 0.3429 (Δ -0.1041) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 4.381 / 2.271 / 4.810 / 3.519 (rel -26.3% / +0.6% / +6.0% / +0.1%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.412 / 0.667 / 0.538 / 0.523 (Δ +0.0039 / -0.0134 / +0.0029 / -0.0193) |
| near P(share | d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.051 / 0.138 / 0.025 / 0.067 (rel -2.2% / +7.6% / -18.0% / +9.1%) |
| validity / length (RG8) | 1.0 / 15 |

criteria: mAP up ✗; U/N up ✓; pair down ✓; S4 not down ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓; decoding AP delta >= -.005 every axis ✗; near P(share|d=1) rel >= -.05 every axis ✗ -> FAIL

Seed-42 gate: FAIL (0 / 3). A pass starts seeds 43 / 44 (same setting); final adoption is a separate review (matched OFF, weak axes,
composition). Nothing here touches the official test; the setting was not changed after any result.
