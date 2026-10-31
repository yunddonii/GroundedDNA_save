# Addendum DV — COCO N44: dense slot values on the v6 recipe

Paired by seed with each arm's comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum DV.

## DV (dense keys + dense values through the visual adapter): V6c1fK64apG0PSDV_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.411 / 0.417 | 0.621 / 0.498 | 0.386 / 0.323 / 0.307 | 0.420 / 0.329 / 0.304 | 3.116 / 2.913 | +0.454 / +0.512 | +0.555 / +0.647 / -0.075 / +0.691 | +0.659 / +0.462 / +0.096 / +0.834 | 0.585 / 0.602 | 0.607 / 0.603 | 0.507 / 0.502 | 0.805 / 0.741 | 0.666 / 0.550 | 0.411 / 0.446 | — |
| 43 | 0.433 / 0.421 | 0.577 / 0.479 | 0.408 / 0.304 / 0.317 | 0.438 / 0.324 / 0.305 | 3.168 / 2.852 | +0.368 / +0.593 | +0.303 / +0.469 / +0.166 / +0.533 | +0.856 / +0.482 / -0.134 / +1.166 | 0.573 / 0.599 | 0.614 / 0.604 | 0.509 / 0.499 | 0.813 / 0.731 | 0.679 / 0.581 | 0.417 / 0.454 | — |
| 44 | 0.442 / 0.467 | 0.611 / 0.514 | 0.408 / 0.322 / 0.315 | 0.456 / 0.324 / 0.312 | 3.120 / 2.907 | +0.479 / +0.555 | +0.498 / +0.326 / +0.425 / +0.667 | +0.996 / +0.121 / +0.391 / +0.713 | 0.580 / 0.599 | 0.615 / 0.614 | 0.530 / 0.510 | 0.800 / 0.746 | 0.661 / 0.578 | 0.410 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.528, 0.376, 0.437]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed top-1 -0.006 (> 0): False
- claim: mean Δ codon S4 -0.120 (≥ 0): False; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0052 (≥ −.008) True; Δ unique +0.012 (≥ −.05) True; Δ slot cos +0.067 (≤ +.05) False; Δ R per axis -0.385 / +0.126 / +0.054 / -0.274 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.106; Δ entries -0.037 / -0.009 / +0.006; Δ slots per patch +0.244; Δ codeword agreement +0.0993; Δ Code-to-Word AP -0.020; Δ exclusive S4 -0.220, per axis -0.426 / -0.073 / -0.086 / -0.296
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.290 / 0.136 / 0.807 ; s43 0.308 / 0.124 / 0.884 ; s44 0.337 / 0.138 / 0.811; Δ vs comparator -0.030 / -0.001 / -0.030; Δ action gap -0.0010
- (comparator is the base)
- **NOT carried forward**

## AA2-DV (frozen CLIP-space routing, epsilon .15 -> .015, + dense values): V6c1fK64apG0PSAe15DV_N44 vs V6c1fK64apG0PSAe15_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.626 / 0.626 | 0.746 / 0.746 | 0.622 / 0.478 / 0.406 | 0.622 / 0.478 / 0.406 | 2.259 / 2.259 | +0.542 / +0.525 | +0.795 / +0.480 / +0.165 / +0.728 | +0.563 / +0.536 / +0.205 / +0.794 | 0.587 / 0.591 | 0.613 / 0.631 | 0.534 / 0.442 | 0.755 / 0.755 | 0.823 / 0.839 | 0.674 / 0.674 | — |
| 43 | 0.624 / 0.624 | 0.746 / 0.746 | 0.619 / 0.479 / 0.404 | 0.619 / 0.479 / 0.404 | 2.267 / 2.267 | +0.500 / +0.542 | +0.887 / +0.390 / +0.236 / +0.488 | +1.043 / +0.428 / +0.049 / +0.647 | 0.592 / 0.596 | 0.623 / 0.632 | 0.534 / 0.464 | 0.754 / 0.757 | 0.818 / 0.838 | 0.673 / 0.673 | — |
| 44 | 0.626 / 0.626 | 0.746 / 0.746 | 0.623 / 0.481 / 0.406 | 0.623 / 0.481 / 0.406 | 2.254 / 2.254 | +0.527 / +0.591 | +0.969 / +0.256 / +0.262 / +0.620 | +0.973 / +0.335 / +0.238 / +0.819 | 0.591 / 0.600 | 0.621 / 0.629 | 0.515 / 0.456 | 0.753 / 0.756 | 0.820 / 0.836 | 0.674 / 0.674 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.565, 0.628, 0.638]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed slot-token cosine -0.002 (< 0): True
- claim: mean Δ codon S4 -0.029 (≥ 0): False; P1 + P2 + P3: True
- guards: Δ mAP@R -0.0117 (≥ −.008) False; Δ unique +0.074 (≥ −.05) True; Δ R per axis +0.024 / -0.058 / +0.057 / -0.141 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.000; Δ entries +0.000 / +0.000 / +0.000; Δ slots per patch +0.000; Δ codeword agreement -0.0172; Δ Code-to-Word AP -0.006; Δ exclusive S4 -0.084, per axis -0.004 / -0.131 / -0.007 / -0.195
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.711 / 0.324 / 1.964 ; s43 0.709 / 0.324 / 1.964 ; s44 0.712 / 0.328 / 1.970; Δ vs comparator +0.000 / +0.000 / +0.000; Δ action gap +0.0000
- vs the base: Δ top-1 +0.190; Δ S4 -0.030; Δ mAP@R +0.0120; Δ unique +0.024; Δ slot cos +0.015; Δ R per axis +0.047 / +0.020 / +0.103 / -0.292
- **NOT carried forward**

## DV-TV (DV + per-slot text<->visual contrastive): V6c1fK64apG0PSDVTV_N44 vs V6c1fK64apG0PSDV_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.440 / 0.411 | 0.619 / 0.621 | 0.376 / 0.318 / 0.306 | 0.386 / 0.323 / 0.307 | 3.238 / 3.116 | +0.492 / +0.454 | +0.297 / +0.667 / +0.281 / +0.722 | +0.555 / +0.647 / -0.075 / +0.691 | 0.587 / 0.585 | 0.607 / 0.607 | 0.548 / 0.507 | 0.812 / 0.805 | 0.643 / 0.666 | 0.379 / 0.411 | 0.684 |
| 43 | 0.430 / 0.433 | 0.627 / 0.577 | 0.393 / 0.332 / 0.323 | 0.408 / 0.304 / 0.317 | 3.179 / 3.168 | +0.637 / +0.368 | +0.473 / +0.823 / +0.427 / +0.823 | +0.303 / +0.469 / +0.166 / +0.533 | 0.591 / 0.573 | 0.590 / 0.614 | 0.536 / 0.509 | 0.799 / 0.813 | 0.637 / 0.679 | 0.385 / 0.417 | 0.682 |
| 44 | 0.443 / 0.442 | 0.617 / 0.611 | 0.398 / 0.330 / 0.315 | 0.408 / 0.322 / 0.315 | 3.179 / 3.120 | +0.505 / +0.479 | +0.456 / +0.550 / +0.385 / +0.629 | +0.498 / +0.326 / +0.425 / +0.667 | 0.589 / 0.580 | 0.598 / 0.615 | 0.550 / 0.530 | 0.799 / 0.800 | 0.646 / 0.661 | 0.383 / 0.410 | 0.679 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.409, 0.638, 0.528]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed top-1 +0.009 (> 0): True
- claim: mean Δ codon S4 +0.111 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R -0.0139 (≥ −.008) False; Δ unique +0.029 (≥ −.05) True; Δ slot cos -0.003 (≤ +.05) True; Δ R per axis -0.043 / +0.199 / +0.192 / +0.095 (≥ −0.090) True; complete True
- reported: Δ caption-routed top-1 +0.018; Δ entries -0.012 / +0.010 / +0.001; Δ slots per patch +0.064; Δ codeword agreement -0.0266; Δ Code-to-Word AP +0.009; Δ exclusive S4 +0.180, per axis +0.015 / +0.348 / +0.254 / +0.101
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.247 / 0.121 / 0.754 ; s43 0.293 / 0.132 / 0.839 ; s44 0.314 / 0.130 / 0.868; Δ vs comparator -0.027 / -0.005 / -0.014; Δ action gap -0.0002
- vs the base: Δ top-1 +0.003; Δ S4 -0.009; Δ mAP@R -0.0087; Δ unique +0.041; Δ slot cos +0.064; Δ R per axis -0.428 / +0.325 / +0.247 / -0.179
- **NOT carried forward**

