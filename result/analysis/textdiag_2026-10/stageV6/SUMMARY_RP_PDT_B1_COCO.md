# Addendum PDS — COCO N44: V6c1fK64apG0PSPDT vs V6c1fK64apG0PS_N44 (mechanism top1T; tag rp_pdt_b1)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSPDT_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.447 / 0.417 | 0.520 / 0.498 | 0.489 / 0.297 / 0.330 | 0.420 / 0.329 / 0.304 | 2.675 / 2.913 | +0.526 / +0.512 | +0.706 / +0.698 / +0.015 / +0.683 | +0.659 / +0.462 / +0.096 / +0.834 | 0.601 / 0.602 | 0.629 / 0.603 | 0.458 / 0.502 | 0.756 / 0.741 | 0.708 / 0.550 | 0.527 / 0.446 | — |
| 43 | 0.449 / 0.421 | 0.482 / 0.479 | 0.451 / 0.319 / 0.341 | 0.438 / 0.324 / 0.305 | 2.638 / 2.852 | +0.545 / +0.593 | +0.925 / +0.313 / +0.379 / +0.563 | +0.856 / +0.482 / -0.134 / +1.166 | 0.598 / 0.599 | 0.630 / 0.604 | 0.461 / 0.499 | 0.751 / 0.731 | 0.714 / 0.581 | 0.527 / 0.454 | — |
| 44 | 0.473 / 0.467 | 0.553 / 0.514 | 0.507 / 0.320 / 0.334 | 0.456 / 0.324 / 0.312 | 2.618 / 2.907 | +0.610 / +0.555 | +0.830 / +0.429 / +0.405 / +0.775 | +0.996 / +0.121 / +0.391 / +0.713 | 0.594 / 0.599 | 0.630 / 0.614 | 0.448 / 0.510 | 0.734 / 0.746 | 0.711 / 0.578 | 0.528 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.629, 0.609, 0.655]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ caption-routed top-1 +0.021 (> 0): True; Δ deployed top-1 +0.021 (reported)
- claim: mean Δ codon S4 +0.007 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0226 (≥ −.008) True; Δ unique -0.048 (≥ −.05) True; Δ slot cos +0.008 (≤ +.05) True; Δ R per axis -0.016 / +0.125 / +0.149 / -0.231 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 1 / 1 / 0 / 2 False; complete True
- per-seed Δ R primary / other / action / scene: s42 +0.048 / +0.236 / -0.081 / -0.150 ; s43 +0.069 / -0.169 / +0.513 / -0.603 ; s44 -0.166 / +0.308 / +0.015 / +0.061
- reported: Δ caption-routed top-1 +0.021; Δ entries +0.044 / -0.014 / +0.028; Δ slots per patch -0.247 (caption-routed +0.095); Δ codeword agreement +0.1416; Δ exclusive S4 -0.001, per axis +0.023 / -0.038 / +0.173 / -0.162
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.421 / 0.101 / 1.085 ; s43 0.397 / 0.130 / 1.143 ; s44 0.456 / 0.136 / 1.149; Δ vs comparator +0.083 / -0.012 / +0.262; Δ action gap +0.0001
- **NOT carried forward**

