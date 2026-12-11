# Addendum PDS(TC) — COCO N44: V6c1fK64apG0PSPDTSTC vs V6c1fK64apG0PS_N44 (mechanism kD; tag pdstc)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSPDTSTC_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.403 / 0.417 | 0.483 / 0.498 | 0.475 / 0.268 / 0.355 | 0.420 / 0.329 / 0.304 | 2.376 / 2.913 | +0.568 / +0.512 | +0.701 / +0.216 / +0.820 / +0.537 | +0.659 / +0.462 / +0.096 / +0.834 | 0.588 / 0.602 | 0.618 / 0.603 | 0.471 / 0.502 | 0.699 / 0.741 | 0.724 / 0.550 | 0.515 / 0.446 | — |
| 43 | 0.472 / 0.421 | 0.505 / 0.479 | 0.501 / 0.324 / 0.328 | 0.438 / 0.324 / 0.305 | 2.410 / 2.852 | +0.643 / +0.593 | +0.803 / +0.662 / +0.319 / +0.786 | +0.856 / +0.482 / -0.134 / +1.166 | 0.598 / 0.599 | 0.623 / 0.604 | 0.475 / 0.499 | 0.697 / 0.731 | 0.715 / 0.581 | 0.507 / 0.454 | — |
| 44 | 0.463 / 0.467 | 0.524 / 0.514 | 0.513 / 0.327 / 0.338 | 0.456 / 0.324 / 0.312 | 2.422 / 2.907 | +0.566 / +0.555 | +0.863 / +0.480 / +0.038 / +0.884 | +0.996 / +0.121 / +0.391 / +0.713 | 0.600 / 0.599 | 0.620 / 0.614 | 0.479 / 0.510 | 0.698 / 0.746 | 0.713 / 0.578 | 0.513 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.386, 0.722, 0.696]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed slots per patch -0.488 (< 0): True; caption-routed +0.164 (reported)
- claim: mean Δ codon S4 +0.039 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0130 (≥ −.008) True; Δ unique -0.028 (≥ −.05) True; Δ slot cos -0.041 (≤ +.05) True; Δ R per axis -0.048 / +0.098 / +0.275 / -0.169 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 1 / 1 / 1 / 2 False; complete True
- per-seed Δ R primary / other / action / scene: s42 +0.043 / -0.246 / +0.724 / -0.297 ; s43 -0.053 / +0.180 / +0.453 / -0.379 ; s44 -0.133 / +0.359 / -0.352 / +0.170
- reported: Δ caption-routed top-1 +0.007; Δ entries +0.058 / -0.019 / +0.033; Δ slots per patch -0.488 (caption-routed +0.164); Δ codeword agreement +0.1478; Δ exclusive S4 +0.054, per axis -0.030 / +0.068 / +0.273 / -0.097
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.446 / 0.066 / 1.239 ; s43 0.469 / 0.128 / 1.076 ; s44 0.457 / 0.133 / 1.204; Δ vs comparator +0.116 / -0.025 / +0.309; Δ action gap -0.0001
- **NOT carried forward**

