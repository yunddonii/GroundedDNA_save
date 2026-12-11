# Addendum PDS — COCO N44: V6c1fK64apG0PSAe15 vs V6c1fK64apG0PS_N44 (mechanism kD; tag rpx_vaa2_b1)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSAe15_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.626 / 0.417 | 0.746 / 0.498 | 0.622 / 0.478 / 0.406 | 0.420 / 0.329 / 0.304 | 2.259 / 2.913 | +0.525 / +0.512 | +0.563 / +0.536 / +0.205 / +0.794 | +0.659 / +0.462 / +0.096 / +0.834 | 0.591 / 0.602 | 0.631 / 0.603 | 0.442 / 0.502 | 0.755 / 0.741 | 0.839 / 0.550 | 0.674 / 0.446 | — |
| 43 | 0.624 / 0.421 | 0.746 / 0.479 | 0.619 / 0.479 / 0.404 | 0.438 / 0.324 / 0.305 | 2.267 / 2.852 | +0.542 / +0.593 | +1.043 / +0.428 / +0.049 / +0.647 | +0.856 / +0.482 / -0.134 / +1.166 | 0.596 / 0.599 | 0.632 / 0.604 | 0.464 / 0.499 | 0.757 / 0.731 | 0.838 / 0.581 | 0.673 / 0.454 | — |
| 44 | 0.626 / 0.467 | 0.746 / 0.514 | 0.623 / 0.481 / 0.406 | 0.456 / 0.324 / 0.312 | 2.254 / 2.907 | +0.591 / +0.555 | +0.973 / +0.335 / +0.238 / +0.819 | +0.996 / +0.121 / +0.391 / +0.713 | 0.600 / 0.599 | 0.629 / 0.614 | 0.456 / 0.510 | 0.756 / 0.746 | 0.836 / 0.578 | 0.674 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.477, 0.725, 0.679]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed slots per patch -0.631 (< 0): True; caption-routed -0.051 (reported)
- claim: mean Δ codon S4 -0.001 (≥ 0): False; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0237 (≥ −.008) True; Δ unique -0.050 (≥ −.05) True; Δ slot cos +0.017 (≤ +.05) True; Δ R per axis +0.023 / +0.078 / +0.046 / -0.151 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 1 / 0 / 1 / 1 True; complete True
- per-seed Δ R primary / other / action / scene: s42 -0.095 / +0.075 / +0.109 / -0.039 ; s43 +0.187 / -0.054 / +0.182 / -0.519 ; s44 -0.023 / +0.214 / -0.152 / +0.105
- reported: Δ caption-routed top-1 +0.249; Δ entries +0.183 / +0.153 / +0.098; Δ slots per patch -0.631 (caption-routed -0.051); Δ codeword agreement +0.2681; Δ exclusive S4 -0.056, per axis +0.014 / +0.059 / -0.218 / -0.078
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.711 / 0.324 / 1.964 ; s43 0.709 / 0.324 / 1.964 ; s44 0.712 / 0.328 / 1.970; Δ vs comparator +0.369 / +0.191 / +1.102; Δ action gap +0.0046
- **NOT carried forward**

