# Addendum TV — COCO N44: the per-slot t↔v term on the residual-value base

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum TV.

## V6c1fK64apG0PSTV_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.430 / 0.417 | 0.494 / 0.498 | 0.384 / 0.330 / 0.305 | 0.420 / 0.329 / 0.304 | 3.117 / 2.913 | +0.513 / +0.512 | +0.611 / +0.241 / +0.290 / +0.909 | +0.659 / +0.462 / +0.096 / +0.834 | 0.598 / 0.602 | 0.589 / 0.603 | 0.521 / 0.502 | 0.768 / 0.741 | 0.527 / 0.550 | 0.397 / 0.446 | 0.580 |
| 43 | 0.365 / 0.421 | 0.497 / 0.479 | 0.351 / 0.317 / 0.300 | 0.438 / 0.324 / 0.305 | 3.104 / 2.852 | +0.466 / +0.593 | +0.409 / +0.857 / -0.278 / +0.874 | +0.856 / +0.482 / -0.134 / +1.166 | 0.614 / 0.599 | 0.611 / 0.604 | 0.519 / 0.499 | 0.771 / 0.731 | 0.534 / 0.581 | 0.394 / 0.454 | 0.588 |
| 44 | 0.429 / 0.467 | 0.514 / 0.514 | 0.383 / 0.340 / 0.303 | 0.456 / 0.324 / 0.312 | 3.106 / 2.907 | +0.524 / +0.555 | +0.531 / +0.698 / +0.276 / +0.593 | +0.996 / +0.121 / +0.391 / +0.713 | 0.599 / 0.599 | 0.609 / 0.614 | 0.524 / 0.510 | 0.767 / 0.746 | 0.524 / 0.578 | 0.398 / 0.449 | 0.583 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.353, 0.622, 0.639]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ Code-to-Word AP +0.004 (> 0): True; per axis -0.018 / -0.006 / +0.028 / +0.011; Δ deployed top-1 -0.027 (reported)
- claim: mean Δ codon S4 -0.053 (≥ 0): False; P1 + P2 + P3: True
- guards: Δ mAP@R -0.0040 (≥ −.008) True; Δ unique +0.018 (≥ −.05) True; Δ slot cos +0.029 (≤ +.05) True; Δ R per axis -0.320 / +0.244 / -0.022 / -0.112 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.005; Δ entries -0.065 / +0.003 / -0.004; Δ slots per patch +0.219; Δ codeword agreement -0.0410; Δ exclusive S4 -0.071, per axis -0.352 / +0.186 / -0.002 / -0.117
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.240 / 0.139 / 0.821 ; s43 0.196 / 0.094 / 0.714 ; s44 0.231 / 0.143 / 0.796; Δ vs comparator -0.119 / -0.009 / -0.087; Δ action gap -0.0008
- **NOT carried forward**

## Alongside (reported, not gates)

| reading | TV − base | DV-TV − DV | TV − DV-TV |
|---|---|---|---|
| S4 | -0.0526 | +0.1108 | -0.0436 |
| mAP | -0.0040 | -0.0139 | +0.0047 |
| unique | +0.0177 | +0.0293 | -0.0233 |
| cos | +0.0293 | -0.0028 | -0.0349 |
| c2w | +0.0037 | +0.0092 | +0.0149 |
| xS4 | -0.0711 | +0.1795 | -0.0305 |
| top1_D | -0.0271 | +0.0089 | -0.0299 |
| C_primary_object | -0.3202 | -0.0434 | +0.1081 |
| C_other_object | +0.2438 | +0.1993 | -0.0813 |
| C_action | -0.0216 | +0.1925 | -0.2684 |
| C_scene_type | -0.1122 | +0.0949 | +0.0671 |

