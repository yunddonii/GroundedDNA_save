# Addenda SN / TC — COCO N44: V6c1fK64apG0PSTC vs V6c1fK64apG0PS_N44 (mechanism c2w; tag tc)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addenda SN / TC (= addendum TV rule).

## V6c1fK64apG0PSTC_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.400 / 0.417 | 0.506 / 0.498 | 0.405 / 0.324 / 0.289 | 0.420 / 0.329 / 0.304 | 2.860 / 2.913 | +0.603 / +0.512 | +0.889 / +0.744 / +0.173 / +0.605 | +0.659 / +0.462 / +0.096 / +0.834 | 0.597 / 0.602 | 0.616 / 0.603 | 0.508 / 0.502 | 0.739 / 0.741 | 0.579 / 0.550 | 0.456 / 0.446 | — |
| 43 | 0.449 / 0.421 | 0.536 / 0.479 | 0.432 / 0.337 / 0.313 | 0.438 / 0.324 / 0.305 | 2.858 / 2.852 | +0.588 / +0.593 | +0.894 / +0.584 / +0.192 / +0.679 | +0.856 / +0.482 / -0.134 / +1.166 | 0.601 / 0.599 | 0.618 / 0.604 | 0.509 / 0.499 | 0.728 / 0.731 | 0.592 / 0.581 | 0.463 / 0.454 | — |
| 44 | 0.418 / 0.467 | 0.507 / 0.514 | 0.438 / 0.336 / 0.312 | 0.456 / 0.324 / 0.312 | 2.843 / 2.907 | +0.603 / +0.555 | +1.025 / +0.588 / -0.040 / +0.839 | +0.996 / +0.121 / +0.391 / +0.713 | 0.593 / 0.599 | 0.609 / 0.614 | 0.506 / 0.510 | 0.729 / 0.746 | 0.584 / 0.578 | 0.465 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.744, 0.729, 0.831]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ Code-to-Word AP -0.003 (> 0): False; per axis -0.004 / +0.005 / -0.022 / +0.010; Δ deployed top-1 -0.013 (reported)
- claim: mean Δ codon S4 +0.044 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0072 (≥ −.008) True; Δ unique +0.004 (≥ −.05) True; Δ slot cos -0.007 (≤ +.05) True; Δ R per axis +0.099 / +0.284 / -0.009 / -0.197 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.019; Δ entries -0.013 / +0.006 / -0.002; Δ slots per patch -0.037; Δ codeword agreement +0.0153; Δ exclusive S4 +0.059, per axis +0.133 / +0.277 / +0.005 / -0.179
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.281 / 0.137 / 0.746 ; s43 0.351 / 0.136 / 0.865 ; s44 0.338 / 0.146 / 0.941; Δ vs comparator -0.018 / +0.006 / -0.013; Δ action gap -0.0006
- **NOT carried forward**

