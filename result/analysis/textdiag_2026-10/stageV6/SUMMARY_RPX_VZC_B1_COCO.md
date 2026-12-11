# Addendum PDS — COCO N44: V6c1fK64apG0PSS vs V6c1fK64apG0PS_N44 (mechanism kD; tag rpx_vzc_b1)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSS_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | — / 0.417 | — / 0.498 | 0.454 / 0.351 / 0.332 | 0.420 / 0.329 / 0.304 | 2.441 / 2.913 | +0.621 / +0.512 | +0.918 / +0.765 / -0.137 / +0.936 | +0.659 / +0.462 / +0.096 / +0.834 | 0.603 / 0.602 | 0.615 / 0.603 | 0.539 / 0.502 | 0.629 / 0.741 | 0.544 / 0.550 | 0.427 / 0.446 | — |
| 43 | — / 0.421 | — / 0.479 | 0.462 / 0.335 / 0.313 | 0.438 / 0.324 / 0.305 | 2.416 / 2.852 | +0.610 / +0.593 | +1.007 / +0.484 / -0.250 / +1.199 | +0.856 / +0.482 / -0.134 / +1.166 | 0.607 / 0.599 | 0.618 / 0.604 | 0.529 / 0.499 | 0.628 / 0.731 | 0.571 / 0.581 | 0.434 / 0.454 | — |
| 44 | — / 0.467 | — / 0.514 | 0.489 / 0.346 / 0.338 | 0.456 / 0.324 / 0.312 | 2.432 / 2.907 | +0.609 / +0.555 | +1.277 / +0.357 / +0.152 / +0.648 | +0.996 / +0.121 / +0.391 / +0.713 | 0.598 / 0.599 | 0.622 / 0.614 | 0.540 / 0.510 | 0.635 / 0.746 | 0.568 / 0.578 | 0.430 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.769, 0.735, 0.842]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed slots per patch -0.461 (< 0): True; caption-routed +0.000 (reported)
- claim: mean Δ codon S4 +0.060 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0114 (≥ −.008) True; Δ unique +0.032 (≥ −.05) True; Δ slot cos -0.108 (≤ +.05) True; Δ R per axis +0.230 / +0.180 / -0.196 / +0.024 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 0 / 0 / 3 / 0 False; complete True
- per-seed Δ R primary / other / action / scene: s42 +0.259 / +0.303 / -0.233 / +0.103 ; s43 +0.150 / +0.001 / -0.116 / +0.034 ; s44 +0.280 / +0.236 / -0.239 / -0.065
- reported: Δ caption-routed top-1 +nan; Δ entries +0.031 / +0.018 / +0.021; Δ slots per patch -0.461 (caption-routed +0.000); Δ codeword agreement -0.0084; Δ exclusive S4 +0.087, per axis +0.238 / +0.246 / -0.191 / +0.055
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.382 / 0.170 / 1.050 ; s43 0.409 / 0.133 / 0.988 ; s44 0.445 / 0.189 / 1.104; Δ vs comparator +0.071 / +0.030 / +0.184; Δ action gap +0.0017
- **NOT carried forward**

