# Addendum Z-C — COCO: D3 (selective plan distillation, keep the lowest-KL half) vs the v6 recipe, confirmation

Paired by seed; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum Z-C (mechanism = deployed slots per patch).

## N44 (V6c1fK64apG0PSS_N44 vs V6c1fK64apG0PS_N44)

| seed | slots/patch deployed arm / base | overlap HI arm / base | entry primary→s1 / other→s2, arm | same, base | train/deploy codeword agreement arm / base | plan agree arm / base | kept frac | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos deployed arm / base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 2.441 / 2.913 | 0.364 / 0.502 | 0.454 / 0.351 | 0.420 / 0.329 | 0.544 / 0.550 | 0.427 / 0.446 | 0.498 | +0.621 / +0.512 | +0.918 / +0.765 / -0.137 / +0.936 | +0.659 / +0.462 / +0.096 / +0.834 | 0.615 / 0.603 | 0.539 / 0.502 | 0.629 / 0.741 |
| 43 | 2.416 / 2.852 | 0.357 / 0.483 | 0.462 / 0.335 | 0.438 / 0.324 | 0.571 / 0.581 | 0.434 / 0.454 | 0.498 | +0.610 / +0.593 | +1.007 / +0.484 / -0.250 / +1.199 | +0.856 / +0.482 / -0.134 / +1.166 | 0.618 / 0.604 | 0.529 / 0.499 | 0.628 / 0.731 |
| 44 | 2.432 / 2.907 | 0.362 / 0.503 | 0.489 / 0.346 | 0.456 / 0.324 | 0.568 / 0.578 | 0.430 / 0.449 | 0.498 | +0.609 / +0.555 | +1.277 / +0.357 / +0.152 / +0.648 | +0.996 / +0.121 / +0.391 / +0.713 | 0.622 / 0.614 | 0.540 / 0.510 | 0.635 / 0.746 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.769, 0.735, 0.842]; P3 {42: True, 43: True, 44: True} → hold

## N39 (V6c1fK64apG0PSS_N39 vs V6c1fK64apG0PS_N39)

| seed | slots/patch deployed arm / base | overlap HI arm / base | entry primary→s1 / other→s2, arm | same, base | train/deploy codeword agreement arm / base | plan agree arm / base | kept frac | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos deployed arm / base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 2.535 / 2.974 | 0.391 / 0.523 | 0.430 / 0.316 | 0.410 / 0.300 | 0.549 / 0.560 | 0.423 / 0.441 | 0.498 | +0.700 / +0.649 | +0.931 / +0.762 / +0.122 / +0.985 | +0.704 / +0.709 / +0.214 / +0.968 | 0.634 / 0.628 | 0.520 / 0.487 | 0.656 / 0.761 |
| 43 | 2.415 / 2.871 | 0.356 / 0.489 | 0.446 / 0.346 | 0.425 / 0.323 | 0.571 / 0.576 | 0.435 / 0.453 | 0.498 | +0.656 / +0.573 | +0.839 / +0.755 / +0.189 / +0.843 | +0.765 / +0.432 / +0.399 / +0.695 | 0.627 / 0.620 | 0.510 / 0.493 | 0.639 / 0.743 |
| 44 | 2.443 / 2.897 | 0.366 / 0.498 | 0.462 / 0.366 | 0.438 / 0.341 | 0.556 / 0.554 | 0.430 / 0.450 | 0.498 | +0.649 / +0.549 | +1.228 / +0.543 / -0.154 / +0.980 | +1.220 / +0.342 / -0.241 / +0.876 | 0.614 / 0.607 | 0.521 / 0.492 | 0.634 / 0.740 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.85, 0.797, 0.843]; P3 {42: True, 43: True, 44: True} → hold

## Rule (coco, both lengths pooled, 6 pairs)

- mechanism: mean Δ deployed slots per patch -0.455 (< 0): True
- claim: mean Δ codon S4 +0.069 (≥ 0): True; P1 + P2 + P3 at both lengths: True
- guards: Δ mAP@R +0.0091 (≥ −.008) True; Δ unique +0.029 (≥ −.05) True; Δ slot cos -0.107 (≤ +.05) True; Δ R per axis +0.166 / +0.186 / -0.134 / +0.056 (≥ −0.090) False
- complete (6 router pairs and 6 score pairs): True
- reported: Δ train/deploy codeword agreement -0.0066; Δ overlap HI -0.134; Δ deployed entry primary→s1 +0.026, other→s2 +0.020
- **NOT CONFIRMED**

