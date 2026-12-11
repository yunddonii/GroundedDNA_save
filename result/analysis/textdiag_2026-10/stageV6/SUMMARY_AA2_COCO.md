# Addendum AA2 — COCO N44: frozen CLIP-space routing with a CLIP-scale epsilon vs the v6 recipe

Paired by seed; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum AA2 (= AA / AB).

## AA2-015 (frozen CLIP-space routing, epsilon 0.15 -> 0.015): V6c1fK64apG0PSAe15_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / base | caption-routed top-1 arm / base | deployed entry primary→1 / other→2 / bg→4, arm | same, base | slots/patch arm / base | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | codeword agreement arm / base | plan agree arm / base | ground loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.626 / 0.417 | 0.746 / 0.498 | 0.622 / 0.478 / 0.406 | 0.420 / 0.329 / 0.304 | 2.259 / 2.913 | +0.525 / +0.512 | +0.563 / +0.536 / +0.205 / +0.794 | +0.659 / +0.462 / +0.096 / +0.834 | 0.631 / 0.603 | 0.442 / 0.502 | 0.755 / 0.741 | 0.839 / 0.550 | 0.674 / 0.446 | — |
| 43 | 0.624 / 0.421 | 0.746 / 0.479 | 0.619 / 0.479 / 0.404 | 0.438 / 0.324 / 0.305 | 2.267 / 2.852 | +0.542 / +0.593 | +1.043 / +0.428 / +0.049 / +0.647 | +0.856 / +0.482 / -0.134 / +1.166 | 0.632 / 0.604 | 0.464 / 0.499 | 0.757 / 0.731 | 0.838 / 0.581 | 0.673 / 0.454 | — |
| 44 | 0.626 / 0.467 | 0.746 / 0.514 | 0.623 / 0.481 / 0.406 | 0.456 / 0.324 / 0.312 | 2.254 / 2.907 | +0.591 / +0.555 | +0.973 / +0.335 / +0.238 / +0.819 | +0.996 / +0.121 / +0.391 / +0.713 | 0.629 / 0.614 | 0.456 / 0.510 | 0.756 / 0.746 | 0.836 / 0.578 | 0.674 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.477, 0.725, 0.679]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed top-1 +0.190 (> 0): True
- claim: mean Δ codon S4 -0.001 (≥ 0): False; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0237 (≥ −.008) True; Δ unique -0.050 (≥ −.05) True; Δ slot cos +0.017 (≤ +.05) True; Δ R per axis +0.023 / +0.078 / +0.046 / -0.151 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.249; Δ deployed top-1 background +0.088; Δ entries +0.183 / +0.153 / +0.098; Δ slots per patch -0.631; Δ codeword agreement +0.2681
- **NOT carried forward**

## AA2-010 (frozen CLIP-space routing, epsilon 0.1 -> 0.01): V6c1fK64apG0PSAe10_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / base | caption-routed top-1 arm / base | deployed entry primary→1 / other→2 / bg→4, arm | same, base | slots/patch arm / base | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | codeword agreement arm / base | plan agree arm / base | ground loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.615 / 0.417 | 0.744 / 0.498 | 0.626 / 0.484 / 0.407 | 0.420 / 0.329 / 0.304 | 2.077 / 2.913 | +0.514 / +0.512 | +0.645 / +0.535 / +0.249 / +0.627 | +0.659 / +0.462 / +0.096 / +0.834 | 0.649 / 0.603 | 0.444 / 0.502 | 0.740 / 0.741 | 0.830 / 0.550 | 0.689 / 0.446 | — |
| 43 | 0.619 / 0.421 | 0.744 / 0.479 | 0.625 / 0.487 / 0.406 | 0.438 / 0.324 / 0.305 | 2.082 / 2.852 | +0.597 / +0.593 | +0.955 / +0.534 / +0.239 / +0.659 | +0.856 / +0.482 / -0.134 / +1.166 | 0.619 / 0.604 | 0.444 / 0.499 | 0.746 / 0.731 | 0.831 / 0.581 | 0.689 / 0.454 | — |
| 44 | 0.621 / 0.467 | 0.744 / 0.514 | 0.628 / 0.489 / 0.407 | 0.456 / 0.324 / 0.312 | 2.071 / 2.907 | +0.576 / +0.555 | +0.585 / +0.681 / +0.260 / +0.779 | +0.996 / +0.121 / +0.391 / +0.713 | 0.640 / 0.614 | 0.453 / 0.510 | 0.743 / 0.746 | 0.837 / 0.578 | 0.689 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.517, 0.734, 0.658]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed top-1 +0.183 (> 0): True
- claim: mean Δ codon S4 +0.009 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0291 (≥ −.008) True; Δ unique -0.057 (≥ −.05) False; Δ slot cos +0.004 (≤ +.05) True; Δ R per axis -0.109 / +0.228 / +0.132 / -0.216 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.247; Δ deployed top-1 background +0.073; Δ entries +0.189 / +0.161 / +0.100; Δ slots per patch -0.814; Δ codeword agreement +0.2631
- **NOT carried forward**

