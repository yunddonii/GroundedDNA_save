# Addenda AA / AB — COCO N44: grounded routing (structural AA, loss AB) vs the v6 recipe

Paired by seed; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addenda AA / AB.

## AA structural (--routing_space clip_dense): V6c1fK64apG0PSA_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / base | caption-routed top-1 arm / base | deployed entry primary→1 / other→2 / bg→4, arm | same, base | slots/patch arm / base | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | codeword agreement arm / base | plan agree arm / base | ground loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.620 / 0.417 | 0.756 / 0.498 | 0.429 / 0.333 / 0.310 | 0.420 / 0.329 / 0.304 | 3.588 / 2.913 | +0.389 / +0.512 | +0.559 / +0.107 / +0.472 / +0.419 | +0.659 / +0.462 / +0.096 / +0.834 | 0.632 / 0.603 | 0.352 / 0.502 | 0.909 / 0.741 | 0.914 / 0.550 | 0.655 / 0.446 | — |
| 43 | 0.621 / 0.421 | 0.756 / 0.479 | 0.428 / 0.333 / 0.310 | 0.438 / 0.324 / 0.305 | 3.590 / 2.852 | +0.384 / +0.593 | +0.632 / +0.105 / +0.444 / +0.355 | +0.856 / +0.482 / -0.134 / +1.166 | 0.630 / 0.604 | 0.355 / 0.499 | 0.910 / 0.731 | 0.913 / 0.581 | 0.654 / 0.454 | — |
| 44 | 0.621 / 0.467 | 0.756 / 0.514 | 0.429 / 0.336 / 0.311 | 0.456 / 0.324 / 0.312 | 3.584 / 2.907 | +0.446 / +0.555 | +0.692 / +0.359 / +0.258 / +0.477 | +0.996 / +0.121 / +0.391 / +0.713 | 0.646 / 0.614 | 0.372 / 0.510 | 0.910 / 0.746 | 0.912 / 0.578 | 0.655 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.26, 0.358, 0.55]; P3 {42: False, 43: True, 44: True} → FAIL
- mechanism: mean Δ deployed top-1 +0.186 (> 0): True
- claim: mean Δ codon S4 -0.147 (≥ 0): False; P1 + P2 + P3: False
- guards: Δ mAP@R +0.0288 (≥ −.008) True; Δ unique -0.144 (≥ −.05) False; Δ slot cos +0.170 (≤ +.05) False; Δ R per axis -0.209 / -0.165 / +0.274 / -0.487 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.259; Δ deployed top-1 background +0.167; Δ entries -0.009 / +0.008 / +0.003; Δ slots per patch +0.697; Δ codeword agreement +0.3434
- **NOT carried forward**

## AB loss (--lambda_ground_distill 0.5): V6c1fK64apG0PSG_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / base | caption-routed top-1 arm / base | deployed entry primary→1 / other→2 / bg→4, arm | same, base | slots/patch arm / base | S4 arm / base | R primary / other / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | codeword agreement arm / base | plan agree arm / base | ground loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.471 / 0.417 | 0.552 / 0.498 | 0.400 / 0.315 / 0.296 | 0.420 / 0.329 / 0.304 | 3.424 / 2.913 | +0.519 / +0.512 | +0.642 / +0.469 / +0.304 / +0.663 | +0.659 / +0.462 / +0.096 / +0.834 | 0.639 / 0.603 | 0.408 / 0.502 | 0.824 / 0.741 | 0.723 / 0.550 | 0.451 / 0.446 | 0.088 |
| 43 | 0.477 / 0.421 | 0.564 / 0.479 | 0.396 / 0.304 / 0.304 | 0.438 / 0.324 / 0.305 | 3.434 / 2.852 | +0.529 / +0.593 | +0.801 / +0.341 / +0.329 / +0.647 | +0.856 / +0.482 / -0.134 / +1.166 | 0.637 / 0.604 | 0.417 / 0.499 | 0.818 / 0.731 | 0.726 / 0.581 | 0.447 / 0.454 | 0.085 |
| 44 | 0.497 / 0.467 | 0.578 / 0.514 | 0.401 / 0.332 / 0.306 | 0.456 / 0.324 / 0.312 | 3.404 / 2.907 | +0.560 / +0.555 | +0.662 / +0.413 / +0.454 / +0.712 | +0.996 / +0.121 / +0.391 / +0.713 | 0.642 / 0.614 | 0.432 / 0.510 | 0.813 / 0.746 | 0.727 / 0.578 | 0.448 / 0.449 | 0.092 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.483, 0.56, 0.562]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed top-1 +0.047 (> 0): True
- claim: mean Δ codon S4 -0.017 (≥ 0): False; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0322 (≥ −.008) True; Δ unique -0.085 (≥ −.05) False; Δ slot cos +0.079 (≤ +.05) False; Δ R per axis -0.136 / +0.053 / +0.245 / -0.230 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 +0.067; Δ deployed top-1 background +0.052; Δ entries -0.039 / -0.009 / -0.005; Δ slots per patch +0.530; Δ codeword agreement +0.1557
- **NOT carried forward**

