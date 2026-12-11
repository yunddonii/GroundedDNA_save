# Addenda SN / TC — COCO N44: V6c1fK64apG0PSNEG vs V6c1fK64apG0PS_N44 (mechanism tcos; tag neg)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addenda SN / TC (= addendum TV rule).

## V6c1fK64apG0PSNEG_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.379 / 0.417 | 0.402 / 0.498 | 0.388 / 0.300 / 0.296 | 0.420 / 0.329 / 0.304 | 2.349 / 2.913 | +0.413 / +0.512 | +0.904 / -0.263 / +0.305 / +0.708 | +0.659 / +0.462 / +0.096 / +0.834 | 0.554 / 0.602 | 0.569 / 0.603 | 0.558 / 0.502 | 0.147 / 0.741 | 0.384 / 0.550 | 0.516 / 0.446 | — |
| 43 | 0.428 / 0.421 | 0.485 / 0.479 | 0.459 / 0.322 / 0.317 | 0.438 / 0.324 / 0.305 | 2.235 / 2.852 | +0.461 / +0.593 | +1.078 / +0.177 / -0.172 / +0.761 | +0.856 / +0.482 / -0.134 / +1.166 | 0.565 / 0.599 | 0.573 / 0.604 | 0.587 / 0.499 | 0.111 / 0.731 | 0.403 / 0.581 | 0.526 / 0.454 | — |
| 44 | 0.347 / 0.467 | 0.408 / 0.514 | 0.399 / 0.249 / 0.292 | 0.456 / 0.324 / 0.312 | 2.293 / 2.907 | +0.400 / +0.555 | +1.016 / -0.458 / +0.096 / +0.945 | +0.996 / +0.121 / +0.391 / +0.713 | 0.557 / 0.599 | 0.567 / 0.614 | 0.544 / 0.510 | 0.125 / 0.746 | 0.383 / 0.578 | 0.519 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.248, 0.617, 0.304]; P3 {42: False, 43: True, 44: False} → FAIL
- mechanism: mean Δ caption-routed slot-token cosine -0.5996 (< 0): True; deployed -0.6117 (reported)
- claim: mean Δ codon S4 -0.129 (≥ 0): False; P1 + P2 + P3: False
- guards: Δ mAP@R -0.0376 (≥ −.008) False; Δ unique +0.059 (≥ −.05) True; Δ slot cos -0.612 (≤ +.05) True; Δ R per axis +0.162 / -0.537 / -0.041 / -0.100 (≥ −0.090) False; complete True
- reported: Δ caption-routed top-1 -0.065; Δ entries -0.023 / -0.036 / -0.006; Δ slots per patch -0.598; Δ codeword agreement -0.1797; Δ exclusive S4 -0.168, per axis +0.005 / -0.496 / -0.076 / -0.107
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.267 / 0.099 / 0.575 ; s43 0.409 / 0.147 / 0.788 ; s44 0.298 / 0.058 / 0.528; Δ vs comparator -0.017 / -0.033 / -0.233; Δ action gap -0.0026
- **NOT carried forward**

