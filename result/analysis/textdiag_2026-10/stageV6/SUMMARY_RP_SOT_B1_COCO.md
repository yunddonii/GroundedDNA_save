# Addendum PDS — COCO N44: V6c1fK64apG0PSSOT vs V6c1fK64apG0PS_N44 (mechanism kD; tag rp_sot_b1)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSSOT_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.393 / 0.417 | 0.443 / 0.498 | 0.394 / 0.308 / 0.282 | 0.420 / 0.329 / 0.304 | 2.881 / 2.913 | +0.597 / +0.512 | +1.075 / +0.917 / -0.366 / +0.762 | +0.659 / +0.462 / +0.096 / +0.834 | 0.601 / 0.602 | 0.619 / 0.603 | 0.528 / 0.502 | 0.652 / 0.741 | 0.533 / 0.550 | 0.421 / 0.446 | — |
| 43 | 0.366 / 0.421 | 0.413 / 0.479 | 0.378 / 0.292 / 0.286 | 0.438 / 0.324 / 0.305 | 2.892 / 2.852 | +0.671 / +0.593 | +1.029 / +0.553 / +0.020 / +1.081 | +0.856 / +0.482 / -0.134 / +1.166 | 0.593 / 0.599 | 0.625 / 0.604 | 0.522 / 0.499 | 0.654 / 0.731 | 0.513 / 0.581 | 0.416 / 0.454 | — |
| 44 | 0.367 / 0.467 | 0.412 / 0.514 | 0.365 / 0.310 / 0.285 | 0.456 / 0.324 / 0.312 | 2.882 / 2.907 | +0.673 / +0.555 | +0.908 / +0.952 / +0.038 / +0.795 | +0.996 / +0.121 / +0.391 / +0.713 | 0.599 / 0.599 | 0.617 / 0.614 | 0.544 / 0.510 | 0.652 / 0.746 | 0.513 / 0.578 | 0.417 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.923, 0.781, 0.955]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed slots per patch -0.005 (< 0): True; caption-routed +0.045 (reported)
- claim: mean Δ codon S4 +0.094 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0135 (≥ −.008) True; Δ unique +0.028 (≥ −.05) True; Δ slot cos -0.086 (≤ +.05) True; Δ R per axis +0.167 / +0.452 / -0.220 / -0.025 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 0 / 0 / 2 / 0 False; complete True
- per-seed Δ R primary / other / action / scene: s42 +0.417 / +0.455 / -0.462 / -0.072 ; s43 +0.173 / +0.071 / +0.154 / -0.084 ; s44 -0.088 / +0.831 / -0.353 / +0.081
- reported: Δ caption-routed top-1 -0.074; Δ entries -0.059 / -0.022 / -0.022; Δ slots per patch -0.005 (caption-routed +0.045); Δ codeword agreement -0.0497; Δ exclusive S4 +0.164, per axis +0.161 / +0.554 / -0.092 / +0.031
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.134 / 0.079 / 0.305 ; s43 0.136 / 0.055 / 0.324 ; s44 0.123 / 0.074 / 0.404; Δ vs comparator -0.211 / -0.065 / -0.519; Δ action gap -0.0032
- **NOT carried forward**

