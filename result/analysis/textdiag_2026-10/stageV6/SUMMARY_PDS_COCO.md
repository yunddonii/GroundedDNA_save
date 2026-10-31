# Addendum PDS — COCO N44: V6c1fK64apG0PSPDTS vs V6c1fK64apG0PS_N44 (mechanism kD; tag pds)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSPDTS_N44 vs V6c1fK64apG0PS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.451 / 0.417 | 0.520 / 0.498 | 0.514 / 0.298 / 0.340 | 0.420 / 0.329 / 0.304 | 2.390 / 2.913 | +0.524 / +0.512 | +0.839 / +0.712 / -0.188 / +0.734 | +0.659 / +0.462 / +0.096 / +0.834 | 0.604 / 0.602 | 0.629 / 0.603 | 0.476 / 0.502 | 0.700 / 0.741 | 0.698 / 0.550 | 0.504 / 0.446 | — |
| 43 | 0.428 / 0.421 | 0.482 / 0.479 | 0.439 / 0.327 / 0.353 | 0.438 / 0.324 / 0.305 | 2.382 / 2.852 | +0.591 / +0.593 | +0.905 / +0.418 / +0.452 / +0.588 | +0.856 / +0.482 / -0.134 / +1.166 | 0.593 / 0.599 | 0.629 / 0.604 | 0.476 / 0.499 | 0.700 / 0.731 | 0.693 / 0.581 | 0.500 / 0.454 | — |
| 44 | 0.466 / 0.467 | 0.553 / 0.514 | 0.528 / 0.323 / 0.349 | 0.456 / 0.324 / 0.312 | 2.356 / 2.907 | +0.652 / +0.555 | +0.941 / +0.395 / +0.487 / +0.787 | +0.996 / +0.121 / +0.391 / +0.713 | 0.593 / 0.599 | 0.631 / 0.614 | 0.465 / 0.510 | 0.681 / 0.746 | 0.699 / 0.578 | 0.507 / 0.449 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.703, 0.651, 0.693]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ deployed slots per patch -0.514 (< 0): True; caption-routed +0.095 (reported)
- claim: mean Δ codon S4 +0.036 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R +0.0227 (≥ −.008) True; Δ unique -0.032 (≥ −.05) True; Δ slot cos -0.046 (≤ +.05) True; Δ R per axis +0.058 / +0.153 / +0.133 / -0.201 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 0 / 0 / 1 / 2 False; complete True
- per-seed Δ R primary / other / action / scene: s42 +0.180 / +0.250 / -0.284 / -0.100 ; s43 +0.049 / -0.064 / +0.586 / -0.578 ; s44 -0.055 / +0.274 / +0.097 / +0.073
- reported: Δ caption-routed top-1 +0.021; Δ entries +0.056 / -0.010 / +0.040; Δ slots per patch -0.514 (caption-routed +0.095); Δ codeword agreement +0.1273; Δ exclusive S4 +0.045, per axis +0.105 / +0.051 / +0.153 / -0.130
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.468 / 0.104 / 1.186 ; s43 0.421 / 0.124 / 1.236 ; s44 0.505 / 0.157 / 1.260; Δ vs comparator +0.123 / -0.005 / +0.364; Δ action gap +0.0006
- **NOT carried forward**

## Alongside (reported, not gates)

| reading | PDS − base | PDT − base | D3 − base | (PDT − base) + (D3 − base) | PDS − PDT | PDS − D3 |
|---|---|---|---|---|---|---|
| S4 | +0.0357 | +0.0068 | +0.0596 | +0.0664 | +0.0289 | -0.0239 |
| mAP | +0.0227 | +0.0226 | +0.0114 | +0.0340 | +0.0001 | +0.0114 |
| unique | -0.0315 | -0.0481 | +0.0323 | -0.0158 | +0.0166 | -0.0639 |
| cos | -0.0458 | +0.0076 | -0.1083 | -0.1007 | -0.0534 | +0.0625 |
| c2w | -0.0033 | -0.0020 | +0.0025 | +0.0005 | -0.0013 | -0.0058 |
| xS4 | +0.0445 | -0.0010 | +0.0870 | +0.0859 | +0.0456 | -0.0424 |
| k_mean | -0.5144 | -0.2469 | -0.4607 | -0.7076 | -0.2675 | -0.0537 |
| top1_D | +0.0132 | +0.0212 | +nan | +nan | -0.0080 | +nan |
| C_primary_object | +0.0581 | -0.0165 | +0.2300 | +0.2135 | +0.0746 | -0.1719 |
| C_other_object | +0.1531 | +0.1252 | +0.1803 | +0.3055 | +0.0280 | -0.0272 |
| C_action | +0.1328 | +0.1490 | -0.1958 | -0.0468 | -0.0162 | +0.3286 |
| C_scene_type | -0.2014 | -0.2306 | +0.0237 | -0.2069 | +0.0292 | -0.2252 |

Anchor recipe B0 val mAP@R 0.6356; arm mean 0.6297; arm − B0 -0.0059 (reported; role per the user's decision)

