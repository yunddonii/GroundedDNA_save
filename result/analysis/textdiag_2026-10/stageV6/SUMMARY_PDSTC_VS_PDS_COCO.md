# Addendum PDS(TC) — COCO N44: V6c1fK64apG0PSPDTSTC vs V6c1fK64apG0PSPDTS_N44 (mechanism c2w; tag pdstc_vs_pds)

Paired by seed with the comparator; deployed codes, codon level; T = 0.18; n = 3, descriptive, no test. Rule fixed in addendum PDS (= addendum SOT rule, axis guard rule (b)).

## V6c1fK64apG0PSPDTSTC_N44 vs V6c1fK64apG0PSPDTS_N44

| seed | deployed top-1 arm / comp | caption-routed top-1 arm / comp | deployed entry primary→1 / other→2 / bg→4, arm | same, comp | slots/patch arm / comp | S4 arm / comp | R primary / other / action / scene, arm | same, comp | Code-to-Word AP arm / comp | mAP@R arm / comp | unique arm / comp | slot cos arm / comp | codeword agreement arm / comp | plan agree arm / comp | t↔v loss (last epoch) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.403 / 0.451 | 0.483 / 0.520 | 0.475 / 0.268 / 0.355 | 0.514 / 0.298 / 0.340 | 2.376 / 2.390 | +0.568 / +0.524 | +0.701 / +0.216 / +0.820 / +0.537 | +0.839 / +0.712 / -0.188 / +0.734 | 0.588 / 0.604 | 0.618 / 0.629 | 0.471 / 0.476 | 0.699 / 0.700 | 0.724 / 0.698 | 0.515 / 0.504 | — |
| 43 | 0.472 / 0.428 | 0.505 / 0.482 | 0.501 / 0.324 / 0.328 | 0.439 / 0.327 / 0.353 | 2.410 / 2.382 | +0.643 / +0.591 | +0.803 / +0.662 / +0.319 / +0.786 | +0.905 / +0.418 / +0.452 / +0.588 | 0.598 / 0.593 | 0.623 / 0.629 | 0.475 / 0.476 | 0.697 / 0.700 | 0.715 / 0.693 | 0.507 / 0.500 | — |
| 44 | 0.463 / 0.466 | 0.524 / 0.553 | 0.513 / 0.327 / 0.338 | 0.528 / 0.323 / 0.349 | 2.422 / 2.356 | +0.566 / +0.652 | +0.863 / +0.480 / +0.038 / +0.884 | +0.941 / +0.395 / +0.487 / +0.787 | 0.600 / 0.593 | 0.620 / 0.631 | 0.479 / 0.465 | 0.698 / 0.681 | 0.713 / 0.699 | 0.513 / 0.507 | — |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.386, 0.722, 0.696]; P3 {42: True, 43: True, 44: True} → hold
- mechanism: mean Δ Code-to-Word AP -0.001 (> 0): False; per axis +0.004 / -0.005 / -0.004 / +0.000; Δ deployed top-1 -0.002 (reported)
- claim: mean Δ codon S4 +0.003 (≥ 0): True; P1 + P2 + P3: True
- guards: Δ mAP@R -0.0097 (≥ −.008) False; Δ unique +0.003 (≥ −.05) True; Δ slot cos +0.004 (≤ +.05) True; Δ R per axis -0.106 / -0.056 / +0.142 / +0.033 (rule (b): fails if >= 2 of 3 seeds < −0.090; seeds below per axis 2 / 1 / 2 / 1 False; complete True
- per-seed Δ R primary / other / action / scene: s42 -0.137 / -0.496 / +1.008 / -0.197 ; s43 -0.102 / +0.244 / -0.133 / +0.198 ; s44 -0.078 / +0.085 / -0.449 / +0.097
- reported: Δ caption-routed top-1 -0.014; Δ entries +0.003 / -0.009 / -0.007; Δ slots per patch +0.027 (caption-routed +0.069); Δ codeword agreement +0.0205; Δ exclusive S4 +0.009, per axis -0.134 / +0.018 / +0.120 / +0.033
- Slot CLIPScore (deployment; reported only) object / other / scene, arm: s42 0.446 / 0.066 / 1.239 ; s43 0.469 / 0.128 / 1.076 ; s44 0.457 / 0.133 / 1.204; Δ vs comparator -0.007 / -0.020 / -0.055; Δ action gap -0.0007
- **NOT carried forward**

