# Addendum PDF (reported) — FLICKR25K N9: base + PDT vs the v6 recipe (tag pdf)

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. Items of addendum PDN computed for Flickr (addendum PDF, reported only).

## N9 (V6fK64apG0PSPDT_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.765 / 0.653 | 0.826 → 0.871 / 0.723 → 0.871 | 0.489 / 0.440 | — | +0.348 / +0.481 | +0.505 / +0.204 / +0.303 / +0.379 | +0.834 / +0.296 / +0.300 / +0.494 | 0.758 / 0.754 | 0.583 / 0.558 |
| 43 | 0.777 / 0.686 | 0.842 → 0.880 / 0.732 → 0.844 | 0.478 / 0.448 | — | +0.439 / +0.459 | +0.864 / +0.283 / +0.052 / +0.556 | +0.580 / +0.228 / +0.458 / +0.571 | 0.739 / 0.751 | 0.548 / 0.591 |
| 44 | 0.765 / 0.683 | 0.824 → 0.867 / 0.733 → 0.852 | 0.481 / 0.437 | — | +0.541 / +0.562 | +0.902 / +0.316 / +0.529 / +0.417 | +0.819 / +0.412 / +0.492 / +0.526 | 0.749 / 0.739 | 0.565 / 0.574 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [0.715, 0.881, 1.025]; P3 {42: True, 43: True, 44: True} → hold

## Rule (flickr25k, N9)

- mechanism: mean Δ train/deploy codeword agreement +0.0948 (> 0): True
- claim: mean Δ codon S4 -0.058 (≥ 0): False; P1 + P2 + P3 (N9): True
- guards: Δ mAP@R +0.0008 (≥ −.008) True; Δ unique -0.009 (≥ −.05) True; Δ slot cos +0.017 (≤ +.05) True; Δ R per axis +0.013 / -0.044 / -0.122 / -0.080 (rule (b): fails if >= 2 of 3 seeds < −0.050; seeds below per axis 1 / 2 / 1 / 2 False; complete True
- per-seed Δ R primary / condition / action / scene: -0.329 / -0.093 / +0.004 / -0.115 ; +0.284 / +0.055 / -0.405 / -0.016 ; +0.084 / -0.095 / +0.036 / -0.109
- anchor recipe B0 val mAP@R 0.7479; arm mean 0.7487; arm − B0 +0.0008 (reported; role per the user's decision)
- **NOT carried forward**

