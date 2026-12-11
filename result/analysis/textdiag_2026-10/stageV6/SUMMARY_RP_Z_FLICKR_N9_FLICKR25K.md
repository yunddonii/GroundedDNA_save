# Addendum PDF (reported) — FLICKR25K N9: base + S vs the v6 recipe (tag rp_z_flickr_n9)

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. Items of addendum PDN computed for Flickr (addendum PDF, reported only).

## N9 (V6fK64apG0PSS_N9 vs V6fK64apG0PS_N9)

| seed | train/deploy codeword agreement arm / base | slot cos train → deploy, arm / base | plan agree arm / base | kept frac (last epoch) | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.637 / 0.653 | 0.723 → 0.799 / 0.723 → 0.871 | 0.425 / 0.440 | 0.498 | +0.540 / +0.481 | +0.926 / +0.296 / +0.357 / +0.581 | +0.834 / +0.296 / +0.300 / +0.494 | 0.756 / 0.754 | 0.600 / 0.558 |
| 43 | 0.655 / 0.686 | 0.732 → 0.784 / 0.732 → 0.844 | 0.434 / 0.448 | 0.498 | +0.523 / +0.459 | +0.724 / +0.219 / +0.472 / +0.677 | +0.580 / +0.228 / +0.458 / +0.571 | 0.749 / 0.751 | 0.621 / 0.591 |
| 44 | 0.663 / 0.683 | 0.733 → 0.777 / 0.733 → 0.852 | 0.425 / 0.437 | 0.498 | +0.580 / +0.562 | +0.830 / +0.391 / +0.543 / +0.554 | +0.819 / +0.412 / +0.492 / +0.526 | 0.744 / 0.739 | 0.607 / 0.574 |

- P1 {42: True, 43: True, 44: True}; P2 Δ vs OFF [1.136, 0.741, 0.953]; P3 {42: True, 43: True, 44: True} → hold

## Rule (flickr25k, N9)

- mechanism: mean Δ train/deploy codeword agreement -0.0220 (> 0): False
- claim: mean Δ codon S4 +0.047 (≥ 0): True; P1 + P2 + P3 (N9): True
- guards: Δ mAP@R +0.0019 (≥ −.008) True; Δ unique +0.035 (≥ −.05) True; Δ slot cos -0.069 (≤ +.05) True; Δ R per axis +0.083 / -0.010 / +0.041 / +0.074 (≥ −0.050) True; complete True
- per-seed Δ R primary / condition / action / scene: +0.092 / +0.000 / +0.058 / +0.087 ; +0.144 / -0.009 / +0.015 / +0.105 ; +0.012 / -0.021 / +0.051 / +0.028
- anchor recipe B0 val mAP@R 0.7479; arm mean 0.7498; arm − B0 +0.0019 (reported; role per the user's decision)
- **NOT carried forward**

