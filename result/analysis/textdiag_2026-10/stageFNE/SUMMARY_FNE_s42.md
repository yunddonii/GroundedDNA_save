# FNE-LEO — local lexical-element-overlap negative exclusion vs the working parent (seed 42 screen)

CURRENT + one change: in the per-slot pre-VQ instance NT-Xent of the LOCAL slots, in-batch negatives whose axis caption shares a filtered
lexical element (A3 v6 rules, fitted on all own opt-train rows, max_df .20) are removed from the denominator (both views, symmetric).
Positive, global slot, dynamic tau, normalization and every other component unchanged; no attraction term. Action = action-caption
content-word overlap (can be a shared object noun), not verified same action. Readings: validation queries -> full opt_train DB, final
BIOG, existing scorers (default path); paired with the existing CURRENT seed-42 outputs. Guard pass = screen eligibility, not adoption.

## coco_T10W15

| reading | CURRENT -> FNE-LEO |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.6050 (Δ -0.0211) |
| U/N tuple / RAW / BIOG | 0.5104 / 0.4703 / 0.4637 -> 0.5579 / 0.4933 / 0.4809 (BIOG Δ +0.0172) |
| pair collision (BIOG) | 1.466e-03 -> 1.742e-03 |
| singleton fraction / largest bucket | 0.351 / 105 -> 0.368 / 114 |
| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | 9.936e-05 / 4.390e-02 / 6.438e-05 [59381 colliding pairs] -> 1.253e-04 / 4.660e-02 / 8.117e-05 [70544 colliding pairs] |
| S4 | 0.5936 -> 0.5549 (Δ -0.0387) |
| own lift per axis (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 -> 6.003 / 2.910 / 5.613 / 6.276 (rel -2.5% / -42.2% / +51.4% / +21.0%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.557 / 0.628 / 0.545 / 0.612 (Δ +0.0008 / -0.0299 / -0.0352 / +0.0280) |
| near P(share given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.074 / 0.034 / 0.019 / 0.154 (rel -3.2% / -5.6% / -41.6% / +15.2%) |
| validity / length | 1.0 / 15 |
| last-epoch exclusion: masked share of negatives / min retained per anchor / all-masked anchors | primary 0.039 / 86 / 0; slot 2 0.023 / 100 / 0; action 0.017 / 100 / 0; scene 0.078 / 80 / 0 |
| last-epoch local loss masked vs unmasked (same batches; descriptive, not a benefit) | primary 2.400 vs 2.581; slot 2 2.444 vs 2.589; action 2.471 vs 2.570; scene 2.290 vs 2.635 |
| fne_stats fields | recorded: calls, anchors, neg_total, neg_masked, masked_share, min_retained, all_masked_anchors, loss_masked_mean, loss_unmasked_mean; NOT recorded: empty-element anchor counts, mean positive probability (promised in B2, not saved by fne_core; no rerun); epochs 0..44 at 140 calls per axis checked; cell rc 0 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up AND pair down): no

## nus_base

| reading | CURRENT -> FNE-LEO |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6806 (Δ -0.0122) |
| U/N tuple / RAW / BIOG | 0.6213 / 0.5658 / 0.5484 -> 0.7562 / 0.6460 / 0.6274 (BIOG Δ +0.0790) |
| pair collision (BIOG) | 1.335e-03 -> 1.022e-03 |
| singleton fraction / largest bucket | 0.435 / 212 -> 0.510 / 225 |
| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | 1.993e-04 / 7.912e-02 / 1.056e-04 [59602 colliding pairs] -> 1.611e-04 / 8.358e-02 / 8.540e-05 [45620 colliding pairs] |
| S4 | 0.7002 -> 0.9803 (Δ +0.2801) |
| own lift per axis (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 -> 9.716 / 3.799 / 8.672 / 6.496 (rel +50.8% / +14.8% / +8.7% / +28.1%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.445 / 0.746 / 0.638 / 0.541 (Δ +0.0200 / -0.0018 / -0.0049 / +0.0278) |
| near P(share given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.052 / 0.200 / 0.014 / 0.152 (rel +3.0% / -20.2% / -47.6% / +4.4%) |
| validity / length | 1.0 / 15 |
| last-epoch exclusion: masked share of negatives / min retained per anchor / all-masked anchors | primary 0.022 / 102 / 0; slot 2 0.138 / 72 / 0; action 0.024 / 98 / 0; scene 0.096 / 70 / 0 |
| last-epoch local loss masked vs unmasked (same batches; descriptive, not a benefit) | primary 2.541 vs 2.638; slot 2 2.151 vs 2.868; action 2.525 vs 2.669; scene 2.330 vs 2.743 |
| fne_stats fields | recorded: calls, anchors, neg_total, neg_masked, masked_share, min_retained, all_masked_anchors, loss_masked_mean, loss_unmasked_mean; NOT recorded: empty-element anchor counts, mean positive probability (promised in B2, not saved by fne_core; no rerun); epochs 0..9 at 147 calls per axis checked; cell rc 0 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✓; decoding AP delta >= -.005 every axis ✓; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up AND pair down): yes

## flickr25k_base

| reading | CURRENT -> FNE-LEO |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7477 (Δ +0.0052) |
| U/N tuple / RAW / BIOG | 0.6333 / 0.5576 / 0.5364 -> 0.6844 / 0.5947 / 0.5811 (BIOG Δ +0.0447) |
| pair collision (BIOG) | 1.959e-03 -> 1.364e-03 |
| singleton fraction / largest bucket | 0.428 / 72 -> 0.469 / 67 |
| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | 1.503e-04 / 3.520e-02 / 6.895e-05 [19828 colliding pairs] -> 1.113e-04 / 3.745e-02 / 5.107e-05 [13804 colliding pairs] |
| S4 | 0.4470 -> 0.6301 (Δ +0.1831) |
| own lift per axis (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 -> 6.000 / 2.907 / 5.461 / 3.672 (rel +0.9% / +28.8% / +20.4% / +4.5%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.404 / 0.734 / 0.547 / 0.543 (Δ -0.0040 / +0.0536 / +0.0121 / +0.0002) |
| near P(share given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.062 / 0.142 / 0.029 / 0.063 (rel +18.0% / +11.3% / -7.1% / +2.5%) |
| validity / length | 1.0 / 15 |
| last-epoch exclusion: masked share of negatives / min retained per anchor / all-masked anchors | primary 0.029 / 94 / 0; slot 2 0.083 / 90 / 0; action 0.019 / 108 / 0; scene 0.040 / 96 / 0 |
| last-epoch local loss masked vs unmasked (same batches; descriptive, not a benefit) | primary 2.571 vs 2.676; slot 2 2.410 vs 2.733; action 2.611 vs 2.658; scene 2.586 vs 2.678 |
| fne_stats fields | recorded: calls, anchors, neg_total, neg_masked, masked_share, min_retained, all_masked_anchors, loss_masked_mean, loss_unmasked_mean; NOT recorded: empty-element anchor counts, mean positive probability (promised in B2, not saved by fne_core; no rerun); epochs 0..9 at 70 calls per axis checked; cell rc 0 |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✓; decoding AP delta >= -.005 every axis ✓; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up AND pair down): yes

Seed-42 screen: FAIL (0 / 3 datasets pass) -> not a common-model candidate

Limits: lexical proxy (not semantic equivalence; does not certify that both crops keep the element); the semantic endpoints use the
same vocabulary (opt-train fitting, held-out evaluation: generalization within the lexical target, not independent visual truth or
unseen-combination generalization); selection vs fewer negatives is not isolated (no random control); the text-DNA term's false
negatives and augmentation mismatch are untouched; one seed, no significance. Lower masked training loss is not a benefit.
