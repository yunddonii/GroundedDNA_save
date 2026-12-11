# T2-V1 — first forward clean instead of aug0, vs CURRENT (seed 42 screen)

CURRENT + one input change: (aug0, aug1) -> (clean, aug1). The first forward's packed tokens and global come from the clean cache. Reader, codebook, loss forms and weights, sampler,
batch, EMA forward count, horizon and eval path unchanged. Changed with it: the first-forward router and plan, the text losses that read it, half of the EMA writes, and the agreement with deployment input.
So no single cause can be named from this result. Aug1's caption routing and the positive pair remain. Readings: validation queries -> full opt_train DB, final BIOG, existing scorers,
paired with the existing CURRENT seed-42 outputs. Decoding AP of both arms: PYTHONHASHSEED = 0 on the decoder only. A fixed hash gives reproducibility; AP stays tie-order dependent.

## coco_T10W15

| reading | CURRENT -> V1 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.6100 (Δ -0.0160) |
| U/N tuple / RAW / BIOG | 0.5104 / 0.4703 / 0.4637 -> 0.5067 / 0.4730 / 0.4646 (BIOG Δ +0.0009) |
| pair collision (BIOG) | 1.466e-03 -> 1.614e-03 (Δ +1.47e-04) |
| singleton fraction / largest bucket | 0.351 / 105 -> 0.357 / 100 |
| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | 9.936e-05 / 4.390e-02 / 6.438e-05 [59381 colliding pairs] -> 8.259e-05 / 3.316e-02 / 5.351e-05 [65343 colliding pairs] |
| S4 | 0.5936 -> 0.5568 (Δ -0.0368) |
| own lift per axis (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 -> 6.253 / 3.345 / 4.435 / 5.719 (rel +1.6% / -33.6% / +19.6% / +10.3%) |
| codon-only decoding AP per axis, hash 0 | 0.556 / 0.658 / 0.580 / 0.584 -> 0.578 / 0.651 / 0.582 / 0.613 (Δ +0.0225 / -0.0072 / +0.0024 / +0.0294) |
| CURRENT decoding AP, stored vs hash 0 (provenance) | 0.556 / 0.658 / 0.580 / 0.584 vs 0.556 / 0.658 / 0.580 / 0.584 |
| near P(share given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.066 / 0.024 / 0.026 / 0.140 (rel -14.0% / -31.4% / -18.0% / +4.5%) |
| validity / length | 1.0 / 15 |

screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL
advance conditions: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible

## nus_base

| reading | CURRENT -> V1 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6723 (Δ -0.0205) |
| U/N tuple / RAW / BIOG | 0.6213 / 0.5658 / 0.5484 -> 0.6127 / 0.5619 / 0.5497 (BIOG Δ +0.0014) |
| pair collision (BIOG) | 1.335e-03 -> 1.083e-03 (Δ -2.52e-04) |
| singleton fraction / largest bucket | 0.435 / 212 -> 0.435 / 116 |
| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | 1.993e-04 / 7.912e-02 / 1.056e-04 [59602 colliding pairs] -> 2.088e-04 / 1.022e-01 / 1.106e-04 [48360 colliding pairs] |
| S4 | 0.7002 -> 0.6427 (Δ -0.0575) |
| own lift per axis (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 -> 7.533 / 3.132 / 6.026 / 5.225 (rel +16.9% / -5.3% / -24.5% / +3.0%) |
| codon-only decoding AP per axis, hash 0 | 0.425 / 0.748 / 0.643 / 0.513 -> 0.445 / 0.754 / 0.626 / 0.537 (Δ +0.0194 / +0.0067 / -0.0167 / +0.0236) |
| CURRENT decoding AP, stored vs hash 0 (provenance) | 0.425 / 0.748 / 0.643 / 0.513 vs 0.425 / 0.748 / 0.643 / 0.513 |
| near P(share given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.060 / 0.242 / 0.052 / 0.130 (rel +18.5% / -3.7% / +95.7% / -10.9%) |
| validity / length | 1.0 / 15 |

screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL
advance conditions: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible

## flickr25k_base

| reading | CURRENT -> V1 |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7444 (Δ +0.0019) |
| U/N tuple / RAW / BIOG | 0.6333 / 0.5576 / 0.5364 -> 0.6396 / 0.5569 / 0.5451 (BIOG Δ +0.0087) |
| pair collision (BIOG) | 1.959e-03 -> 1.728e-03 (Δ -2.31e-04) |
| singleton fraction / largest bucket | 0.428 / 72 -> 0.427 / 57 |
| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | 1.503e-04 / 3.520e-02 / 6.895e-05 [19828 colliding pairs] -> 1.656e-04 / 4.396e-02 / 7.597e-05 [17494 colliding pairs] |
| S4 | 0.4470 -> 0.4834 (Δ +0.0364) |
| own lift per axis (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 -> 5.953 / 2.893 / 5.062 / 3.186 (rel +0.2% / +28.2% / +11.6% / -9.3%) |
| codon-only decoding AP per axis, hash 0 | 0.408 / 0.680 / 0.535 / 0.543 -> 0.415 / 0.710 / 0.546 / 0.519 (Δ +0.0063 / +0.0302 / +0.0113 / -0.0235) |
| CURRENT decoding AP, stored vs hash 0 (provenance) | 0.408 / 0.680 / 0.535 / 0.543 vs 0.408 / 0.680 / 0.535 / 0.543 |
| near P(share given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.070 / 0.162 / 0.029 / 0.073 (rel +32.8% / +26.8% / -5.5% / +19.8%) |
| validity / length | 1.0 / 15 |

screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL
advance conditions: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible

Seed-42 screen: 0 / 3 datasets pass the screen; advance-eligible on 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this input setting missed the guards. It does not reject the augmentation hypothesis; aug1 positives and the EMA path may still matter. A pass does not isolate a cause.
Nothing starts automatically from this result: no extra seed, V2 / V3, FNE, combination or grid.
