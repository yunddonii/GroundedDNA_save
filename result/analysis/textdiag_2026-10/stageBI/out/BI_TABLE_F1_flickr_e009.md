# T2CT SR flickr e009 — BU0 vs CURB, seeds 42 / 43 / 44

PRIMARY endpoint. BU0 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6598 / 0.6723 / -0.0126 [-0.0190, -0.0055] ▼ (n=432) | 0.6709 / 0.6760 / -0.0051 [-0.0124, +0.0022] ○ (n=432) | 0.6589 / 0.6642 / -0.0054 [-0.0124, +0.0016] ○ (n=432) | mixed |
| scene | 0.7323 / 0.7129 / +0.0193 [+0.0104, +0.0291] ▲ (n=359) | 0.7325 / 0.7329 / -0.0004 [-0.0104, +0.0084] ○ (n=359) | 0.7619 / 0.7421 / +0.0198 [+0.0104, +0.0288] ▲ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6067 / 0.6318 / -0.0251 [-0.0336, -0.0162] ▼ (n=432) | 0.6295 / 0.6189 / +0.0106 [+0.0020, +0.0194] ▲ (n=432) | 0.6188 / 0.6428 / -0.0240 [-0.0325, -0.0152] ▼ (n=432) | mixed |
| slot4/scene | 0.6800 / 0.6256 / +0.0544 [+0.0397, +0.0705] ▲ (n=359) | 0.6280 / 0.6166 / +0.0114 [-0.0004, +0.0245] ○ (n=359) | 0.6538 / 0.6234 / +0.0304 [+0.0164, +0.0433] ▲ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0304 / 0.0509 / -0.0205 [-0.0307, -0.0105] ▼ (n=432) | 0.0519 / 0.0337 / +0.0182 [+0.0081, +0.0285] ▲ (n=432) | 0.0398 / 0.0704 / -0.0306 [-0.0405, -0.0208] ▼ (n=432) | mixed |
| slot4/scene | 0.0530 / 0.0041 / +0.0489 [+0.0336, +0.0658] ▲ (n=359) | -0.0017 / -0.0157 / +0.0140 [+0.0008, +0.0291] ▲ (n=359) | -0.0059 / -0.0192 / +0.0133 [-0.0039, +0.0282] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0509 / 0.0606 (-0.0097) | 0.0679 / 0.0625 (+0.0054) | 0.0540 / 0.0656 (-0.0116) | −+− | mixed |
| slot1/object | U1 | 0.0104 / 0.0072 (+0.0032) | 0.0090 / 0.0125 (-0.0036) | 0.0091 / 0.0073 (+0.0018) | +−+ | mixed |
| slot1/object | precision | 0.8203 / 0.8873 (-0.0670) | 0.8767 / 0.8238 (+0.0528) | 0.8475 / 0.8941 (-0.0466) | −+− | mixed |
| slot1/object | lift | 1.6962 / 1.8347 (-0.1385) | 1.8127 / 1.7035 (+0.1092) | 1.7524 / 1.8489 (-0.0964) | −+− | mixed |
| slot1/object | supports | s42 BU0 S/E/J 817295/50709/1689984, CURB 817295/55854/1689984 | s43 BU0 S/E/J 817295/63341/1689984, CURB 817295/61996/1689984 | s44 BU0 S/E/J 817295/52116/1689984, CURB 817295/59983/1689984 | | |
| slot4/scene | E1 | 0.0829 / 0.0591 (+0.0238) | 0.0587 / 0.0560 (+0.0028) | 0.0664 / 0.0735 (-0.0070) | ++− | mixed |
| slot4/scene | U1 | 0.0134 / 0.0101 (+0.0033) | 0.0112 / 0.0099 (+0.0013) | 0.0102 / 0.0146 (-0.0044) | ++− | mixed |
| slot4/scene | precision | 0.8451 / 0.8374 (+0.0077) | 0.8227 / 0.8328 (-0.0100) | 0.8516 / 0.8161 (+0.0356) | +−+ | mixed |
| slot4/scene | lift | 1.8009 / 1.7845 (+0.0164) | 1.7533 / 1.7747 (-0.0214) | 1.8148 / 1.7390 (+0.0758) | +−+ | mixed |
| slot4/scene | supports | s42 BU0 S/E/J 534200/52383/1138389, CURB 534200/37699/1138389 | s43 BU0 S/E/J 534200/38137/1138389, CURB 534200/35900/1138389 | s44 BU0 S/E/J 534200/41654/1138389, CURB 534200/48082/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2294 / 0.2419 (-0.0126) | 0.2582 / 0.2464 (+0.0118) | 0.2398 / 0.2777 (-0.0380) | −+− | mixed |
| slot1/object | near U1 | 0.1205 / 0.0948 (+0.0256) | 0.1058 / 0.1069 (-0.0011) | 0.1167 / 0.0999 (+0.0168) | +−+ | mixed |
| slot1/object | near precision | 0.6407 / 0.7050 (-0.0643) | 0.6956 / 0.6834 (+0.0122) | 0.6581 / 0.7226 (-0.0645) | −+− | mixed |
| slot4/scene | near E1 | 0.3343 / 0.2606 (+0.0737) | 0.2526 / 0.2449 (+0.0077) | 0.2984 / 0.2798 (+0.0186) | +++ | same sign + (3/3) |
| slot4/scene | near U1 | 0.0856 / 0.0970 (-0.0114) | 0.0932 / 0.1048 (-0.0116) | 0.0912 / 0.1015 (-0.0103) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7753 / 0.7036 (+0.0717) | 0.7056 / 0.6738 (+0.0318) | 0.7431 / 0.7090 (+0.0341) | +++ | same sign + (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_flickr_s42_e009 | True | 0.742480 | 0.742480 |
| CURB_flickr_s43_e009 | True | 0.739888 | 0.739888 |
| CURB_flickr_s44_e009 | True | 0.732302 | 0.732302 |
| BU0_flickr_s42_e009 | True | 0.737860 | 0.737860 |
| BU0_flickr_s43_e009 | True | 0.744050 | 0.744050 |
| BU0_flickr_s44_e009 | True | 0.739249 | 0.739249 |
