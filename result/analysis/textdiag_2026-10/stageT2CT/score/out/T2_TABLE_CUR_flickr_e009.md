# T2CT SR flickr e009 — CURT2 vs CURB, seeds 42 / 43 / 44

PRIMARY endpoint. CURT2 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6799 / 0.6723 / +0.0076 [+0.0017, +0.0139] ▲ (n=432) | 0.6764 / 0.6760 / +0.0004 [-0.0060, +0.0070] ○ (n=432) | 0.6681 / 0.6642 / +0.0038 [-0.0030, +0.0105] ○ (n=432) | mixed |
| scene | 0.7324 / 0.7129 / +0.0194 [+0.0106, +0.0292] ▲ (n=359) | 0.7541 / 0.7329 / +0.0213 [+0.0122, +0.0311] ▲ (n=359) | 0.7176 / 0.7421 / -0.0245 [-0.0343, -0.0150] ▼ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6109 / 0.6318 / -0.0209 [-0.0301, -0.0111] ▼ (n=432) | 0.6245 / 0.6189 / +0.0056 [-0.0037, +0.0151] ○ (n=432) | 0.6405 / 0.6428 / -0.0023 [-0.0125, +0.0082] ○ (n=432) | mixed |
| slot4/scene | 0.6242 / 0.6256 / -0.0014 [-0.0133, +0.0121] ○ (n=359) | 0.6212 / 0.6166 / +0.0046 [-0.0078, +0.0171] ○ (n=359) | 0.5929 / 0.6234 / -0.0305 [-0.0439, -0.0170] ▼ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0258 / 0.0509 / -0.0251 [-0.0362, -0.0142] ▼ (n=432) | 0.0464 / 0.0337 / +0.0127 [+0.0019, +0.0230] ▲ (n=432) | 0.0721 / 0.0704 / +0.0017 [-0.0096, +0.0134] ○ (n=432) | mixed |
| slot4/scene | -0.0071 / 0.0041 / -0.0112 [-0.0256, +0.0045] ○ (n=359) | -0.0253 / -0.0157 / -0.0095 [-0.0245, +0.0054] ○ (n=359) | -0.0399 / -0.0192 / -0.0207 [-0.0371, -0.0054] ▼ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CURT2 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0484 / 0.0606 (-0.0122) | 0.0535 / 0.0625 (-0.0090) | 0.0606 / 0.0656 (-0.0051) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0068 / 0.0072 (-0.0004) | 0.0060 / 0.0125 (-0.0065) | 0.0069 / 0.0073 (-0.0003) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.8699 / 0.8873 (-0.0173) | 0.8925 / 0.8238 (+0.0686) | 0.8911 / 0.8941 (-0.0031) | −+− | mixed |
| slot1/object | lift | 1.7988 / 1.8347 (-0.0359) | 1.8454 / 1.7035 (+0.1419) | 1.8426 / 1.8489 (-0.0063) | −+− | mixed |
| slot1/object | supports | s42 CURT2 S/E/J 817295/45484/1689984, CURB 817295/55854/1689984 | s43 CURT2 S/E/J 817295/49031/1689984, CURB 817295/61996/1689984 | s44 CURT2 S/E/J 817295/55547/1689984, CURB 817295/59983/1689984 | | |
| slot4/scene | E1 | 0.0523 / 0.0591 (-0.0068) | 0.0761 / 0.0560 (+0.0201) | 0.0585 / 0.0735 (-0.0150) | −+− | mixed |
| slot4/scene | U1 | 0.0075 / 0.0101 (-0.0027) | 0.0212 / 0.0099 (+0.0113) | 0.0185 / 0.0146 (+0.0038) | −++ | mixed |
| slot4/scene | precision | 0.8610 / 0.8374 (+0.0236) | 0.7601 / 0.8328 (-0.0726) | 0.7369 / 0.8161 (-0.0792) | +−− | mixed |
| slot4/scene | lift | 1.8347 / 1.7845 (+0.0502) | 1.6199 / 1.7747 (-0.1548) | 1.5704 / 1.7390 (-0.1687) | +−− | mixed |
| slot4/scene | supports | s42 CURT2 S/E/J 534200/32432/1138389, CURB 534200/37699/1138389 | s43 CURT2 S/E/J 534200/53478/1138389, CURB 534200/35900/1138389 | s44 CURT2 S/E/J 534200/42400/1138389, CURB 534200/48082/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2248 / 0.2419 (-0.0171) | 0.2611 / 0.2464 (+0.0147) | 0.2572 / 0.2777 (-0.0205) | −+− | mixed |
| slot1/object | near U1 | 0.1192 / 0.0948 (+0.0244) | 0.1138 / 0.1069 (+0.0070) | 0.0900 / 0.0999 (-0.0098) | ++− | mixed |
| slot1/object | near precision | 0.6385 / 0.7050 (-0.0665) | 0.6824 / 0.6834 (-0.0011) | 0.7279 / 0.7226 (+0.0053) | −−+ | mixed |
| slot4/scene | near E1 | 0.2594 / 0.2606 (-0.0012) | 0.2817 / 0.2449 (+0.0368) | 0.2605 / 0.2798 (-0.0193) | −+− | mixed |
| slot4/scene | near U1 | 0.0969 / 0.0970 (-0.0001) | 0.1311 / 0.1048 (+0.0263) | 0.1225 / 0.1015 (+0.0210) | −++ | mixed |
| slot4/scene | near precision | 0.7029 / 0.7036 (-0.0007) | 0.6552 / 0.6738 (-0.0187) | 0.6528 / 0.7090 (-0.0562) | −−− | same sign − (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_flickr_s42_e009 | True | 0.742480 | 0.742480 |
| CURB_flickr_s43_e009 | True | 0.739888 | 0.739888 |
| CURB_flickr_s44_e009 | True | 0.732302 | 0.732302 |
| CURT2_flickr_s42_e009 | True | 0.748790 | 0.748790 |
| CURT2_flickr_s43_e009 | True | 0.753008 | 0.753008 |
| CURT2_flickr_s44_e009 | True | 0.724183 | 0.724183 |
| CTRLCUR_flickr_s42_e009 | True | 0.742480 | 0.742480 |
