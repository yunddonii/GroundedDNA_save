# T2CT SR flickr e009 — BU0TKE vs BU0, seeds 42 / 43 / 44

PRIMARY endpoint. BU0TKE − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6572 / 0.6598 / -0.0025 [-0.0098, +0.0046] ○ (n=432) | 0.6662 / 0.6709 / -0.0047 [-0.0115, +0.0021] ○ (n=432) | 0.6635 / 0.6589 / +0.0047 [-0.0018, +0.0116] ○ (n=432) | mixed |
| scene | 0.7303 / 0.7323 / -0.0020 [-0.0124, +0.0080] ○ (n=359) | 0.7539 / 0.7325 / +0.0214 [+0.0111, +0.0309] ▲ (n=359) | 0.7171 / 0.7619 / -0.0448 [-0.0553, -0.0342] ▼ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6261 / 0.6067 / +0.0194 [+0.0112, +0.0276] ▲ (n=432) | 0.6140 / 0.6295 / -0.0155 [-0.0243, -0.0062] ▼ (n=432) | 0.6161 / 0.6188 / -0.0028 [-0.0120, +0.0059] ○ (n=432) | mixed |
| slot4/scene | 0.6363 / 0.6800 / -0.0437 [-0.0565, -0.0312] ▼ (n=359) | 0.6709 / 0.6280 / +0.0429 [+0.0289, +0.0549] ▲ (n=359) | 0.5913 / 0.6538 / -0.0624 [-0.0753, -0.0488] ▼ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0623 / 0.0304 / +0.0318 [+0.0213, +0.0427] ▲ (n=432) | 0.0344 / 0.0519 / -0.0176 [-0.0278, -0.0071] ▼ (n=432) | 0.0396 / 0.0398 / -0.0002 [-0.0107, +0.0099] ○ (n=432) | mixed |
| slot4/scene | -0.0031 / 0.0530 / -0.0562 [-0.0703, -0.0424] ▼ (n=359) | 0.0218 / -0.0017 / +0.0235 [+0.0085, +0.0375] ▲ (n=359) | -0.0394 / -0.0059 / -0.0336 [-0.0470, -0.0181] ▼ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TKE / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0583 / 0.0509 (+0.0074) | 0.0540 / 0.0679 (-0.0139) | 0.0561 / 0.0540 (+0.0021) | +−+ | mixed |
| slot1/object | U1 | 0.0115 / 0.0104 (+0.0010) | 0.0117 / 0.0090 (+0.0027) | 0.0100 / 0.0091 (+0.0009) | +++ | same sign + (3/3) |
| slot1/object | precision | 0.8264 / 0.8203 (+0.0061) | 0.8128 / 0.8767 (-0.0638) | 0.8406 / 0.8475 (-0.0069) | +−− | mixed |
| slot1/object | lift | 1.7088 / 1.6962 (+0.0126) | 1.6807 / 1.8127 (-0.1320) | 1.7382 / 1.7524 (-0.0142) | +−− | mixed |
| slot1/object | supports | s42 BU0TKE S/E/J 817295/57656/1689984, BU0 817295/50709/1689984 | s43 BU0TKE S/E/J 817295/54339/1689984, BU0 817295/63341/1689984 | s44 BU0TKE S/E/J 817295/54584/1689984, BU0 817295/52116/1689984 | | |
| slot4/scene | E1 | 0.0760 / 0.0829 (-0.0069) | 0.0704 / 0.0587 (+0.0117) | 0.0737 / 0.0664 (+0.0073) | −++ | mixed |
| slot4/scene | U1 | 0.0174 / 0.0134 (+0.0040) | 0.0125 / 0.0112 (+0.0013) | 0.0282 / 0.0102 (+0.0180) | +++ | same sign + (3/3) |
| slot4/scene | precision | 0.7944 / 0.8451 (-0.0507) | 0.8330 / 0.8227 (+0.0102) | 0.6980 / 0.8516 (-0.1537) | −+− | mixed |
| slot4/scene | lift | 1.6930 / 1.8009 (-0.1080) | 1.7751 / 1.7533 (+0.0218) | 1.4874 / 1.8148 (-0.3275) | −+− | mixed |
| slot4/scene | supports | s42 BU0TKE S/E/J 534200/51093/1138389, BU0 534200/52383/1138389 | s43 BU0TKE S/E/J 534200/45147/1138389, BU0 534200/38137/1138389 | s44 BU0TKE S/E/J 534200/56432/1138389, BU0 534200/41654/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2654 / 0.2294 (+0.0361) | 0.2320 / 0.2582 (-0.0262) | 0.2264 / 0.2398 (-0.0134) | +−− | mixed |
| slot1/object | near U1 | 0.1096 / 0.1205 (-0.0109) | 0.1181 / 0.1058 (+0.0123) | 0.1040 / 0.1167 (-0.0127) | −+− | mixed |
| slot1/object | near precision | 0.6941 / 0.6407 (+0.0534) | 0.6479 / 0.6956 (-0.0477) | 0.6709 / 0.6581 (+0.0128) | +−+ | mixed |
| slot4/scene | near E1 | 0.2991 / 0.3343 (-0.0352) | 0.3072 / 0.2526 (+0.0546) | 0.2494 / 0.2984 (-0.0490) | −+− | mixed |
| slot4/scene | near U1 | 0.1124 / 0.0856 (+0.0268) | 0.0908 / 0.0932 (-0.0024) | 0.1399 / 0.0912 (+0.0487) | +−+ | mixed |
| slot4/scene | near precision | 0.7017 / 0.7753 (-0.0736) | 0.7495 / 0.7056 (+0.0439) | 0.6118 / 0.7431 (-0.1312) | −+− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_flickr_s42_e009 | True | 0.737860 | 0.737860 |
| BU0_flickr_s43_e009 | True | 0.744050 | 0.744050 |
| BU0_flickr_s44_e009 | True | 0.739249 | 0.739249 |
| BU0TKE_flickr_s42_e009 | True | 0.733056 | 0.733056 |
| BU0TKE_flickr_s43_e009 | True | 0.746513 | 0.746513 |
| BU0TKE_flickr_s44_e009 | True | 0.731557 | 0.731557 |
