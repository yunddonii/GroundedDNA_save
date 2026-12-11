# T2CT SR flickr e059 — BU0TKE vs BU0, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). BU0TKE − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6294 / 0.6365 / -0.0070 [-0.0148, +0.0008] ○ (n=432) | 0.6543 / 0.6294 / +0.0249 [+0.0181, +0.0321] ▲ (n=432) | 0.6298 / 0.6317 / -0.0019 [-0.0088, +0.0053] ○ (n=432) | mixed |
| scene | 0.7001 / 0.7173 / -0.0172 [-0.0289, -0.0054] ▼ (n=359) | 0.7100 / 0.6868 / +0.0232 [+0.0129, +0.0333] ▲ (n=359) | 0.6979 / 0.6896 / +0.0083 [-0.0020, +0.0184] ○ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6096 / 0.5926 / +0.0170 [+0.0069, +0.0271] ▲ (n=432) | 0.6016 / 0.5879 / +0.0138 [+0.0054, +0.0220] ▲ (n=432) | 0.5850 / 0.6092 / -0.0242 [-0.0326, -0.0158] ▼ (n=432) | mixed |
| slot4/scene | 0.6112 / 0.6148 / -0.0036 [-0.0163, +0.0090] ○ (n=359) | 0.5776 / 0.6031 / -0.0255 [-0.0365, -0.0136] ▼ (n=359) | 0.6002 / 0.6058 / -0.0056 [-0.0187, +0.0061] ○ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0653 / 0.0352 / +0.0301 [+0.0195, +0.0415] ▲ (n=432) | 0.0368 / 0.0342 / +0.0026 [-0.0073, +0.0127] ○ (n=432) | 0.0319 / 0.0627 / -0.0309 [-0.0400, -0.0213] ▼ (n=432) | mixed |
| slot4/scene | 0.0079 / -0.0036 / +0.0115 [-0.0030, +0.0255] ○ (n=359) | -0.0406 / 0.0103 / -0.0509 [-0.0645, -0.0379] ▼ (n=359) | -0.0048 / 0.0184 / -0.0232 [-0.0378, -0.0083] ▼ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TKE / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0483 / 0.0451 (+0.0032) | 0.0429 / 0.0445 (-0.0016) | 0.0439 / 0.0492 (-0.0053) | +−− | mixed |
| slot1/object | U1 | 0.0077 / 0.0066 (+0.0011) | 0.0065 / 0.0077 (-0.0012) | 0.0065 / 0.0069 (-0.0005) | +−− | mixed |
| slot1/object | precision | 0.8541 / 0.8650 (-0.0109) | 0.8606 / 0.8445 (+0.0161) | 0.8642 / 0.8696 (-0.0054) | −+− | mixed |
| slot1/object | lift | 1.7661 / 1.7887 (-0.0226) | 1.7795 / 1.7462 (+0.0333) | 1.7869 / 1.7981 (-0.0112) | −+− | mixed |
| slot1/object | supports | s42 BU0TKE S/E/J 817295/46193/1689984, BU0 817295/42592/1689984 | s43 BU0TKE S/E/J 817295/40740/1689984, BU0 817295/43074/1689984 | s44 BU0TKE S/E/J 817295/41474/1689984, BU0 817295/46230/1689984 | | |
| slot4/scene | E1 | 0.0596 / 0.0632 (-0.0036) | 0.0492 / 0.0565 (-0.0073) | 0.0587 / 0.0857 (-0.0271) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0178 / 0.0147 (+0.0031) | 0.0151 / 0.0234 (-0.0083) | 0.0196 / 0.0383 (-0.0187) | +−− | mixed |
| slot4/scene | precision | 0.7477 / 0.7918 (-0.0441) | 0.7426 / 0.6811 (+0.0615) | 0.7257 / 0.6645 (+0.0612) | −++ | mixed |
| slot4/scene | lift | 1.5934 / 1.6874 (-0.0940) | 1.5825 / 1.4515 (+0.1310) | 1.5465 / 1.4160 (+0.1305) | −++ | mixed |
| slot4/scene | supports | s42 BU0TKE S/E/J 534200/42589/1138389, BU0 534200/42662/1138389 | s43 BU0TKE S/E/J 534200/35397/1138389, BU0 534200/44285/1138389 | s44 BU0TKE S/E/J 534200/43185/1138389, BU0 534200/68923/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2374 / 0.2127 (+0.0247) | 0.2195 / 0.2077 (+0.0117) | 0.1969 / 0.2477 (-0.0508) | ++− | mixed |
| slot1/object | near U1 | 0.1095 / 0.1167 (-0.0073) | 0.1208 / 0.1248 (-0.0039) | 0.1256 / 0.1171 (+0.0085) | −−+ | mixed |
| slot1/object | near precision | 0.6701 / 0.6306 (+0.0395) | 0.6297 / 0.6092 (+0.0205) | 0.5949 / 0.6645 (-0.0696) | ++− | mixed |
| slot4/scene | near E1 | 0.2438 / 0.2612 (-0.0174) | 0.2236 / 0.2499 (-0.0263) | 0.2570 / 0.2848 (-0.0278) | −−− | same sign − (3/3) |
| slot4/scene | near U1 | 0.1051 / 0.1100 (-0.0049) | 0.1225 / 0.1142 (+0.0083) | 0.1189 / 0.1314 (-0.0125) | −+− | mixed |
| slot4/scene | near precision | 0.6723 / 0.6774 (-0.0051) | 0.6174 / 0.6592 (-0.0418) | 0.6566 / 0.6572 (-0.0006) | −−− | same sign − (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_flickr_s42_e059 | True | 0.709427 | 0.709427 |
| BU0_flickr_s43_e059 | True | 0.702230 | 0.702230 |
| BU0_flickr_s44_e059 | True | 0.702040 | 0.702040 |
| BU0TKE_flickr_s42_e059 | True | 0.702336 | 0.702336 |
| BU0TKE_flickr_s43_e059 | True | 0.719822 | 0.719822 |
| BU0TKE_flickr_s44_e059 | True | 0.699286 | 0.699286 |
