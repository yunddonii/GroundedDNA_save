# T2CT SR flickr e009 — BU0TW vs BU0, seeds 42 / 43 / 44

PRIMARY endpoint. BU0TW − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6514 / 0.6598 / -0.0084 [-0.0144, -0.0014] ▼ (n=432) | 0.6647 / 0.6709 / -0.0062 [-0.0130, -0.0000] ▼ (n=432) | 0.6606 / 0.6589 / +0.0017 [-0.0057, +0.0091] ○ (n=432) | mixed |
| scene | 0.7454 / 0.7323 / +0.0131 [+0.0017, +0.0236] ▲ (n=359) | 0.7341 / 0.7325 / +0.0016 [-0.0070, +0.0102] ○ (n=359) | 0.7383 / 0.7619 / -0.0236 [-0.0331, -0.0140] ▼ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6302 / 0.6067 / +0.0235 [+0.0141, +0.0334] ▲ (n=432) | 0.6238 / 0.6295 / -0.0057 [-0.0156, +0.0032] ○ (n=432) | 0.6308 / 0.6188 / +0.0120 [+0.0013, +0.0219] ▲ (n=432) | mixed |
| slot4/scene | 0.6579 / 0.6800 / -0.0221 [-0.0358, -0.0084] ▼ (n=359) | 0.6526 / 0.6280 / +0.0246 [+0.0138, +0.0338] ▲ (n=359) | 0.6248 / 0.6538 / -0.0290 [-0.0414, -0.0165] ▼ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0584 / 0.0304 / +0.0280 [+0.0172, +0.0393] ▲ (n=432) | 0.0489 / 0.0519 / -0.0030 [-0.0136, +0.0070] ○ (n=432) | 0.0623 / 0.0398 / +0.0226 [+0.0107, +0.0337] ▲ (n=432) | mixed |
| slot4/scene | 0.0113 / 0.0530 / -0.0417 [-0.0562, -0.0274] ▼ (n=359) | 0.0175 / -0.0017 / +0.0192 [+0.0066, +0.0306] ▲ (n=359) | -0.0105 / -0.0059 / -0.0046 [-0.0187, +0.0097] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TW / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0561 / 0.0509 (+0.0052) | 0.0627 / 0.0679 (-0.0052) | 0.0534 / 0.0540 (-0.0007) | +−− | mixed |
| slot1/object | U1 | 0.0083 / 0.0104 (-0.0021) | 0.0074 / 0.0090 (-0.0015) | 0.0065 / 0.0091 (-0.0026) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.8633 / 0.8203 (+0.0430) | 0.8879 / 0.8767 (+0.0112) | 0.8842 / 0.8475 (+0.0367) | +++ | same sign + (3/3) |
| slot1/object | lift | 1.7852 / 1.6962 (+0.0889) | 1.8360 / 1.8127 (+0.0233) | 1.8284 / 1.7524 (+0.0760) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 BU0TW S/E/J 817295/53065/1689984, BU0 817295/50709/1689984 | s43 BU0TW S/E/J 817295/57733/1689984, BU0 817295/63341/1689984 | s44 BU0TW S/E/J 817295/49323/1689984, BU0 817295/52116/1689984 | | |
| slot4/scene | E1 | 0.0723 / 0.0829 (-0.0106) | 0.0659 / 0.0587 (+0.0071) | 0.0612 / 0.0664 (-0.0052) | −+− | mixed |
| slot4/scene | U1 | 0.0210 / 0.0134 (+0.0075) | 0.0164 / 0.0112 (+0.0053) | 0.0139 / 0.0102 (+0.0037) | +++ | same sign + (3/3) |
| slot4/scene | precision | 0.7531 / 0.8451 (-0.0920) | 0.7799 / 0.8227 (-0.0429) | 0.7955 / 0.8516 (-0.0562) | −−− | same sign − (3/3) |
| slot4/scene | lift | 1.6048 / 1.8009 (-0.1961) | 1.6619 / 1.7533 (-0.0914) | 1.6952 / 1.8148 (-0.1197) | −−− | same sign − (3/3) |
| slot4/scene | supports | s42 BU0TW S/E/J 534200/51271/1138389, BU0 534200/52383/1138389 | s43 BU0TW S/E/J 534200/45124/1138389, BU0 534200/38137/1138389 | s44 BU0TW S/E/J 534200/41096/1138389, BU0 534200/41654/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2455 / 0.2294 (+0.0162) | 0.2432 / 0.2582 (-0.0150) | 0.2549 / 0.2398 (+0.0152) | +−+ | mixed |
| slot1/object | near U1 | 0.1216 / 0.1205 (+0.0012) | 0.1205 / 0.1058 (+0.0147) | 0.1122 / 0.1167 (-0.0045) | ++− | mixed |
| slot1/object | near precision | 0.6540 / 0.6407 (+0.0133) | 0.6540 / 0.6956 (-0.0416) | 0.6803 / 0.6581 (+0.0223) | +−+ | mixed |
| slot4/scene | near E1 | 0.2905 / 0.3343 (-0.0438) | 0.2736 / 0.2526 (+0.0210) | 0.2845 / 0.2984 (-0.0139) | −+− | mixed |
| slot4/scene | near U1 | 0.0975 / 0.0856 (+0.0119) | 0.0878 / 0.0932 (-0.0054) | 0.1218 / 0.0912 (+0.0305) | +−+ | mixed |
| slot4/scene | near precision | 0.7248 / 0.7753 (-0.0506) | 0.7337 / 0.7056 (+0.0281) | 0.6738 / 0.7431 (-0.0692) | −+− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_flickr_s42_e009 | True | 0.737860 | 0.737860 |
| BU0_flickr_s43_e009 | True | 0.744050 | 0.744050 |
| BU0_flickr_s44_e009 | True | 0.739249 | 0.739249 |
| BU0TW_flickr_s42_e009 | True | 0.734484 | 0.734484 |
| BU0TW_flickr_s43_e009 | True | 0.733962 | 0.733962 |
| BU0TW_flickr_s44_e009 | True | 0.737524 | 0.737524 |
