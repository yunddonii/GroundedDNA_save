# T2CT SR flickr e059 — CURT2 vs CURB, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). CURT2 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6381 / 0.6405 / -0.0025 [-0.0101, +0.0043] ○ (n=432) | 0.6495 / 0.6453 / +0.0042 [-0.0025, +0.0115] ○ (n=432) | 0.6306 / 0.6433 / -0.0127 [-0.0199, -0.0052] ▼ (n=432) | mixed |
| scene | 0.6808 / 0.6732 / +0.0076 [-0.0038, +0.0182] ○ (n=359) | 0.7257 / 0.6953 / +0.0304 [+0.0196, +0.0415] ▲ (n=359) | 0.7166 / 0.7110 / +0.0055 [-0.0046, +0.0155] ○ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.5917 / 0.6142 / -0.0225 [-0.0321, -0.0132] ▼ (n=432) | 0.6019 / 0.5944 / +0.0074 [-0.0014, +0.0154] ○ (n=432) | 0.5992 / 0.6091 / -0.0099 [-0.0200, -0.0007] ▼ (n=432) | mixed |
| slot4/scene | 0.5731 / 0.5859 / -0.0128 [-0.0251, -0.0006] ▼ (n=359) | 0.6045 / 0.5687 / +0.0358 [+0.0237, +0.0471] ▲ (n=359) | 0.5824 / 0.5862 / -0.0038 [-0.0154, +0.0070] ○ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0453 / 0.0623 / -0.0170 [-0.0275, -0.0070] ▼ (n=432) | 0.0454 / 0.0368 / +0.0085 [-0.0010, +0.0179] ○ (n=432) | 0.0522 / 0.0503 / +0.0020 [-0.0085, +0.0106] ○ (n=432) | mixed |
| slot4/scene | -0.0191 / -0.0014 / -0.0177 [-0.0311, -0.0037] ▼ (n=359) | -0.0120 / -0.0369 / +0.0250 [+0.0100, +0.0382] ▲ (n=359) | -0.0375 / -0.0364 / -0.0011 [-0.0154, +0.0129] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CURT2 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0372 / 0.0467 (-0.0095) | 0.0368 / 0.0454 (-0.0085) | 0.0358 / 0.0438 (-0.0080) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0057 / 0.0060 (-0.0003) | 0.0049 / 0.0065 (-0.0016) | 0.0059 / 0.0060 (-0.0001) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.8598 / 0.8793 (-0.0194) | 0.8763 / 0.8673 (+0.0090) | 0.8508 / 0.8732 (-0.0224) | −+− | mixed |
| slot1/object | lift | 1.7780 / 1.8181 (-0.0401) | 1.8120 / 1.7935 (+0.0185) | 1.7593 / 1.8055 (-0.0462) | −+− | mixed |
| slot1/object | supports | s42 CURT2 S/E/J 817295/35376/1689984, CURB 817295/43397/1689984 | s43 CURT2 S/E/J 817295/34360/1689984, CURB 817295/42759/1689984 | s44 CURT2 S/E/J 817295/34358/1689984, CURB 817295/40952/1689984 | | |
| slot4/scene | E1 | 0.0432 / 0.0949 (-0.0518) | 0.0444 / 0.0650 (-0.0207) | 0.0874 / 0.0740 (+0.0134) | −−+ | mixed |
| slot4/scene | U1 | 0.0207 / 0.0545 (-0.0338) | 0.0117 / 0.0411 (-0.0294) | 0.0565 / 0.0360 (+0.0204) | −−+ | mixed |
| slot4/scene | precision | 0.6481 / 0.6063 (+0.0417) | 0.7697 / 0.5831 (+0.1866) | 0.5779 / 0.6449 (-0.0670) | ++− | mixed |
| slot4/scene | lift | 1.3810 / 1.2921 (+0.0889) | 1.6401 / 1.2426 (+0.3976) | 1.2315 / 1.3742 (-0.1428) | ++− | mixed |
| slot4/scene | supports | s42 CURT2 S/E/J 534200/35589/1138389, CURB 534200/83649/1138389 | s43 CURT2 S/E/J 534200/30797/1138389, CURB 534200/59570/1138389 | s44 CURT2 S/E/J 534200/80805/1138389, CURB 534200/61305/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2214 / 0.2389 (-0.0175) | 0.2336 / 0.2097 (+0.0239) | 0.2196 / 0.2311 (-0.0116) | −+− | mixed |
| slot1/object | near U1 | 0.1177 / 0.1131 (+0.0045) | 0.1107 / 0.1126 (-0.0019) | 0.1083 / 0.1135 (-0.0052) | +−− | mixed |
| slot1/object | near precision | 0.6379 / 0.6641 (-0.0262) | 0.6639 / 0.6355 (+0.0283) | 0.6551 / 0.6561 (-0.0010) | −+− | mixed |
| slot4/scene | near E1 | 0.2273 / 0.2589 (-0.0315) | 0.2627 / 0.2332 (+0.0295) | 0.2456 / 0.2583 (-0.0127) | −+− | mixed |
| slot4/scene | near U1 | 0.1274 / 0.1311 (-0.0037) | 0.1232 / 0.1445 (-0.0213) | 0.1329 / 0.1311 (+0.0017) | −−+ | mixed |
| slot4/scene | near precision | 0.6120 / 0.6358 (-0.0238) | 0.6534 / 0.5879 (+0.0655) | 0.6205 / 0.6352 (-0.0148) | −+− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_flickr_s42_e059 | True | 0.701843 | 0.701843 |
| CURB_flickr_s43_e059 | True | 0.706975 | 0.706975 |
| CURB_flickr_s44_e059 | True | 0.713370 | 0.713370 |
| CURT2_flickr_s42_e059 | True | 0.700830 | 0.700830 |
| CURT2_flickr_s43_e059 | True | 0.724755 | 0.724755 |
| CURT2_flickr_s44_e059 | True | 0.703245 | 0.703245 |
