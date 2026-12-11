# T2CT SR flickr e059 — BU0 vs CURB, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). BU0 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6365 / 0.6405 / -0.0041 [-0.0118, +0.0031] ○ (n=432) | 0.6294 / 0.6453 / -0.0159 [-0.0226, -0.0091] ▼ (n=432) | 0.6317 / 0.6433 / -0.0116 [-0.0188, -0.0048] ▼ (n=432) | mixed |
| scene | 0.7173 / 0.6732 / +0.0441 [+0.0310, +0.0564] ▲ (n=359) | 0.6868 / 0.6953 / -0.0085 [-0.0188, +0.0016] ○ (n=359) | 0.6896 / 0.7110 / -0.0214 [-0.0316, -0.0109] ▼ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.5926 / 0.6142 / -0.0216 [-0.0312, -0.0123] ▼ (n=432) | 0.5879 / 0.5944 / -0.0066 [-0.0148, +0.0023] ○ (n=432) | 0.6092 / 0.6091 / +0.0001 [-0.0089, +0.0080] ○ (n=432) | mixed |
| slot4/scene | 0.6148 / 0.5859 / +0.0289 [+0.0157, +0.0417] ▲ (n=359) | 0.6031 / 0.5687 / +0.0344 [+0.0238, +0.0449] ▲ (n=359) | 0.6058 / 0.5862 / +0.0196 [+0.0084, +0.0308] ▲ (n=359) | consistent increase |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0352 / 0.0623 / -0.0271 [-0.0385, -0.0158] ▼ (n=432) | 0.0342 / 0.0368 / -0.0027 [-0.0123, +0.0074] ○ (n=432) | 0.0627 / 0.0503 / +0.0125 [+0.0025, +0.0218] ▲ (n=432) | mixed |
| slot4/scene | -0.0036 / -0.0014 / -0.0022 [-0.0167, +0.0117] ○ (n=359) | 0.0103 / -0.0369 / +0.0472 [+0.0348, +0.0598] ▲ (n=359) | 0.0184 / -0.0364 / +0.0547 [+0.0393, +0.0692] ▲ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0451 / 0.0467 (-0.0016) | 0.0445 / 0.0454 (-0.0009) | 0.0492 / 0.0438 (+0.0054) | −−+ | mixed |
| slot1/object | U1 | 0.0066 / 0.0060 (+0.0006) | 0.0077 / 0.0065 (+0.0012) | 0.0069 / 0.0060 (+0.0010) | +++ | same sign + (3/3) |
| slot1/object | precision | 0.8650 / 0.8793 (-0.0142) | 0.8445 / 0.8673 (-0.0229) | 0.8696 / 0.8732 (-0.0036) | −−− | same sign − (3/3) |
| slot1/object | lift | 1.7887 / 1.8181 (-0.0294) | 1.7462 / 1.7935 (-0.0473) | 1.7981 / 1.8055 (-0.0074) | −−− | same sign − (3/3) |
| slot1/object | supports | s42 BU0 S/E/J 817295/42592/1689984, CURB 817295/43397/1689984 | s43 BU0 S/E/J 817295/43074/1689984, CURB 817295/42759/1689984 | s44 BU0 S/E/J 817295/46230/1689984, CURB 817295/40952/1689984 | | |
| slot4/scene | E1 | 0.0632 / 0.0949 (-0.0317) | 0.0565 / 0.0650 (-0.0086) | 0.0857 / 0.0740 (+0.0117) | −−+ | mixed |
| slot4/scene | U1 | 0.0147 / 0.0545 (-0.0398) | 0.0234 / 0.0411 (-0.0177) | 0.0383 / 0.0360 (+0.0022) | −−+ | mixed |
| slot4/scene | precision | 0.7918 / 0.6063 (+0.1855) | 0.6811 / 0.5831 (+0.0980) | 0.6645 / 0.6449 (+0.0196) | +++ | same sign + (3/3) |
| slot4/scene | lift | 1.6874 / 1.2921 (+0.3953) | 1.4515 / 1.2426 (+0.2089) | 1.4160 / 1.3742 (+0.0417) | +++ | same sign + (3/3) |
| slot4/scene | supports | s42 BU0 S/E/J 534200/42662/1138389, CURB 534200/83649/1138389 | s43 BU0 S/E/J 534200/44285/1138389, CURB 534200/59570/1138389 | s44 BU0 S/E/J 534200/68923/1138389, CURB 534200/61305/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2127 / 0.2389 (-0.0262) | 0.2077 / 0.2097 (-0.0020) | 0.2477 / 0.2311 (+0.0165) | −−+ | mixed |
| slot1/object | near U1 | 0.1167 / 0.1131 (+0.0036) | 0.1248 / 0.1126 (+0.0122) | 0.1171 / 0.1135 (+0.0036) | +++ | same sign + (3/3) |
| slot1/object | near precision | 0.6306 / 0.6641 (-0.0335) | 0.6092 / 0.6355 (-0.0263) | 0.6645 / 0.6561 (+0.0085) | −−+ | mixed |
| slot4/scene | near E1 | 0.2612 / 0.2589 (+0.0023) | 0.2499 / 0.2332 (+0.0167) | 0.2848 / 0.2583 (+0.0265) | +++ | same sign + (3/3) |
| slot4/scene | near U1 | 0.1100 / 0.1311 (-0.0212) | 0.1142 / 0.1445 (-0.0303) | 0.1314 / 0.1311 (+0.0002) | −−+ | mixed |
| slot4/scene | near precision | 0.6774 / 0.6358 (+0.0416) | 0.6592 / 0.5879 (+0.0713) | 0.6572 / 0.6352 (+0.0220) | +++ | same sign + (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_flickr_s42_e059 | True | 0.701843 | 0.701843 |
| CURB_flickr_s43_e059 | True | 0.706975 | 0.706975 |
| CURB_flickr_s44_e059 | True | 0.713370 | 0.713370 |
| BU0_flickr_s42_e059 | True | 0.709427 | 0.709427 |
| BU0_flickr_s43_e059 | True | 0.702230 | 0.702230 |
| BU0_flickr_s44_e059 | True | 0.702040 | 0.702040 |
