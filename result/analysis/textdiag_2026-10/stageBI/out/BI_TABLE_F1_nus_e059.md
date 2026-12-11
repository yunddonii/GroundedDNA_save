# T2CT SR nus e059 — BU0 vs CURB, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). BU0 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4194 / 0.4241 / -0.0047 [-0.0125, +0.0037] ○ (n=637) | 0.4301 / 0.4052 / +0.0248 [+0.0173, +0.0320] ▲ (n=637) | 0.4113 / 0.4235 / -0.0121 [-0.0210, -0.0032] ▼ (n=637) | mixed |
| scene | 0.5980 / 0.5994 / -0.0014 [-0.0062, +0.0031] ○ (n=844) | 0.6046 / 0.5999 / +0.0047 [-0.0000, +0.0092] ○ (n=844) | 0.6057 / 0.6134 / -0.0077 [-0.0128, -0.0025] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3852 / 0.3945 / -0.0094 [-0.0190, +0.0016] ○ (n=637) | 0.3763 / 0.3717 / +0.0046 [-0.0063, +0.0148] ○ (n=637) | 0.3789 / 0.3710 / +0.0079 [-0.0029, +0.0187] ○ (n=637) | mixed |
| slot4/scene | 0.5700 / 0.5817 / -0.0116 [-0.0176, -0.0054] ▼ (n=844) | 0.5808 / 0.5800 / +0.0008 [-0.0044, +0.0062] ○ (n=844) | 0.5771 / 0.5962 / -0.0191 [-0.0260, -0.0127] ▼ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1098 / 0.1178 / -0.0080 [-0.0191, +0.0039] ○ (n=637) | 0.0980 / 0.1056 / -0.0076 [-0.0199, +0.0041] ○ (n=637) | 0.1062 / 0.0978 / +0.0084 [-0.0036, +0.0208] ○ (n=637) | mixed |
| slot4/scene | 0.0159 / 0.0278 / -0.0119 [-0.0184, -0.0050] ▼ (n=844) | 0.0290 / 0.0283 / +0.0007 [-0.0052, +0.0064] ○ (n=844) | 0.0188 / 0.0389 / -0.0201 [-0.0278, -0.0132] ▼ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0936 / 0.0970 (-0.0034) | 0.0953 / 0.0902 (+0.0050) | 0.0956 / 0.0918 (+0.0037) | −++ | mixed |
| slot1/object | U1 | 0.0126 / 0.0101 (+0.0025) | 0.0137 / 0.0094 (+0.0043) | 0.0104 / 0.0145 (-0.0041) | ++− | mixed |
| slot1/object | precision | 0.6663 / 0.7211 (-0.0548) | 0.6519 / 0.7210 (-0.0691) | 0.7114 / 0.6294 (+0.0821) | −−+ | mixed |
| slot1/object | lift | 3.1452 / 3.4038 (-0.2586) | 3.0772 / 3.4034 (-0.3262) | 3.3581 / 2.9707 (+0.3874) | −−+ | mixed |
| slot1/object | supports | s42 BU0 S/E/J 783812/110061/3699696, CURB 783812/105437/3699696 | s43 BU0 S/E/J 783812/114553/3699696, CURB 783812/98095/3699696 | s44 BU0 S/E/J 783812/105306/3699696, CURB 783812/114373/3699696 | | |
| slot4/scene | E1 | 0.0449 / 0.0421 (+0.0028) | 0.0419 / 0.0388 (+0.0032) | 0.0466 / 0.0436 (+0.0029) | +++ | same sign + (3/3) |
| slot4/scene | U1 | 0.0196 / 0.0166 (+0.0030) | 0.0109 / 0.0177 (-0.0068) | 0.0150 / 0.0136 (+0.0014) | +−+ | mixed |
| slot4/scene | precision | 0.8109 / 0.8260 (-0.0151) | 0.8781 / 0.8040 (+0.0741) | 0.8537 / 0.8576 (-0.0039) | −+− | mixed |
| slot4/scene | lift | 1.2435 / 1.2666 (-0.0231) | 1.3466 / 1.2330 (+0.1136) | 1.3091 / 1.3150 (-0.0059) | −+− | mixed |
| slot4/scene | supports | s42 BU0 S/E/J 4149875/229563/6363760, CURB 4149875/211439/6363760 | s43 BU0 S/E/J 4149875/198152/6363760, CURB 4149875/200143/6363760 | s44 BU0 S/E/J 4149875/226398/6363760, CURB 4149875/211169/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3218 / 0.3423 (-0.0206) | 0.3409 / 0.3421 (-0.0012) | 0.3290 / 0.3536 (-0.0247) | −−− | same sign − (3/3) |
| slot1/object | near U1 | 0.1224 / 0.1243 (-0.0019) | 0.1408 / 0.1337 (+0.0070) | 0.1163 / 0.1414 (-0.0251) | −+− | mixed |
| slot1/object | near precision | 0.4141 / 0.4254 (-0.0113) | 0.3943 / 0.4075 (-0.0132) | 0.4320 / 0.4020 (+0.0300) | −−+ | mixed |
| slot4/scene | near E1 | 0.1960 / 0.2015 (-0.0055) | 0.1783 / 0.1972 (-0.0189) | 0.2031 / 0.2111 (-0.0080) | −−− | same sign − (3/3) |
| slot4/scene | near U1 | 0.1502 / 0.1266 (+0.0236) | 0.1242 / 0.1364 (-0.0122) | 0.1384 / 0.1260 (+0.0124) | +−+ | mixed |
| slot4/scene | near precision | 0.7098 / 0.7490 (-0.0392) | 0.7291 / 0.7305 (-0.0014) | 0.7334 / 0.7585 (-0.0251) | −−− | same sign − (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_nus_s42_e059 | True | 0.679421 | 0.679421 |
| CURB_nus_s43_e059 | True | 0.669083 | 0.669083 |
| CURB_nus_s44_e059 | True | 0.683576 | 0.683576 |
| BU0_nus_s42_e059 | True | 0.669055 | 0.669055 |
| BU0_nus_s43_e059 | True | 0.681026 | 0.681026 |
| BU0_nus_s44_e059 | True | 0.682531 | 0.682531 |
