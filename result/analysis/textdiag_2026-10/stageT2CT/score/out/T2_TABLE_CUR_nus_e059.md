# T2CT SR nus e059 — CURT2 vs CURB, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). CURT2 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4055 / 0.4241 / -0.0187 [-0.0269, -0.0091] ▼ (n=637) | 0.4112 / 0.4052 / +0.0060 [-0.0015, +0.0138] ○ (n=637) | 0.4214 / 0.4235 / -0.0021 [-0.0103, +0.0074] ○ (n=637) | mixed |
| scene | 0.6029 / 0.5994 / +0.0034 [-0.0008, +0.0078] ○ (n=844) | 0.6032 / 0.5999 / +0.0033 [-0.0012, +0.0074] ○ (n=844) | 0.5982 / 0.6134 / -0.0153 [-0.0198, -0.0106] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3627 / 0.3945 / -0.0318 [-0.0439, -0.0204] ▼ (n=637) | 0.3708 / 0.3717 / -0.0009 [-0.0114, +0.0101] ○ (n=637) | 0.3814 / 0.3710 / +0.0104 [-0.0016, +0.0217] ○ (n=637) | mixed |
| slot4/scene | 0.5819 / 0.5817 / +0.0003 [-0.0052, +0.0058] ○ (n=844) | 0.5693 / 0.5800 / -0.0108 [-0.0164, -0.0056] ▼ (n=844) | 0.5760 / 0.5962 / -0.0202 [-0.0259, -0.0142] ▼ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1008 / 0.1178 / -0.0170 [-0.0297, -0.0051] ▼ (n=637) | 0.1112 / 0.1056 / +0.0056 [-0.0057, +0.0171] ○ (n=637) | 0.1216 / 0.0978 / +0.0238 [+0.0100, +0.0362] ▲ (n=637) | mixed |
| slot4/scene | 0.0271 / 0.0278 / -0.0007 [-0.0069, +0.0057] ○ (n=844) | 0.0123 / 0.0283 / -0.0161 [-0.0220, -0.0103] ▼ (n=844) | 0.0238 / 0.0389 / -0.0151 [-0.0215, -0.0084] ▼ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CURT2 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0781 / 0.0970 (-0.0189) | 0.0774 / 0.0902 (-0.0128) | 0.0785 / 0.0918 (-0.0134) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0085 / 0.0101 (-0.0015) | 0.0080 / 0.0094 (-0.0014) | 0.0083 / 0.0145 (-0.0063) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.7109 / 0.7211 (-0.0102) | 0.7234 / 0.7210 (+0.0023) | 0.7188 / 0.6294 (+0.0895) | −++ | mixed |
| slot1/object | lift | 3.3555 / 3.4038 (-0.0483) | 3.4144 / 3.4034 (+0.0110) | 3.3930 / 2.9707 (+0.4223) | −++ | mixed |
| slot1/object | supports | s42 CURT2 S/E/J 783812/86141/3699696, CURB 783812/105437/3699696 | s43 CURT2 S/E/J 783812/83904/3699696, CURB 783812/98095/3699696 | s44 CURT2 S/E/J 783812/85581/3699696, CURB 783812/114373/3699696 | | |
| slot4/scene | E1 | 0.0312 / 0.0421 (-0.0109) | 0.0278 / 0.0388 (-0.0109) | 0.0293 / 0.0436 (-0.0143) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0107 / 0.0166 (-0.0059) | 0.0121 / 0.0177 (-0.0056) | 0.0102 / 0.0136 (-0.0034) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8452 / 0.8260 (+0.0192) | 0.8113 / 0.8040 (+0.0073) | 0.8439 / 0.8576 (-0.0137) | ++− | mixed |
| slot4/scene | lift | 1.2961 / 1.2666 (+0.0295) | 1.2442 / 1.2330 (+0.0112) | 1.2941 / 1.3150 (-0.0209) | ++− | mixed |
| slot4/scene | supports | s42 CURT2 S/E/J 4149875/153125/6363760, CURB 4149875/211439/6363760 | s43 CURT2 S/E/J 4149875/142404/6363760, CURB 4149875/200143/6363760 | s44 CURT2 S/E/J 4149875/144199/6363760, CURB 4149875/211169/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3351 / 0.3423 (-0.0072) | 0.3310 / 0.3421 (-0.0111) | 0.3330 / 0.3536 (-0.0206) | −−− | same sign − (3/3) |
| slot1/object | near U1 | 0.1360 / 0.1243 (+0.0117) | 0.1342 / 0.1337 (+0.0005) | 0.1225 / 0.1414 (-0.0189) | ++− | mixed |
| slot1/object | near precision | 0.3984 / 0.4254 (-0.0270) | 0.3986 / 0.4075 (-0.0089) | 0.4222 / 0.4020 (+0.0202) | −−+ | mixed |
| slot4/scene | near E1 | 0.2067 / 0.2015 (+0.0052) | 0.1848 / 0.1972 (-0.0124) | 0.1906 / 0.2111 (-0.0206) | +−− | mixed |
| slot4/scene | near U1 | 0.1314 / 0.1266 (+0.0048) | 0.1297 / 0.1364 (-0.0067) | 0.1291 / 0.1260 (+0.0031) | +−+ | mixed |
| slot4/scene | near precision | 0.7467 / 0.7490 (-0.0023) | 0.7277 / 0.7305 (-0.0028) | 0.7345 / 0.7585 (-0.0240) | −−− | same sign − (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_nus_s42_e059 | True | 0.679421 | 0.679421 |
| CURB_nus_s43_e059 | True | 0.669083 | 0.669083 |
| CURB_nus_s44_e059 | True | 0.683576 | 0.683576 |
| CURT2_nus_s42_e059 | True | 0.669706 | 0.669706 |
| CURT2_nus_s43_e059 | True | 0.675897 | 0.675897 |
| CURT2_nus_s44_e059 | True | 0.666988 | 0.666988 |
