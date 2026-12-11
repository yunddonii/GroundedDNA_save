# T2CT SR nus e004 — CPDT2 vs CPDB, seeds 42 / 43 / 44

early endpoint (descriptive). CPDT2 − CPDB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4183 / 0.4297 / -0.0114 [-0.0194, -0.0035] ▼ (n=637) | 0.4678 / 0.4376 / +0.0302 [+0.0212, +0.0394] ▲ (n=637) | 0.4638 / 0.4482 / +0.0156 [+0.0071, +0.0244] ▲ (n=637) | mixed |
| scene | 0.6440 / 0.6228 / +0.0212 [+0.0167, +0.0258] ▲ (n=844) | 0.6427 / 0.6211 / +0.0216 [+0.0170, +0.0260] ▲ (n=844) | 0.6245 / 0.6237 / +0.0008 [-0.0039, +0.0054] ○ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4246 / 0.3916 / +0.0329 [+0.0219, +0.0448] ▲ (n=637) | 0.4183 / 0.4117 / +0.0066 [-0.0039, +0.0175] ○ (n=637) | 0.4377 / 0.4098 / +0.0279 [+0.0158, +0.0415] ▲ (n=637) | mixed |
| slot4/scene | 0.5998 / 0.5910 / +0.0089 [+0.0036, +0.0145] ▲ (n=844) | 0.6014 / 0.5834 / +0.0180 [+0.0125, +0.0236] ▲ (n=844) | 0.5827 / 0.5864 / -0.0038 [-0.0089, +0.0012] ○ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1484 / 0.0859 / +0.0626 [+0.0503, +0.0762] ▲ (n=637) | 0.1122 / 0.1221 / -0.0099 [-0.0217, +0.0020] ○ (n=637) | 0.1439 / 0.1112 / +0.0327 [+0.0197, +0.0462] ▲ (n=637) | mixed |
| slot4/scene | 0.0176 / 0.0166 / +0.0011 [-0.0057, +0.0078] ○ (n=844) | 0.0218 / 0.0117 / +0.0101 [+0.0037, +0.0167] ▲ (n=844) | 0.0117 / 0.0124 / -0.0007 [-0.0068, +0.0050] ○ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CPDT2 / CPDB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1101 / 0.1305 (-0.0204) | 0.0975 / 0.1133 (-0.0158) | 0.1146 / 0.1283 (-0.0137) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0093 / 0.0134 (-0.0040) | 0.0084 / 0.0109 (-0.0025) | 0.0099 / 0.0161 (-0.0063) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.7604 / 0.7242 (+0.0362) | 0.7568 / 0.7368 (+0.0200) | 0.7576 / 0.6815 (+0.0760) | +++ | same sign + (3/3) |
| slot1/object | lift | 3.5890 / 3.4183 (+0.1706) | 3.5722 / 3.4779 (+0.0943) | 3.5758 / 3.2169 (+0.3589) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 CPDT2 S/E/J 783812/113525/3699696, CPDB 783812/141266/3699696 | s43 CPDT2 S/E/J 783812/100980/3699696, CPDB 783812/120559/3699696 | s44 CPDT2 S/E/J 783812/118552/3699696, CPDB 783812/147521/3699696 | | |
| slot4/scene | E1 | 0.0381 / 0.0493 (-0.0112) | 0.0369 / 0.0441 (-0.0072) | 0.0336 / 0.0386 (-0.0050) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0112 / 0.0165 (-0.0053) | 0.0131 / 0.0143 (-0.0012) | 0.0114 / 0.0147 (-0.0034) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8643 / 0.8486 (+0.0158) | 0.8403 / 0.8522 (-0.0119) | 0.8473 / 0.8309 (+0.0164) | +−+ | mixed |
| slot4/scene | lift | 1.3254 / 1.3013 (+0.0242) | 1.2886 / 1.3069 (-0.0183) | 1.2993 / 1.2741 (+0.0252) | +−+ | mixed |
| slot4/scene | supports | s42 CPDT2 S/E/J 4149875/182821/6363760, CPDB 4149875/240905/6363760 | s43 CPDT2 S/E/J 4149875/181988/6363760, CPDB 4149875/214673/6363760 | s44 CPDT2 S/E/J 4149875/164619/6363760, CPDB 4149875/192970/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3975 / 0.3275 (+0.0701) | 0.3835 / 0.3687 (+0.0148) | 0.4048 / 0.3695 (+0.0353) | +++ | same sign + (3/3) |
| slot1/object | near U1 | 0.1310 / 0.1186 (+0.0124) | 0.1264 / 0.1224 (+0.0040) | 0.1176 / 0.1296 (-0.0120) | ++− | mixed |
| slot1/object | near precision | 0.4492 / 0.4260 (+0.0232) | 0.4493 / 0.4475 (+0.0018) | 0.4807 / 0.4339 (+0.0467) | +++ | same sign + (3/3) |
| slot4/scene | near E1 | 0.1957 / 0.2134 (-0.0178) | 0.2113 / 0.1910 (+0.0203) | 0.1824 / 0.1845 (-0.0021) | −+− | mixed |
| slot4/scene | near U1 | 0.1154 / 0.1377 (-0.0223) | 0.1241 / 0.1288 (-0.0047) | 0.1217 / 0.1173 (+0.0044) | −−+ | mixed |
| slot4/scene | near precision | 0.7607 / 0.7440 (+0.0167) | 0.7614 / 0.7354 (+0.0260) | 0.7374 / 0.7467 (-0.0093) | ++− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CPDB_nus_s42_e004 | True | 0.699740 | 0.699740 |
| CPDB_nus_s43_e004 | True | 0.699396 | 0.699396 |
| CPDB_nus_s44_e004 | True | 0.699831 | 0.699831 |
| CPDT2_nus_s42_e004 | True | 0.698747 | 0.698747 |
| CPDT2_nus_s43_e004 | True | 0.720971 | 0.720971 |
| CPDT2_nus_s44_e004 | True | 0.701760 | 0.701760 |
