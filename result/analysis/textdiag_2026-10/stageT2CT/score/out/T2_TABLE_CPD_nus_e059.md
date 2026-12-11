# T2CT SR nus e059 — CPDT2 vs CPDB, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). CPDT2 − CPDB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4095 / 0.4227 / -0.0131 [-0.0225, -0.0035] ▼ (n=637) | 0.4331 / 0.4131 / +0.0200 [+0.0125, +0.0277] ▲ (n=637) | 0.4351 / 0.4268 / +0.0083 [-0.0005, +0.0166] ○ (n=637) | mixed |
| scene | 0.6173 / 0.6096 / +0.0077 [+0.0032, +0.0127] ▲ (n=844) | 0.6183 / 0.6003 / +0.0181 [+0.0135, +0.0225] ▲ (n=844) | 0.6090 / 0.6108 / -0.0018 [-0.0066, +0.0026] ○ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3772 / 0.4021 / -0.0248 [-0.0371, -0.0133] ▼ (n=637) | 0.3789 / 0.3775 / +0.0014 [-0.0099, +0.0125] ○ (n=637) | 0.3887 / 0.3961 / -0.0075 [-0.0200, +0.0041] ○ (n=637) | mixed |
| slot4/scene | 0.5835 / 0.5860 / -0.0025 [-0.0073, +0.0029] ○ (n=844) | 0.5865 / 0.5765 / +0.0100 [+0.0046, +0.0152] ▲ (n=844) | 0.5855 / 0.5851 / +0.0004 [-0.0043, +0.0051] ○ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1078 / 0.1182 / -0.0104 [-0.0235, +0.0018] ○ (n=637) | 0.1057 / 0.0985 / +0.0072 [-0.0054, +0.0190] ○ (n=637) | 0.1235 / 0.1214 / +0.0022 [-0.0115, +0.0135] ○ (n=637) | mixed |
| slot4/scene | 0.0178 / 0.0258 / -0.0080 [-0.0137, -0.0023] ▼ (n=844) | 0.0264 / 0.0220 / +0.0044 [-0.0015, +0.0103] ○ (n=844) | 0.0292 / 0.0271 / +0.0021 [-0.0031, +0.0075] ○ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CPDT2 / CPDB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0836 / 0.1027 (-0.0190) | 0.0777 / 0.0925 (-0.0147) | 0.0818 / 0.1000 (-0.0182) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0082 / 0.0157 (-0.0075) | 0.0070 / 0.0127 (-0.0057) | 0.0072 / 0.0172 (-0.0100) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.7327 / 0.6372 (+0.0955) | 0.7479 / 0.6617 (+0.0862) | 0.7540 / 0.6104 (+0.1437) | +++ | same sign + (3/3) |
| slot1/object | lift | 3.4582 / 3.0075 (+0.4507) | 3.5303 / 3.1232 (+0.4071) | 3.5592 / 2.8810 (+0.6782) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 CPDT2 S/E/J 783812/89477/3699696, CPDB 783812/126297/3699696 | s43 CPDT2 S/E/J 783812/81439/3699696, CPDB 783812/109525/3699696 | s44 CPDT2 S/E/J 783812/85000/3699696, CPDB 783812/128438/3699696 | | |
| slot4/scene | E1 | 0.0266 / 0.0431 (-0.0165) | 0.0279 / 0.0370 (-0.0091) | 0.0270 / 0.0429 (-0.0159) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0098 / 0.0192 (-0.0094) | 0.0084 / 0.0142 (-0.0059) | 0.0088 / 0.0184 (-0.0096) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8354 / 0.8077 (+0.0278) | 0.8621 / 0.8298 (+0.0323) | 0.8524 / 0.8138 (+0.0385) | +++ | same sign + (3/3) |
| slot4/scene | lift | 1.2811 / 1.2386 (+0.0426) | 1.3221 / 1.2726 (+0.0495) | 1.3071 / 1.2480 (+0.0591) | +++ | same sign + (3/3) |
| slot4/scene | supports | s42 CPDT2 S/E/J 4149875/131974/6363760, CPDB 4149875/221384/6363760 | s43 CPDT2 S/E/J 4149875/134138/6363760, CPDB 4149875/185107/6363760 | s44 CPDT2 S/E/J 4149875/131373/6363760, CPDB 4149875/218786/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3434 / 0.3560 (-0.0125) | 0.3391 / 0.3276 (+0.0114) | 0.3506 / 0.3384 (+0.0121) | −++ | mixed |
| slot1/object | near U1 | 0.1330 / 0.1231 (+0.0100) | 0.1291 / 0.1299 (-0.0008) | 0.1216 / 0.1234 (-0.0018) | +−− | mixed |
| slot1/object | near precision | 0.4097 / 0.4375 (-0.0278) | 0.4139 / 0.4041 (+0.0098) | 0.4366 / 0.4244 (+0.0123) | −++ | mixed |
| slot4/scene | near E1 | 0.1931 / 0.2018 (-0.0088) | 0.1956 / 0.1854 (+0.0102) | 0.1903 / 0.1996 (-0.0092) | −+− | mixed |
| slot4/scene | near U1 | 0.1211 / 0.1353 (-0.0142) | 0.1177 / 0.1244 (-0.0067) | 0.1213 / 0.1245 (-0.0032) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7492 / 0.7365 (+0.0127) | 0.7570 / 0.7364 (+0.0206) | 0.7462 / 0.7502 (-0.0040) | ++− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CPDB_nus_s42_e059 | True | 0.677902 | 0.677902 |
| CPDB_nus_s43_e059 | True | 0.672730 | 0.672730 |
| CPDB_nus_s44_e059 | True | 0.686185 | 0.686185 |
| CPDT2_nus_s42_e059 | True | 0.680801 | 0.680801 |
| CPDT2_nus_s43_e059 | True | 0.687371 | 0.687371 |
| CPDT2_nus_s44_e059 | True | 0.683026 | 0.683026 |
