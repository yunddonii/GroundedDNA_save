# T2CT SR nus e009 — CPDT2 vs CPDB, seeds 42 / 43 / 44

PRIMARY endpoint. CPDT2 − CPDB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4341 / 0.4420 / -0.0078 [-0.0173, +0.0016] ○ (n=637) | 0.4577 / 0.4493 / +0.0084 [-0.0004, +0.0168] ○ (n=637) | 0.4551 / 0.4450 / +0.0101 [+0.0009, +0.0186] ▲ (n=637) | mixed |
| scene | 0.6278 / 0.6240 / +0.0038 [-0.0003, +0.0077] ○ (n=844) | 0.6215 / 0.6171 / +0.0045 [+0.0003, +0.0086] ▲ (n=844) | 0.6087 / 0.6258 / -0.0171 [-0.0221, -0.0125] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4097 / 0.4052 / +0.0045 [-0.0079, +0.0163] ○ (n=637) | 0.4065 / 0.4020 / +0.0045 [-0.0071, +0.0160] ○ (n=637) | 0.4133 / 0.4358 / -0.0225 [-0.0342, -0.0111] ▼ (n=637) | mixed |
| slot4/scene | 0.5918 / 0.5999 / -0.0081 [-0.0137, -0.0025] ▼ (n=844) | 0.5923 / 0.5842 / +0.0082 [+0.0024, +0.0134] ▲ (n=844) | 0.5938 / 0.5814 / +0.0124 [+0.0068, +0.0180] ▲ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1285 / 0.1016 / +0.0269 [+0.0141, +0.0392] ▲ (n=637) | 0.1173 / 0.1051 / +0.0122 [-0.0009, +0.0248] ○ (n=637) | 0.1262 / 0.1472 / -0.0210 [-0.0339, -0.0092] ▼ (n=637) | mixed |
| slot4/scene | 0.0175 / 0.0329 / -0.0154 [-0.0219, -0.0086] ▼ (n=844) | 0.0290 / 0.0187 / +0.0103 [+0.0043, +0.0165] ▲ (n=844) | 0.0381 / 0.0069 / +0.0312 [+0.0253, +0.0376] ▲ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CPDT2 / CPDB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0994 / 0.1036 (-0.0042) | 0.0881 / 0.1061 (-0.0180) | 0.1037 / 0.1192 (-0.0154) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0090 / 0.0097 (-0.0007) | 0.0072 / 0.0113 (-0.0040) | 0.0090 / 0.0134 (-0.0044) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.7478 / 0.7407 (+0.0071) | 0.7665 / 0.7170 (+0.0495) | 0.7562 / 0.7050 (+0.0511) | +++ | same sign + (3/3) |
| slot1/object | lift | 3.5299 / 3.4963 (+0.0336) | 3.6181 / 3.3845 (+0.2336) | 3.5692 / 3.3278 (+0.2413) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 CPDT2 S/E/J 783812/104178/3699696, CPDB 783812/109629/3699696 | s43 CPDT2 S/E/J 783812/90109/3699696, CPDB 783812/116028/3699696 | s44 CPDT2 S/E/J 783812/107507/3699696, CPDB 783812/132479/3699696 | | |
| slot4/scene | E1 | 0.0340 / 0.0529 (-0.0189) | 0.0334 / 0.0391 (-0.0057) | 0.0313 / 0.0393 (-0.0080) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0105 / 0.0182 (-0.0077) | 0.0112 / 0.0131 (-0.0019) | 0.0111 / 0.0232 (-0.0121) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8587 / 0.8450 (+0.0137) | 0.8479 / 0.8479 (-0.0000) | 0.8416 / 0.7610 (+0.0806) | +−+ | mixed |
| slot4/scene | lift | 1.3168 / 1.2958 (+0.0210) | 1.3002 / 1.3002 (-0.0000) | 1.2905 / 1.1669 (+0.1236) | +−+ | mixed |
| slot4/scene | supports | s42 CPDT2 S/E/J 4149875/164312/6363760, CPDB 4149875/259651/6363760 | s43 CPDT2 S/E/J 4149875/163356/6363760, CPDB 4149875/191313/6363760 | s44 CPDT2 S/E/J 4149875/154475/6363760, CPDB 4149875/214425/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3873 / 0.3451 (+0.0423) | 0.3652 / 0.3503 (+0.0148) | 0.3833 / 0.4057 (-0.0223) | ++− | mixed |
| slot1/object | near U1 | 0.1292 / 0.1162 (+0.0130) | 0.1229 / 0.1184 (+0.0045) | 0.1289 / 0.1223 (+0.0067) | +++ | same sign + (3/3) |
| slot1/object | near precision | 0.4462 / 0.4439 (+0.0023) | 0.4440 / 0.4430 (+0.0010) | 0.4442 / 0.4714 (-0.0272) | ++− | mixed |
| slot4/scene | near E1 | 0.1944 / 0.2185 (-0.0240) | 0.1929 / 0.1823 (+0.0106) | 0.1881 / 0.1962 (-0.0081) | −+− | mixed |
| slot4/scene | near U1 | 0.1185 / 0.1156 (+0.0029) | 0.1143 / 0.1200 (-0.0057) | 0.1163 / 0.1499 (-0.0336) | +−− | mixed |
| slot4/scene | near precision | 0.7546 / 0.7798 (-0.0252) | 0.7598 / 0.7400 (+0.0198) | 0.7519 / 0.7104 (+0.0415) | −++ | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CPDB_nus_s42_e009 | True | 0.701168 | 0.701168 |
| CPDB_nus_s43_e009 | True | 0.693680 | 0.693680 |
| CPDB_nus_s44_e009 | True | 0.702634 | 0.702634 |
| CPDT2_nus_s42_e009 | True | 0.700081 | 0.700081 |
| CPDT2_nus_s43_e009 | True | 0.697380 | 0.697380 |
| CPDT2_nus_s44_e009 | True | 0.688623 | 0.688623 |
| CTRLCPD_nus_s42_e009 | True | 0.701168 | 0.701168 |
