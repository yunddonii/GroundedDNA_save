# T2CT SR nus e009 — CURT2 vs CURB, seeds 42 / 43 / 44

PRIMARY endpoint. CURT2 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4419 / 0.4364 / +0.0055 [-0.0045, +0.0145] ○ (n=637) | 0.4334 / 0.4276 / +0.0058 [-0.0028, +0.0137] ○ (n=637) | 0.4421 / 0.4463 / -0.0042 [-0.0131, +0.0046] ○ (n=637) | mixed |
| scene | 0.6125 / 0.6111 / +0.0014 [-0.0031, +0.0060] ○ (n=844) | 0.6162 / 0.6177 / -0.0015 [-0.0064, +0.0029] ○ (n=844) | 0.6294 / 0.6185 / +0.0109 [+0.0062, +0.0155] ▲ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4016 / 0.3880 / +0.0135 [+0.0010, +0.0253] ▲ (n=637) | 0.4052 / 0.3862 / +0.0190 [+0.0061, +0.0321] ▲ (n=637) | 0.3889 / 0.4140 / -0.0251 [-0.0374, -0.0127] ▼ (n=637) | mixed |
| slot4/scene | 0.5971 / 0.5918 / +0.0053 [-0.0001, +0.0114] ○ (n=844) | 0.5766 / 0.5778 / -0.0011 [-0.0071, +0.0043] ○ (n=844) | 0.5897 / 0.5838 / +0.0059 [+0.0002, +0.0117] ▲ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1076 / 0.0913 / +0.0163 [+0.0036, +0.0287] ▲ (n=637) | 0.1263 / 0.1063 / +0.0201 [+0.0063, +0.0341] ▲ (n=637) | 0.1129 / 0.1257 / -0.0128 [-0.0266, +0.0015] ○ (n=637) | mixed |
| slot4/scene | 0.0383 / 0.0303 / +0.0080 [+0.0017, +0.0146] ▲ (n=844) | 0.0123 / 0.0122 / +0.0001 [-0.0062, +0.0062] ○ (n=844) | 0.0238 / 0.0212 / +0.0026 [-0.0038, +0.0093] ○ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CURT2 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1009 / 0.1081 (-0.0071) | 0.0967 / 0.1130 (-0.0163) | 0.0879 / 0.1095 (-0.0216) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0088 / 0.0153 (-0.0065) | 0.0081 / 0.0132 (-0.0050) | 0.0086 / 0.0143 (-0.0057) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.7553 / 0.6548 (+0.1006) | 0.7613 / 0.6975 (+0.0638) | 0.7343 / 0.6733 (+0.0610) | +++ | same sign + (3/3) |
| slot1/object | lift | 3.5653 / 3.0906 (+0.4746) | 3.5936 / 3.2923 (+0.3013) | 3.4660 / 3.1783 (+0.2877) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 CURT2 S/E/J 783812/104755/3699696, CURB 783812/129368/3699696 | s43 CURT2 S/E/J 783812/99547/3699696, CURB 783812/126972/3699696 | s44 CURT2 S/E/J 783812/93857/3699696, CURB 783812/127494/3699696 | | |
| slot4/scene | E1 | 0.0385 / 0.0509 (-0.0124) | 0.0330 / 0.0408 (-0.0078) | 0.0388 / 0.0420 (-0.0031) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0107 / 0.0224 (-0.0117) | 0.0109 / 0.0202 (-0.0094) | 0.0135 / 0.0158 (-0.0023) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8710 / 0.8100 (+0.0610) | 0.8508 / 0.7909 (+0.0600) | 0.8436 / 0.8324 (+0.0112) | +++ | same sign + (3/3) |
| slot4/scene | lift | 1.3357 / 1.2421 (+0.0936) | 1.3047 / 1.2128 (+0.0919) | 1.2936 / 1.2765 (+0.0171) | +++ | same sign + (3/3) |
| slot4/scene | supports | s42 CURT2 S/E/J 4149875/183366/6363760, CURB 4149875/260731/6363760 | s43 CURT2 S/E/J 4149875/161013/6363760, CURB 4149875/214243/6363760 | s44 CURT2 S/E/J 4149875/190905/6363760, CURB 4149875/209159/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3858 / 0.3551 (+0.0307) | 0.3717 / 0.3637 (+0.0080) | 0.3458 / 0.3737 (-0.0280) | ++− | mixed |
| slot1/object | near U1 | 0.1369 / 0.1355 (+0.0014) | 0.1276 / 0.1378 (-0.0102) | 0.1255 / 0.1150 (+0.0105) | +−+ | mixed |
| slot1/object | near precision | 0.4311 / 0.4133 (+0.0177) | 0.4390 / 0.4150 (+0.0241) | 0.4255 / 0.4662 (-0.0407) | ++− | mixed |
| slot4/scene | near E1 | 0.2174 / 0.2304 (-0.0130) | 0.1958 / 0.2078 (-0.0120) | 0.1960 / 0.1948 (+0.0013) | −−+ | mixed |
| slot4/scene | near U1 | 0.1215 / 0.1501 (-0.0286) | 0.1305 / 0.1381 (-0.0076) | 0.1239 / 0.1312 (-0.0073) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7704 / 0.7421 (+0.0282) | 0.7377 / 0.7383 (-0.0006) | 0.7478 / 0.7356 (+0.0123) | +−+ | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_nus_s42_e009 | True | 0.692850 | 0.692850 |
| CURB_nus_s43_e009 | True | 0.693673 | 0.693673 |
| CURB_nus_s44_e009 | True | 0.692375 | 0.692375 |
| CURT2_nus_s42_e009 | True | 0.692210 | 0.692210 |
| CURT2_nus_s43_e009 | True | 0.693329 | 0.693329 |
| CURT2_nus_s44_e009 | True | 0.696496 | 0.696496 |
| CTRLCUR_nus_s42_e009 | True | 0.692850 | 0.692850 |
