# T2CT SR nus e009 — BU0 vs CURB, seeds 42 / 43 / 44

PRIMARY endpoint. BU0 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4200 / 0.4364 / -0.0164 [-0.0245, -0.0084] ▼ (n=637) | 0.4382 / 0.4276 / +0.0106 [+0.0017, +0.0191] ▲ (n=637) | 0.4589 / 0.4463 / +0.0126 [+0.0041, +0.0213] ▲ (n=637) | mixed |
| scene | 0.6219 / 0.6111 / +0.0108 [+0.0062, +0.0158] ▲ (n=844) | 0.5997 / 0.6177 / -0.0179 [-0.0223, -0.0137] ▼ (n=844) | 0.6082 / 0.6185 / -0.0104 [-0.0148, -0.0058] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3982 / 0.3880 / +0.0102 [-0.0008, +0.0214] ○ (n=637) | 0.3850 / 0.3862 / -0.0012 [-0.0133, +0.0121] ○ (n=637) | 0.4109 / 0.4140 / -0.0031 [-0.0147, +0.0095] ○ (n=637) | mixed |
| slot4/scene | 0.5864 / 0.5918 / -0.0054 [-0.0109, +0.0005] ○ (n=844) | 0.5795 / 0.5778 / +0.0018 [-0.0036, +0.0072] ○ (n=844) | 0.5889 / 0.5838 / +0.0051 [+0.0001, +0.0103] ▲ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1180 / 0.0913 / +0.0268 [+0.0148, +0.0382] ▲ (n=637) | 0.0913 / 0.1063 / -0.0149 [-0.0282, -0.0002] ▼ (n=637) | 0.1120 / 0.1257 / -0.0137 [-0.0263, +0.0002] ○ (n=637) | mixed |
| slot4/scene | 0.0154 / 0.0303 / -0.0149 [-0.0209, -0.0086] ▼ (n=844) | 0.0275 / 0.0122 / +0.0153 [+0.0092, +0.0215] ▲ (n=844) | 0.0327 / 0.0212 / +0.0115 [+0.0057, +0.0169] ▲ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1062 / 0.1081 (-0.0019) | 0.1037 / 0.1130 (-0.0093) | 0.1246 / 0.1095 (+0.0151) | −−+ | mixed |
| slot1/object | U1 | 0.0114 / 0.0153 (-0.0039) | 0.0167 / 0.0132 (+0.0035) | 0.0135 / 0.0143 (-0.0008) | −+− | mixed |
| slot1/object | precision | 0.7151 / 0.6548 (+0.0604) | 0.6252 / 0.6975 (-0.0723) | 0.7135 / 0.6733 (+0.0401) | +−+ | mixed |
| slot1/object | lift | 3.3755 / 3.0906 (+0.2849) | 2.9512 / 3.2923 (-0.3412) | 3.3676 / 3.1783 (+0.1894) | +−+ | mixed |
| slot1/object | supports | s42 BU0 S/E/J 783812/116414/3699696, CURB 783812/129368/3699696 | s43 BU0 S/E/J 783812/129941/3699696, CURB 783812/126972/3699696 | s44 BU0 S/E/J 783812/136906/3699696, CURB 783812/127494/3699696 | | |
| slot4/scene | E1 | 0.0490 / 0.0509 (-0.0019) | 0.0447 / 0.0408 (+0.0039) | 0.0422 / 0.0420 (+0.0002) | −++ | mixed |
| slot4/scene | U1 | 0.0211 / 0.0224 (-0.0013) | 0.0172 / 0.0202 (-0.0031) | 0.0163 / 0.0158 (+0.0004) | −−+ | mixed |
| slot4/scene | precision | 0.8129 / 0.8100 (+0.0029) | 0.8299 / 0.7909 (+0.0390) | 0.8293 / 0.8324 (-0.0031) | ++− | mixed |
| slot4/scene | lift | 1.2466 / 1.2421 (+0.0045) | 1.2726 / 1.2128 (+0.0599) | 1.2717 / 1.2765 (-0.0048) | ++− | mixed |
| slot4/scene | supports | s42 BU0 S/E/J 4149875/249946/6363760, CURB 4149875/260731/6363760 | s43 BU0 S/E/J 4149875/223451/6363760, CURB 4149875/214243/6363760 | s44 BU0 S/E/J 4149875/211074/6363760, CURB 4149875/209159/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3349 / 0.3551 (-0.0201) | 0.3556 / 0.3637 (-0.0081) | 0.3869 / 0.3737 (+0.0131) | −−+ | mixed |
| slot1/object | near U1 | 0.1212 / 0.1355 (-0.0143) | 0.1346 / 0.1378 (-0.0032) | 0.1345 / 0.1150 (+0.0195) | −−+ | mixed |
| slot1/object | near precision | 0.4262 / 0.4133 (+0.0129) | 0.4152 / 0.4150 (+0.0002) | 0.4360 / 0.4662 (-0.0302) | ++− | mixed |
| slot4/scene | near E1 | 0.2129 / 0.2304 (-0.0175) | 0.2051 / 0.2078 (-0.0027) | 0.2219 / 0.1948 (+0.0272) | −−+ | mixed |
| slot4/scene | near U1 | 0.1420 / 0.1501 (-0.0080) | 0.1362 / 0.1381 (-0.0019) | 0.1411 / 0.1312 (+0.0098) | −−+ | mixed |
| slot4/scene | near precision | 0.7375 / 0.7421 (-0.0046) | 0.7384 / 0.7383 (+0.0001) | 0.7468 / 0.7356 (+0.0112) | −++ | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_nus_s42_e009 | True | 0.692850 | 0.692850 |
| CURB_nus_s43_e009 | True | 0.693673 | 0.693673 |
| CURB_nus_s44_e009 | True | 0.692375 | 0.692375 |
| BU0_nus_s42_e009 | True | 0.695026 | 0.695026 |
| BU0_nus_s43_e009 | True | 0.682281 | 0.682281 |
| BU0_nus_s44_e009 | True | 0.692928 | 0.692928 |
