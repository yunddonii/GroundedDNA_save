# T2CT SR nus e009 — BU0TW vs BU0, seeds 42 / 43 / 44

PRIMARY endpoint. BU0TW − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4281 / 0.4200 / +0.0080 [+0.0007, +0.0156] ▲ (n=637) | 0.4290 / 0.4382 / -0.0093 [-0.0175, -0.0012] ▼ (n=637) | 0.4576 / 0.4589 / -0.0013 [-0.0090, +0.0072] ○ (n=637) | mixed |
| scene | 0.6108 / 0.6219 / -0.0112 [-0.0154, -0.0067] ▼ (n=844) | 0.6005 / 0.5997 / +0.0007 [-0.0037, +0.0048] ○ (n=844) | 0.6204 / 0.6082 / +0.0122 [+0.0073, +0.0171] ▲ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3898 / 0.3982 / -0.0084 [-0.0204, +0.0040] ○ (n=637) | 0.3820 / 0.3850 / -0.0030 [-0.0156, +0.0091] ○ (n=637) | 0.4022 / 0.4109 / -0.0087 [-0.0188, +0.0023] ○ (n=637) | mixed |
| slot4/scene | 0.5837 / 0.5864 / -0.0026 [-0.0081, +0.0028] ○ (n=844) | 0.5929 / 0.5795 / +0.0134 [+0.0072, +0.0189] ▲ (n=844) | 0.5871 / 0.5889 / -0.0019 [-0.0073, +0.0035] ○ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1042 / 0.1180 / -0.0139 [-0.0265, -0.0009] ▼ (n=637) | 0.0938 / 0.0913 / +0.0025 [-0.0114, +0.0159] ○ (n=637) | 0.1019 / 0.1120 / -0.0101 [-0.0220, +0.0024] ○ (n=637) | mixed |
| slot4/scene | 0.0215 / 0.0154 / +0.0060 [-0.0002, +0.0122] ○ (n=844) | 0.0435 / 0.0275 / +0.0160 [+0.0091, +0.0224] ▲ (n=844) | 0.0208 / 0.0327 / -0.0119 [-0.0180, -0.0060] ▼ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TW / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1164 / 0.1062 (+0.0102) | 0.1015 / 0.1037 (-0.0021) | 0.1173 / 0.1246 (-0.0074) | +−− | mixed |
| slot1/object | U1 | 0.0160 / 0.0114 (+0.0046) | 0.0102 / 0.0167 (-0.0065) | 0.0140 / 0.0135 (+0.0006) | +−+ | mixed |
| slot1/object | precision | 0.6615 / 0.7151 (-0.0536) | 0.7280 / 0.6252 (+0.1027) | 0.6921 / 0.7135 (-0.0214) | −+− | mixed |
| slot1/object | lift | 3.1223 / 3.3755 (-0.2532) | 3.4362 / 2.9512 (+0.4850) | 3.2668 / 3.3676 (-0.1008) | −+− | mixed |
| slot1/object | supports | s42 BU0TW S/E/J 783812/137978/3699696, BU0 783812/116414/3699696 | s43 BU0TW S/E/J 783812/109308/3699696, BU0 783812/129941/3699696 | s44 BU0TW S/E/J 783812/132791/3699696, BU0 783812/136906/3699696 | | |
| slot4/scene | E1 | 0.0444 / 0.0490 (-0.0045) | 0.0464 / 0.0447 (+0.0017) | 0.0431 / 0.0422 (+0.0010) | −++ | mixed |
| slot4/scene | U1 | 0.0164 / 0.0211 (-0.0048) | 0.0187 / 0.0172 (+0.0015) | 0.0198 / 0.0163 (+0.0036) | −++ | mixed |
| slot4/scene | precision | 0.8358 / 0.8129 (+0.0229) | 0.8231 / 0.8299 (-0.0068) | 0.8030 / 0.8293 (-0.0263) | +−− | mixed |
| slot4/scene | lift | 1.2818 / 1.2466 (+0.0351) | 1.2622 / 1.2726 (-0.0104) | 1.2313 / 1.2717 (-0.0403) | +−− | mixed |
| slot4/scene | supports | s42 BU0TW S/E/J 4149875/220590/6363760, BU0 4149875/249946/6363760 | s43 BU0TW S/E/J 4149875/234026/6363760, BU0 4149875/223451/6363760 | s44 BU0TW S/E/J 4149875/222968/6363760, BU0 4149875/211074/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3575 / 0.3349 (+0.0225) | 0.3291 / 0.3556 (-0.0265) | 0.3611 / 0.3869 (-0.0258) | +−− | mixed |
| slot1/object | near U1 | 0.1285 / 0.1212 (+0.0073) | 0.1285 / 0.1346 (-0.0061) | 0.1216 / 0.1345 (-0.0129) | +−− | mixed |
| slot1/object | near precision | 0.4279 / 0.4262 (+0.0017) | 0.4077 / 0.4152 (-0.0075) | 0.4439 / 0.4360 (+0.0079) | +−+ | mixed |
| slot4/scene | near E1 | 0.1846 / 0.2129 (-0.0283) | 0.2191 / 0.2051 (+0.0140) | 0.2014 / 0.2219 (-0.0206) | −+− | mixed |
| slot4/scene | near U1 | 0.1151 / 0.1420 (-0.0269) | 0.1341 / 0.1362 (-0.0021) | 0.1343 / 0.1411 (-0.0068) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7504 / 0.7375 (+0.0129) | 0.7538 / 0.7384 (+0.0154) | 0.7376 / 0.7468 (-0.0092) | ++− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_nus_s42_e009 | True | 0.695026 | 0.695026 |
| BU0_nus_s43_e009 | True | 0.682281 | 0.682281 |
| BU0_nus_s44_e009 | True | 0.692928 | 0.692928 |
| BU0TW_nus_s42_e009 | True | 0.683101 | 0.683101 |
| BU0TW_nus_s43_e009 | True | 0.675010 | 0.675010 |
| BU0TW_nus_s44_e009 | True | 0.698650 | 0.698650 |
