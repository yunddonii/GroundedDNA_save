# T2CT SR nus e009 — BU0TKE vs BU0, seeds 42 / 43 / 44

PRIMARY endpoint. BU0TKE − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4178 / 0.4200 / -0.0022 [-0.0106, +0.0048] ○ (n=637) | 0.4450 / 0.4382 / +0.0068 [-0.0024, +0.0159] ○ (n=637) | 0.4357 / 0.4589 / -0.0232 [-0.0320, -0.0144] ▼ (n=637) | mixed |
| scene | 0.6047 / 0.6219 / -0.0173 [-0.0215, -0.0130] ▼ (n=844) | 0.6139 / 0.5997 / +0.0141 [+0.0099, +0.0186] ▲ (n=844) | 0.6200 / 0.6082 / +0.0118 [+0.0077, +0.0163] ▲ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3925 / 0.3982 / -0.0057 [-0.0179, +0.0055] ○ (n=637) | 0.4022 / 0.3850 / +0.0172 [+0.0062, +0.0280] ▲ (n=637) | 0.3886 / 0.4109 / -0.0223 [-0.0331, -0.0100] ▼ (n=637) | mixed |
| slot4/scene | 0.5869 / 0.5864 / +0.0006 [-0.0048, +0.0064] ○ (n=844) | 0.5882 / 0.5795 / +0.0087 [+0.0029, +0.0137] ▲ (n=844) | 0.6032 / 0.5889 / +0.0142 [+0.0075, +0.0205] ▲ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1015 / 0.1180 / -0.0165 [-0.0293, -0.0048] ▼ (n=637) | 0.1114 / 0.0913 / +0.0200 [+0.0084, +0.0316] ▲ (n=637) | 0.0993 / 0.1120 / -0.0127 [-0.0262, +0.0011] ○ (n=637) | mixed |
| slot4/scene | 0.0301 / 0.0154 / +0.0146 [+0.0086, +0.0210] ▲ (n=844) | 0.0241 / 0.0275 / -0.0034 [-0.0097, +0.0028] ○ (n=844) | 0.0406 / 0.0327 / +0.0078 [+0.0011, +0.0144] ▲ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TKE / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0997 / 0.1062 (-0.0065) | 0.1239 / 0.1037 (+0.0203) | 0.1067 / 0.1246 (-0.0179) | −+− | mixed |
| slot1/object | U1 | 0.0119 / 0.0114 (+0.0005) | 0.0110 / 0.0167 (-0.0057) | 0.0139 / 0.0135 (+0.0005) | +−+ | mixed |
| slot1/object | precision | 0.6930 / 0.7151 (-0.0221) | 0.7525 / 0.6252 (+0.1273) | 0.6734 / 0.7135 (-0.0400) | −+− | mixed |
| slot1/object | lift | 3.2712 / 3.3755 (-0.1043) | 3.5521 / 2.9512 (+0.6009) | 3.1788 / 3.3676 (-0.1889) | −+− | mixed |
| slot1/object | supports | s42 BU0TKE S/E/J 783812/112732/3699696, BU0 783812/116414/3699696 | s43 BU0TKE S/E/J 783812/129055/3699696, BU0 783812/129941/3699696 | s44 BU0TKE S/E/J 783812/124164/3699696, BU0 783812/136906/3699696 | | |
| slot4/scene | E1 | 0.0427 / 0.0490 (-0.0062) | 0.0394 / 0.0447 (-0.0053) | 0.0500 / 0.0422 (+0.0079) | −−+ | mixed |
| slot4/scene | U1 | 0.0158 / 0.0211 (-0.0053) | 0.0158 / 0.0172 (-0.0013) | 0.0164 / 0.0163 (+0.0002) | −−+ | mixed |
| slot4/scene | precision | 0.8351 / 0.8129 (+0.0221) | 0.8235 / 0.8299 (-0.0064) | 0.8509 / 0.8293 (+0.0216) | +−+ | mixed |
| slot4/scene | lift | 1.2806 / 1.2466 (+0.0340) | 1.2627 / 1.2726 (-0.0099) | 1.3048 / 1.2717 (+0.0331) | +−+ | mixed |
| slot4/scene | supports | s42 BU0TKE S/E/J 4149875/212405/6363760, BU0 4149875/249946/6363760 | s43 BU0TKE S/E/J 4149875/198477/6363760, BU0 4149875/223451/6363760 | s44 BU0TKE S/E/J 4149875/244041/6363760, BU0 4149875/211074/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3549 / 0.3349 (+0.0199) | 0.3426 / 0.3556 (-0.0130) | 0.3428 / 0.3869 (-0.0440) | +−− | mixed |
| slot1/object | near U1 | 0.1228 / 0.1212 (+0.0016) | 0.1219 / 0.1346 (-0.0127) | 0.1248 / 0.1345 (-0.0097) | +−− | mixed |
| slot1/object | near precision | 0.4371 / 0.4262 (+0.0109) | 0.4303 / 0.4152 (+0.0151) | 0.4248 / 0.4360 (-0.0112) | ++− | mixed |
| slot4/scene | near E1 | 0.2175 / 0.2129 (+0.0046) | 0.2174 / 0.2051 (+0.0123) | 0.2285 / 0.2219 (+0.0066) | +++ | same sign + (3/3) |
| slot4/scene | near U1 | 0.1325 / 0.1420 (-0.0096) | 0.1247 / 0.1362 (-0.0115) | 0.1246 / 0.1411 (-0.0165) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7548 / 0.7375 (+0.0173) | 0.7657 / 0.7384 (+0.0272) | 0.7747 / 0.7468 (+0.0279) | +++ | same sign + (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_nus_s42_e009 | True | 0.695026 | 0.695026 |
| BU0_nus_s43_e009 | True | 0.682281 | 0.682281 |
| BU0_nus_s44_e009 | True | 0.692928 | 0.692928 |
| BU0TKE_nus_s42_e009 | True | 0.676174 | 0.676174 |
| BU0TKE_nus_s43_e009 | True | 0.697024 | 0.697024 |
| BU0TKE_nus_s44_e009 | True | 0.692873 | 0.692873 |
