# T2CT SR nus e004 — CURT2 vs CURB, seeds 42 / 43 / 44

early endpoint (descriptive). CURT2 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4577 / 0.4531 / +0.0046 [-0.0049, +0.0140] ○ (n=637) | 0.4613 / 0.4707 / -0.0094 [-0.0187, -0.0001] ▼ (n=637) | 0.4709 / 0.4727 / -0.0018 [-0.0097, +0.0062] ○ (n=637) | mixed |
| scene | 0.6188 / 0.6170 / +0.0017 [-0.0031, +0.0066] ○ (n=844) | 0.6250 / 0.6313 / -0.0063 [-0.0116, -0.0014] ▼ (n=844) | 0.6282 / 0.6233 / +0.0050 [+0.0002, +0.0095] ▲ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4410 / 0.4330 / +0.0080 [-0.0030, +0.0192] ○ (n=637) | 0.4307 / 0.4076 / +0.0231 [+0.0119, +0.0341] ▲ (n=637) | 0.4261 / 0.4316 / -0.0054 [-0.0161, +0.0074] ○ (n=637) | mixed |
| slot4/scene | 0.5837 / 0.5956 / -0.0119 [-0.0178, -0.0058] ▼ (n=844) | 0.5776 / 0.5833 / -0.0057 [-0.0113, +0.0000] ○ (n=844) | 0.5943 / 0.5879 / +0.0064 [-0.0006, +0.0132] ○ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1512 / 0.1291 / +0.0221 [+0.0102, +0.0355] ▲ (n=637) | 0.1392 / 0.1042 / +0.0350 [+0.0232, +0.0464] ▲ (n=637) | 0.1294 / 0.1212 / +0.0083 [-0.0037, +0.0218] ○ (n=637) | mixed |
| slot4/scene | 0.0169 / 0.0291 / -0.0122 [-0.0191, -0.0058] ▼ (n=844) | 0.0064 / 0.0072 / -0.0008 [-0.0070, +0.0057] ○ (n=844) | 0.0260 / 0.0198 / +0.0062 [-0.0016, +0.0140] ○ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CURT2 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1324 / 0.1481 (-0.0157) | 0.1160 / 0.1345 (-0.0185) | 0.1176 / 0.1419 (-0.0243) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0095 / 0.0152 (-0.0057) | 0.0096 / 0.0152 (-0.0056) | 0.0102 / 0.0125 (-0.0023) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.7886 / 0.7232 (+0.0654) | 0.7646 / 0.7042 (+0.0604) | 0.7554 / 0.7534 (+0.0020) | +++ | same sign + (3/3) |
| slot1/object | lift | 3.7223 / 3.4135 (+0.3088) | 3.6089 / 3.3237 (+0.2851) | 3.5655 / 3.5560 (+0.0095) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 CURT2 S/E/J 783812/131571/3699696, CURB 783812/160504/3699696 | s43 CURT2 S/E/J 783812/118945/3699696, CURB 783812/149730/3699696 | s44 CURT2 S/E/J 783812/122004/3699696, CURB 783812/147640/3699696 | | |
| slot4/scene | E1 | 0.0356 / 0.0440 (-0.0085) | 0.0355 / 0.0411 (-0.0057) | 0.0409 / 0.0463 (-0.0054) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0138 / 0.0175 (-0.0037) | 0.0124 / 0.0174 (-0.0050) | 0.0128 / 0.0142 (-0.0014) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8284 / 0.8247 (+0.0037) | 0.8425 / 0.8155 (+0.0270) | 0.8566 / 0.8590 (-0.0025) | ++− | mixed |
| slot4/scene | lift | 1.2703 / 1.2647 (+0.0056) | 1.2920 / 1.2505 (+0.0414) | 1.3135 / 1.3173 (-0.0038) | ++− | mixed |
| slot4/scene | supports | s42 CURT2 S/E/J 4149875/178119/6363760, CURB 4149875/221553/6363760 | s43 CURT2 S/E/J 4149875/174684/6363760, CURB 4149875/209251/6363760 | s44 CURT2 S/E/J 4149875/198231/6363760, CURB 4149875/223707/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3814 / 0.4017 (-0.0203) | 0.4123 / 0.3965 (+0.0158) | 0.4071 / 0.3667 (+0.0405) | −++ | mixed |
| slot1/object | near U1 | 0.1087 / 0.1258 (-0.0172) | 0.1360 / 0.1331 (+0.0029) | 0.1330 / 0.1106 (+0.0224) | −++ | mixed |
| slot1/object | near precision | 0.4855 / 0.4618 (+0.0237) | 0.4490 / 0.4447 (+0.0043) | 0.4514 / 0.4712 (-0.0197) | ++− | mixed |
| slot4/scene | near E1 | 0.1994 / 0.2213 (-0.0219) | 0.2040 / 0.2066 (-0.0026) | 0.2162 / 0.1965 (+0.0197) | −−+ | mixed |
| slot4/scene | near U1 | 0.1286 / 0.1293 (-0.0007) | 0.1377 / 0.1454 (-0.0076) | 0.1256 / 0.1258 (-0.0002) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7440 / 0.7623 (-0.0183) | 0.7352 / 0.7270 (+0.0082) | 0.7633 / 0.7454 (+0.0180) | −++ | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_nus_s42_e004 | True | 0.701658 | 0.701658 |
| CURB_nus_s43_e004 | True | 0.712127 | 0.712127 |
| CURB_nus_s44_e004 | True | 0.704497 | 0.704497 |
| CURT2_nus_s42_e004 | True | 0.699679 | 0.699679 |
| CURT2_nus_s43_e004 | True | 0.704227 | 0.704227 |
| CURT2_nus_s44_e004 | True | 0.705316 | 0.705316 |
