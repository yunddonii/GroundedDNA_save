# T2CT SR nus e059 — BU0TW vs BU0, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). BU0TW − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4064 / 0.4194 / -0.0130 [-0.0210, -0.0048] ▼ (n=637) | 0.4143 / 0.4301 / -0.0157 [-0.0252, -0.0065] ▼ (n=637) | 0.4424 / 0.4113 / +0.0310 [+0.0227, +0.0402] ▲ (n=637) | mixed |
| scene | 0.6088 / 0.5980 / +0.0108 [+0.0066, +0.0150] ▲ (n=844) | 0.5946 / 0.6046 / -0.0100 [-0.0145, -0.0057] ▼ (n=844) | 0.6117 / 0.6057 / +0.0060 [+0.0013, +0.0105] ▲ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3863 / 0.3852 / +0.0011 [-0.0110, +0.0121] ○ (n=637) | 0.3678 / 0.3763 / -0.0085 [-0.0199, +0.0036] ○ (n=637) | 0.3883 / 0.3789 / +0.0094 [-0.0012, +0.0198] ○ (n=637) | mixed |
| slot4/scene | 0.5903 / 0.5700 / +0.0202 [+0.0146, +0.0266] ▲ (n=844) | 0.5892 / 0.5808 / +0.0084 [+0.0027, +0.0145] ▲ (n=844) | 0.5877 / 0.5771 / +0.0105 [+0.0051, +0.0161] ▲ (n=844) | consistent increase |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1174 / 0.1098 / +0.0076 [-0.0061, +0.0197] ○ (n=637) | 0.0938 / 0.0980 / -0.0042 [-0.0168, +0.0090] ○ (n=637) | 0.1121 / 0.1062 / +0.0059 [-0.0055, +0.0171] ○ (n=637) | mixed |
| slot4/scene | 0.0360 / 0.0159 / +0.0201 [+0.0139, +0.0272] ▲ (n=844) | 0.0417 / 0.0290 / +0.0127 [+0.0065, +0.0194] ▲ (n=844) | 0.0297 / 0.0188 / +0.0109 [+0.0050, +0.0168] ▲ (n=844) | consistent increase |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TW / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0842 / 0.0936 (-0.0094) | 0.0921 / 0.0953 (-0.0032) | 0.0912 / 0.0956 (-0.0044) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0091 / 0.0126 (-0.0035) | 0.0121 / 0.0137 (-0.0016) | 0.0125 / 0.0104 (+0.0021) | −−+ | mixed |
| slot1/object | precision | 0.7127 / 0.6663 (+0.0464) | 0.6724 / 0.6519 (+0.0205) | 0.6621 / 0.7114 (-0.0493) | ++− | mixed |
| slot1/object | lift | 3.3640 / 3.1452 (+0.2188) | 3.1740 / 3.0772 (+0.0969) | 3.1254 / 3.3581 (-0.2327) | ++− | mixed |
| slot1/object | supports | s42 BU0TW S/E/J 783812/92576/3699696, BU0 783812/110061/3699696 | s43 BU0TW S/E/J 783812/107362/3699696, BU0 783812/114553/3699696 | s44 BU0TW S/E/J 783812/107980/3699696, BU0 783812/105306/3699696 | | |
| slot4/scene | E1 | 0.0487 / 0.0449 (+0.0039) | 0.0504 / 0.0419 (+0.0084) | 0.0400 / 0.0466 (-0.0066) | ++− | mixed |
| slot4/scene | U1 | 0.0174 / 0.0196 (-0.0022) | 0.0234 / 0.0109 (+0.0125) | 0.0150 / 0.0150 (+0.0001) | −++ | mixed |
| slot4/scene | precision | 0.8401 / 0.8109 (+0.0292) | 0.8011 / 0.8781 (-0.0770) | 0.8330 / 0.8537 (-0.0207) | +−− | mixed |
| slot4/scene | lift | 1.2883 / 1.2435 (+0.0448) | 1.2285 / 1.3466 (-0.1180) | 1.2773 / 1.3091 (-0.0318) | +−− | mixed |
| slot4/scene | supports | s42 BU0TW S/E/J 4149875/240663/6363760, BU0 4149875/229563/6363760 | s43 BU0TW S/E/J 4149875/260931/6363760, BU0 4149875/198152/6363760 | s44 BU0TW S/E/J 4149875/199157/6363760, BU0 4149875/226398/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3495 / 0.3218 (+0.0278) | 0.3156 / 0.3409 (-0.0253) | 0.3453 / 0.3290 (+0.0163) | +−+ | mixed |
| slot1/object | near U1 | 0.1243 / 0.1224 (+0.0020) | 0.1306 / 0.1408 (-0.0102) | 0.1241 / 0.1163 (+0.0078) | +−+ | mixed |
| slot1/object | near precision | 0.4304 / 0.4141 (+0.0163) | 0.3939 / 0.3943 (-0.0005) | 0.4280 / 0.4320 (-0.0040) | +−− | mixed |
| slot4/scene | near E1 | 0.1854 / 0.1960 (-0.0106) | 0.2058 / 0.1783 (+0.0274) | 0.1835 / 0.2031 (-0.0196) | −+− | mixed |
| slot4/scene | near U1 | 0.1176 / 0.1502 (-0.0326) | 0.1269 / 0.1242 (+0.0027) | 0.1130 / 0.1384 (-0.0254) | −+− | mixed |
| slot4/scene | near precision | 0.7472 / 0.7098 (+0.0374) | 0.7524 / 0.7291 (+0.0233) | 0.7528 / 0.7334 (+0.0194) | +++ | same sign + (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_nus_s42_e059 | True | 0.669055 | 0.669055 |
| BU0_nus_s43_e059 | True | 0.681026 | 0.681026 |
| BU0_nus_s44_e059 | True | 0.682531 | 0.682531 |
| BU0TW_nus_s42_e059 | True | 0.671085 | 0.671085 |
| BU0TW_nus_s43_e059 | True | 0.667252 | 0.667252 |
| BU0TW_nus_s44_e059 | True | 0.682231 | 0.682231 |
