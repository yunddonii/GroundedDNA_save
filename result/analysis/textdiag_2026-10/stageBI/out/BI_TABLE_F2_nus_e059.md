# T2CT SR nus e059 — BU0TKE vs BU0, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). BU0TKE − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4166 / 0.4194 / -0.0029 [-0.0116, +0.0056] ○ (n=637) | 0.4196 / 0.4301 / -0.0105 [-0.0185, -0.0015] ▼ (n=637) | 0.4346 / 0.4113 / +0.0232 [+0.0147, +0.0325] ▲ (n=637) | mixed |
| scene | 0.5963 / 0.5980 / -0.0017 [-0.0061, +0.0030] ○ (n=844) | 0.5953 / 0.6046 / -0.0093 [-0.0138, -0.0045] ▼ (n=844) | 0.5957 / 0.6057 / -0.0100 [-0.0149, -0.0050] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4190 / 0.3852 / +0.0339 [+0.0238, +0.0447] ▲ (n=637) | 0.3749 / 0.3763 / -0.0015 [-0.0128, +0.0104] ○ (n=637) | 0.3898 / 0.3789 / +0.0109 [+0.0016, +0.0211] ▲ (n=637) | mixed |
| slot4/scene | 0.5781 / 0.5700 / +0.0080 [+0.0026, +0.0142] ▲ (n=844) | 0.5835 / 0.5808 / +0.0026 [-0.0031, +0.0083] ○ (n=844) | 0.5915 / 0.5771 / +0.0144 [+0.0079, +0.0206] ▲ (n=844) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TKE / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.1471 / 0.1098 / +0.0373 [+0.0262, +0.0489] ▲ (n=637) | 0.1014 / 0.0980 / +0.0034 [-0.0090, +0.0161] ○ (n=637) | 0.1129 / 0.1062 / +0.0067 [-0.0039, +0.0171] ○ (n=637) | mixed |
| slot4/scene | 0.0247 / 0.0159 / +0.0088 [+0.0028, +0.0152] ▲ (n=844) | 0.0349 / 0.0290 / +0.0059 [-0.0004, +0.0121] ○ (n=844) | 0.0435 / 0.0188 / +0.0247 [+0.0175, +0.0317] ▲ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TKE / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0985 / 0.0936 (+0.0050) | 0.0976 / 0.0953 (+0.0023) | 0.0898 / 0.0956 (-0.0058) | ++− | mixed |
| slot1/object | U1 | 0.0090 / 0.0126 (-0.0036) | 0.0112 / 0.0137 (-0.0025) | 0.0114 / 0.0104 (+0.0010) | −−+ | mixed |
| slot1/object | precision | 0.7472 / 0.6663 (+0.0808) | 0.7007 / 0.6519 (+0.0488) | 0.6790 / 0.7114 (-0.0325) | ++− | mixed |
| slot1/object | lift | 3.5268 / 3.1452 (+0.3816) | 3.3073 / 3.0772 (+0.2301) | 3.2048 / 3.3581 (-0.1533) | ++− | mixed |
| slot1/object | supports | s42 BU0TKE S/E/J 783812/103370/3699696, BU0 783812/110061/3699696 | s43 BU0TKE S/E/J 783812/109127/3699696, BU0 783812/114553/3699696 | s44 BU0TKE S/E/J 783812/103624/3699696, BU0 783812/105306/3699696 | | |
| slot4/scene | E1 | 0.0406 / 0.0449 (-0.0042) | 0.0335 / 0.0419 (-0.0084) | 0.0329 / 0.0466 (-0.0137) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0187 / 0.0196 (-0.0009) | 0.0103 / 0.0109 (-0.0006) | 0.0111 / 0.0150 (-0.0039) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8031 / 0.8109 (-0.0078) | 0.8586 / 0.8781 (-0.0195) | 0.8476 / 0.8537 (-0.0061) | −−− | same sign − (3/3) |
| slot4/scene | lift | 1.2315 / 1.2435 (-0.0120) | 1.3167 / 1.3466 (-0.0299) | 1.2998 / 1.3091 (-0.0093) | −−− | same sign − (3/3) |
| slot4/scene | supports | s42 BU0TKE S/E/J 4149875/210009/6363760, BU0 4149875/229563/6363760 | s43 BU0TKE S/E/J 4149875/161885/6363760, BU0 4149875/198152/6363760 | s44 BU0TKE S/E/J 4149875/161051/6363760, BU0 4149875/226398/6363760 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.3853 / 0.3218 (+0.0636) | 0.3230 / 0.3409 (-0.0180) | 0.3442 / 0.3290 (+0.0152) | +−+ | mixed |
| slot1/object | near U1 | 0.1283 / 0.1224 (+0.0059) | 0.1286 / 0.1408 (-0.0122) | 0.1216 / 0.1163 (+0.0053) | +−+ | mixed |
| slot1/object | near precision | 0.4467 / 0.4141 (+0.0326) | 0.4030 / 0.3943 (+0.0087) | 0.4321 / 0.4320 (+0.0001) | +++ | same sign + (3/3) |
| slot4/scene | near E1 | 0.2087 / 0.1960 (+0.0127) | 0.1962 / 0.1783 (+0.0179) | 0.2024 / 0.2031 (-0.0007) | ++− | mixed |
| slot4/scene | near U1 | 0.1242 / 0.1502 (-0.0260) | 0.1233 / 0.1242 (-0.0009) | 0.1206 / 0.1384 (-0.0178) | −−− | same sign − (3/3) |
| slot4/scene | near precision | 0.7590 / 0.7098 (+0.0492) | 0.7489 / 0.7291 (+0.0198) | 0.7588 / 0.7334 (+0.0255) | +++ | same sign + (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_nus_s42_e059 | True | 0.669055 | 0.669055 |
| BU0_nus_s43_e059 | True | 0.681026 | 0.681026 |
| BU0_nus_s44_e059 | True | 0.682531 | 0.682531 |
| BU0TKE_nus_s42_e059 | True | 0.670893 | 0.670893 |
| BU0TKE_nus_s43_e059 | True | 0.667922 | 0.667922 |
| BU0TKE_nus_s44_e059 | True | 0.668156 | 0.668156 |
