# TCX SR nus e009 — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44

PRIMARY endpoint. TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is tcx_verdict.py.

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4163 / 0.4420 / -0.0257 [-0.0335, -0.0174] ▼ (n=637) | 0.4192 / 0.4493 / -0.0301 [-0.0385, -0.0222] ▼ (n=637) | 0.4396 / 0.4450 / -0.0054 [-0.0138, +0.0031] ○ (n=637) | mixed |
| scene | 0.6135 / 0.6240 / -0.0105 [-0.0154, -0.0056] ▼ (n=844) | 0.6172 / 0.6171 / +0.0001 [-0.0043, +0.0046] ○ (n=844) | 0.6149 / 0.6258 / -0.0110 [-0.0157, -0.0059] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4063 / 0.4052 / +0.0012 [-0.0102, +0.0130] ○ (n=637) | 0.3960 / 0.4020 / -0.0059 [-0.0180, +0.0054] ○ (n=637) | 0.4287 / 0.4358 / -0.0071 [-0.0185, +0.0042] ○ (n=637) | mixed |
| slot4/scene | 0.5823 / 0.5999 / -0.0176 [-0.0231, -0.0115] ▼ (n=844) | 0.5875 / 0.5842 / +0.0033 [-0.0019, +0.0086] ○ (n=844) | 0.5873 / 0.5814 / +0.0058 [-0.0004, +0.0119] ○ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1017 / 0.1036 (-0.0019) | 0.1019 / 0.1061 (-0.0043) | 0.1222 / 0.1192 (+0.0031) | −−+ | mixed |
| slot1/object | U1 | 0.0110 / 0.0097 (+0.0013) | 0.0160 / 0.0113 (+0.0047) | 0.0182 / 0.0134 (+0.0048) | +++ | same sign + (3/3) |
| slot1/object | precision | 0.7126 / 0.7407 (-0.0281) | 0.6315 / 0.7170 (-0.0855) | 0.6433 / 0.7050 (-0.0617) | −−− | same sign − (3/3) |
| slot1/object | lift | 3.3636 / 3.4963 (-0.1327) | 2.9808 / 3.3845 (-0.4037) | 3.0366 / 3.3278 (-0.2912) | −−− | same sign − (3/3) |
| slot1/object | supports | s42 TC S/E/J 783812/111900/3699696, BASE 783812/109629/3699696 | s43 TC S/E/J 783812/126443/3699696, BASE 783812/116028/3699696 | s44 TC S/E/J 783812/148922/3699696, BASE 783812/132479/3699696 | | |
| slot4/scene | E1 | 0.0463 / 0.0529 (-0.0066) | 0.0424 / 0.0391 (+0.0033) | 0.0412 / 0.0393 (+0.0019) | −++ | mixed |
| slot4/scene | U1 | 0.0163 / 0.0182 (-0.0018) | 0.0175 / 0.0131 (+0.0043) | 0.0158 / 0.0232 (-0.0073) | −+− | mixed |
| slot4/scene | precision | 0.8416 / 0.8450 (-0.0034) | 0.8198 / 0.8479 (-0.0281) | 0.8301 / 0.7610 (+0.0691) | −−+ | mixed |
| slot4/scene | lift | 1.2906 / 1.2958 (-0.0052) | 1.2572 / 1.3002 (-0.0431) | 1.2729 / 1.1669 (+0.1060) | −−+ | mixed |
| slot4/scene | supports | s42 TC S/E/J 4149875/228289/6363760, BASE 4149875/259651/6363760 | s43 TC S/E/J 4149875/214796/6363760, BASE 4149875/191313/6363760 | s44 TC S/E/J 4149875/206096/6363760, BASE 4149875/214425/6363760 | | |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BASE_nus_s42_e009 | True | 0.701168 | 0.701168 |
| BASE_nus_s43_e009 | True | 0.693680 | 0.693680 |
| BASE_nus_s44_e009 | True | 0.702634 | 0.702634 |
| CTRL_nus_s42_e009 | True | 0.701168 | 0.701168 |
| TC_nus_s42_e009 | True | 0.677437 | 0.677437 |
| TC_nus_s43_e009 | True | 0.686895 | 0.686895 |
| TC_nus_s44_e009 | True | 0.688631 | 0.688631 |
