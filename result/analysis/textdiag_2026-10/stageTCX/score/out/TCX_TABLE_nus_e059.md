# TCX SR nus e059 — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is tcx_verdict.py.

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.3883 / 0.4227 / -0.0344 [-0.0429, -0.0257] ▼ (n=637) | 0.4180 / 0.4131 / +0.0049 [-0.0033, +0.0130] ○ (n=637) | 0.4267 / 0.4268 / -0.0001 [-0.0087, +0.0081] ○ (n=637) | mixed |
| scene | 0.5887 / 0.6096 / -0.0209 [-0.0256, -0.0161] ▼ (n=844) | 0.6027 / 0.6003 / +0.0025 [-0.0024, +0.0070] ○ (n=844) | 0.6003 / 0.6108 / -0.0106 [-0.0148, -0.0059] ▼ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.3959 / 0.4021 / -0.0061 [-0.0185, +0.0063] ○ (n=637) | 0.3873 / 0.3775 / +0.0099 [-0.0023, +0.0224] ○ (n=637) | 0.3857 / 0.3961 / -0.0104 [-0.0220, +0.0008] ○ (n=637) | mixed |
| slot4/scene | 0.5810 / 0.5860 / -0.0050 [-0.0100, +0.0001] ○ (n=844) | 0.5772 / 0.5765 / +0.0007 [-0.0042, +0.0058] ○ (n=844) | 0.5788 / 0.5851 / -0.0063 [-0.0116, -0.0006] ▼ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1020 / 0.1027 (-0.0006) | 0.0984 / 0.0925 (+0.0060) | 0.0986 / 0.1000 (-0.0014) | −+− | mixed |
| slot1/object | U1 | 0.0185 / 0.0157 (+0.0027) | 0.0149 / 0.0127 (+0.0021) | 0.0132 / 0.0172 (-0.0039) | ++− | mixed |
| slot1/object | precision | 0.5978 / 0.6372 (-0.0394) | 0.6404 / 0.6617 (-0.0212) | 0.6674 / 0.6104 (+0.0570) | −−+ | mixed |
| slot1/object | lift | 2.8217 / 3.0075 (-0.1858) | 3.0229 / 3.1232 (-0.1003) | 3.1501 / 2.8810 (+0.2691) | −−+ | mixed |
| slot1/object | supports | s42 TC S/E/J 783812/133802/3699696, BASE 783812/126297/3699696 | s43 TC S/E/J 783812/120458/3699696, BASE 783812/109525/3699696 | s44 TC S/E/J 783812/115835/3699696, BASE 783812/128438/3699696 | | |
| slot4/scene | E1 | 0.0406 / 0.0431 (-0.0025) | 0.0369 / 0.0370 (-0.0001) | 0.0382 / 0.0429 (-0.0047) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0177 / 0.0192 (-0.0015) | 0.0170 / 0.0142 (+0.0028) | 0.0167 / 0.0184 (-0.0017) | −+− | mixed |
| slot4/scene | precision | 0.8111 / 0.8077 (+0.0034) | 0.8029 / 0.8298 (-0.0269) | 0.8107 / 0.8138 (-0.0032) | +−− | mixed |
| slot4/scene | lift | 1.2438 / 1.2386 (+0.0052) | 1.2313 / 1.2726 (-0.0413) | 1.2431 / 1.2480 (-0.0049) | +−− | mixed |
| slot4/scene | supports | s42 TC S/E/J 4149875/207632/6363760, BASE 4149875/221384/6363760 | s43 TC S/E/J 4149875/190930/6363760, BASE 4149875/185107/6363760 | s44 TC S/E/J 4149875/195789/6363760, BASE 4149875/218786/6363760 | | |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BASE_nus_s42_e059 | True | 0.677902 | 0.677902 |
| BASE_nus_s43_e059 | True | 0.672730 | 0.672730 |
| BASE_nus_s44_e059 | True | 0.686185 | 0.686185 |
| TC_nus_s42_e059 | True | 0.655707 | 0.655707 |
| TC_nus_s43_e059 | True | 0.677839 | 0.677839 |
| TC_nus_s44_e059 | True | 0.677553 | 0.677553 |
