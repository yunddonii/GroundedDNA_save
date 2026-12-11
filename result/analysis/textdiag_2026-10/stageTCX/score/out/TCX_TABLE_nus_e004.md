# TCX SR nus e004 — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44

early endpoint (descriptive). TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. The verdict is tcx_verdict.py.

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.4432 / 0.4297 / +0.0135 [+0.0051, +0.0223] ▲ (n=637) | 0.4365 / 0.4376 / -0.0011 [-0.0095, +0.0075] ○ (n=637) | 0.4547 / 0.4482 / +0.0066 [-0.0020, +0.0147] ○ (n=637) | mixed |
| scene | 0.6301 / 0.6228 / +0.0073 [+0.0033, +0.0116] ▲ (n=844) | 0.6235 / 0.6211 / +0.0025 [-0.0019, +0.0068] ○ (n=844) | 0.6425 / 0.6237 / +0.0188 [+0.0148, +0.0232] ▲ (n=844) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.4151 / 0.3916 / +0.0235 [+0.0127, +0.0350] ▲ (n=637) | 0.4094 / 0.4117 / -0.0023 [-0.0135, +0.0086] ○ (n=637) | 0.4235 / 0.4098 / +0.0138 [+0.0007, +0.0265] ▲ (n=637) | mixed |
| slot4/scene | 0.5961 / 0.5910 / +0.0051 [+0.0005, +0.0097] ▲ (n=844) | 0.5825 / 0.5834 / -0.0009 [-0.0061, +0.0040] ○ (n=844) | 0.5931 / 0.5864 / +0.0067 [+0.0008, +0.0124] ▲ (n=844) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.1094 / 0.1305 (-0.0212) | 0.1113 / 0.1133 (-0.0020) | 0.1403 / 0.1283 (+0.0120) | −−+ | mixed |
| slot1/object | U1 | 0.0126 / 0.0134 (-0.0007) | 0.0106 / 0.0109 (-0.0003) | 0.0162 / 0.0161 (+0.0001) | −−+ | mixed |
| slot1/object | precision | 0.6995 / 0.7242 (-0.0247) | 0.7391 / 0.7368 (+0.0023) | 0.6997 / 0.6815 (+0.0182) | −++ | mixed |
| slot1/object | lift | 3.3016 / 3.4183 (-0.1167) | 3.4888 / 3.4779 (+0.0109) | 3.3027 / 3.2169 (+0.0858) | −++ | mixed |
| slot1/object | supports | s42 TC S/E/J 783812/122536/3699696, BASE 783812/141266/3699696 | s43 TC S/E/J 783812/118056/3699696, BASE 783812/120559/3699696 | s44 TC S/E/J 783812/157129/3699696, BASE 783812/147521/3699696 | | |
| slot4/scene | E1 | 0.0564 / 0.0493 (+0.0072) | 0.0377 / 0.0441 (-0.0064) | 0.0419 / 0.0386 (+0.0033) | +−+ | mixed |
| slot4/scene | U1 | 0.0165 / 0.0165 (-0.0000) | 0.0155 / 0.0143 (+0.0012) | 0.0149 / 0.0147 (+0.0002) | −++ | mixed |
| slot4/scene | precision | 0.8653 / 0.8486 (+0.0167) | 0.8196 / 0.8522 (-0.0327) | 0.8404 / 0.8309 (+0.0096) | +−+ | mixed |
| slot4/scene | lift | 1.3269 / 1.3013 (+0.0256) | 1.2568 / 1.3069 (-0.0501) | 1.2888 / 1.2741 (+0.0147) | +−+ | mixed |
| slot4/scene | supports | s42 TC S/E/J 4149875/270551/6363760, BASE 4149875/240905/6363760 | s43 TC S/E/J 4149875/190652/6363760, BASE 4149875/214673/6363760 | s44 TC S/E/J 4149875/207135/6363760, BASE 4149875/192970/6363760 | | |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BASE_nus_s42_e004 | True | 0.699740 | 0.699740 |
| BASE_nus_s43_e004 | True | 0.699396 | 0.699396 |
| BASE_nus_s44_e004 | True | 0.699831 | 0.699831 |
| TC_nus_s42_e004 | True | 0.706394 | 0.706394 |
| TC_nus_s43_e004 | True | 0.695735 | 0.695735 |
| TC_nus_s44_e004 | True | 0.713392 | 0.713392 |
