# TCRTSR e019 — TC26 (centered dynamic-tau caption space) vs B26 (raw), same current source, SR COCO, seeds 42 / 43 / 44

Epoch 19: fixed sensitivity epoch (descriptive). Descriptive; not an adoption gate; the October TC failure gate stands. TC − BASE. ▲ / ○ / ▼ come from the exact ends of the scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory (21 intervals). The 3-seed label is a descriptive summary, not seed-level joint significance. The arms were trained on 2026-11-27 from the same current source and differ in one recorded flag (cibhash_dynamic_tau_space raw → centered); this is a matched current-code comparison, not a reproduction of the October runs.

Inputs: s42 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e019/coco_TC_vs_BASE_s42.json; s43 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e019/coco_TC_vs_BASE_s43.json; s44 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e019/coco_TC_vs_BASE_s44.json

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| O | 0.4825 / 0.4664 / +0.0161 [+0.0094, +0.0224] ▲ (n=1000) | 0.4692 / 0.4622 / +0.0070 [+0.0015, +0.0126] ▲ (n=1000) | 0.4547 / 0.4531 / +0.0016 [-0.0043, +0.0081] ○ (n=1000) | mixed |
| O-p | 0.3863 / 0.3972 / -0.0109 [-0.0180, -0.0043] ▼ (n=999) | 0.4004 / 0.4055 / -0.0051 [-0.0116, +0.0008] ○ (n=999) | 0.3887 / 0.3912 / -0.0025 [-0.0087, +0.0047] ○ (n=999) | mixed |
| A | 0.2145 / 0.2084 / +0.0062 [+0.0014, +0.0113] ▲ (n=513) | 0.2135 / 0.2214 / -0.0079 [-0.0124, -0.0031] ▼ (n=513) | 0.2063 / 0.2162 / -0.0100 [-0.0150, -0.0051] ▼ (n=513) | mixed |
| L | 0.4518 / 0.4372 / +0.0146 [+0.0052, +0.0247] ▲ (n=458) | 0.4396 / 0.4274 / +0.0122 [+0.0012, +0.0225] ▲ (n=458) | 0.4489 / 0.4546 / -0.0057 [-0.0147, +0.0029] ○ (n=458) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/O | 0.4168 / 0.4258 / -0.0090 [-0.0181, +0.0007] ○ (n=1000) | 0.4167 / 0.4217 / -0.0050 [-0.0146, +0.0037] ○ (n=1000) | 0.4063 / 0.3965 / +0.0097 [+0.0019, +0.0187] ▲ (n=1000) | mixed |
| slot3/A | 0.1969 / 0.1865 / +0.0104 [+0.0034, +0.0182] ▲ (n=513) | 0.1874 / 0.2051 / -0.0176 [-0.0249, -0.0104] ▼ (n=513) | 0.1864 / 0.2015 / -0.0151 [-0.0223, -0.0087] ▼ (n=513) | mixed |
| slot4/L | 0.4000 / 0.3971 / +0.0029 [-0.0102, +0.0153] ○ (n=458) | 0.3941 / 0.3882 / +0.0059 [-0.0100, +0.0205] ○ (n=458) | 0.4022 / 0.4152 / -0.0130 [-0.0255, -0.0006] ▼ (n=458) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval; signs only)

A higher U1 is not an improvement (more unrelated pairs share the code). Read E1 / precision / lift (shared meaning) and U1 (unshared collisions) separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/O | E1 | 0.0660 / 0.1065 (-0.0405) | 0.0746 / 0.0670 (+0.0076) | 0.0668 / 0.0596 (+0.0072) | −++ | mixed |
| slot1/O | U1 | 0.0082 / 0.0094 (-0.0012) | 0.0096 / 0.0093 (+0.0003) | 0.0097 / 0.0099 (-0.0002) | −+− | mixed |
| slot1/O | precision | 0.8060 / 0.8545 (-0.0485) | 0.8005 / 0.7875 (+0.0130) | 0.7812 / 0.7578 (+0.0234) | −++ | mixed |
| slot1/O | lift | 2.3655 / 2.5079 (-0.1424) | 2.3494 / 2.3113 (+0.0381) | 2.2928 / 2.2241 (+0.0688) | −++ | mixed |
| slot1/O | supports | s42 TC S/E/J 3066515/250976/9000000, BASE 3066515/382192/9000000 | s43 TC S/E/J 3066515/285861/9000000, BASE 3066515/261014/9000000 | s44 TC S/E/J 3066515/262211/9000000, BASE 3066515/241369/9000000 | | |
| slot3/A | E1 | 0.1039 / 0.0993 (+0.0047) | 0.1013 / 0.1112 (-0.0099) | 0.0979 / 0.1178 (-0.0199) | +−− | mixed |
| slot3/A | U1 | 0.0368 / 0.0369 (-0.0001) | 0.0414 / 0.0351 (+0.0063) | 0.0454 / 0.0408 (+0.0046) | −++ | mixed |
| slot3/A | precision | 0.2563 / 0.2471 (+0.0093) | 0.2299 / 0.2785 (-0.0487) | 0.2082 / 0.2605 (-0.0523) | +−− | mixed |
| slot3/A | lift | 2.3593 / 2.2740 (+0.0853) | 2.1157 / 2.5636 (-0.4479) | 1.9160 / 2.3975 (-0.4815) | +−− | mixed |
| slot3/A | supports | s42 TC S/E/J 262441/106432/2415717, BASE 262441/105436/2415717 | s43 TC S/E/J 262441/115635/2415717, BASE 262441/104769/2415717 | s44 TC S/E/J 262441/123471/2415717, BASE 262441/118730/2415717 | | |
| slot4/L | E1 | 0.3599 / 0.3686 (-0.0088) | 0.3439 / 0.3155 (+0.0285) | 0.3894 / 0.3587 (+0.0307) | −++ | mixed |
| slot4/L | U1 | 0.0184 / 0.0184 (+0.0000) | 0.0216 / 0.0197 (+0.0019) | 0.0208 / 0.0192 (+0.0016) | +++ | same sign + (3/3) |
| slot4/L | precision | 0.5838 / 0.5896 (-0.0059) | 0.5338 / 0.5351 (-0.0013) | 0.5733 / 0.5723 (+0.0010) | −−+ | mixed |
| slot4/L | lift | 8.7173 / 8.8053 (-0.0880) | 7.9709 / 7.9908 (-0.0199) | 8.5617 / 8.5465 (+0.0152) | −−+ | mixed |
| slot4/L | supports | s42 TC S/E/J 123509/76136/1844366, BASE 123509/77212/1844366 | s43 TC S/E/J 123509/79575/1844366, BASE 123509/72810/1844366 | s44 TC S/E/J 123509/83875/1844366, BASE 123509/77404/1844366 | | |

## Extraction checks

| entry | gate pass | legacy (extraction) | compat | report |
|---|---|---|---|---|
| BASE_s42_e019 | True | 0.617621 | 0.617621 | {"historical": "new run (no stored reference)"} |
| BASE_s43_e019 | True | 0.617034 | 0.617034 | {"historical": "new run (no stored reference)"} |
| BASE_s44_e019 | True | 0.615447 | 0.615447 | {"historical": "new run (no stored reference)"} |
| TC_s42_e019 | True | 0.635086 | 0.635086 | {"historical": "new run (no stored reference)"} |
| TC_s43_e019 | True | 0.624590 | 0.624590 | {"historical": "new run (no stored reference)"} |
| TC_s44_e019 | True | 0.608987 | 0.608987 | {"historical": "new run (no stored reference)"} |
