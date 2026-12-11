# TCRTSR e044 — TC26 (centered dynamic-tau caption space) vs B26 (raw), same current source, SR COCO, seeds 42 / 43 / 44

Epoch 44: PRIMARY endpoint. Descriptive; not an adoption gate; the October TC failure gate stands. TC − BASE. ▲ / ○ / ▼ come from the exact ends of the scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory (21 intervals). The 3-seed label is a descriptive summary, not seed-level joint significance. The arms were trained on 2026-11-27 from the same current source and differ in one recorded flag (cibhash_dynamic_tau_space raw → centered); this is a matched current-code comparison, not a reproduction of the October runs.

Inputs: s42 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e044/coco_TC_vs_BASE_s42.json; s43 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e044/coco_TC_vs_BASE_s43.json; s44 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e044/coco_TC_vs_BASE_s44.json

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| O | 0.4510 / 0.4284 / +0.0225 [+0.0150, +0.0294] ▲ (n=1000) | 0.4497 / 0.4318 / +0.0179 [+0.0105, +0.0248] ▲ (n=1000) | 0.4355 / 0.4490 / -0.0134 [-0.0199, -0.0069] ▼ (n=1000) | mixed |
| O-p | 0.3420 / 0.3509 / -0.0089 [-0.0158, -0.0021] ▼ (n=999) | 0.3668 / 0.3383 / +0.0285 [+0.0206, +0.0362] ▲ (n=999) | 0.3542 / 0.3541 / +0.0001 [-0.0070, +0.0069] ○ (n=999) | mixed |
| A | 0.2125 / 0.2074 / +0.0051 [-0.0005, +0.0105] ○ (n=513) | 0.2223 / 0.2106 / +0.0116 [+0.0067, +0.0166] ▲ (n=513) | 0.2174 / 0.2043 / +0.0131 [+0.0073, +0.0185] ▲ (n=513) | mixed |
| L | 0.3913 / 0.3847 / +0.0066 [-0.0028, +0.0175] ○ (n=458) | 0.4216 / 0.3806 / +0.0411 [+0.0293, +0.0517] ▲ (n=458) | 0.4026 / 0.3963 / +0.0063 [-0.0059, +0.0183] ○ (n=458) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/O | 0.4139 / 0.3989 / +0.0150 [+0.0053, +0.0255] ▲ (n=1000) | 0.4318 / 0.4047 / +0.0272 [+0.0172, +0.0374] ▲ (n=1000) | 0.4343 / 0.4041 / +0.0302 [+0.0216, +0.0395] ▲ (n=1000) | consistent increase |
| slot3/A | 0.2103 / 0.2080 / +0.0024 [-0.0070, +0.0107] ○ (n=513) | 0.2249 / 0.2076 / +0.0173 [+0.0081, +0.0265] ▲ (n=513) | 0.2089 / 0.1942 / +0.0147 [+0.0061, +0.0232] ▲ (n=513) | mixed |
| slot4/L | 0.3822 / 0.3599 / +0.0223 [+0.0063, +0.0404] ▲ (n=458) | 0.4116 / 0.3890 / +0.0227 [+0.0057, +0.0410] ▲ (n=458) | 0.3807 / 0.3615 / +0.0192 [+0.0023, +0.0363] ▲ (n=458) | consistent increase |

## Own-slot pair metrics — POINT values from validated integer counts (no interval; signs only)

A higher U1 is not an improvement (more unrelated pairs share the code). Read E1 / precision / lift (shared meaning) and U1 (unshared collisions) separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/O | E1 | 0.0948 / 0.0792 (+0.0156) | 0.0761 / 0.0818 (-0.0057) | 0.0698 / 0.0744 (-0.0046) | +−− | mixed |
| slot1/O | U1 | 0.0159 / 0.0166 (-0.0007) | 0.0110 / 0.0124 (-0.0015) | 0.0110 / 0.0156 (-0.0045) | −−− | same sign − (3/3) |
| slot1/O | precision | 0.7552 / 0.7116 (+0.0436) | 0.7821 / 0.7726 (+0.0095) | 0.7656 / 0.7117 (+0.0539) | +++ | same sign + (3/3) |
| slot1/O | lift | 2.2163 / 2.0885 (+0.1278) | 2.2954 / 2.2676 (+0.0278) | 2.2470 / 2.0888 (+0.1582) | +++ | same sign + (3/3) |
| slot1/O | supports | s42 TC S/E/J 3066515/384922/9000000, BASE 3066515/341415/9000000 | s43 TC S/E/J 3066515/298363/9000000, BASE 3066515/324496/9000000 | s44 TC S/E/J 3066515/279554/9000000, BASE 3066515/320469/9000000 | | |
| slot3/A | E1 | 0.1801 / 0.2333 (-0.0532) | 0.1920 / 0.1967 (-0.0048) | 0.1718 / 0.1717 (+0.0001) | −−+ | mixed |
| slot3/A | U1 | 0.0595 / 0.0750 (-0.0155) | 0.0527 / 0.0617 (-0.0090) | 0.0632 / 0.0766 (-0.0134) | −−− | same sign − (3/3) |
| slot3/A | precision | 0.2694 / 0.2749 (-0.0054) | 0.3074 / 0.2798 (+0.0277) | 0.2490 / 0.2146 (+0.0344) | −++ | mixed |
| slot3/A | lift | 2.4800 / 2.5300 (-0.0500) | 2.8298 / 2.5751 (+0.2547) | 2.2924 / 1.9757 (+0.3167) | −++ | mixed |
| slot3/A | supports | s42 TC S/E/J 262441/175465/2415717, BASE 262441/222766/2415717 | s43 TC S/E/J 262441/163866/2415717, BASE 262441/184548/2415717 | s44 TC S/E/J 262441/181084/2415717, BASE 262441/209931/2415717 | | |
| slot4/L | E1 | 0.3298 / 0.2992 (+0.0307) | 0.3135 / 0.3353 (-0.0219) | 0.3069 / 0.3055 (+0.0013) | +−+ | mixed |
| slot4/L | U1 | 0.0227 / 0.0178 (+0.0049) | 0.0157 / 0.0175 (-0.0018) | 0.0159 / 0.0207 (-0.0048) | +−− | mixed |
| slot4/L | precision | 0.5105 / 0.5474 (-0.0369) | 0.5884 / 0.5784 (+0.0100) | 0.5802 / 0.5145 (+0.0657) | −++ | mixed |
| slot4/L | lift | 7.6232 / 8.1748 (-0.5516) | 8.7872 / 8.6378 (+0.1494) | 8.6644 / 7.6836 (+0.9808) | −++ | mixed |
| slot4/L | supports | s42 TC S/E/J 123509/79799/1844366, BASE 123509/67497/1844366 | s43 TC S/E/J 123509/65791/1844366, BASE 123509/71597/1844366 | s44 TC S/E/J 123509/65319/1844366, BASE 123509/73344/1844366 | | |

## Extraction checks

| entry | gate pass | legacy (extraction) | compat | report |
|---|---|---|---|---|
| BASE_s42_e044 | True | 0.589568 | 0.589568 | {"historical": "new run (no stored reference)"} |
| BASE_s43_e044 | True | 0.588680 | 0.588680 | {"historical": "new run (no stored reference)"} |
| BASE_s44_e044 | True | 0.602117 | 0.602117 | {"historical": "new run (no stored reference)"} |
| CTRL_s42_e044 | True | 0.626010 | 0.626010 | {"ctrl_arrays": "all arrays equal"} |
| TC_s42_e044 | True | 0.605890 | 0.605890 | {"historical": "new run (no stored reference)"} |
| TC_s43_e044 | True | 0.604020 | 0.604020 | {"historical": "new run (no stored reference)"} |
| TC_s44_e044 | True | 0.590884 | 0.590884 | {"historical": "new run (no stored reference)"} |
