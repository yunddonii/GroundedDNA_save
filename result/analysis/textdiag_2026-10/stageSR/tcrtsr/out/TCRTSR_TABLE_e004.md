# TCRTSR e004 — TC26 (centered dynamic-tau caption space) vs B26 (raw), same current source, SR COCO, seeds 42 / 43 / 44

Epoch 4: fixed sensitivity epoch (descriptive). Descriptive; not an adoption gate; the October TC failure gate stands. TC − BASE. ▲ / ○ / ▼ come from the exact ends of the scorer's paired bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory (21 intervals). The 3-seed label is a descriptive summary, not seed-level joint significance. The arms were trained on 2026-11-27 from the same current source and differ in one recorded flag (cibhash_dynamic_tau_space raw → centered); this is a matched current-code comparison, not a reproduction of the October runs.

Inputs: s42 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e004/coco_TC_vs_BASE_s42.json; s43 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e004/coco_TC_vs_BASE_s43.json; s44 /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/out/score/e004/coco_TC_vs_BASE_s44.json

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| O | 0.4528 / 0.4338 / +0.0190 [+0.0123, +0.0256] ▲ (n=1000) | 0.4412 / 0.4465 / -0.0053 [-0.0117, +0.0010] ○ (n=1000) | 0.4377 / 0.4276 / +0.0101 [+0.0048, +0.0156] ▲ (n=1000) | mixed |
| O-p | 0.3747 / 0.3683 / +0.0064 [+0.0003, +0.0119] ▲ (n=999) | 0.3889 / 0.3863 / +0.0026 [-0.0036, +0.0088] ○ (n=999) | 0.3775 / 0.3816 / -0.0040 [-0.0094, +0.0014] ○ (n=999) | mixed |
| A | 0.1971 / 0.2023 / -0.0052 [-0.0099, -0.0012] ▼ (n=513) | 0.2036 / 0.2072 / -0.0035 [-0.0085, +0.0009] ○ (n=513) | 0.1980 / 0.2009 / -0.0029 [-0.0068, +0.0010] ○ (n=513) | mixed |
| L | 0.4515 / 0.4557 / -0.0042 [-0.0158, +0.0077] ○ (n=458) | 0.4534 / 0.4427 / +0.0107 [+0.0015, +0.0207] ▲ (n=458) | 0.4605 / 0.4604 / +0.0001 [-0.0103, +0.0096] ○ (n=458) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/O | 0.3790 / 0.3876 / -0.0086 [-0.0169, -0.0013] ▼ (n=1000) | 0.3784 / 0.3887 / -0.0103 [-0.0188, -0.0009] ▼ (n=1000) | 0.3801 / 0.3842 / -0.0040 [-0.0127, +0.0038] ○ (n=1000) | mixed |
| slot3/A | 0.1699 / 0.1765 / -0.0066 [-0.0112, -0.0022] ▼ (n=513) | 0.1724 / 0.1779 / -0.0055 [-0.0117, +0.0010] ○ (n=513) | 0.1680 / 0.1669 / +0.0012 [-0.0034, +0.0057] ○ (n=513) | mixed |
| slot4/L | 0.3721 / 0.3585 / +0.0136 [-0.0026, +0.0282] ○ (n=458) | 0.3596 / 0.4111 / -0.0515 [-0.0663, -0.0360] ▼ (n=458) | 0.4224 / 0.3705 / +0.0519 [+0.0370, +0.0671] ▲ (n=458) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval; signs only)

A higher U1 is not an improvement (more unrelated pairs share the code). Read E1 / precision / lift (shared meaning) and U1 (unshared collisions) separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/O | E1 | 0.0603 / 0.0671 (-0.0068) | 0.0679 / 0.0634 (+0.0045) | 0.0693 / 0.0674 (+0.0019) | −++ | mixed |
| slot1/O | U1 | 0.0163 / 0.0147 (+0.0015) | 0.0153 / 0.0155 (-0.0001) | 0.0159 / 0.0131 (+0.0028) | +−+ | mixed |
| slot1/O | precision | 0.6571 / 0.7021 (-0.0450) | 0.6963 / 0.6796 (+0.0167) | 0.6925 / 0.7260 (-0.0335) | −+− | mixed |
| slot1/O | lift | 1.9285 / 2.0606 (-0.1321) | 2.0437 / 1.9947 (+0.0491) | 2.0324 / 2.1307 (-0.0983) | −+− | mixed |
| slot1/O | supports | s42 TC S/E/J 3066515/281244/9000000, BASE 3066515/292955/9000000 | s43 TC S/E/J 3066515/299196/9000000, BASE 3066515/286205/9000000 | s44 TC S/E/J 3066515/307004/9000000, BASE 3066515/284720/9000000 | | |
| slot3/A | E1 | 0.0785 / 0.0979 (-0.0194) | 0.0819 / 0.0996 (-0.0177) | 0.0837 / 0.0873 (-0.0037) | −−− | same sign − (3/3) |
| slot3/A | U1 | 0.0329 / 0.0360 (-0.0032) | 0.0326 / 0.0401 (-0.0075) | 0.0371 / 0.0342 (+0.0029) | −−+ | mixed |
| slot3/A | precision | 0.2256 / 0.2488 (-0.0231) | 0.2341 / 0.2323 (+0.0018) | 0.2158 / 0.2376 (-0.0218) | −+− | mixed |
| slot3/A | lift | 2.0769 / 2.2898 (-0.2128) | 2.1552 / 2.1384 (+0.0168) | 1.9863 / 2.1871 (-0.2008) | −+− | mixed |
| slot3/A | supports | s42 TC S/E/J 262441/91350/2415717, BASE 262441/103292/2415717 | s43 TC S/E/J 262441/91792/2415717, BASE 262441/112548/2415717 | s44 TC S/E/J 262441/101769/2415717, BASE 262441/96463/2415717 | | |
| slot4/L | E1 | 0.3197 / 0.3870 (-0.0673) | 0.3710 / 0.3689 (+0.0021) | 0.4336 / 0.3234 (+0.1102) | −++ | mixed |
| slot4/L | U1 | 0.0213 / 0.0304 (-0.0091) | 0.0307 / 0.0151 (+0.0155) | 0.0239 / 0.0212 (+0.0027) | −++ | mixed |
| slot4/L | precision | 0.5186 / 0.4773 (+0.0412) | 0.4648 / 0.6363 (-0.1715) | 0.5661 / 0.5231 (+0.0430) | +−+ | mixed |
| slot4/L | lift | 7.7436 / 7.1280 (+0.6156) | 6.9405 / 9.5019 (-2.5613) | 8.4533 / 7.8116 (+0.6417) | +−+ | mixed |
| slot4/L | supports | s42 TC S/E/J 123509/76158/1844366, BASE 123509/100144/1844366 | s43 TC S/E/J 123509/98583/1844366, BASE 123509/71597/1844366 | s44 TC S/E/J 123509/94614/1844366, BASE 123509/76357/1844366 | | |

## Extraction checks

| entry | gate pass | legacy (extraction) | compat | report |
|---|---|---|---|---|
| BASE_s42_e004 | True | 0.584151 | 0.584151 | {"historical": "new run (no stored reference)"} |
| BASE_s43_e004 | True | 0.600908 | 0.600908 | {"historical": "new run (no stored reference)"} |
| BASE_s44_e004 | True | 0.589507 | 0.589507 | {"historical": "new run (no stored reference)"} |
| TC_s42_e004 | True | 0.602059 | 0.602059 | {"historical": "new run (no stored reference)"} |
| TC_s43_e004 | True | 0.600287 | 0.600287 | {"historical": "new run (no stored reference)"} |
| TC_s44_e004 | True | 0.588736 | 0.588736 | {"historical": "new run (no stored reference)"} |
