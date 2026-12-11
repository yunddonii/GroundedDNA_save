## 2026-12-09 [user order "2. BU0에서 해석성을 확인해보고, `text_code_kl` 손실함수에 대해서 다시 논의해보자." → stage BI: SR interpretability of CURRENT-BU0 on validation (final BIOG DNA, 15 nt), with two comparison families F1 = BU0 − CURB (bu removal) and F2 = BU0TKE − BU0 (Euclidean text_code_kl, the whole EK change); CPU, no training] 🟡 BU0's own slot reads its axis above chance in 42/42 axis × endpoint × seed readings and better than the other local slots in 39/42 (all 3 exceptions are provisional Flickr scene). Neither comparison is a uniform change: F1 lowers COCO own-slot AP at P on all three axes (−.006 to −.011) and raises label-disjoint full-code collisions (mean, 6/6); F2 raises COCO place at e059 (+.032, 3/3 intervals > 0) and NUS scene at both endpoints, and lowers COCO object (−.018 P / −.007 L) and Flickr scene. Descriptive; no verdict, no adoption

**What ran.** `stageBI/run_bi.sh` once, tmux `bi_run_20261209`, 2026-12-09 03:01:23–03:51:22 KST, rc 0 (2999 s), CPU only.
Prereg `stageBI/PREREGISTRATION_BI.md`; manifest `bi_manifest.json` a41751b6 (54 entries = 3 datasets × P/L × CURB/BU0/BU0TKE ×
s42–44 = 27 training runs read at two endpoints); PINS_BI 8d53db11 (post-run pins rc 0). Query = val, gallery = opt_train (COCO
1000/9000, NUS 1050/9450, Flickr 500/4500, Flickr provisional). P = COCO e044 / NUS e009 / Flickr e009, L = e059 (same runs).
Results document (report only, from the existing scorer outputs, nothing re-scored): `stageBI/report/BI_RESULTS_20261209_v2.md`
742565c8 / `.json` 136091e0, tool `report/bi_results.py` 02eb4723 (v1 md 293e0479 kept; its D-a table printed a meaningless sign column).

**Completeness.** 6/6 streams with both family tables and D-a; verify 54/54; CURB bridge 18/18 (re-extraction on the TK tree = the
stored T2CT CURB codes, all arrays equal, as reported by the checker); 36 paired score files; near records 36/36 pass; 12 tables;
54 collision + 54 usage records; output caps ok (checked after completion). BU0's values in the F1 and F2 score files agree (0 mismatches).

**BU0 absolute (3-seed mean; chance = exact expected AP@5000 of a random ranking of each query's judged gallery).**

| dataset | axis (own slot) | n | own-slot AP P / L | chance | own − other P / L | exact E1 / U1 / precision (P) |
|---|---|---|---|---|---|---|
| COCO | O object (1) | 1000 | .4250 / .4174 | .1983 | +.126 / +.125 | .079 / .011 / .797 |
| COCO | A action (3) | 513 | .2105 / .2156 | .1102 | +.055 / +.062 | .203 / .073 / .253 |
| COCO | L place (4) | 458 | .3746 / .3686 | .0688 | +.139 / +.142 | .311 / .018 / .555 |
| NUS | object (1) | 637 | .3980 / .3801 | .1835 | +.107 / +.105 | .112 / .014 / .685 |
| NUS | scene (4) | 844 | .5849 / .5760 | .5078 | +.025 / +.021 | .045 / .018 / .824 |
| Flickr (prov.) | object (1) | 432 | .6184 / .5965 | .4846 | +.041 / +.044 | .058 / .010 / .848 |
| Flickr (prov.) | scene (4) | 359 | .6539 / .6079 | .4705 | +.015 / +.008 | .069 / .012 / .840 |

Whole-code graded nDCG@10 (mean similarity over the co-observed axes, one value per code): COCO .454 (chance .082), NUS .553 (.217),
Flickr .622 (.248) at P. Coverage of the action / place axes on COCO is .513 / .458 (judged exclusion .73 / .80).

**F1 = BU0 − CURB and F2 = BU0TKE − BU0, own-slot AP (3-seed mean Δ; per-seed paired-bootstrap marks, uncorrected).**

| dataset / axis | F1 P | F1 L | F2 P | F2 L |
|---|---|---|---|---|
| COCO O | −.0093 ▼○○ | +.0007 ▼▲▲ | −.0184 ▲▼▼ | −.0074 ▲○▼ |
| COCO A | −.0062 ▲○▼ | −.0034 ○○○ | +.0021 ▼○▲ | −.0013 ▼○▲ |
| COCO L | −.0108 ○▼○ | −.0107 ○▼○ | +.0108 ○▲○ | +.0322 ▲▲▲ |
| NUS object | +.0020 ○○○ | +.0011 ○○○ | −.0036 ○▲▼ | +.0144 ▲○▲ |
| NUS scene | +.0005 ○○▲ | −.0100 ▼○▼ | +.0078 ○▲▲ | +.0083 ▲○▲ |
| Flickr object (prov.) | −.0128 ▼▲▼ | −.0094 ▼○○ | +.0004 ▲▼○ | +.0022 ▲▲▼ |
| Flickr scene (prov.) | +.0321 ▲○▲ | +.0277 ▲▲▲ | −.0211 ▼▲▼ | −.0116 ○▼○ |

- Pair metrics move separately from AP: F2 COCO action at P has exact E1 −.038 (−−−), U1 −.018 (−−−), precision +.015 (+++), i.e.
  fewer own-codon hits overall; F2 NUS scene at L has exact E1 −.009 and precision −.011 (both −−−) while its AP rises. A better
  ranking is not the same as "same element → same codon".
- D-a (opt_train gallery, a different denominator; codeword usage = first 1000 opt_train rows): label-disjoint full-code collision
  F1 mean Δ > 0 in 6/6 (all seeds agree in 4/6); F2 mean Δ < 0 in 5/6 (all seeds agree in 2/6). BIOG length 15, valid fraction 1.0 in 54/54.

**Reading (descriptive).** BU0's codes carry axis information in the slot trained for that axis, on every observed axis (absolute
signal). The bu removal (F1) is not an interpretability gain: on COCO it lowers own-slot AP slightly and full-code collisions rise.
The Euclidean text_code_kl change (F2) trades: place / scene gain, object loss on COCO, provisional Flickr scene loss. Scope: observed
axes only, annotation-based, validation; not natural-language decoding, not a text ON/OFF effect; P and L reuse the same runs; pair
metrics carry no interval. The BI_TABLE_* titles "T2CT SR" and the line "The verdict is t2_verdict.py" are inherited from the reused
t2_table.py and do not apply: BI has no verdict. Supervision 6d / b5 reviews: every quoted number was re-derived from the score files
independently and matched. No change to CURRENT-BU0, no official / sealed test, no paper table.

