# Stage TW SR results — window arm BU0TW vs BU0 (validation, final BIOG 15 nt), report only

Generated 2026-12-10 22:13:01 KST by stageTW/sr/tw_sr_results.py from the outputs run_tw_sr.sh already wrote (no re-extraction, no re-scoring). Validation split only: query = val, gallery = opt_train (COCO 1000/9000, NUS 1050/9450, Flickr 500/4500). Endpoints: P = COCO e044 / NUS e009 / Flickr e009, L = e059 (two epochs of the same training runs). Code = final BIOG DNA, 15 nt, nucleotide Hamming.

**No verdict and no adoption from these readings.** BU0TW = final CURRENT-BU0 with ONLY the confidence-adaptive top-p window changed (COCO / Flickr (.60, .95) → (.40, .80); NUS (.40, .80) → (.30, .70)); the TR full-range flag stays off; this is not the TR arm. The TW_TABLE_* titles "T2CT SR" and "The verdict is t2_verdict.py" are inherited text from the reused t2_table.py. Interpretability direction is a hypothesis: passing the RAW guard is not a gain. Flickr is provisional (label-column names not verified): reported, not read. Datasets, seeds, P and L are never pooled.

## 0. Summary (descriptive; counts computed below from the same files)

- BU0 absolute: own-slot (B-layer) AP above its chance AP in 42/42 (axis × endpoint × seed; COCO O/A/L, NUS and Flickr object/scene; O-p not counted); own−other > 0 in 39/42; exceptions: flickr e009 scene s43, flickr e009 scene s44, flickr e059 scene s42.
- BU0TW absolute: own-slot (B-layer) AP above its chance AP in 42/42 (axis × endpoint × seed; COCO O/A/L, NUS and Flickr object/scene; O-p not counted); own−other > 0 in 39/42; exceptions: flickr e009 scene s44, flickr e059 scene s42, flickr e059 scene s44.
- F3 (BU0TW − BU0): B-layer own-slot AP mean Δ per (dataset, endpoint, axis), marks per seed:
  - coco: e044 slot1/O -0.0092 (○▼▼); e044 slot3/A -0.0016 (○○○); e044 slot4/L +0.0216 (▲▲○); e059 slot1/O -0.0065 (▲▼▼); e059 slot3/A +0.0030 (○○○); e059 slot4/L +0.0155 (▲▲○)
  - nus: e009 slot1/object -0.0067 (○○○); e009 slot4/scene +0.0029 (○▲○); e059 slot1/object +0.0007 (○○○); e059 slot4/scene +0.0130 (▲▲▲)
  - flickr (provisional): e009 slot1/object +0.0099 (▲○▲); e009 slot4/scene -0.0088 (▼▲▼); e059 slot1/object +0.0190 (▲▲○); e059 slot4/scene -0.0067 (○▲▼)
- coco e044: BIOG legacy mAP@R Δ +0.0030 (signs ++−); D-a label-disjoint collision Δ -0.075e-4 (signs −+−)
- coco e059: BIOG legacy mAP@R Δ +0.0053 (signs ++−); D-a label-disjoint collision Δ +0.210e-4 (signs −++)
- nus e009: BIOG legacy mAP@R Δ -0.0045 (signs −−+); D-a label-disjoint collision Δ -0.123e-4 (signs −−+)
- nus e059: BIOG legacy mAP@R Δ -0.0040 (signs +−−); D-a label-disjoint collision Δ -0.073e-4 (signs −−+)
- flickr e009: BIOG legacy mAP@R Δ -0.0051 (signs −−−); D-a label-disjoint collision Δ -0.820e-4 (signs −−−)
- flickr e059: BIOG legacy mAP@R Δ +0.0031 (signs +++); D-a label-disjoint collision Δ -0.121e-4 (signs +−−)

## 1. Completeness

- runner: rc=0; post-run pins rc 0: True; output caps ok lines: 2 (caps are checked after completion, not enforced while running)
- streams: 6 logs, 6 with the F3 table, 6 with D-a complete
- verify: 36/36 pass; BU0 bridge: 18/18 (re-extraction on this tree = the stored stageBI BU0 code, all arrays equal, as reported by the checker)
- paired score JSON: 18; near records: 18/18 pass; tables: 6 JSON + 6 MD
- D-a: 36 collision + 36 usage records
- BU0 sections in the TW F3 score files vs the stageBI F2 score files differ in 0 sections (expected 0)

## 2. BIOG 15-nt legacy retrieval (validation mAP@R, R 5000; separate from the trainer RAW mAP@R of TABLE_TW and from SR)

| ds | ep | BU0 s42 / s43 / s44 | BU0TW s42 / s43 / s44 | Δ per seed | signs |
|---|---|---|---|---|---|
| coco | e044 | 0.5946 / 0.6057 / 0.6076 | 0.6119 / 0.6071 / 0.5979 | +0.0173 / +0.0014 / -0.0097 | ++− |
| coco | e059 | 0.5907 / 0.5950 / 0.6088 | 0.6130 / 0.5995 / 0.5978 | +0.0223 / +0.0045 / -0.0109 | ++− |
| nus | e009 | 0.6950 / 0.6823 / 0.6929 | 0.6831 / 0.6750 / 0.6987 | -0.0119 / -0.0073 / +0.0057 | −−+ |
| nus | e059 | 0.6691 / 0.6810 / 0.6825 | 0.6711 / 0.6673 / 0.6822 | +0.0020 / -0.0138 / -0.0003 | +−− |
| flickr | e009 | 0.7379 / 0.7441 / 0.7392 | 0.7345 / 0.7340 / 0.7375 | -0.0034 / -0.0101 / -0.0017 | −−− |
| flickr | e059 | 0.7094 / 0.7022 / 0.7020 | 0.7135 / 0.7040 / 0.7055 | +0.0040 / +0.0018 / +0.0035 | +++ |

## 3. Absolute readings, both arms (3-seed mean shown; per seed in the JSON)

Chance AP = the exact expected AP@R (R 5000) of a uniformly random ranking of each query's judged gallery (all judged items in one tie), averaged over eligible queries; not a prevalence and not a trained baseline. P@10 chance: same construction. Eligible n = queries with ≥ 1 judged relevant item. Coverage = fraction of queries with the axis observed; exclusion = mean fraction of the gallery left unjudged for a query. A layer = whole 15-nt code; B layer = own slot's 3-nt codon only. own−other = own-slot AP − mean AP of the other three local slots (same eligible queries).

| arm | ds | ep | axis (own slot) | A AP / chance (n) | A P@10 / chance | B own AP / chance (n) | B own AP per seed | own−other (signs) | coverage / exclusion |
|---|---|---|---|---|---|---|---|---|---|
| BU0 | coco | e044 | O (slot1) | 0.4483 / 0.1983 (1000) | 0.8571 / 0.3407 | 0.4250 / 0.1983 (1000) | 0.4090 / 0.4348 / 0.4312 | 0.1261 (+++) | 1.0000 / 0.0000 |
| BU0 | coco | e044 | O-p (slot1) | 0.3571 / 0.0476 (999) | 0.7057 / 0.0839 | 0.2472 / 0.0476 (999) | 0.2487 / 0.2566 / 0.2364 | 0.0461 (+++) | 0.9990 / 0.0041 |
| BU0 | coco | e044 | A (slot3) | 0.2151 / 0.1102 (513) | 0.3678 / 0.1086 | 0.2105 / 0.1102 (513) | 0.2234 / 0.2110 / 0.1971 | 0.0552 (+++) | 0.5130 / 0.7316 |
| BU0 | coco | e044 | L (slot4) | 0.4134 / 0.0688 (458) | 0.5857 / 0.0670 | 0.3746 / 0.0688 (458) | 0.3614 / 0.3836 / 0.3789 | 0.1388 (+++) | 0.4580 / 0.7951 |
| BU0TW | coco | e044 | O (slot1) | 0.4503 / 0.1983 (1000) | 0.8551 / 0.3407 | 0.4159 / 0.1983 (1000) | 0.4177 / 0.4198 / 0.4100 | 0.1164 (+++) | 1.0000 / 0.0000 |
| BU0TW | coco | e044 | O-p (slot1) | 0.3650 / 0.0476 (999) | 0.7059 / 0.0839 | 0.2340 / 0.0476 (999) | 0.2301 / 0.2452 / 0.2266 | 0.0275 (+++) | 0.9990 / 0.0041 |
| BU0TW | coco | e044 | A (slot3) | 0.2104 / 0.1102 (513) | 0.3719 / 0.1086 | 0.2089 / 0.1102 (513) | 0.2150 / 0.2059 / 0.2058 | 0.0581 (+++) | 0.5130 / 0.7316 |
| BU0TW | coco | e044 | L (slot4) | 0.4027 / 0.0688 (458) | 0.5874 / 0.0670 | 0.3963 / 0.0688 (458) | 0.3932 / 0.4052 / 0.3904 | 0.1770 (+++) | 0.4580 / 0.7951 |
| BU0 | coco | e059 | O (slot1) | 0.4407 / 0.1983 (1000) | 0.8595 / 0.3407 | 0.4174 / 0.1983 (1000) | 0.3936 / 0.4240 / 0.4347 | 0.1248 (+++) | 1.0000 / 0.0000 |
| BU0 | coco | e059 | O-p (slot1) | 0.3559 / 0.0476 (999) | 0.7109 / 0.0839 | 0.2485 / 0.0476 (999) | 0.2380 / 0.2559 / 0.2515 | 0.0522 (+++) | 0.9990 / 0.0041 |
| BU0 | coco | e059 | A (slot3) | 0.2138 / 0.1102 (513) | 0.3703 / 0.1086 | 0.2156 / 0.1102 (513) | 0.2257 / 0.2184 / 0.2028 | 0.0617 (+++) | 0.5130 / 0.7316 |
| BU0 | coco | e059 | L (slot4) | 0.4002 / 0.0688 (458) | 0.5823 / 0.0670 | 0.3686 / 0.0688 (458) | 0.3654 / 0.3691 / 0.3715 | 0.1418 (+++) | 0.4580 / 0.7951 |
| BU0TW | coco | e059 | O (slot1) | 0.4480 / 0.1983 (1000) | 0.8576 / 0.3407 | 0.4110 / 0.1983 (1000) | 0.4173 / 0.4059 / 0.4097 | 0.1104 (+++) | 1.0000 / 0.0000 |
| BU0TW | coco | e059 | O-p (slot1) | 0.3649 / 0.0476 (999) | 0.7084 / 0.0839 | 0.2334 / 0.0476 (999) | 0.2280 / 0.2361 / 0.2360 | 0.0285 (+++) | 0.9990 / 0.0041 |
| BU0TW | coco | e059 | A (slot3) | 0.2167 / 0.1102 (513) | 0.3756 / 0.1086 | 0.2186 / 0.1102 (513) | 0.2245 / 0.2242 / 0.2070 | 0.0670 (+++) | 0.5130 / 0.7316 |
| BU0TW | coco | e059 | L (slot4) | 0.3988 / 0.0688 (458) | 0.5809 / 0.0670 | 0.3842 / 0.0688 (458) | 0.3869 / 0.3973 / 0.3683 | 0.1665 (+++) | 0.4580 / 0.7951 |
| BU0 | nus | e009 | object (slot1) | 0.4390 / 0.1835 (637) | 0.7526 / 0.2119 | 0.3980 / 0.1835 (637) | 0.3982 / 0.3850 / 0.4109 | 0.1071 (+++) | 0.6067 / 0.6271 |
| BU0 | nus | e009 | scene (slot4) | 0.6099 / 0.5078 (844) | 0.8537 / 0.6521 | 0.5849 / 0.5078 (844) | 0.5864 / 0.5795 / 0.5889 | 0.0252 (+++) | 0.8038 / 0.3587 |
| BU0TW | nus | e009 | object (slot1) | 0.4382 / 0.1835 (637) | 0.7493 / 0.2119 | 0.3913 / 0.1835 (637) | 0.3898 / 0.3820 / 0.4022 | 0.1000 (+++) | 0.6067 / 0.6271 |
| BU0TW | nus | e009 | scene (slot4) | 0.6105 / 0.5078 (844) | 0.8547 / 0.6521 | 0.5879 / 0.5078 (844) | 0.5837 / 0.5929 / 0.5871 | 0.0286 (+++) | 0.8038 / 0.3587 |
| BU0 | nus | e059 | object (slot1) | 0.4203 / 0.1835 (637) | 0.7510 / 0.2119 | 0.3801 / 0.1835 (637) | 0.3852 / 0.3763 / 0.3789 | 0.1047 (+++) | 0.6067 / 0.6271 |
| BU0 | nus | e059 | scene (slot4) | 0.6028 / 0.5078 (844) | 0.8564 / 0.6521 | 0.5760 / 0.5078 (844) | 0.5700 / 0.5808 / 0.5771 | 0.0212 (+++) | 0.8038 / 0.3587 |
| BU0TW | nus | e059 | object (slot1) | 0.4210 / 0.1835 (637) | 0.7490 / 0.2119 | 0.3808 / 0.1835 (637) | 0.3863 / 0.3678 / 0.3883 | 0.1078 (+++) | 0.6067 / 0.6271 |
| BU0TW | nus | e059 | scene (slot4) | 0.6050 / 0.5078 (844) | 0.8562 / 0.6521 | 0.5890 / 0.5078 (844) | 0.5903 / 0.5892 / 0.5877 | 0.0358 (+++) | 0.8038 / 0.3587 |
| BU0 | flickr (prov.) | e009 | object (slot1) | 0.6632 / 0.4846 (432) | 0.8608 / 0.4836 | 0.6184 / 0.4846 (432) | 0.6067 / 0.6295 / 0.6188 | 0.0407 (+++) | 0.8640 / 0.2489 |
| BU0 | flickr (prov.) | e009 | scene (slot4) | 0.7422 / 0.4705 (359) | 0.8817 / 0.4693 | 0.6539 / 0.4705 (359) | 0.6800 / 0.6280 / 0.6538 | 0.0152 (+−−) | 0.7180 / 0.4940 |
| BU0TW | flickr (prov.) | e009 | object (slot1) | 0.6589 / 0.4846 (432) | 0.8655 / 0.4836 | 0.6283 / 0.4846 (432) | 0.6302 / 0.6238 / 0.6308 | 0.0566 (+++) | 0.8640 / 0.2489 |
| BU0TW | flickr (prov.) | e009 | scene (slot4) | 0.7393 / 0.4705 (359) | 0.8843 / 0.4693 | 0.6451 / 0.4705 (359) | 0.6579 / 0.6526 / 0.6248 | 0.0061 (++−) | 0.7180 / 0.4940 |
| BU0 | flickr (prov.) | e059 | object (slot1) | 0.6325 / 0.4846 (432) | 0.8622 / 0.4836 | 0.5965 / 0.4846 (432) | 0.5926 / 0.5879 / 0.6092 | 0.0440 (+++) | 0.8640 / 0.2489 |
| BU0 | flickr (prov.) | e059 | scene (slot4) | 0.6979 / 0.4705 (359) | 0.8780 / 0.4693 | 0.6079 / 0.4705 (359) | 0.6148 / 0.6031 / 0.6058 | 0.0084 (−++) | 0.7180 / 0.4940 |
| BU0TW | flickr (prov.) | e059 | object (slot1) | 0.6393 / 0.4846 (432) | 0.8592 / 0.4836 | 0.6155 / 0.4846 (432) | 0.6169 / 0.6137 / 0.6159 | 0.0607 (+++) | 0.8640 / 0.2489 |
| BU0TW | flickr (prov.) | e059 | scene (slot4) | 0.6994 / 0.4705 (359) | 0.8694 / 0.4693 | 0.6012 / 0.4705 (359) | 0.6039 / 0.6182 / 0.5815 | -0.0072 (−+−) | 0.7180 / 0.4940 |

Whole-DNA graded nDCG: per-pair relevance = mean Jaccard similarity over axes observed in both images (COCO O/A/L; NUS and Flickr object/scene). Not a per-axis score.

| arm | ds | ep | nDCG@10 / chance | nDCG@100 / chance | nDCG@1000 / chance | n |
|---|---|---|---|---|---|---|
| BU0 | coco | e044 | 0.4542 / 0.0816 | 0.4929 / 0.1012 | 0.5088 / 0.1824 | 1000 |
| BU0TW | coco | e044 | 0.4543 / 0.0816 | 0.4944 / 0.1012 | 0.5106 / 0.1824 | 1000 |
| BU0 | coco | e059 | 0.4568 / 0.0816 | 0.4922 / 0.1012 | 0.5043 / 0.1824 | 1000 |
| BU0TW | coco | e059 | 0.4558 / 0.0816 | 0.4948 / 0.1012 | 0.5111 / 0.1824 | 1000 |
| BU0 | nus | e009 | 0.5532 / 0.2169 | 0.5354 / 0.2256 | 0.5349 / 0.2990 | 1048 |
| BU0TW | nus | e009 | 0.5538 / 0.2169 | 0.5362 / 0.2256 | 0.5379 / 0.2990 | 1048 |
| BU0 | nus | e059 | 0.5546 / 0.2169 | 0.5336 / 0.2256 | 0.5261 / 0.2990 | 1048 |
| BU0TW | nus | e059 | 0.5529 / 0.2169 | 0.5278 / 0.2256 | 0.5223 / 0.2990 | 1048 |
| BU0 | flickr | e009 | 0.6224 / 0.2483 | 0.6022 / 0.2616 | 0.6263 / 0.3603 | 491 |
| BU0TW | flickr | e009 | 0.6192 / 0.2483 | 0.5975 / 0.2616 | 0.6206 / 0.3603 | 491 |
| BU0 | flickr | e059 | 0.6202 / 0.2483 | 0.5867 / 0.2616 | 0.5959 / 0.3603 | 491 |
| BU0TW | flickr | e059 | 0.6220 / 0.2483 | 0.5862 / 0.2616 | 0.6001 / 0.3603 | 491 |

Own-slot pair metrics (exact = same own-slot codon; near = own-slot 3-nt Hamming ≤ 1). E1 = P(codon hit | the pair shares an element of the axis); U1 = P(codon hit | judged, no shared element); precision = P(shares | hit); lift = precision / base rate. A higher U1 is not an improvement. Point values from integer counts; no interval. Supports per seed in the JSON.

| arm | ds | ep | axis | exact E1 / U1 / precision | lift (base rate) | near E1 / U1 / precision | s42 supports S / hits / J |
|---|---|---|---|---|---|---|---|
| BU0 | coco | e044 | O | 0.0790 / 0.0106 / 0.7974 | 2.3403 (0.3407) | 0.2935 / 0.1250 / 0.5483 | 3066515 / 354804 / 9000000 |
| BU0 | coco | e044 | O-p | 0.1382 / 0.0242 / 0.3485 | 4.1525 (0.0839) | 0.3341 / 0.1683 / 0.1540 | 752291 / 351547 / 8963028 |
| BU0 | coco | e044 | A | 0.2031 / 0.0728 / 0.2530 | 2.3284 (0.1086) | 0.3390 / 0.1894 / 0.1804 | 262441 / 218982 / 2415717 |
| BU0 | coco | e044 | L | 0.3108 / 0.0179 / 0.5552 | 8.2913 (0.0670) | 0.6071 / 0.1424 / 0.2343 | 123509 / 66406 / 1844366 |
| BU0TW | coco | e044 | O | 0.0802 / 0.0132 / 0.7594 | 2.2289 (0.3407) | 0.2788 / 0.1237 / 0.5381 | 3066515 / 293405 / 9000000 |
| BU0TW | coco | e044 | O-p | 0.1377 / 0.0266 / 0.3231 | 3.8499 (0.0839) | 0.3205 / 0.1632 / 0.1524 | 752291 / 292102 / 8963028 |
| BU0TW | coco | e044 | A | 0.1908 / 0.0597 / 0.2809 | 2.5861 (0.1086) | 0.3140 / 0.1681 / 0.1855 | 262441 / 152624 / 2415717 |
| BU0TW | coco | e044 | L | 0.3203 / 0.0165 / 0.5828 | 8.7036 (0.0670) | 0.6346 / 0.1451 / 0.2389 | 123509 / 70172 / 1844366 |
| BU0 | coco | e059 | O | 0.0748 / 0.0107 / 0.7841 | 2.3011 (0.3407) | 0.2733 / 0.1204 / 0.5395 | 3066515 / 321331 / 9000000 |
| BU0 | coco | e059 | O-p | 0.1393 / 0.0227 / 0.3630 | 4.3245 (0.0839) | 0.3253 / 0.1583 / 0.1585 | 752291 / 319492 / 8963028 |
| BU0 | coco | e059 | A | 0.1781 / 0.0637 / 0.2564 | 2.3602 (0.1086) | 0.3477 / 0.1762 / 0.1939 | 262441 / 210424 / 2415717 |
| BU0 | coco | e059 | L | 0.3020 / 0.0168 / 0.5645 | 8.4301 (0.0670) | 0.5935 / 0.1428 / 0.2299 | 123509 / 68568 / 1844366 |
| BU0TW | coco | e059 | O | 0.0665 / 0.0121 / 0.7397 | 2.1711 (0.3407) | 0.2589 / 0.1230 / 0.5216 | 3066515 / 279816 / 9000000 |
| BU0TW | coco | e059 | O-p | 0.1300 / 0.0215 / 0.3569 | 4.2528 (0.0839) | 0.3127 / 0.1560 / 0.1552 | 752291 / 278411 / 8963028 |
| BU0TW | coco | e059 | A | 0.2028 / 0.0654 / 0.2776 | 2.5553 (0.1086) | 0.3122 / 0.1468 / 0.2059 | 262441 / 153480 / 2415717 |
| BU0TW | coco | e059 | L | 0.3026 / 0.0177 / 0.5508 | 8.2253 (0.0670) | 0.6222 / 0.1450 / 0.2357 | 123509 / 67127 / 1844366 |
| BU0 | nus | e009 | object | 0.1115 / 0.0138 / 0.6846 | 3.2314 (0.2119) | 0.3591 / 0.1301 / 0.4258 | 783812 / 116414 / 3699696 |
| BU0 | nus | e009 | scene | 0.0453 / 0.0182 / 0.8240 | 1.2636 (0.6521) | 0.2133 / 0.1398 / 0.7409 | 4149875 / 249946 / 6363760 |
| BU0TW | nus | e009 | object | 0.1117 / 0.0134 / 0.6939 | 3.2751 (0.2119) | 0.3492 / 0.1262 / 0.4265 | 783812 / 137978 / 3699696 |
| BU0TW | nus | e009 | scene | 0.0447 / 0.0183 / 0.8206 | 1.2584 (0.6521) | 0.2017 / 0.1278 / 0.7473 | 4149875 / 220590 / 6363760 |
| BU0 | nus | e059 | object | 0.0948 / 0.0122 / 0.6766 | 3.1935 (0.2119) | 0.3306 / 0.1265 / 0.4135 | 783812 / 110061 / 3699696 |
| BU0 | nus | e059 | scene | 0.0445 / 0.0152 / 0.8476 | 1.2997 (0.6521) | 0.1925 / 0.1376 / 0.7241 | 4149875 / 229563 / 6363760 |
| BU0TW | nus | e059 | object | 0.0892 / 0.0112 / 0.6824 | 3.2211 (0.2119) | 0.3368 / 0.1263 / 0.4174 | 783812 / 92576 / 3699696 |
| BU0TW | nus | e059 | scene | 0.0464 / 0.0186 / 0.8247 | 1.2647 (0.6521) | 0.1916 / 0.1192 / 0.7508 | 4149875 / 240663 / 6363760 |
| BU0 | flickr | e009 | object | 0.0576 / 0.0095 / 0.8482 | 1.7538 (0.4836) | 0.2424 / 0.1143 / 0.6648 | 817295 / 50709 / 1689984 |
| BU0 | flickr | e009 | scene | 0.0693 / 0.0116 / 0.8398 | 1.7897 (0.4693) | 0.2951 / 0.0900 / 0.7413 | 534200 / 52383 / 1138389 |
| BU0TW | flickr | e009 | object | 0.0574 / 0.0074 / 0.8785 | 1.8165 (0.4836) | 0.2479 / 0.1181 / 0.6628 | 817295 / 53065 / 1689984 |
| BU0TW | flickr | e009 | scene | 0.0665 / 0.0171 / 0.7761 | 1.6540 (0.4693) | 0.2828 / 0.1024 / 0.7108 | 534200 / 51271 / 1138389 |
| BU0 | flickr | e059 | object | 0.0463 / 0.0071 / 0.8597 | 1.7777 (0.4836) | 0.2227 / 0.1195 / 0.6348 | 817295 / 42592 / 1689984 |
| BU0 | flickr | e059 | scene | 0.0685 / 0.0255 / 0.7125 | 1.5183 (0.4693) | 0.2653 / 0.1185 / 0.6646 | 534200 / 42662 / 1138389 |
| BU0TW | flickr | e059 | object | 0.0461 / 0.0054 / 0.8879 | 1.8361 (0.4836) | 0.2293 / 0.1064 / 0.6686 | 817295 / 41414 / 1689984 |
| BU0TW | flickr | e059 | scene | 0.0701 / 0.0348 / 0.6509 | 1.3870 (0.4693) | 0.2491 / 0.1126 / 0.6622 | 534200 / 59080 / 1138389 |

## 4. F3 = BU0TW − BU0 (3-seed mean Δ; per-seed marks ▲/○/▼ from the paired query bootstrap, 1000 resamples, uncorrected, conditional on the fixed gallery and training seed)

| ds | ep | row | mean Δ | marks | signs |
|---|---|---|---|---|---|
| coco | e044 | A:O | 0.0020 | ▲○▼ | ++− |
| coco | e044 | A:O-p | 0.0079 | ▲▲○ | +++ |
| coco | e044 | A:A | -0.0047 | ▼○○ | −−− |
| coco | e044 | A:L | -0.0107 | ○▼○ | −−− |
| coco | e044 | B:slot1/O | -0.0092 | ○▼▼ | +−− |
| coco | e044 | B:slot3/A | -0.0016 | ○○○ | −−+ |
| coco | e044 | B:slot4/L | 0.0216 | ▲▲○ | +++ |
| coco | e044 | O:slot1/O | -0.0098 | ○▼▼ | −−− |
| coco | e044 | O:slot3/A | 0.0029 | ○○▲ | −−+ |
| coco | e044 | O:slot4/L | 0.0382 | ▲▲○ | +++ |
| coco | e044 | exact:slot1/O:E1 | 0.0012 | (point) | −++ |
| coco | e044 | exact:slot1/O:U1 | 0.0026 | (point) | −++ |
| coco | e044 | exact:slot1/O:precision | -0.0380 | (point) | +−− |
| coco | e044 | exact:slot3/A:E1 | -0.0123 | (point) | −−+ |
| coco | e044 | exact:slot3/A:U1 | -0.0132 | (point) | −−− |
| coco | e044 | exact:slot3/A:precision | 0.0280 | (point) | +++ |
| coco | e044 | exact:slot4/L:E1 | 0.0095 | (point) | ++− |
| coco | e044 | exact:slot4/L:U1 | -0.0014 | (point) | +−− |
| coco | e044 | exact:slot4/L:precision | 0.0276 | (point) | +++ |
| coco | e044 | near:slot1/O:E1 | -0.0147 | (point) | −−− |
| coco | e044 | near:slot1/O:U1 | -0.0012 | (point) | −+− |
| coco | e044 | near:slot1/O:precision | -0.0102 | (point) | +−− |
| coco | e044 | near:slot3/A:E1 | -0.0250 | (point) | +−− |
| coco | e044 | near:slot3/A:U1 | -0.0213 | (point) | +−− |
| coco | e044 | near:slot3/A:precision | 0.0051 | (point) | −++ |
| coco | e044 | near:slot4/L:E1 | 0.0275 | (point) | ++− |
| coco | e044 | near:slot4/L:U1 | 0.0027 | (point) | ++− |
| coco | e044 | near:slot4/L:precision | 0.0046 | (point) | +−− |
| coco | e059 | A:O | 0.0073 | ▲○▼ | ++− |
| coco | e059 | A:O-p | 0.0090 | ▲▲▼ | ++− |
| coco | e059 | A:A | 0.0028 | ○○○ | −++ |
| coco | e059 | A:L | -0.0015 | ▲○▼ | +−− |
| coco | e059 | B:slot1/O | -0.0065 | ▲▼▼ | +−− |
| coco | e059 | B:slot3/A | 0.0030 | ○○○ | −++ |
| coco | e059 | B:slot4/L | 0.0155 | ▲▲○ | ++− |
| coco | e059 | O:slot1/O | -0.0143 | ○▼▼ | +−− |
| coco | e059 | O:slot3/A | 0.0053 | ○○○ | +++ |
| coco | e059 | O:slot4/L | 0.0247 | ▲▲○ | +++ |
| coco | e059 | exact:slot1/O:E1 | -0.0084 | (point) | −−− |
| coco | e059 | exact:slot1/O:U1 | 0.0014 | (point) | −+− |
| coco | e059 | exact:slot1/O:precision | -0.0443 | (point) | −−+ |
| coco | e059 | exact:slot3/A:E1 | 0.0247 | (point) | −++ |
| coco | e059 | exact:slot3/A:U1 | 0.0018 | (point) | −++ |
| coco | e059 | exact:slot3/A:precision | 0.0212 | (point) | ++− |
| coco | e059 | exact:slot4/L:E1 | 0.0006 | (point) | −+− |
| coco | e059 | exact:slot4/L:U1 | 0.0010 | (point) | +++ |
| coco | e059 | exact:slot4/L:precision | -0.0137 | (point) | −−− |
| coco | e059 | near:slot1/O:E1 | -0.0144 | (point) | +−− |
| coco | e059 | near:slot1/O:U1 | 0.0026 | (point) | −+− |
| coco | e059 | near:slot1/O:precision | -0.0180 | (point) | +−− |
| coco | e059 | near:slot3/A:E1 | -0.0355 | (point) | −−+ |
| coco | e059 | near:slot3/A:U1 | -0.0294 | (point) | −−− |
| coco | e059 | near:slot3/A:precision | 0.0120 | (point) | +++ |
| coco | e059 | near:slot4/L:E1 | 0.0288 | (point) | ++− |
| coco | e059 | near:slot4/L:U1 | 0.0022 | (point) | −+− |
| coco | e059 | near:slot4/L:precision | 0.0057 | (point) | ++− |
| nus | e009 | A:object | -0.0008 | ▲▼○ | +−− |
| nus | e009 | A:scene | 0.0006 | ▼○▲ | −++ |
| nus | e009 | B:slot1/object | -0.0067 | ○○○ | −−− |
| nus | e009 | B:slot4/scene | 0.0029 | ○▲○ | −+− |
| nus | e009 | O:slot1/object | -0.0072 | ▼○○ | −+− |
| nus | e009 | O:slot4/scene | 0.0034 | ○▲▼ | ++− |
| nus | e009 | exact:slot1/object:E1 | 0.0002 | (point) | +−− |
| nus | e009 | exact:slot1/object:U1 | -0.0004 | (point) | +−+ |
| nus | e009 | exact:slot1/object:precision | 0.0092 | (point) | −+− |
| nus | e009 | exact:slot4/scene:E1 | -0.0006 | (point) | −++ |
| nus | e009 | exact:slot4/scene:U1 | 0.0001 | (point) | −++ |
| nus | e009 | exact:slot4/scene:precision | -0.0034 | (point) | +−− |
| nus | e009 | near:slot1/object:E1 | -0.0099 | (point) | +−− |
| nus | e009 | near:slot1/object:U1 | -0.0039 | (point) | +−− |
| nus | e009 | near:slot1/object:precision | 0.0007 | (point) | +−+ |
| nus | e009 | near:slot4/scene:E1 | -0.0116 | (point) | −+− |
| nus | e009 | near:slot4/scene:U1 | -0.0119 | (point) | −−− |
| nus | e009 | near:slot4/scene:precision | 0.0064 | (point) | ++− |
| nus | e059 | A:object | 0.0008 | ▼▼▲ | −−+ |
| nus | e059 | A:scene | 0.0023 | ▲▼▲ | +−+ |
| nus | e059 | B:slot1/object | 0.0007 | ○○○ | +−+ |
| nus | e059 | B:slot4/scene | 0.0130 | ▲▲▲ | +++ |
| nus | e059 | O:slot1/object | 0.0031 | ○○○ | +−+ |
| nus | e059 | O:slot4/scene | 0.0146 | ▲▲▲ | +++ |
| nus | e059 | exact:slot1/object:E1 | -0.0056 | (point) | −−− |
| nus | e059 | exact:slot1/object:U1 | -0.0010 | (point) | −−+ |
| nus | e059 | exact:slot1/object:precision | 0.0059 | (point) | ++− |
| nus | e059 | exact:slot4/scene:E1 | 0.0019 | (point) | ++− |
| nus | e059 | exact:slot4/scene:U1 | 0.0035 | (point) | −++ |
| nus | e059 | exact:slot4/scene:precision | -0.0228 | (point) | +−− |
| nus | e059 | near:slot1/object:E1 | 0.0063 | (point) | +−+ |
| nus | e059 | near:slot1/object:U1 | -0.0001 | (point) | +−+ |
| nus | e059 | near:slot1/object:precision | 0.0039 | (point) | +−− |
| nus | e059 | near:slot4/scene:E1 | -0.0009 | (point) | −+− |
| nus | e059 | near:slot4/scene:U1 | -0.0184 | (point) | −+− |
| nus | e059 | near:slot4/scene:precision | 0.0267 | (point) | +++ |
| flickr | e009 | A:object | -0.0043 | ▼▼○ | −−+ |
| flickr | e009 | A:scene | -0.0030 | ▲○▼ | ++− |
| flickr | e009 | B:slot1/object | 0.0099 | ▲○▲ | +−+ |
| flickr | e009 | B:slot4/scene | -0.0088 | ▼▲▼ | −+− |
| flickr | e009 | O:slot1/object | 0.0159 | ▲○▲ | +−+ |
| flickr | e009 | O:slot4/scene | -0.0091 | ▼▲○ | −+− |
| flickr | e009 | exact:slot1/object:E1 | -0.0002 | (point) | +−− |
| flickr | e009 | exact:slot1/object:U1 | -0.0021 | (point) | −−− |
| flickr | e009 | exact:slot1/object:precision | 0.0303 | (point) | +++ |
| flickr | e009 | exact:slot4/scene:E1 | -0.0029 | (point) | −+− |
| flickr | e009 | exact:slot4/scene:U1 | 0.0055 | (point) | +++ |
| flickr | e009 | exact:slot4/scene:precision | -0.0637 | (point) | −−− |
| flickr | e009 | near:slot1/object:E1 | 0.0054 | (point) | +−+ |
| flickr | e009 | near:slot1/object:U1 | 0.0038 | (point) | ++− |
| flickr | e009 | near:slot1/object:precision | -0.0020 | (point) | +−+ |
| flickr | e009 | near:slot4/scene:E1 | -0.0123 | (point) | −+− |
| flickr | e009 | near:slot4/scene:U1 | 0.0123 | (point) | +−+ |
| flickr | e009 | near:slot4/scene:precision | -0.0306 | (point) | −+− |
| flickr | e059 | A:object | 0.0067 | ○▲▲ | −++ |
| flickr | e059 | A:scene | 0.0015 | ○▼○ | +−+ |
| flickr | e059 | B:slot1/object | 0.0190 | ▲▲○ | +++ |
| flickr | e059 | B:slot4/scene | -0.0067 | ○▲▼ | −+− |
| flickr | e059 | O:slot1/object | 0.0166 | ▲▲○ | ++− |
| flickr | e059 | O:slot4/scene | -0.0156 | ▼▲▼ | −+− |
| flickr | e059 | exact:slot1/object:E1 | -0.0002 | (point) | +−+ |
| flickr | e059 | exact:slot1/object:U1 | -0.0016 | (point) | −−− |
| flickr | e059 | exact:slot1/object:precision | 0.0282 | (point) | +++ |
| flickr | e059 | exact:slot4/scene:E1 | 0.0016 | (point) | ++− |
| flickr | e059 | exact:slot4/scene:U1 | 0.0093 | (point) | +−+ |
| flickr | e059 | exact:slot4/scene:precision | -0.0616 | (point) | −+− |
| flickr | e059 | near:slot1/object:E1 | 0.0066 | (point) | ++− |
| flickr | e059 | near:slot1/object:U1 | -0.0131 | (point) | −−− |
| flickr | e059 | near:slot1/object:precision | 0.0338 | (point) | +++ |
| flickr | e059 | near:slot4/scene:E1 | -0.0162 | (point) | −+− |
| flickr | e059 | near:slot4/scene:U1 | -0.0059 | (point) | +−− |
| flickr | e059 | near:slot4/scene:precision | -0.0024 | (point) | −+− |

## 5. D-a (opt_train gallery only; a separate diagnostic, different denominator from the SR pair metrics)

Full-code (BIOG) U/N and label-disjoint pair collision over all opt_train pairs (N = 9000 / 9450 / 4500); codeword usage = the tool default, the first 1000 opt_train rows. Usage and uniqueness alone are not interpretability evidence.

| ds | ep | arm | U/N | unrelated pair collision (×1e-4) | usage perplexity (min used) | BIOG len / valid |
|---|---|---|---|---|---|---|
| coco | e044 | BU0 | 0.4478 | 1.277 | 47.64 (62) | 15 / 1.0 |
| coco | e044 | BU0TW | 0.4840 | 1.202 | 49.39 (62) | 15 / 1.0 |
| coco | e059 | BU0 | 0.4554 | 1.117 | 48.03 (62) | 15 / 1.0 |
| coco | e059 | BU0TW | 0.4838 | 1.327 | 49.55 (61) | 15 / 1.0 |
| nus | e009 | BU0 | 0.5484 | 2.022 | 52.79 (62) | 15 / 1.0 |
| nus | e009 | BU0TW | 0.5536 | 1.898 | 53.21 (61) | 15 / 1.0 |
| nus | e059 | BU0 | 0.5939 | 0.974 | 49.50 (62) | 15 / 1.0 |
| nus | e059 | BU0TW | 0.6014 | 0.901 | 49.94 (63) | 15 / 1.0 |
| flickr | e009 | BU0 | 0.5612 | 1.840 | 51.97 (57) | 15 / 1.0 |
| flickr | e009 | BU0TW | 0.5965 | 1.019 | 55.37 (58) | 15 / 1.0 |
| flickr | e059 | BU0 | 0.6844 | 0.626 | 51.45 (62) | 15 / 1.0 |
| flickr | e059 | BU0TW | 0.7061 | 0.505 | 52.89 (62) | 15 / 1.0 |

## 6. Scope

Observed-axis conditional results (COCO O/A/L with O-p as a sensitivity row; NUS object/scene; Flickr provisional); A = caption-word sharing (consensus ≥ 2 captions), L = place words. Not the interpretability of every image or axis, not natural-language decoding accuracy, not a text ON/OFF effect, not proof that the window is optimal. The three seeds are training repetitions; P and L reuse the same runs. No official / sealed test data. No verdict, no adoption, no change to CURRENT-BU0 from this document.
