# Stage BI results — BU0 interpretability on validation (SR, final BIOG 15 nt), report only

Generated 2026-12-09 16:29:15 KST by stageBI/report/bi_results.py from the outputs the BI run already wrote (no re-extraction, no re-scoring). Validation split only: query = val, gallery = opt_train (COCO 1000/9000, NUS 1050/9450, Flickr 500/4500). Endpoints: P = COCO e044 / NUS e009 / Flickr e009, L = e059 (same training runs as P). Code = final BIOG DNA, 15 nt, nucleotide Hamming.

**BI has no verdict and no adoption.** The BI_TABLE_* files were written by the reused t2_table.py: their title "T2CT SR" and the line "The verdict is t2_verdict.py" are inherited text and do not apply (no verdict tool ran). F1 = BU0 − CURB (the only command difference besides the tag is lambda_bu 0.02 → 0.0; read as the bu-removal recipe change, within the range the runtime bridge covers). F2 = BU0TKE − BU0 (the whole EK change: text_code_kl target geometry + detached scaling + teacher change, not a metric-only change). Flickr is provisional (its label-column names are not verified).

## 0. Summary (descriptive; counts computed below from the same files)

- BU0 absolute: own-slot (B-layer) AP is above its chance AP in 42/42 (axis × endpoint × seed; axes COCO O/A/L, NUS and Flickr object/scene; O-p sensitivity row not counted); own−other > 0 in 39/42; the exceptions: flickr e009 scene s43, flickr e009 scene s44, flickr e059 scene s42. These are not independent repetitions (3 training seeds × 2 endpoints of the same runs).
- F1 (BU0 − CURB): B-layer own-slot AP mean Δ per (dataset, endpoint, axis):
  - coco: e044 slot1/O -0.0093 (▼○○); e044 slot3/A -0.0062 (▲○▼); e044 slot4/L -0.0108 (○▼○); e059 slot1/O +0.0007 (▼▲▲); e059 slot3/A -0.0034 (○○○); e059 slot4/L -0.0107 (○▼○)
  - nus: e009 slot1/object +0.0020 (○○○); e009 slot4/scene +0.0005 (○○▲); e059 slot1/object +0.0011 (○○○); e059 slot4/scene -0.0100 (▼○▼)
  - flickr: e009 slot1/object -0.0128 (▼▲▼); e009 slot4/scene +0.0321 (▲○▲); e059 slot1/object -0.0094 (▼○○); e059 slot4/scene +0.0277 (▲▲▲)
- F2 (BU0TKE − BU0): B-layer own-slot AP mean Δ per (dataset, endpoint, axis):
  - coco: e044 slot1/O -0.0184 (▲▼▼); e044 slot3/A +0.0021 (▼○▲); e044 slot4/L +0.0108 (○▲○); e059 slot1/O -0.0074 (▲○▼); e059 slot3/A -0.0013 (▼○▲); e059 slot4/L +0.0322 (▲▲▲)
  - nus: e009 slot1/object -0.0036 (○▲▼); e009 slot4/scene +0.0078 (○▲▲); e059 slot1/object +0.0144 (▲○▲); e059 slot4/scene +0.0083 (▲○▲)
  - flickr: e009 slot1/object +0.0004 (▲▼○); e009 slot4/scene -0.0211 (▼▲▼); e059 slot1/object +0.0022 (▲▲▼); e059 slot4/scene -0.0116 (○▼○)
- D-a F1: label-disjoint full-code collision mean Δ > 0 in 6/6 (dataset, endpoint); all three seeds share the sign of the mean in 4/6.
- D-a F2: label-disjoint full-code collision mean Δ > 0 in 1/6 (dataset, endpoint); all three seeds share the sign of the mean in 2/6.

## 1. Completeness

- runner: rc=0 seconds=2999 end=2026-12-09 03:51:22; post-run pins rc 0: True; output caps ok lines: 2 (caps are checked after completion, not enforced while running)
- streams: 6 logs, 6 with both family tables, 6 with D-a complete
- verify: 54/54 pass; CURB bridge: 18/18 (re-extraction on this tree = the stored T2CT CURB code, all arrays equal, as reported by the checker)
- paired score JSON: 36; near records: 36/36 pass; tables: 12 JSON + 12 MD
- D-a: 54 collision + 54 usage records
- BU0 values in the F1 and F2 score files (BU0 appears in both) differ in 0 sections (expected 0)

## 2. BU0 absolute readings (3-seed mean; per seed in the JSON)

Chance AP = the exact expected AP@R (R 5000) of a uniformly random ranking of each query's judged gallery (all judged items in one tie), averaged over eligible queries; it is not a prevalence and not a trained baseline. P@10 chance is the same construction for P@10. Eligible n = queries with ≥ 1 judged relevant item (AP is NA otherwise). Coverage = fraction of queries with the axis observed; exclusion = mean fraction of the gallery left unjudged for a query. A layer = whole 15-nt code; B layer = own slot's 3-nt codon only. own−other = own-slot AP − mean AP of the other three local slots (same eligible queries).

| ds | ep | axis (own slot) | A AP / chance (n) | A P@10 / chance | B own AP / chance | own−other (signs) | coverage / exclusion |
|---|---|---|---|---|---|---|---|
| coco | e044 | O (slot1) | 0.4483 / 0.1983 (1000) | 0.8571 / 0.3407 | 0.4250 / 0.1983 | 0.1261 (+++) | 1.0000 / 0.0000 |
| coco | e044 | O-p (slot1) | 0.3571 / 0.0476 (999) | 0.7057 / 0.0839 | 0.2472 / 0.0476 | 0.0461 (+++) | 0.9990 / 0.0041 |
| coco | e044 | A (slot3) | 0.2151 / 0.1102 (513) | 0.3678 / 0.1086 | 0.2105 / 0.1102 | 0.0552 (+++) | 0.5130 / 0.7316 |
| coco | e044 | L (slot4) | 0.4134 / 0.0688 (458) | 0.5857 / 0.0670 | 0.3746 / 0.0688 | 0.1388 (+++) | 0.4580 / 0.7951 |
| coco | e059 | O (slot1) | 0.4407 / 0.1983 (1000) | 0.8595 / 0.3407 | 0.4174 / 0.1983 | 0.1248 (+++) | 1.0000 / 0.0000 |
| coco | e059 | O-p (slot1) | 0.3559 / 0.0476 (999) | 0.7109 / 0.0839 | 0.2485 / 0.0476 | 0.0522 (+++) | 0.9990 / 0.0041 |
| coco | e059 | A (slot3) | 0.2138 / 0.1102 (513) | 0.3703 / 0.1086 | 0.2156 / 0.1102 | 0.0617 (+++) | 0.5130 / 0.7316 |
| coco | e059 | L (slot4) | 0.4002 / 0.0688 (458) | 0.5823 / 0.0670 | 0.3686 / 0.0688 | 0.1418 (+++) | 0.4580 / 0.7951 |
| nus | e009 | object (slot1) | 0.4390 / 0.1835 (637) | 0.7526 / 0.2119 | 0.3980 / 0.1835 | 0.1071 (+++) | 0.6067 / 0.6271 |
| nus | e009 | scene (slot4) | 0.6099 / 0.5078 (844) | 0.8537 / 0.6521 | 0.5849 / 0.5078 | 0.0252 (+++) | 0.8038 / 0.3587 |
| nus | e059 | object (slot1) | 0.4203 / 0.1835 (637) | 0.7510 / 0.2119 | 0.3801 / 0.1835 | 0.1047 (+++) | 0.6067 / 0.6271 |
| nus | e059 | scene (slot4) | 0.6028 / 0.5078 (844) | 0.8564 / 0.6521 | 0.5760 / 0.5078 | 0.0212 (+++) | 0.8038 / 0.3587 |
| flickr (prov.) | e009 | object (slot1) | 0.6632 / 0.4846 (432) | 0.8608 / 0.4836 | 0.6184 / 0.4846 | 0.0407 (+++) | 0.8640 / 0.2489 |
| flickr (prov.) | e009 | scene (slot4) | 0.7422 / 0.4705 (359) | 0.8817 / 0.4693 | 0.6539 / 0.4705 | 0.0152 (+−−) | 0.7180 / 0.4940 |
| flickr (prov.) | e059 | object (slot1) | 0.6325 / 0.4846 (432) | 0.8622 / 0.4836 | 0.5965 / 0.4846 | 0.0440 (+++) | 0.8640 / 0.2489 |
| flickr (prov.) | e059 | scene (slot4) | 0.6979 / 0.4705 (359) | 0.8780 / 0.4693 | 0.6079 / 0.4705 | 0.0084 (−++) | 0.7180 / 0.4940 |

Whole-DNA graded nDCG evaluates the ranking using per-pair relevance equal to mean Jaccard similarity over axes observed in both images (COCO: O/A/L; NUS and Flickr: object/scene). It is not a per-axis score. (v3 wording; v2 called the nDCG itself the mean similarity and wrongly listed 'ambiguous' for NUS / Flickr — supervision 81.)

| ds | ep | nDCG@10 / chance | nDCG@100 / chance | nDCG@1000 / chance | n |
|---|---|---|---|---|---|
| coco | e044 | 0.4542 / 0.0816 | 0.4929 / 0.1012 | 0.5088 / 0.1824 | 1000 |
| coco | e059 | 0.4568 / 0.0816 | 0.4922 / 0.1012 | 0.5043 / 0.1824 | 1000 |
| nus | e009 | 0.5532 / 0.2169 | 0.5354 / 0.2256 | 0.5349 / 0.2990 | 1048 |
| nus | e059 | 0.5546 / 0.2169 | 0.5336 / 0.2256 | 0.5261 / 0.2990 | 1048 |
| flickr | e009 | 0.6224 / 0.2483 | 0.6022 / 0.2616 | 0.6263 / 0.3603 | 491 |
| flickr | e059 | 0.6202 / 0.2483 | 0.5867 / 0.2616 | 0.5959 / 0.3603 | 491 |

Own-slot pair metrics (exact = same own-slot codon; near = own-slot 3-nt Hamming ≤ 1). E1 = P(codon hit | the pair shares an element of the axis); U1 = P(codon hit | judged, no shared element) — not P(unrelated | collision); precision = P(shares | hit); lift = precision / base rate. Point values from integer counts; no interval. Supports per seed in the JSON.

| ds | ep | axis | exact E1 / U1 / precision | lift (base rate) | near E1 / U1 / precision | s42 supports S / hits / J |
|---|---|---|---|---|---|---|
| coco | e044 | O | 0.0790 / 0.0106 / 0.7974 | 2.3403 (0.3407) | 0.2935 / 0.1250 / 0.5483 | 3066515 / 354804 / 9000000 |
| coco | e044 | O-p | 0.1382 / 0.0242 / 0.3485 | 4.1525 (0.0839) | 0.3341 / 0.1683 / 0.1540 | 752291 / 351547 / 8963028 |
| coco | e044 | A | 0.2031 / 0.0728 / 0.2530 | 2.3284 (0.1086) | 0.3390 / 0.1894 / 0.1804 | 262441 / 218982 / 2415717 |
| coco | e044 | L | 0.3108 / 0.0179 / 0.5552 | 8.2913 (0.0670) | 0.6071 / 0.1424 / 0.2343 | 123509 / 66406 / 1844366 |
| coco | e059 | O | 0.0748 / 0.0107 / 0.7841 | 2.3011 (0.3407) | 0.2733 / 0.1204 / 0.5395 | 3066515 / 321331 / 9000000 |
| coco | e059 | O-p | 0.1393 / 0.0227 / 0.3630 | 4.3245 (0.0839) | 0.3253 / 0.1583 / 0.1585 | 752291 / 319492 / 8963028 |
| coco | e059 | A | 0.1781 / 0.0637 / 0.2564 | 2.3602 (0.1086) | 0.3477 / 0.1762 / 0.1939 | 262441 / 210424 / 2415717 |
| coco | e059 | L | 0.3020 / 0.0168 / 0.5645 | 8.4301 (0.0670) | 0.5935 / 0.1428 / 0.2299 | 123509 / 68568 / 1844366 |
| nus | e009 | object | 0.1115 / 0.0138 / 0.6846 | 3.2314 (0.2119) | 0.3591 / 0.1301 / 0.4258 | 783812 / 116414 / 3699696 |
| nus | e009 | scene | 0.0453 / 0.0182 / 0.8240 | 1.2636 (0.6521) | 0.2133 / 0.1398 / 0.7409 | 4149875 / 249946 / 6363760 |
| nus | e059 | object | 0.0948 / 0.0122 / 0.6766 | 3.1935 (0.2119) | 0.3306 / 0.1265 / 0.4135 | 783812 / 110061 / 3699696 |
| nus | e059 | scene | 0.0445 / 0.0152 / 0.8476 | 1.2997 (0.6521) | 0.1925 / 0.1376 / 0.7241 | 4149875 / 229563 / 6363760 |
| flickr | e009 | object | 0.0576 / 0.0095 / 0.8482 | 1.7538 (0.4836) | 0.2424 / 0.1143 / 0.6648 | 817295 / 50709 / 1689984 |
| flickr | e009 | scene | 0.0693 / 0.0116 / 0.8398 | 1.7897 (0.4693) | 0.2951 / 0.0900 / 0.7413 | 534200 / 52383 / 1138389 |
| flickr | e059 | object | 0.0463 / 0.0071 / 0.8597 | 1.7777 (0.4836) | 0.2227 / 0.1195 / 0.6348 | 817295 / 42592 / 1689984 |
| flickr | e059 | scene | 0.0685 / 0.0255 / 0.7125 | 1.5183 (0.4693) | 0.2653 / 0.1185 / 0.6646 | 534200 / 42662 / 1138389 |

## 3a. F1 = BU0 − CURB (3-seed mean Δ; per-seed marks ▲/○/▼ from the paired query bootstrap, 1000 resamples, uncorrected, conditional on the fixed gallery and training seed)

| ds | ep | row | mean Δ | marks | signs |
|---|---|---|---|---|---|
| coco | e044 | A:O | -0.0095 | ▼○○ | −++ |
| coco | e044 | A:O-p | -0.0178 | ▼▼▼ | −−− |
| coco | e044 | A:A | 0.0002 | ▲○▼ | ++− |
| coco | e044 | A:L | -0.0014 | ○○○ | −+− |
| coco | e044 | B:slot1/O | -0.0093 | ▼○○ | −+− |
| coco | e044 | B:slot3/A | -0.0062 | ▲○▼ | +−− |
| coco | e044 | B:slot4/L | -0.0108 | ○▼○ | −−− |
| coco | e044 | O:slot1/O | -0.0027 | ○○○ | −−− |
| coco | e044 | O:slot3/A | -0.0073 | ○○▼ | +−− |
| coco | e044 | O:slot4/L | -0.0113 | ○▼○ | −−+ |
| coco | e044 | exact:slot1/O:E1 | 0.0002 | (point) | +−− |
| coco | e044 | exact:slot1/O:U1 | 0.0012 | (point) | +−− |
| coco | e044 | exact:slot1/O:precision | -0.0154 | (point) | −−− |
| coco | e044 | exact:slot3/A:E1 | 0.0259 | (point) | ++− |
| coco | e044 | exact:slot3/A:U1 | 0.0157 | (point) | +++ |
| coco | e044 | exact:slot3/A:precision | -0.0212 | (point) | −−− |
| coco | e044 | exact:slot4/L:E1 | -0.0373 | (point) | −−− |
| coco | e044 | exact:slot4/L:U1 | -0.0037 | (point) | −+− |
| coco | e044 | exact:slot4/L:precision | 0.0147 | (point) | +−+ |
| coco | e044 | near:slot1/O:E1 | 0.0049 | (point) | +++ |
| coco | e044 | near:slot1/O:U1 | 0.0083 | (point) | +++ |
| coco | e044 | near:slot1/O:precision | -0.0129 | (point) | −+− |
| coco | e044 | near:slot3/A:E1 | -0.0382 | (point) | −−− |
| coco | e044 | near:slot3/A:U1 | 0.0008 | (point) | −++ |
| coco | e044 | near:slot3/A:precision | -0.0155 | (point) | −−− |
| coco | e044 | near:slot4/L:E1 | -0.0195 | (point) | −−+ |
| coco | e044 | near:slot4/L:U1 | -0.0021 | (point) | +−− |
| coco | e044 | near:slot4/L:precision | -0.0031 | (point) | −−+ |
| coco | e059 | A:O | -0.0045 | ▼○▲ | −++ |
| coco | e059 | A:O-p | -0.0055 | ▼▼▲ | −−+ |
| coco | e059 | A:A | -0.0028 | ○○▼ | −+− |
| coco | e059 | A:L | 0.0042 | ○▲○ | −++ |
| coco | e059 | B:slot1/O | 0.0007 | ▼▲▲ | −++ |
| coco | e059 | B:slot3/A | -0.0034 | ○○○ | +−− |
| coco | e059 | B:slot4/L | -0.0107 | ○▼○ | −−+ |
| coco | e059 | O:slot1/O | 0.0058 | ○○▲ | −++ |
| coco | e059 | O:slot3/A | -0.0046 | ○○▼ | +−− |
| coco | e059 | O:slot4/L | -0.0195 | ○▼○ | −−− |
| coco | e059 | exact:slot1/O:E1 | 0.0041 | (point) | +−+ |
| coco | e059 | exact:slot1/O:U1 | -0.0009 | (point) | +−− |
| coco | e059 | exact:slot1/O:precision | 0.0231 | (point) | −++ |
| coco | e059 | exact:slot3/A:E1 | -0.0124 | (point) | −+− |
| coco | e059 | exact:slot3/A:U1 | -0.0000 | (point) | ++− |
| coco | e059 | exact:slot3/A:precision | -0.0119 | (point) | −−+ |
| coco | e059 | exact:slot4/L:E1 | -0.0146 | (point) | +−− |
| coco | e059 | exact:slot4/L:U1 | 0.0003 | (point) | +−+ |
| coco | e059 | exact:slot4/L:precision | -0.0153 | (point) | −−− |
| coco | e059 | near:slot1/O:E1 | 0.0223 | (point) | +++ |
| coco | e059 | near:slot1/O:U1 | 0.0025 | (point) | −−+ |
| coco | e059 | near:slot1/O:precision | 0.0151 | (point) | +++ |
| coco | e059 | near:slot3/A:E1 | 0.0003 | (point) | ++− |
| coco | e059 | near:slot3/A:U1 | 0.0112 | (point) | −+− |
| coco | e059 | near:slot3/A:precision | -0.0105 | (point) | +−− |
| coco | e059 | near:slot4/L:E1 | -0.0243 | (point) | −−+ |
| coco | e059 | near:slot4/L:U1 | -0.0086 | (point) | −−+ |
| coco | e059 | near:slot4/L:precision | 0.0032 | (point) | ++− |
| nus | e009 | A:object | 0.0023 | ▼▲▲ | −++ |
| nus | e009 | A:scene | -0.0058 | ▲▼▼ | +−− |
| nus | e009 | B:slot1/object | 0.0020 | ○○○ | +−− |
| nus | e009 | B:slot4/scene | 0.0005 | ○○▲ | −++ |
| nus | e009 | O:slot1/object | -0.0006 | ▲▼○ | +−− |
| nus | e009 | O:slot4/scene | 0.0040 | ▼▲▲ | −++ |
| nus | e009 | exact:slot1/object:E1 | 0.0013 | (point) | −−+ |
| nus | e009 | exact:slot1/object:U1 | -0.0004 | (point) | −+− |
| nus | e009 | exact:slot1/object:precision | 0.0094 | (point) | +−+ |
| nus | e009 | exact:slot4/scene:E1 | 0.0007 | (point) | −++ |
| nus | e009 | exact:slot4/scene:U1 | -0.0013 | (point) | −−+ |
| nus | e009 | exact:slot4/scene:precision | 0.0129 | (point) | ++− |
| nus | e009 | near:slot1/object:E1 | -0.0050 | (point) | −−+ |
| nus | e009 | near:slot1/object:U1 | 0.0007 | (point) | −−+ |
| nus | e009 | near:slot1/object:precision | -0.0057 | (point) | ++− |
| nus | e009 | near:slot4/scene:E1 | 0.0023 | (point) | −−+ |
| nus | e009 | near:slot4/scene:U1 | -0.0000 | (point) | −−+ |
| nus | e009 | near:slot4/scene:precision | 0.0022 | (point) | −++ |
| nus | e059 | A:object | 0.0027 | ○▲▼ | −+− |
| nus | e059 | A:scene | -0.0015 | ○○▼ | −+− |
| nus | e059 | B:slot1/object | 0.0011 | ○○○ | −++ |
| nus | e059 | B:slot4/scene | -0.0100 | ▼○▼ | −+− |
| nus | e059 | O:slot1/object | -0.0024 | ○○○ | −−+ |
| nus | e059 | O:slot4/scene | -0.0104 | ▼○▼ | −+− |
| nus | e059 | exact:slot1/object:E1 | 0.0018 | (point) | −++ |
| nus | e059 | exact:slot1/object:U1 | 0.0009 | (point) | ++− |
| nus | e059 | exact:slot1/object:precision | -0.0139 | (point) | −−+ |
| nus | e059 | exact:slot4/scene:E1 | 0.0030 | (point) | +++ |
| nus | e059 | exact:slot4/scene:U1 | -0.0008 | (point) | +−+ |
| nus | e059 | exact:slot4/scene:precision | 0.0184 | (point) | −+− |
| nus | e059 | near:slot1/object:E1 | -0.0155 | (point) | −−− |
| nus | e059 | near:slot1/object:U1 | -0.0067 | (point) | −+− |
| nus | e059 | near:slot1/object:precision | 0.0018 | (point) | −−+ |
| nus | e059 | near:slot4/scene:E1 | -0.0108 | (point) | −−− |
| nus | e059 | near:slot4/scene:U1 | 0.0079 | (point) | +−+ |
| nus | e059 | near:slot4/scene:precision | -0.0219 | (point) | −−− |
| flickr | e009 | A:object | -0.0077 | ▼○○ | −−− |
| flickr | e009 | A:scene | 0.0129 | ▲○▲ | +−+ |
| flickr | e009 | B:slot1/object | -0.0128 | ▼▲▼ | −+− |
| flickr | e009 | B:slot4/scene | 0.0321 | ▲○▲ | +++ |
| flickr | e009 | O:slot1/object | -0.0110 | ▼▲▼ | −+− |
| flickr | e009 | O:slot4/scene | 0.0254 | ▲▲○ | +++ |
| flickr | e009 | exact:slot1/object:E1 | -0.0053 | (point) | −+− |
| flickr | e009 | exact:slot1/object:U1 | 0.0005 | (point) | +−+ |
| flickr | e009 | exact:slot1/object:precision | -0.0203 | (point) | −+− |
| flickr | e009 | exact:slot4/scene:E1 | 0.0065 | (point) | ++− |
| flickr | e009 | exact:slot4/scene:U1 | 0.0000 | (point) | ++− |
| flickr | e009 | exact:slot4/scene:precision | 0.0111 | (point) | +−+ |
| flickr | e009 | near:slot1/object:E1 | -0.0129 | (point) | −+− |
| flickr | e009 | near:slot1/object:U1 | 0.0138 | (point) | +−+ |
| flickr | e009 | near:slot1/object:precision | -0.0389 | (point) | −+− |
| flickr | e009 | near:slot4/scene:E1 | 0.0334 | (point) | +++ |
| flickr | e009 | near:slot4/scene:U1 | -0.0111 | (point) | −−− |
| flickr | e009 | near:slot4/scene:precision | 0.0459 | (point) | +++ |
| flickr | e059 | A:object | -0.0105 | ○▼▼ | −−− |
| flickr | e059 | A:scene | 0.0047 | ▲○▼ | +−− |
| flickr | e059 | B:slot1/object | -0.0094 | ▼○○ | −−+ |
| flickr | e059 | B:slot4/scene | 0.0277 | ▲▲▲ | +++ |
| flickr | e059 | O:slot1/object | -0.0058 | ▼○▲ | −−+ |
| flickr | e059 | O:slot4/scene | 0.0333 | ○▲▲ | −++ |
| flickr | e059 | exact:slot1/object:E1 | 0.0010 | (point) | −−+ |
| flickr | e059 | exact:slot1/object:U1 | 0.0009 | (point) | +++ |
| flickr | e059 | exact:slot1/object:precision | -0.0136 | (point) | −−− |
| flickr | e059 | exact:slot4/scene:E1 | -0.0095 | (point) | −−+ |
| flickr | e059 | exact:slot4/scene:U1 | -0.0184 | (point) | −−+ |
| flickr | e059 | exact:slot4/scene:precision | 0.1010 | (point) | +++ |
| flickr | e059 | near:slot1/object:E1 | -0.0039 | (point) | −−+ |
| flickr | e059 | near:slot1/object:U1 | 0.0065 | (point) | +++ |
| flickr | e059 | near:slot1/object:precision | -0.0171 | (point) | −−+ |
| flickr | e059 | near:slot4/scene:E1 | 0.0152 | (point) | +++ |
| flickr | e059 | near:slot4/scene:U1 | -0.0171 | (point) | −−+ |
| flickr | e059 | near:slot4/scene:precision | 0.0450 | (point) | +++ |

## 3b. F2 = BU0TKE − BU0 (3-seed mean Δ; per-seed marks ▲/○/▼ from the paired query bootstrap, 1000 resamples, uncorrected, conditional on the fixed gallery and training seed)

| ds | ep | row | mean Δ | marks | signs |
|---|---|---|---|---|---|
| coco | e044 | A:O | 0.0027 | ▲○▼ | +−− |
| coco | e044 | A:O-p | 0.0265 | ▲▲▲ | +++ |
| coco | e044 | A:A | -0.0013 | ▼○▲ | −++ |
| coco | e044 | A:L | 0.0081 | ○○○ | +++ |
| coco | e044 | B:slot1/O | -0.0184 | ▲▼▼ | +−− |
| coco | e044 | B:slot3/A | 0.0021 | ▼○▲ | −++ |
| coco | e044 | B:slot4/L | 0.0108 | ○▲○ | ++− |
| coco | e044 | O:slot1/O | -0.0269 | ○▼▼ | −−− |
| coco | e044 | O:slot3/A | 0.0022 | ○○▲ | −−+ |
| coco | e044 | O:slot4/L | 0.0048 | ○▲▼ | ++− |
| coco | e044 | exact:slot1/O:E1 | -0.0121 | (point) | −−− |
| coco | e044 | exact:slot1/O:U1 | -0.0007 | (point) | −+− |
| coco | e044 | exact:slot1/O:precision | -0.0199 | (point) | +−− |
| coco | e044 | exact:slot3/A:E1 | -0.0382 | (point) | −−− |
| coco | e044 | exact:slot3/A:U1 | -0.0177 | (point) | −−− |
| coco | e044 | exact:slot3/A:precision | 0.0148 | (point) | +++ |
| coco | e044 | exact:slot4/L:E1 | -0.0093 | (point) | −+− |
| coco | e044 | exact:slot4/L:U1 | -0.0014 | (point) | +−− |
| coco | e044 | exact:slot4/L:precision | 0.0119 | (point) | −++ |
| coco | e044 | near:slot1/O:E1 | -0.0318 | (point) | +−− |
| coco | e044 | near:slot1/O:U1 | 0.0026 | (point) | −++ |
| coco | e044 | near:slot1/O:precision | -0.0355 | (point) | +−− |
| coco | e044 | near:slot3/A:E1 | -0.0247 | (point) | −−+ |
| coco | e044 | near:slot3/A:U1 | -0.0190 | (point) | +−− |
| coco | e044 | near:slot3/A:precision | 0.0036 | (point) | −++ |
| coco | e044 | near:slot4/L:E1 | -0.0082 | (point) | ++− |
| coco | e044 | near:slot4/L:U1 | -0.0020 | (point) | +−− |
| coco | e044 | near:slot4/L:precision | 0.0005 | (point) | −+− |
| coco | e059 | A:O | 0.0137 | ▲▲○ | ++− |
| coco | e059 | A:O-p | 0.0218 | ▲▲▲ | +++ |
| coco | e059 | A:A | 0.0006 | ▼○▲ | −−+ |
| coco | e059 | A:L | 0.0204 | ▲▲○ | +++ |
| coco | e059 | B:slot1/O | -0.0074 | ▲○▼ | ++− |
| coco | e059 | B:slot3/A | -0.0013 | ▼○▲ | −−+ |
| coco | e059 | B:slot4/L | 0.0322 | ▲▲▲ | +++ |
| coco | e059 | O:slot1/O | -0.0215 | ▲▼▼ | +−− |
| coco | e059 | O:slot3/A | -0.0004 | ▼○▲ | −−+ |
| coco | e059 | O:slot4/L | 0.0256 | ○▲○ | +++ |
| coco | e059 | exact:slot1/O:E1 | 0.0025 | (point) | −+− |
| coco | e059 | exact:slot1/O:U1 | -0.0005 | (point) | −+− |
| coco | e059 | exact:slot1/O:precision | 0.0095 | (point) | +++ |
| coco | e059 | exact:slot3/A:E1 | 0.0022 | (point) | +−+ |
| coco | e059 | exact:slot3/A:U1 | -0.0037 | (point) | −−+ |
| coco | e059 | exact:slot3/A:precision | 0.0137 | (point) | +−+ |
| coco | e059 | exact:slot4/L:E1 | 0.0270 | (point) | −++ |
| coco | e059 | exact:slot4/L:U1 | -0.0002 | (point) | −+− |
| coco | e059 | exact:slot4/L:precision | 0.0215 | (point) | −++ |
| coco | e059 | near:slot1/O:E1 | 0.0007 | (point) | ++− |
| coco | e059 | near:slot1/O:U1 | 0.0054 | (point) | +−+ |
| coco | e059 | near:slot1/O:precision | -0.0123 | (point) | ++− |
| coco | e059 | near:slot3/A:E1 | -0.0373 | (point) | −−+ |
| coco | e059 | near:slot3/A:U1 | -0.0215 | (point) | −−+ |
| coco | e059 | near:slot3/A:precision | 0.0030 | (point) | ++− |
| coco | e059 | near:slot4/L:E1 | 0.0514 | (point) | ++− |
| coco | e059 | near:slot4/L:U1 | 0.0010 | (point) | ++− |
| coco | e059 | near:slot4/L:precision | 0.0140 | (point) | +++ |
| nus | e009 | A:object | -0.0062 | ○○▼ | −+− |
| nus | e009 | A:scene | 0.0029 | ▼▲▲ | −++ |
| nus | e009 | B:slot1/object | -0.0036 | ○▲▼ | −+− |
| nus | e009 | B:slot4/scene | 0.0078 | ○▲▲ | +++ |
| nus | e009 | O:slot1/object | -0.0030 | ▼▲○ | −+− |
| nus | e009 | O:slot4/scene | 0.0064 | ▲○▲ | +−+ |
| nus | e009 | exact:slot1/object:E1 | -0.0014 | (point) | −+− |
| nus | e009 | exact:slot1/object:U1 | -0.0016 | (point) | +−+ |
| nus | e009 | exact:slot1/object:precision | 0.0217 | (point) | −+− |
| nus | e009 | exact:slot4/scene:E1 | -0.0012 | (point) | −−+ |
| nus | e009 | exact:slot4/scene:U1 | -0.0022 | (point) | −−+ |
| nus | e009 | exact:slot4/scene:precision | 0.0124 | (point) | +−+ |
| nus | e009 | near:slot1/object:E1 | -0.0124 | (point) | +−− |
| nus | e009 | near:slot1/object:U1 | -0.0069 | (point) | +−− |
| nus | e009 | near:slot1/object:precision | 0.0049 | (point) | ++− |
| nus | e009 | near:slot4/scene:E1 | 0.0078 | (point) | +++ |
| nus | e009 | near:slot4/scene:U1 | -0.0125 | (point) | −−− |
| nus | e009 | near:slot4/scene:precision | 0.0241 | (point) | +++ |
| nus | e059 | A:object | 0.0033 | ○▼▲ | −−+ |
| nus | e059 | A:scene | -0.0070 | ○▼▼ | −−− |
| nus | e059 | B:slot1/object | 0.0144 | ▲○▲ | +−+ |
| nus | e059 | B:slot4/scene | 0.0083 | ▲○▲ | +++ |
| nus | e059 | O:slot1/object | 0.0158 | ▲○○ | +++ |
| nus | e059 | O:slot4/scene | 0.0131 | ▲○▲ | +++ |
| nus | e059 | exact:slot1/object:E1 | 0.0005 | (point) | ++− |
| nus | e059 | exact:slot1/object:U1 | -0.0017 | (point) | −−+ |
| nus | e059 | exact:slot1/object:precision | 0.0324 | (point) | ++− |
| nus | e059 | exact:slot4/scene:E1 | -0.0088 | (point) | −−− |
| nus | e059 | exact:slot4/scene:U1 | -0.0018 | (point) | −−− |
| nus | e059 | exact:slot4/scene:precision | -0.0111 | (point) | −−− |
| nus | e059 | near:slot1/object:E1 | 0.0203 | (point) | +−+ |
| nus | e059 | near:slot1/object:U1 | -0.0003 | (point) | +−+ |
| nus | e059 | near:slot1/object:precision | 0.0138 | (point) | +++ |
| nus | e059 | near:slot4/scene:E1 | 0.0100 | (point) | ++− |
| nus | e059 | near:slot4/scene:U1 | -0.0149 | (point) | −−− |
| nus | e059 | near:slot4/scene:precision | 0.0315 | (point) | +++ |
| flickr | e009 | A:object | -0.0008 | ○○○ | −−+ |
| flickr | e009 | A:scene | -0.0084 | ○▲▼ | −+− |
| flickr | e009 | B:slot1/object | 0.0004 | ▲▼○ | +−− |
| flickr | e009 | B:slot4/scene | -0.0211 | ▼▲▼ | −+− |
| flickr | e009 | O:slot1/object | 0.0047 | ▲▼○ | +−− |
| flickr | e009 | O:slot4/scene | -0.0221 | ▼▲▼ | −+− |
| flickr | e009 | exact:slot1/object:E1 | -0.0015 | (point) | +−+ |
| flickr | e009 | exact:slot1/object:U1 | 0.0015 | (point) | +++ |
| flickr | e009 | exact:slot1/object:precision | -0.0215 | (point) | +−− |
| flickr | e009 | exact:slot4/scene:E1 | 0.0040 | (point) | −++ |
| flickr | e009 | exact:slot4/scene:U1 | 0.0077 | (point) | +++ |
| flickr | e009 | exact:slot4/scene:precision | -0.0647 | (point) | −+− |
| flickr | e009 | near:slot1/object:E1 | -0.0012 | (point) | +−− |
| flickr | e009 | near:slot1/object:U1 | -0.0038 | (point) | −+− |
| flickr | e009 | near:slot1/object:precision | 0.0061 | (point) | +−+ |
| flickr | e009 | near:slot4/scene:E1 | -0.0098 | (point) | −+− |
| flickr | e009 | near:slot4/scene:U1 | 0.0243 | (point) | +−+ |
| flickr | e009 | near:slot4/scene:precision | -0.0536 | (point) | −+− |
| flickr | e059 | A:object | 0.0053 | ○▲○ | −+− |
| flickr | e059 | A:scene | 0.0048 | ▼▲○ | −++ |
| flickr | e059 | B:slot1/object | 0.0022 | ▲▲▼ | ++− |
| flickr | e059 | B:slot4/scene | -0.0116 | ○▼○ | −−− |
| flickr | e059 | O:slot1/object | 0.0006 | ▲○▼ | ++− |
| flickr | e059 | O:slot4/scene | -0.0209 | ○▼▼ | +−− |
| flickr | e059 | exact:slot1/object:E1 | -0.0012 | (point) | +−− |
| flickr | e059 | exact:slot1/object:U1 | -0.0002 | (point) | +−− |
| flickr | e059 | exact:slot1/object:precision | -0.0001 | (point) | −+− |
| flickr | e059 | exact:slot4/scene:E1 | -0.0126 | (point) | −−− |
| flickr | e059 | exact:slot4/scene:U1 | -0.0080 | (point) | +−− |
| flickr | e059 | exact:slot4/scene:precision | 0.0262 | (point) | −++ |
| flickr | e059 | near:slot1/object:E1 | -0.0048 | (point) | ++− |
| flickr | e059 | near:slot1/object:U1 | -0.0009 | (point) | −−+ |
| flickr | e059 | near:slot1/object:precision | -0.0032 | (point) | ++− |
| flickr | e059 | near:slot4/scene:E1 | -0.0238 | (point) | −−− |
| flickr | e059 | near:slot4/scene:U1 | -0.0030 | (point) | −+− |
| flickr | e059 | near:slot4/scene:precision | -0.0159 | (point) | −−− |

## 4. D-a (opt_train gallery only; a separate diagnostic, different denominator from the SR pair metrics)

Full-code (BIOG) U/N and label-disjoint pair collision over all opt_train pairs (N = 9000 / 9450 / 4500); codeword usage = the tool default, the first 1000 opt_train rows. Usage and uniqueness alone are not interpretability evidence.

| ds | ep | arm | U/N | unrelated pair collision (×1e-4) | usage perplexity (min used) | BIOG len / valid |
|---|---|---|---|---|---|---|
| coco | e044 | CURB | 0.4589 | 1.091 | 48.11 (63) | 15 / 1.0 |
| coco | e044 | BU0 | 0.4478 | 1.277 | 47.64 (62) | 15 / 1.0 |
| coco | e044 | BU0TKE | 0.4485 | 1.007 | 51.06 (62) | 15 / 1.0 |
| coco | e059 | CURB | 0.4728 | 1.037 | 48.04 (59) | 15 / 1.0 |
| coco | e059 | BU0 | 0.4554 | 1.117 | 48.03 (62) | 15 / 1.0 |
| coco | e059 | BU0TKE | 0.4459 | 0.990 | 51.52 (63) | 15 / 1.0 |
| nus | e009 | CURB | 0.5463 | 1.859 | 51.99 (62) | 15 / 1.0 |
| nus | e009 | BU0 | 0.5484 | 2.022 | 52.79 (62) | 15 / 1.0 |
| nus | e009 | BU0TKE | 0.5470 | 2.008 | 53.44 (62) | 15 / 1.0 |
| nus | e059 | CURB | 0.5966 | 0.877 | 50.16 (63) | 15 / 1.0 |
| nus | e059 | BU0 | 0.5939 | 0.974 | 49.50 (62) | 15 / 1.0 |
| nus | e059 | BU0TKE | 0.5952 | 1.019 | 52.31 (62) | 15 / 1.0 |
| flickr | e009 | CURB | 0.5599 | 1.611 | 52.22 (56) | 15 / 1.0 |
| flickr | e009 | BU0 | 0.5612 | 1.840 | 51.97 (57) | 15 / 1.0 |
| flickr | e009 | BU0TKE | 0.5896 | 1.378 | 52.57 (58) | 15 / 1.0 |
| flickr | e059 | CURB | 0.6914 | 0.573 | 51.64 (62) | 15 / 1.0 |
| flickr | e059 | BU0 | 0.6844 | 0.626 | 51.45 (62) | 15 / 1.0 |
| flickr | e059 | BU0TKE | 0.6976 | 0.492 | 53.22 (63) | 15 / 1.0 |

Seed-wise D-a deltas (unrelated pair collision, BIOG):

- F1 coco e044: mean Δ +0.186e-4, signs +++
- F1 coco e059: mean Δ +0.080e-4, signs −++
- F1 nus e009: mean Δ +0.163e-4, signs +++
- F1 nus e059: mean Δ +0.097e-4, signs +++
- F1 flickr e009: mean Δ +0.228e-4, signs +++
- F1 flickr e059: mean Δ +0.053e-4, signs +−+
- F2 coco e044: mean Δ -0.270e-4, signs −−−
- F2 coco e059: mean Δ -0.126e-4, signs −+−
- F2 nus e009: mean Δ -0.013e-4, signs +−+
- F2 nus e059: mean Δ +0.045e-4, signs −++
- F2 flickr e009: mean Δ -0.462e-4, signs −−−
- F2 flickr e059: mean Δ -0.134e-4, signs −+−

## 5. Scope

Observed-axis conditional results (COCO O/A/L with O-p as a sensitivity row; NUS/Flickr object/scene); A = caption-word sharing (consensus ≥ 2 captions), L = place words. Not the interpretability of every image or every semantic axis, not natural-language decoding accuracy, not a text ON/OFF causal effect. The three seeds are training repetitions; P and L reuse the same runs. No official / sealed test data. No verdict, no adoption, no change to CURRENT-BU0.
