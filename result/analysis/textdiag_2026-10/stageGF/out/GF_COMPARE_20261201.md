# Validation baseline comparisons: default-DP vs same global-first projection (2026-12-01) — E* SELECTED-METRIC SUMMARY

Scope: E* rows and selected metrics only (AP O / A / L or object / scene, legacy mAP@R). Not a replacement of the full NF / SRB tables
(final / CPD / TC rows and other metrics are in GF_FULL_TABLE_20261201.md). Flickr 'scene' here is the merged scene+condition group.

Ours (final BIOG, global-first) identical in both; only the baseline projection differs. Baselines: seed-42 code files on substitute features.

## COCO (SRB-DNA, E* rows)

| code | AP O (DP -> GF) | AP A | AP L | mAP@R legacy |
|---|---|---|---|---|
| CURRENT_s42 | 0.4692 | 0.2137 | 0.4096 | 0.6260 |
| cibhash_estar | 0.4222 -> 0.4204 | 0.1985 -> 0.1935 | 0.3667 -> 0.3620 | 0.5860 -> 0.5851 |
| cimon_estar | 0.3994 -> 0.4024 | 0.2020 -> 0.2018 | 0.2801 -> 0.2806 | 0.5536 -> 0.5558 |
| mls3rduh_estar | 0.3584 -> 0.3564 | 0.1824 -> 0.1830 | 0.2477 -> 0.2499 | 0.5206 -> 0.5181 |
| greedyhash_estar | 0.3049 -> 0.3114 | 0.1624 -> 0.1605 | 0.1738 -> 0.1690 | 0.4592 -> 0.4631 |
| bihalf_estar | 0.4367 -> 0.4410 | 0.2166 -> 0.2167 | 0.2926 -> 0.2903 | 0.5774 -> 0.5794 |
| oh_estar | 0.4492 -> 0.4566 | 0.2062 -> 0.2094 | 0.3600 -> 0.3639 | 0.6088 -> 0.6150 |
| sdc_paper_estar | 0.4241 -> 0.4264 | 0.1970 -> 0.1988 | 0.3566 -> 0.3589 | 0.5947 -> 0.5969 |
| hhch_estar | 0.2418 -> 0.2414 | 0.1251 -> 0.1251 | 0.1167 -> 0.1157 | 0.3904 -> 0.3900 |
| crovca_estar | 0.4611 -> 0.4635 | 0.1951 -> 0.1959 | 0.3698 -> 0.3716 | 0.6320 -> 0.6332 |

## NUS (NF, E* rows)

| code | AP object (DP -> GF) | AP scene | mAP@R legacy |
|---|---|---|---|
| CURRENT_nus_s42 | 0.4364 | 0.6111 | 0.6929 |
| bihalf_estar | 0.4949 -> 0.4977 | 0.5889 -> 0.5873 | 0.6825 -> 0.6837 |
| cibhash_estar | 0.4520 -> 0.4650 | 0.5945 -> 0.5941 | 0.6744 -> 0.6784 |
| cimon_estar | 0.5080 -> 0.5025 | 0.6134 -> 0.6135 | 0.7082 -> 0.7116 |
| crovca_estar | 0.4850 -> 0.4852 | 0.5842 -> 0.5790 | 0.6849 -> 0.6824 |
| greedyhash_estar | 0.3329 -> 0.3321 | 0.6132 -> 0.6131 | 0.6380 -> 0.6369 |
| hhch_estar | 0.2025 -> 0.2131 | 0.5440 -> 0.5565 | 0.5211 -> 0.5620 |
| mls3rduh_estar | 0.4642 -> 0.4647 | 0.6172 -> 0.6195 | 0.7036 -> 0.7045 |
| oh_estar | 0.5363 -> 0.5393 | 0.6205 -> 0.6193 | 0.7207 -> 0.7194 |
| sdc_paper_estar | 0.3919 -> 0.3932 | 0.5833 -> 0.5812 | 0.6485 -> 0.6463 |

## FLICKR (NF, E* rows)

| code | AP object (DP -> GF) | AP scene | mAP@R legacy |
|---|---|---|---|
| CURRENT_flickr_s42 | 0.6723 | 0.7129 | 0.7425 |
| bihalf_estar | 0.6749 -> 0.6806 | 0.6942 -> 0.6972 | 0.7323 -> 0.7366 |
| cibhash_estar | 0.6487 -> 0.6459 | 0.5919 -> 0.5858 | 0.6770 -> 0.6744 |
| cimon_estar | 0.6731 -> 0.6785 | 0.6537 -> 0.6589 | 0.7139 -> 0.7176 |
| crovca_estar | 0.6378 -> 0.6403 | 0.5781 -> 0.5794 | 0.6653 -> 0.6679 |
| greedyhash_estar | 0.5243 -> 0.5247 | 0.5460 -> 0.5495 | 0.5927 -> 0.5943 |
| hhch_estar | 0.5112 -> 0.5112 | 0.5116 -> 0.5116 | 0.5853 -> 0.5852 |
| mls3rduh_estar | 0.6121 -> 0.6121 | 0.5765 -> 0.5800 | 0.6549 -> 0.6548 |
| oh_estar | 0.7037 -> 0.7072 | 0.6778 -> 0.6760 | 0.7399 -> 0.7416 |
| sdc_paper_estar | 0.6006 -> 0.5986 | 0.5674 -> 0.5671 | 0.6388 -> 0.6393 |
