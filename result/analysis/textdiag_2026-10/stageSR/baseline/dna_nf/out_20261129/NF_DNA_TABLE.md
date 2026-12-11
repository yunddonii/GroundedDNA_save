# SRB-DNA NF: NUS-WIDE and Flickr25k baselines in DNA space (seed 42; validation queries / opt_train gallery)

**Status.** Exploratory point values: seed 42, one population per dataset, no confidence intervals. Baseline rows are
checkpoints (E* + last-saved) of 9 methods, run on substitute CLIP features (the SR cache's global features; the original
/data training caches are unreadable); E* was selected by the D6 raw-15-base Hamming mAP@R on the same carved validation
queries, and our models also saw this validation set (selection biases not assumed to cancel). packbio is a post-hoc transform
of those checkpoints. Whole-code retrieval does not establish slot-level semantic separation; the TCX failure and
scientific_goal_met=false are unchanged. Flickr axes are provisional (no column-name source) and are reported, not judged.

**Codes and distance.** Baselines are compared as 4-base DNA with nucleotide Hamming: `pack` (consecutive bit pairs, 2*b0 + b1)
and `packbio` (pack + dp_base_hamming_v1 projection, GC .40-.60 = 6..9 of 15 nt, max run 3). `bits` (native 30-bit bit
Hamming) is a labelled control column only. Ours: stored final BIOG DNA (global-first tie-break). Constraint-matched, not an
identical projection policy.

**Two different AP metrics.** legacy = stable gallery-order sort; sum of precision at relevant hits inside the top R divided by
the number of relevant items FOUND inside the top R (0 when none) -- the headline mAP@R rule. tie-aware = expected numerator over
tie orderings divided by min(total judged relevant items, R); queries without relevant items excluded. They differ in tie
treatment AND denominator, so level or rank differences between the two are not attributable to ties alone. R 5000;
relevance = multi-hot Jaccard > 0.

**Bases and population.** CURRENT and CPD are separate bases: their rows are listed and ranked individually and are never
pooled or averaged; TC (CPD + centered tau, e009) is shown as given. Fixed population only: carved validation queries vs the
opt_train gallery of the train split; the official test split is never used for selection, control or gate.

**Gates (all passed for every table below).** G1 our legacy mAP@R = stored record; G2 every input sha256 = expected; G3
cross-input population/order check; G4 query + gallery labels = annotation, every input; G5 packbio 100 % valid; G6 pack != bits
for >= 1 baseline; G7 every legacy mAP@R = an independent implementation (evaluation_siglip2 for DNA codes, base_model for
bits); G8 population size; G9 scored baseline rows = exactly the manifest's listed rows (same-as-E* and NA rows are not
scored). Fail-closed COCO control, run first: the NF extractor reproduced the audited extract14 CIBHash E* and final arrays
bitwise, and the NF scorer reproduced every SRB_DNA_s42.json value of CURRENT / CPD / TC and both CIBHash rows (bits, pack,
packbio) and the SRB_s42.json bits A-layer AP exactly.

COCO control record: NF_CONTROL_coco.json pass = True (5 rows re-scored).

## NUS-WIDE

Effective queries per axis AP: object 637, scene 844, ambiguous 211

### Whole-code label mAP@R (R 5000)

| model | code | legacy | tie-aware | gallery unique |
|---|---|---|---|---|
| CURRENT_nus_s42 | final BIOG DNA | 0.6929 | 0.5230 | 0.548 |
| CPD_nus_s42 | final BIOG DNA | 0.7012 | 0.5278 | 0.509 |
| TC_nus_s42_e009 | final BIOG DNA | 0.6774 | 0.5061 | 0.527 |
| bihalf_estar | 15 nt packed + bio | 0.6825 | 0.5229 | 0.529 |
| bihalf_estar | 15 nt pair-packed | 0.6877 | 0.5266 | 0.554 |
| bihalf_estar | 30 bit (control) | 0.6900 | 0.5339 | 0.554 |
| cibhash_estar | 15 nt packed + bio | 0.6744 | 0.4901 | 0.806 |
| cibhash_estar | 15 nt pair-packed | 0.6939 | 0.5118 | 0.823 |
| cibhash_estar | 30 bit (control) | 0.7105 | 0.5315 | 0.823 |
| cibhash_final | 15 nt packed + bio | 0.6222 | 0.4318 | 0.912 |
| cibhash_final | 15 nt pair-packed | 0.6359 | 0.4453 | 0.924 |
| cibhash_final | 30 bit (control) | 0.6591 | 0.4689 | 0.924 |
| cimon_estar | 15 nt packed + bio | 0.7082 | 0.5432 | 0.690 |
| cimon_estar | 15 nt pair-packed | 0.7228 | 0.5622 | 0.714 |
| cimon_estar | 30 bit (control) | 0.7324 | 0.5813 | 0.714 |
| cimon_final | 15 nt packed + bio | 0.7072 | 0.5418 | 0.693 |
| cimon_final | 15 nt pair-packed | 0.7223 | 0.5609 | 0.716 |
| cimon_final | 30 bit (control) | 0.7318 | 0.5800 | 0.716 |
| crovca_estar | 15 nt packed + bio | 0.6849 | 0.5056 | 0.785 |
| crovca_estar | 15 nt pair-packed | 0.6901 | 0.5096 | 0.797 |
| crovca_estar | 30 bit (control) | 0.7059 | 0.5260 | 0.797 |
| greedyhash_estar | 15 nt packed + bio | 0.6380 | 0.5030 | 0.172 |
| greedyhash_estar | 15 nt pair-packed | 0.6423 | 0.5075 | 0.180 |
| greedyhash_estar | 30 bit (control) | 0.6440 | 0.5081 | 0.180 |
| hhch_estar | 15 nt packed + bio | 0.5211 | 0.3450 | 0.021 |
| hhch_estar | 15 nt pair-packed | 0.5740 | 0.3976 | 0.025 |
| hhch_estar | 30 bit (control) | 0.5754 | 0.3988 | 0.025 |
| hhch_final | 15 nt packed + bio | 0.5149 | 0.3368 | 0.022 |
| hhch_final | 15 nt pair-packed | 0.5636 | 0.3856 | 0.027 |
| hhch_final | 30 bit (control) | 0.5645 | 0.3861 | 0.027 |
| mls3rduh_estar | 15 nt packed + bio | 0.7036 | 0.5484 | 0.572 |
| mls3rduh_estar | 15 nt pair-packed | 0.7102 | 0.5584 | 0.585 |
| mls3rduh_estar | 30 bit (control) | 0.7164 | 0.5625 | 0.585 |
| mls3rduh_final | 15 nt packed + bio | 0.7029 | 0.5478 | 0.569 |
| mls3rduh_final | 15 nt pair-packed | 0.7094 | 0.5578 | 0.582 |
| mls3rduh_final | 30 bit (control) | 0.7157 | 0.5620 | 0.582 |
| oh_estar | 15 nt packed + bio | 0.7207 | 0.5629 | 0.564 |
| oh_estar | 15 nt pair-packed | 0.7289 | 0.5733 | 0.587 |
| oh_estar | 30 bit (control) | 0.7361 | 0.5908 | 0.587 |
| oh_final | 15 nt packed + bio | 0.7120 | 0.5492 | 0.584 |
| oh_final | 15 nt pair-packed | 0.7201 | 0.5596 | 0.610 |
| oh_final | 30 bit (control) | 0.7272 | 0.5750 | 0.610 |
| sdc_paper_estar | 15 nt packed + bio | 0.6485 | 0.4643 | 0.905 |
| sdc_paper_estar | 15 nt pair-packed | 0.6575 | 0.4725 | 0.914 |
| sdc_paper_estar | 30 bit (control) | 0.6796 | 0.4987 | 0.914 |
| sdc_paper_final | 15 nt packed + bio | 0.6388 | 0.4515 | 0.861 |
| sdc_paper_final | 15 nt pair-packed | 0.6474 | 0.4592 | 0.871 |
| sdc_paper_final | 30 bit (control) | 0.6694 | 0.4834 | 0.871 |

**Individual ranks** (row set = packbio baseline rows + our 3 BIOG rows):

- legacy: 1 oh_estar 0.7207, 2 oh_final 0.7120, 3 cimon_estar 0.7082, 4 cimon_final 0.7072, 5 mls3rduh_estar 0.7036, 6 mls3rduh_final 0.7029, 7 CPD_nus_s42 0.7012, 8 CURRENT_nus_s42 0.6929, ...
- tie-aware: 1 oh_estar 0.5629, 2 oh_final 0.5492, 3 mls3rduh_estar 0.5484, 4 mls3rduh_final 0.5478, 5 cimon_estar 0.5432, 6 cimon_final 0.5418, 7 CPD_nus_s42 0.5278, 8 CURRENT_nus_s42 0.5230, ...

### A layer AP@R per axis (tie-aware, R 5000)

| model | code | object | scene | ambiguous |
|---|---|---|---|---|
| CURRENT_nus_s42 | BIOG | 0.4364 | 0.6111 | 0.7285 |
| CPD_nus_s42 | BIOG | 0.4420 | 0.6240 | 0.7959 |
| TC_nus_s42_e009 | BIOG | 0.4163 | 0.6135 | 0.7757 |
| bihalf_estar | packbio | 0.4949 | 0.5889 | 0.6448 |
| bihalf_estar | pack | 0.5066 | 0.5893 | 0.6471 |
| bihalf_estar | bits | 0.5183 | 0.5926 | 0.6531 |
| cibhash_estar | packbio | 0.4520 | 0.5945 | 0.7555 |
| cibhash_estar | pack | 0.4855 | 0.6007 | 0.7608 |
| cibhash_estar | bits | 0.5131 | 0.6097 | 0.7719 |
| cibhash_final | packbio | 0.3718 | 0.5686 | 0.7256 |
| cibhash_final | pack | 0.3939 | 0.5750 | 0.7300 |
| cibhash_final | bits | 0.4290 | 0.5856 | 0.7472 |
| cimon_estar | packbio | 0.5080 | 0.6134 | 0.7083 |
| cimon_estar | pack | 0.5215 | 0.6185 | 0.7099 |
| cimon_estar | bits | 0.5443 | 0.6280 | 0.7129 |
| cimon_final | packbio | 0.5094 | 0.6125 | 0.7060 |
| cimon_final | pack | 0.5232 | 0.6178 | 0.7092 |
| cimon_final | bits | 0.5460 | 0.6271 | 0.7124 |
| crovca_estar | packbio | 0.4850 | 0.5842 | 0.6864 |
| crovca_estar | pack | 0.4997 | 0.5841 | 0.7009 |
| crovca_estar | bits | 0.5281 | 0.5925 | 0.7235 |
| greedyhash_estar | packbio | 0.3329 | 0.6132 | 0.5827 |
| greedyhash_estar | pack | 0.3446 | 0.6133 | 0.5827 |
| greedyhash_estar | bits | 0.3445 | 0.6136 | 0.5847 |
| hhch_estar | packbio | 0.2025 | 0.5440 | 0.5898 |
| hhch_estar | pack | 0.2168 | 0.5701 | 0.5916 |
| hhch_estar | bits | 0.2205 | 0.5701 | 0.5908 |
| hhch_final | packbio | 0.2046 | 0.5339 | 0.5948 |
| hhch_final | pack | 0.2175 | 0.5595 | 0.5984 |
| hhch_final | bits | 0.2212 | 0.5592 | 0.5967 |
| mls3rduh_estar | packbio | 0.4642 | 0.6172 | 0.6216 |
| mls3rduh_estar | pack | 0.4727 | 0.6220 | 0.6222 |
| mls3rduh_estar | bits | 0.4806 | 0.6255 | 0.6259 |
| mls3rduh_final | packbio | 0.4645 | 0.6165 | 0.6219 |
| mls3rduh_final | pack | 0.4726 | 0.6211 | 0.6218 |
| mls3rduh_final | bits | 0.4803 | 0.6247 | 0.6254 |
| oh_estar | packbio | 0.5363 | 0.6205 | 0.7243 |
| oh_estar | pack | 0.5518 | 0.6249 | 0.7325 |
| oh_estar | bits | 0.5735 | 0.6355 | 0.7367 |
| oh_final | packbio | 0.5416 | 0.6080 | 0.7278 |
| oh_final | pack | 0.5563 | 0.6134 | 0.7364 |
| oh_final | bits | 0.5771 | 0.6230 | 0.7429 |
| sdc_paper_estar | packbio | 0.3919 | 0.5833 | 0.7141 |
| sdc_paper_estar | pack | 0.4090 | 0.5864 | 0.7175 |
| sdc_paper_estar | bits | 0.4441 | 0.5994 | 0.7261 |
| sdc_paper_final | packbio | 0.3943 | 0.5746 | 0.7008 |
| sdc_paper_final | pack | 0.4107 | 0.5774 | 0.7056 |
| sdc_paper_final | bits | 0.4465 | 0.5902 | 0.7163 |

### Bio projection of the baseline codes

| model | valid before (q / g) | mean edits (q / g) |
|---|---|---|
| bihalf_estar | 0.575 / 0.566 | 0.551 / 0.571 |
| cibhash_estar | 0.586 / 0.594 | 0.607 / 0.589 |
| cibhash_final | 0.649 / 0.638 | 0.485 / 0.523 |
| cimon_estar | 0.637 / 0.614 | 0.624 / 0.659 |
| cimon_final | 0.640 / 0.610 | 0.608 / 0.664 |
| crovca_estar | 0.649 / 0.648 | 0.484 / 0.504 |
| greedyhash_estar | 0.887 / 0.886 | 0.147 / 0.155 |
| hhch_estar | 0.766 / 0.682 | 0.247 / 0.336 |
| hhch_final | 0.739 / 0.672 | 0.286 / 0.352 |
| mls3rduh_estar | 0.706 / 0.661 | 0.413 / 0.485 |
| mls3rduh_final | 0.711 / 0.663 | 0.410 / 0.484 |
| oh_estar | 0.623 / 0.609 | 0.549 / 0.591 |
| oh_final | 0.623 / 0.599 | 0.542 / 0.599 |
| sdc_paper_estar | 0.641 / 0.638 | 0.523 / 0.516 |
| sdc_paper_final | 0.624 / 0.617 | 0.535 / 0.557 |

## Flickr25k (axes provisional: report only)

Effective queries per axis AP: object 432, scene 359, ambiguous 239

### Whole-code label mAP@R (R 5000)

| model | code | legacy | tie-aware | gallery unique |
|---|---|---|---|---|
| CURRENT_flickr_s42 | final BIOG DNA | 0.7425 | 0.7501 | 0.536 |
| CPD_flickr_s42 | final BIOG DNA | 0.7482 | 0.7558 | 0.562 |
| TC_flickr_s42_e009 | final BIOG DNA | 0.7340 | 0.7415 | 0.560 |
| bihalf_estar | 15 nt packed + bio | 0.7323 | 0.7396 | 0.682 |
| bihalf_estar | 15 nt pair-packed | 0.7420 | 0.7495 | 0.703 |
| bihalf_estar | 30 bit (control) | 0.7509 | 0.7584 | 0.703 |
| cibhash_estar | 15 nt packed + bio | 0.6770 | 0.6837 | 0.932 |
| cibhash_estar | 15 nt pair-packed | 0.6841 | 0.6910 | 0.942 |
| cibhash_estar | 30 bit (control) | 0.7001 | 0.7071 | 0.942 |
| cibhash_final | 15 nt packed + bio | 0.6380 | 0.6444 | 0.977 |
| cibhash_final | 15 nt pair-packed | 0.6441 | 0.6506 | 0.980 |
| cibhash_final | 30 bit (control) | 0.6589 | 0.6656 | 0.980 |
| cimon_estar | 15 nt packed + bio | 0.7139 | 0.7211 | 0.849 |
| cimon_estar | 15 nt pair-packed | 0.7254 | 0.7328 | 0.866 |
| cimon_estar | 30 bit (control) | 0.7387 | 0.7462 | 0.866 |
| cimon_final | 15 nt packed + bio | 0.7092 | 0.7164 | 0.818 |
| cimon_final | 15 nt pair-packed | 0.7196 | 0.7269 | 0.837 |
| cimon_final | 30 bit (control) | 0.7338 | 0.7413 | 0.837 |
| crovca_estar | 15 nt packed + bio | 0.6653 | 0.6721 | 0.925 |
| crovca_estar | 15 nt pair-packed | 0.6736 | 0.6805 | 0.930 |
| crovca_estar | 30 bit (control) | 0.6914 | 0.6985 | 0.930 |
| greedyhash_estar | 15 nt packed + bio | 0.5927 | 0.5981 | 0.334 |
| greedyhash_estar | 15 nt pair-packed | 0.5949 | 0.6003 | 0.344 |
| greedyhash_estar | 30 bit (control) | 0.5951 | 0.6005 | 0.344 |
| hhch_estar | 15 nt packed + bio | 0.5853 | 0.5917 | 0.047 |
| hhch_estar | 15 nt pair-packed | 0.5829 | 0.5899 | 0.052 |
| hhch_estar | 30 bit (control) | 0.5832 | 0.5900 | 0.052 |
| hhch_final | 15 nt packed + bio | 0.5789 | 0.5855 | 0.073 |
| hhch_final | 15 nt pair-packed | 0.5761 | 0.5829 | 0.086 |
| hhch_final | 30 bit (control) | 0.5751 | 0.5819 | 0.086 |
| mls3rduh_estar | 15 nt packed + bio | 0.6549 | 0.6615 | 0.712 |
| mls3rduh_estar | 15 nt pair-packed | 0.6588 | 0.6655 | 0.720 |
| mls3rduh_estar | 30 bit (control) | 0.6659 | 0.6726 | 0.720 |
| oh_estar | 15 nt packed + bio | 0.7399 | 0.7475 | 0.707 |
| oh_estar | 15 nt pair-packed | 0.7480 | 0.7557 | 0.723 |
| oh_estar | 30 bit (control) | 0.7578 | 0.7654 | 0.723 |
| oh_final | 15 nt packed + bio | 0.7396 | 0.7471 | 0.704 |
| oh_final | 15 nt pair-packed | 0.7476 | 0.7552 | 0.721 |
| oh_final | 30 bit (control) | 0.7573 | 0.7650 | 0.721 |
| sdc_paper_estar | 15 nt packed + bio | 0.6388 | 0.6454 | 0.974 |
| sdc_paper_estar | 15 nt pair-packed | 0.6469 | 0.6535 | 0.978 |
| sdc_paper_estar | 30 bit (control) | 0.6603 | 0.6671 | 0.978 |
| sdc_paper_final | 15 nt packed + bio | 0.6326 | 0.6391 | 0.965 |
| sdc_paper_final | 15 nt pair-packed | 0.6403 | 0.6469 | 0.969 |
| sdc_paper_final | 30 bit (control) | 0.6529 | 0.6596 | 0.969 |

**Individual ranks** (row set = packbio baseline rows + our 3 BIOG rows):

- legacy: 1 CPD_flickr_s42 0.7482, 2 CURRENT_flickr_s42 0.7425, 3 oh_estar 0.7399, 4 oh_final 0.7396, 5 TC_flickr_s42_e009 0.7340, 6 bihalf_estar 0.7323, 7 cimon_estar 0.7139, 8 cimon_final 0.7092, ...
- tie-aware: 1 CPD_flickr_s42 0.7558, 2 CURRENT_flickr_s42 0.7501, 3 oh_estar 0.7475, 4 oh_final 0.7471, 5 TC_flickr_s42_e009 0.7415, 6 bihalf_estar 0.7396, 7 cimon_estar 0.7211, 8 cimon_final 0.7164, ...

### A layer AP@R per axis (tie-aware, R 5000)

| model | code | object | scene | ambiguous |
|---|---|---|---|---|
| CURRENT_flickr_s42 | BIOG | 0.6723 | 0.7129 | 0.8258 |
| CPD_flickr_s42 | BIOG | 0.6776 | 0.7194 | 0.8382 |
| TC_flickr_s42_e009 | BIOG | 0.6701 | 0.7168 | 0.8352 |
| bihalf_estar | packbio | 0.6749 | 0.6942 | 0.8654 |
| bihalf_estar | pack | 0.6860 | 0.7046 | 0.8669 |
| bihalf_estar | bits | 0.6930 | 0.7135 | 0.8699 |
| cibhash_estar | packbio | 0.6487 | 0.5919 | 0.7775 |
| cibhash_estar | pack | 0.6600 | 0.5934 | 0.7824 |
| cibhash_estar | bits | 0.6735 | 0.6121 | 0.7978 |
| cibhash_final | packbio | 0.6072 | 0.5575 | 0.7376 |
| cibhash_final | pack | 0.6172 | 0.5607 | 0.7433 |
| cibhash_final | bits | 0.6320 | 0.5788 | 0.7559 |
| cimon_estar | packbio | 0.6731 | 0.6537 | 0.8271 |
| cimon_estar | pack | 0.6893 | 0.6642 | 0.8406 |
| cimon_estar | bits | 0.7018 | 0.6764 | 0.8509 |
| cimon_final | packbio | 0.6705 | 0.6502 | 0.8293 |
| cimon_final | pack | 0.6854 | 0.6586 | 0.8437 |
| cimon_final | bits | 0.6990 | 0.6714 | 0.8551 |
| crovca_estar | packbio | 0.6378 | 0.5781 | 0.7908 |
| crovca_estar | pack | 0.6474 | 0.5855 | 0.8011 |
| crovca_estar | bits | 0.6685 | 0.6068 | 0.8193 |
| greedyhash_estar | packbio | 0.5243 | 0.5460 | 0.7353 |
| greedyhash_estar | pack | 0.5263 | 0.5511 | 0.7363 |
| greedyhash_estar | bits | 0.5261 | 0.5532 | 0.7378 |
| hhch_estar | packbio | 0.5112 | 0.5116 | 0.6845 |
| hhch_estar | pack | 0.5100 | 0.5093 | 0.6809 |
| hhch_estar | bits | 0.5110 | 0.5082 | 0.6817 |
| hhch_final | packbio | 0.5057 | 0.5049 | 0.6930 |
| hhch_final | pack | 0.5011 | 0.5077 | 0.6934 |
| hhch_final | bits | 0.5010 | 0.5046 | 0.6934 |
| mls3rduh_estar | packbio | 0.6121 | 0.5765 | 0.8185 |
| mls3rduh_estar | pack | 0.6171 | 0.5818 | 0.8220 |
| mls3rduh_estar | bits | 0.6239 | 0.5896 | 0.8295 |
| oh_estar | packbio | 0.7037 | 0.6778 | 0.8491 |
| oh_estar | pack | 0.7174 | 0.6793 | 0.8571 |
| oh_estar | bits | 0.7306 | 0.6876 | 0.8637 |
| oh_final | packbio | 0.7040 | 0.6773 | 0.8487 |
| oh_final | pack | 0.7172 | 0.6785 | 0.8565 |
| oh_final | bits | 0.7302 | 0.6869 | 0.8633 |
| sdc_paper_estar | packbio | 0.6006 | 0.5674 | 0.7492 |
| sdc_paper_estar | pack | 0.6120 | 0.5750 | 0.7546 |
| sdc_paper_estar | bits | 0.6302 | 0.5906 | 0.7711 |
| sdc_paper_final | packbio | 0.5940 | 0.5621 | 0.7333 |
| sdc_paper_final | pack | 0.6043 | 0.5707 | 0.7399 |
| sdc_paper_final | bits | 0.6219 | 0.5843 | 0.7558 |

### Bio projection of the baseline codes

| model | valid before (q / g) | mean edits (q / g) |
|---|---|---|
| bihalf_estar | 0.532 / 0.568 | 0.708 / 0.626 |
| cibhash_estar | 0.580 / 0.630 | 0.596 / 0.511 |
| cibhash_final | 0.634 / 0.618 | 0.520 / 0.542 |
| cimon_estar | 0.586 / 0.577 | 0.572 / 0.624 |
| cimon_final | 0.600 / 0.582 | 0.570 / 0.609 |
| crovca_estar | 0.620 / 0.606 | 0.556 / 0.584 |
| greedyhash_estar | 0.848 / 0.857 | 0.178 / 0.164 |
| hhch_estar | 0.202 / 0.327 | 0.800 / 0.676 |
| hhch_final | 0.324 / 0.419 | 0.680 / 0.591 |
| mls3rduh_estar | 0.748 / 0.730 | 0.322 / 0.340 |
| oh_estar | 0.678 / 0.636 | 0.494 / 0.539 |
| oh_final | 0.684 / 0.630 | 0.470 / 0.549 |
| sdc_paper_estar | 0.620 / 0.626 | 0.538 / 0.543 |
| sdc_paper_final | 0.634 / 0.611 | 0.514 / 0.552 |

