# Stage CS results — caption similarity of Hamming top-k (COCO validation 1000 vs opt_train 9000)

pre-registration sha 614a0f2b; embeddings sha 4a0f1353; script sha 9c0776df; evaluator all-mpnet-base-v2 e8c3b32e; gates G1 True G2 min 5 G3 True G4 True G5 True G6 True G7 True

| row | s@10 | s@10 - s_rand | oracle-norm@10 | s@50 | s@100 | centroid s@10 | q with >=10 at d=0 | median d=0 group | median d@10 | distinct gallery codes |
|---|---|---|---|---|---|---|---|---|---|---|
| CURRENT_s42 | 0.3952 | 0.3009 | 0.630 | 0.3707 | 0.3498 | 0.5593 | 0.297 | 2 | 2 | 0.464 |
| CPD_s42 | 0.3971 | 0.3028 | 0.634 | 0.3732 | 0.3552 | 0.5623 | 0.349 | 3 | 2 | 0.422 |
| OFF_s42 | 0.3708 | 0.2764 | 0.579 | 0.3326 | 0.3076 | 0.5260 | 0.647 | 20 | 0 | 0.228 |
| CURRENT_s43 | 0.3929 | 0.2986 | 0.625 | 0.3683 | 0.3481 | 0.5562 | 0.303 | 2 | 2 | 0.462 |
| CPD_s43 | 0.3880 | 0.2937 | 0.615 | 0.3676 | 0.3485 | 0.5493 | 0.373 | 3 | 2 | 0.412 |
| OFF_s43 | 0.3675 | 0.2732 | 0.572 | 0.3339 | 0.3067 | 0.5209 | 0.651 | 23 | 0 | 0.218 |
| CURRENT_s44 | 0.3904 | 0.2961 | 0.620 | 0.3657 | 0.3489 | 0.5530 | 0.308 | 2 | 2 | 0.451 |
| CPD_s44 | 0.3891 | 0.2948 | 0.618 | 0.3662 | 0.3476 | 0.5514 | 0.338 | 3 | 2 | 0.413 |
| OFF_s44 | 0.3366 | 0.2423 | 0.508 | 0.3157 | 0.2891 | 0.4768 | 0.685 | 47 | 0 | 0.208 |
| bihalf_s42 | 0.3499 | 0.2556 | 0.535 | 0.3351 | 0.3251 | 0.4972 | 0.549 | 24 | 0 | 0.310 |
| cibhash_s42 | 0.4062 | 0.3118 | 0.653 | 0.3786 | 0.3577 | 0.5739 | 0.110 | 0 | 3 | 0.690 |
| cimon_s42 | 0.3432 | 0.2489 | 0.521 | 0.3243 | 0.3121 | 0.4872 | 0.316 | 1 | 2 | 0.532 |
| crovca_s42 | 0.4087 | 0.3143 | 0.658 | 0.3912 | 0.3759 | 0.5773 | 0.392 | 1 | 2 | 0.521 |
| greedyhash_s42 | 0.2601 | 0.1657 | 0.347 | 0.2405 | 0.2289 | 0.3690 | 0.513 | 10 | 0 | 0.316 |
| hhch_s42 | 0.1640 | 0.0697 | 0.146 | 0.1596 | 0.1565 | 0.2326 | 0.952 | 387 | 0 | 0.033 |
| mls3rduh_s42 | 0.3105 | 0.2162 | 0.453 | 0.2931 | 0.2840 | 0.4402 | 0.269 | 0 | 2 | 0.606 |
| oh_s42 | 0.3782 | 0.2839 | 0.595 | 0.3614 | 0.3488 | 0.5354 | 0.350 | 2 | 1 | 0.453 |
| sdc_paper_s42 | 0.4257 | 0.3314 | 0.694 | 0.3980 | 0.3748 | 0.6016 | 0.137 | 0 | 3 | 0.679 |
| CLIP_kNN | 0.4511 | 0.3568 | 0.747 | 0.4037 | 0.3734 | 0.6354 | - | - | - | - |
| oracle | 0.5718 | 0.4774 | 1.000 | 0.5137 | 0.4779 | 0.7849 | - | - | - | - |
| random | 0.0943 | 0.0000 | 0.000 | 0.0943 | 0.0943 | 0.1351 | - | - | - | - |

3-seed s@10 (mean, SD): CURRENT 0.3928 (0.0024); CPD 0.3914 (0.0049); OFF 0.3583 (0.0188)

| paired difference of s@10 | mean | 95 % interval (query bootstrap, unadjusted) |
|---|---|---|
| CURRENT_s42 - OFF_s42 | +0.0245 | [+0.0186, +0.0302] |
| CPD_s42 - OFF_s42 | +0.0263 | [+0.0210, +0.0318] |
| CURRENT_s42 - CPD_s42 | -0.0018 | [-0.0068, +0.0025] |
| CURRENT_s43 - OFF_s43 | +0.0254 | [+0.0202, +0.0312] |
| CPD_s43 - OFF_s43 | +0.0205 | [+0.0150, +0.0263] |
| CURRENT_s43 - CPD_s43 | +0.0048 | [+0.0004, +0.0096] |
| CURRENT_s44 - OFF_s44 | +0.0538 | [+0.0469, +0.0613] |
| CPD_s44 - OFF_s44 | +0.0525 | [+0.0456, +0.0599] |
| CURRENT_s44 - CPD_s44 | +0.0012 | [-0.0032, +0.0057] |
| CURRENT_s42 - bihalf_s42 | +0.0453 | [+0.0386, +0.0516] |
| CURRENT_s42 - cibhash_s42 | -0.0109 | [-0.0164, -0.0057] |
| CURRENT_s42 - cimon_s42 | +0.0521 | [+0.0455, +0.0585] |
| CURRENT_s42 - crovca_s42 | -0.0134 | [-0.0191, -0.0081] |
| CURRENT_s42 - greedyhash_s42 | +0.1352 | [+0.1278, +0.1424] |
| CURRENT_s42 - hhch_s42 | +0.2313 | [+0.2229, +0.2397] |
| CURRENT_s42 - mls3rduh_s42 | +0.0847 | [+0.0786, +0.0910] |
| CURRENT_s42 - oh_s42 | +0.0170 | [+0.0108, +0.0227] |
| CURRENT_s42 - sdc_paper_s42 | -0.0305 | [-0.0360, -0.0255] |
| CPD_s42 - bihalf_s42 | +0.0471 | [+0.0411, +0.0538] |
| CPD_s42 - cibhash_s42 | -0.0091 | [-0.0142, -0.0038] |
| CPD_s42 - cimon_s42 | +0.0539 | [+0.0476, +0.0603] |
| CPD_s42 - crovca_s42 | -0.0116 | [-0.0170, -0.0064] |
| CPD_s42 - greedyhash_s42 | +0.1370 | [+0.1299, +0.1442] |
| CPD_s42 - hhch_s42 | +0.2331 | [+0.2254, +0.2418] |
| CPD_s42 - mls3rduh_s42 | +0.0866 | [+0.0802, +0.0932] |
| CPD_s42 - oh_s42 | +0.0188 | [+0.0136, +0.0245] |
| CPD_s42 - sdc_paper_s42 | -0.0287 | [-0.0340, -0.0237] |

Reading (pre-registered, 3/3 seeds): CURRENT vs OFF: higher; CPD vs OFF: higher; CURRENT vs CPD: mixed

Scope: an evaluator not trained in our pipeline (proxy), not human semantic truth; object words can dominate; reported apart from mAP@R / SR / FGR; baseline rows are seed 42 E* only (seed variation not covered); intervals conditional on the fixed checkpoints.
