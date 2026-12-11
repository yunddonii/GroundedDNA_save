# SR first scoring — Amendment 1 (supplementary tables; original tables and JSON unchanged; no rescoring)

Source: out/score_attempt2_20261125/*.json (12 runs) and the runner log. Intervals = paired query bootstrap (1,000, seed 0), not tests.

## (d) Runs (runner log)

|run|rc|seconds|output|
|---|---|---|---|
|coco_all_vs_CURRENT_s42|0|373|out/score_attempt2_20261125/coco_all_vs_CURRENT_s42.json|
|coco_CURRENT_vs_OFF_s42|0|116|out/score_attempt2_20261125/coco_CURRENT_vs_OFF_s42.json|
|coco_CURRENT_vs_OFF_s43|0|127|out/score_attempt2_20261125/coco_CURRENT_vs_OFF_s43.json|
|coco_CURRENT_vs_OFF_s44|0|112|out/score_attempt2_20261125/coco_CURRENT_vs_OFF_s44.json|
|nus_all_vs_CURRENT_s42|0|169|out/score_attempt2_20261125/nus_all_vs_CURRENT_s42.json|
|nus_CURRENT_vs_OFF_s42|0|60|out/score_attempt2_20261125/nus_CURRENT_vs_OFF_s42.json|
|nus_CURRENT_vs_OFF_s43|0|57|out/score_attempt2_20261125/nus_CURRENT_vs_OFF_s43.json|
|nus_CURRENT_vs_OFF_s44|0|49|out/score_attempt2_20261125/nus_CURRENT_vs_OFF_s44.json|
|flickr_all_vs_CURRENT_s42|0|56|out/score_attempt2_20261125/flickr_all_vs_CURRENT_s42.json|
|flickr_CURRENT_vs_OFF_s42|0|16|out/score_attempt2_20261125/flickr_CURRENT_vs_OFF_s42.json|
|flickr_CURRENT_vs_OFF_s43|0|20|out/score_attempt2_20261125/flickr_CURRENT_vs_OFF_s43.json|
|flickr_CURRENT_vs_OFF_s44|0|19|out/score_attempt2_20261125/flickr_CURRENT_vs_OFF_s44.json|

12 runs, all rc 0: True; total 1174 s.

## COCO

### (b) CPD s42 - CURRENT s42, every A-layer key (6 decimals; one seed, query uncertainty only)

|key|diff [95 % interval]|
|---|---|
|A/O/ap|-0.007078 [-0.014504, -0.000074]|
|A/O-p/ap|+0.002608 [-0.004391, +0.009593]|
|A/A/ap|-0.001435 [-0.006601, +0.003961]|
|A/L/ap|+0.029562 [+0.018605, +0.039849]|
|A/A1/ap|-0.000153 [-0.004284, +0.004029]|
|A/L1/ap|+0.025081 [+0.016589, +0.033712]|
|A/graded/ndcg10|-0.002138 [-0.010420, +0.006205]|
|A/graded/ndcg100|+0.001418 [-0.006284, +0.008809]|
|A/graded/ndcg1000|+0.001375 [-0.003664, +0.006406]|

### (c) Sensitivity axes (A layer AP@R; not part of the main table)

|model|A1 AP (N)|L1 AP (N)|
|---|---|---|
|CPD_s42|0.2655 (851)|0.3999 (681)|
|CURRENT_s42|0.2656 (851)|0.3748 (681)|
|CURRENT_s43|0.2681 (851)|0.3764 (681)|
|CURRENT_s44|0.2683 (851)|0.3834 (681)|
|OFF_s42|0.2062 (851)|0.2565 (681)|
|OFF_s43|0.2117 (851)|0.2644 (681)|
|OFF_s44|0.1991 (851)|0.2550 (681)|
|chance|0.1541|0.0849|

|contrast|A1|L1|
|---|---|---|
|CPD_s42 - CURRENT_s42|-0.0002 [-0.0043, +0.0040]|+0.0251 [+0.0166, +0.0337]|
|CURRENT_s42 - OFF_s42|+0.0595 [+0.0543, +0.0646]|+0.1183 [+0.1074, +0.1300]|
|CURRENT_s43 - OFF_s43|+0.0565 [+0.0517, +0.0615]|+0.1120 [+0.0995, +0.1240]|
|CURRENT_s44 - OFF_s44|+0.0692 [+0.0636, +0.0741]|+0.1283 [+0.1169, +0.1391]|

coverage of the sensitivity axes: A1 0.851 (judged-pair exclusion 0.269, queries without a judged gallery 149); L1 0.681 (judged-pair exclusion 0.530, queries without a judged gallery 319)

### (c) Graded nDCG: valid N, judged exclusion, observed-axis count (gain = mean similarity of the OBSERVED axes of a pair)

axes used: ['O', 'A', 'L']; judged-pair exclusion 0.0000; observed-axis count over 9,000,000 pairs: 1 axes 5,189,917 (57.7%), 2 axes 3,360,083 (37.3%), 3 axes 450,000 (5.0%)

|model|nDCG@10 (N)|nDCG@100 (N)|nDCG@1000 (N)|
|---|---|---|---|
|CPD_s42|0.4675 (1000)|0.5109 (1000)|0.5241 (1000)|
|CURRENT_s42|0.4696 (1000)|0.5095 (1000)|0.5227 (1000)|
|CURRENT_s43|0.4597 (1000)|0.4995 (1000)|0.5184 (1000)|
|CURRENT_s44|0.4548 (1000)|0.4955 (1000)|0.5186 (1000)|
|OFF_s42|0.4249 (1000)|0.4326 (1000)|0.3988 (1000)|
|OFF_s43|0.4169 (1000)|0.4317 (1000)|0.4009 (1000)|
|OFF_s44|0.3855 (1000)|0.4093 (1000)|0.3870 (1000)|
|chance|0.0816|0.1012|0.1824|

This ranks by the mean similarity of the axes observed for a pair; it is not a test of understanding the whole combination of elements.

## NUS

### (b) CPD s42 - CURRENT s42, every A-layer key (6 decimals; one seed, query uncertainty only)

|key|diff [95 % interval]|
|---|---|
|A/object/ap|+0.005538 [-0.003681, +0.014363]|
|A/scene/ap|+0.012862 [+0.008403, +0.017751]|
|A/ambiguous/ap|+0.067336 [+0.054228, +0.080673]|
|A/graded/ndcg10|+0.010986 [+0.002531, +0.019656]|
|A/graded/ndcg100|+0.011485 [+0.005701, +0.017480]|
|A/graded/ndcg1000|+0.019426 [+0.014406, +0.024465]|

### (c) Sensitivity axes (A layer AP@R; not part of the main table)

|model|ambiguous AP (N)|
|---|---|
|CPD_s42|0.7959 (211)|
|CURRENT_s42|0.7285 (211)|
|CURRENT_s43|0.7364 (211)|
|CURRENT_s44|0.7406 (211)|
|OFF_s42|0.7097 (211)|
|OFF_s43|0.6907 (211)|
|OFF_s44|0.7177 (211)|
|chance|0.5687|

|contrast|ambiguous|
|---|---|
|CPD_s42 - CURRENT_s42|+0.0673 [+0.0542, +0.0807]|
|CURRENT_s42 - OFF_s42|+0.0188 [+0.0021, +0.0364]|
|CURRENT_s43 - OFF_s43|+0.0458 [+0.0316, +0.0609]|
|CURRENT_s44 - OFF_s44|+0.0228 [+0.0100, +0.0356]|

coverage of the sensitivity axes: ambiguous 0.201 (judged-pair exclusion 0.960, queries without a judged gallery 839)

### (c) Graded nDCG: valid N, judged exclusion, observed-axis count (gain = mean similarity of the OBSERVED axes of a pair)

axes used: ['object', 'scene']; judged-pair exclusion 0.1581; observed-axis count over 9,922,500 pairs: 0 axes 1,568,528 (15.8%), 1 axes 6,644,488 (67.0%), 2 axes 1,709,484 (17.2%)

|model|nDCG@10 (N)|nDCG@100 (N)|nDCG@1000 (N)|
|---|---|---|---|
|CPD_s42|0.5577 (1048)|0.5440 (1048)|0.5542 (1048)|
|CURRENT_s42|0.5467 (1048)|0.5325 (1048)|0.5348 (1048)|
|CURRENT_s43|0.5493 (1048)|0.5321 (1048)|0.5325 (1048)|
|CURRENT_s44|0.5658 (1048)|0.5461 (1048)|0.5473 (1048)|
|OFF_s42|0.5181 (1048)|0.5057 (1048)|0.4929 (1048)|
|OFF_s43|0.5199 (1048)|0.5054 (1048)|0.4919 (1048)|
|OFF_s44|0.5296 (1048)|0.5134 (1048)|0.4922 (1048)|
|chance|0.2169|0.2256|0.2990|

This ranks by the mean similarity of the axes observed for a pair; it is not a test of understanding the whole combination of elements.

### (c) Conditioned selectivity per seed, both directions, both supports

S(a given b) = P(codon equal : a shared, b disjoint) - P(codon equal : a disjoint, b shared); supports = pair counts of the two conditions. By this definition S(b given a) = -S(a given b) with the supports swapped: the two directions carry the same information.

|slot|direction|CPD_s42|CURRENT_s42|CURRENT_s43|CURRENT_s44|OFF_s42|OFF_s43|OFF_s44|
|---|---|---|---|---|---|---|---|---|
|0|object given scene|+0.03212 (144,439 / 715,807)|+0.04018 (144,439 / 715,807)|+0.05582 (144,439 / 715,807)|+0.04755 (144,439 / 715,807)|+0.05236 (144,439 / 715,807)|+0.05605 (144,439 / 715,807)|+0.04710 (144,439 / 715,807)|
|0|scene given object|-0.03212 (715,807 / 144,439)|-0.04018 (715,807 / 144,439)|-0.05582 (715,807 / 144,439)|-0.04755 (715,807 / 144,439)|-0.05236 (715,807 / 144,439)|-0.05605 (715,807 / 144,439)|-0.04710 (715,807 / 144,439)|
|1|object given scene|+0.06965 (144,439 / 715,807)|+0.05699 (144,439 / 715,807)|+0.06348 (144,439 / 715,807)|+0.06663 (144,439 / 715,807)|+0.01710 (144,439 / 715,807)|+0.00393 (144,439 / 715,807)|+0.00723 (144,439 / 715,807)|
|1|scene given object|-0.06965 (715,807 / 144,439)|-0.05699 (715,807 / 144,439)|-0.06348 (715,807 / 144,439)|-0.06663 (715,807 / 144,439)|-0.01710 (715,807 / 144,439)|-0.00393 (715,807 / 144,439)|-0.00723 (715,807 / 144,439)|
|2|object given scene|-0.02846 (144,439 / 715,807)|+0.02028 (144,439 / 715,807)|-0.01730 (144,439 / 715,807)|-0.01602 (144,439 / 715,807)|+0.01326 (144,439 / 715,807)|+0.00695 (144,439 / 715,807)|+0.01253 (144,439 / 715,807)|
|2|scene given object|+0.02846 (715,807 / 144,439)|-0.02028 (715,807 / 144,439)|+0.01730 (715,807 / 144,439)|+0.01602 (715,807 / 144,439)|-0.01326 (715,807 / 144,439)|-0.00695 (715,807 / 144,439)|-0.01253 (715,807 / 144,439)|
|3|object given scene|+0.02996 (144,439 / 715,807)|+0.01284 (144,439 / 715,807)|+0.03286 (144,439 / 715,807)|+0.04771 (144,439 / 715,807)|+0.01629 (144,439 / 715,807)|+0.01270 (144,439 / 715,807)|+0.00438 (144,439 / 715,807)|
|3|scene given object|-0.02996 (715,807 / 144,439)|-0.01284 (715,807 / 144,439)|-0.03286 (715,807 / 144,439)|-0.04771 (715,807 / 144,439)|-0.01629 (715,807 / 144,439)|-0.01270 (715,807 / 144,439)|-0.00438 (715,807 / 144,439)|
|4|object given scene|+0.01077 (144,439 / 715,807)|+0.00778 (144,439 / 715,807)|+0.01185 (144,439 / 715,807)|+0.01058 (144,439 / 715,807)|+0.01503 (144,439 / 715,807)|+0.02333 (144,439 / 715,807)|+0.00407 (144,439 / 715,807)|
|4|scene given object|-0.01077 (715,807 / 144,439)|-0.00778 (715,807 / 144,439)|-0.01185 (715,807 / 144,439)|-0.01058 (715,807 / 144,439)|-0.01503 (715,807 / 144,439)|-0.02333 (715,807 / 144,439)|-0.00407 (715,807 / 144,439)|

## FLICKR (provisional axes)

### (b) CPD s42 - CURRENT s42, every A-layer key (6 decimals; one seed, query uncertainty only)

|key|diff [95 % interval]|
|---|---|
|A/object/ap|+0.005296 [-0.000788, +0.012033]|
|A/scene/ap|+0.006483 [-0.003708, +0.016558]|
|A/ambiguous/ap|+0.012333 [+0.001943, +0.022731]|
|A/graded/ndcg10|+0.013582 [+0.001304, +0.025269]|
|A/graded/ndcg100|+0.010565 [+0.002375, +0.018215]|
|A/graded/ndcg1000|+0.010907 [+0.003759, +0.018019]|

### (c) Sensitivity axes (A layer AP@R; not part of the main table)

|model|ambiguous AP (N)|
|---|---|
|CPD_s42|0.8382 (239)|
|CURRENT_s42|0.8258 (239)|
|CURRENT_s43|0.8458 (239)|
|CURRENT_s44|0.8299 (239)|
|OFF_s42|0.7804 (239)|
|OFF_s43|0.8109 (239)|
|OFF_s44|0.8023 (239)|
|chance|0.6538|

|contrast|ambiguous|
|---|---|
|CPD_s42 - CURRENT_s42|+0.0123 [+0.0019, +0.0227]|
|CURRENT_s42 - OFF_s42|+0.0455 [+0.0328, +0.0567]|
|CURRENT_s43 - OFF_s43|+0.0350 [+0.0206, +0.0486]|
|CURRENT_s44 - OFF_s44|+0.0276 [+0.0163, +0.0397]|

coverage of the sensitivity axes: ambiguous 0.478 (judged-pair exclusion 0.772, queries without a judged gallery 261)

### (c) Graded nDCG: valid N, judged exclusion, observed-axis count (gain = mean similarity of the OBSERVED axes of a pair)

axes used: ['object', 'scene']; judged-pair exclusion 0.1009; observed-axis count over 2,250,000 pairs: 0 axes 227,127 (10.1%), 1 axes 1,217,373 (54.1%), 2 axes 805,500 (35.8%)

|model|nDCG@10 (N)|nDCG@100 (N)|nDCG@1000 (N)|
|---|---|---|---|
|CPD_s42|0.6251 (491)|0.6034 (491)|0.6244 (491)|
|CURRENT_s42|0.6115 (491)|0.5928 (491)|0.6135 (491)|
|CURRENT_s43|0.6232 (491)|0.6057 (491)|0.6302 (491)|
|CURRENT_s44|0.6263 (491)|0.6034 (491)|0.6251 (491)|
|OFF_s42|0.5931 (491)|0.5780 (491)|0.5689 (491)|
|OFF_s43|0.5942 (491)|0.5804 (491)|0.5740 (491)|
|OFF_s44|0.5989 (491)|0.5799 (491)|0.5663 (491)|
|chance|0.2483|0.2616|0.3603|

This ranks by the mean similarity of the axes observed for a pair; it is not a test of understanding the whole combination of elements.

### (c) Conditioned selectivity per seed, both directions, both supports (provisional)

S(a given b) = P(codon equal : a shared, b disjoint) - P(codon equal : a disjoint, b shared); supports = pair counts of the two conditions. By this definition S(b given a) = -S(a given b) with the supports swapped: the two directions carry the same information.

|slot|direction|CPD_s42|CURRENT_s42|CURRENT_s43|CURRENT_s44|OFF_s42|OFF_s43|OFF_s44|
|---|---|---|---|---|---|---|---|---|
|0|object given scene|+0.00642 (153,650 / 152,550)|-0.00097 (153,650 / 152,550)|+0.01083 (153,650 / 152,550)|-0.00310 (153,650 / 152,550)|+0.00066 (153,650 / 152,550)|+0.00595 (153,650 / 152,550)|+0.00382 (153,650 / 152,550)|
|0|scene given object|-0.00642 (152,550 / 153,650)|+0.00097 (152,550 / 153,650)|-0.01083 (152,550 / 153,650)|+0.00310 (152,550 / 153,650)|-0.00066 (152,550 / 153,650)|-0.00595 (152,550 / 153,650)|-0.00382 (152,550 / 153,650)|
|1|object given scene|+0.00164 (153,650 / 152,550)|+0.02640 (153,650 / 152,550)|+0.01782 (153,650 / 152,550)|+0.02402 (153,650 / 152,550)|-0.00202 (153,650 / 152,550)|+0.00125 (153,650 / 152,550)|-0.00340 (153,650 / 152,550)|
|1|scene given object|-0.00164 (152,550 / 153,650)|-0.02640 (152,550 / 153,650)|-0.01782 (152,550 / 153,650)|-0.02402 (152,550 / 153,650)|+0.00202 (152,550 / 153,650)|-0.00125 (152,550 / 153,650)|+0.00340 (152,550 / 153,650)|
|2|object given scene|-0.08616 (153,650 / 152,550)|-0.11513 (153,650 / 152,550)|-0.20449 (153,650 / 152,550)|-0.13227 (153,650 / 152,550)|+0.00865 (153,650 / 152,550)|-0.00160 (153,650 / 152,550)|-0.00702 (153,650 / 152,550)|
|2|scene given object|+0.08616 (152,550 / 153,650)|+0.11513 (152,550 / 153,650)|+0.20449 (152,550 / 153,650)|+0.13227 (152,550 / 153,650)|-0.00865 (152,550 / 153,650)|+0.00160 (152,550 / 153,650)|+0.00702 (152,550 / 153,650)|
|3|object given scene|-0.00295 (153,650 / 152,550)|-0.00356 (153,650 / 152,550)|+0.01765 (153,650 / 152,550)|-0.01037 (153,650 / 152,550)|-0.00077 (153,650 / 152,550)|-0.00845 (153,650 / 152,550)|-0.00582 (153,650 / 152,550)|
|3|scene given object|+0.00295 (152,550 / 153,650)|+0.00356 (152,550 / 153,650)|-0.01765 (152,550 / 153,650)|+0.01037 (152,550 / 153,650)|+0.00077 (152,550 / 153,650)|+0.00845 (152,550 / 153,650)|+0.00582 (152,550 / 153,650)|
|4|object given scene|-0.02946 (153,650 / 152,550)|-0.01583 (153,650 / 152,550)|-0.01255 (153,650 / 152,550)|-0.02823 (153,650 / 152,550)|-0.00758 (153,650 / 152,550)|-0.01242 (153,650 / 152,550)|-0.00012 (153,650 / 152,550)|
|4|scene given object|+0.02946 (152,550 / 153,650)|+0.01583 (152,550 / 153,650)|+0.01255 (152,550 / 153,650)|+0.02823 (152,550 / 153,650)|+0.00758 (152,550 / 153,650)|+0.01242 (152,550 / 153,650)|+0.00012 (152,550 / 153,650)|

