# Stage TF results: confidence-adaptive top-p window, one .05 step sparser (S) / denser (D) around the proposed window

Pre-registered rule R1–R5 (PREREGISTRATION_TF.md §3, AMEND1) per dataset, neighbour and endpoint; admissible = R1–R5 at P AND at L. Selection uses validation labels (SR v2.2, validation query vs opt_train gallery); n = 3 seeds; P and L are two endpoints of the same runs, not independent replications; bootstrap marks uncorrected; pair statistics are point values without intervals. No adoption.

How to read the choice: a chosen neighbour is rule-preferred among the tested windows (one .05 step on a one-dimensional line, the denser upper end clipped at .99), not an optimized or certified optimum. 'retained' means no neighbour satisfied the fixed acceptance rule on this round; it does not show a local optimum, absence of harm, or that the neighbours are worse. 'not admissible' = inputs complete, rule failed; 'NOT ESTABLISHED' = some input missing.

Known rule limits: R1 is own-slot AP minus the mean of the other three local slots (not superiority over every slot, not improvement vs BU0); R2 is an uncorrected bootstrap sign count, not formal non-inferiority; R3 is the conjunction precision down AND U1 up; R5 can be met by one own axis while another metric trades off; E1 and the A-layer AP are not selection gates and are shown below.

## coco: BU0 ('0.6', '0.95'), S ('0.55', '0.9'), D ('0.65', '0.99') -> **retained** (no neighbour satisfied the fixed acceptance rule on this round (BU0TFS: not admissible, BU0TFD: not admissible))

Neighbour status: BU0TFS not admissible; BU0TFD not admissible.

Claim form: among the predeclared nearby windows, the proposed window (BU0) was retained under the fixed conservative R1–R5 validation rule, with the per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.

| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |
|---|---|---|---|---|---|---|---|---|
| BU0TFS | P | pass | pass | FAIL | pass | yes | — | O: prec↓&U1↑ 2/3 |
| BU0TFS | L | pass | pass | FAIL | pass | yes | — | O: prec↓&U1↑ 2/3 |
| BU0TFD | P | pass | FAIL | pass | pass | yes | — | O: own AP ▼ 2/3 |
| BU0TFD | L | pass | pass | pass | pass | yes | — | — |

Sensitivity (reported, not used): drop R3 -> BU0TFS; drop R5 -> retained; drop R3 and R5 -> BU0TFS; P admission, P/L tie-break -> retained ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice: P, then L, then the sparser).

Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer (whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):

| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | unrelated judged pairs | A-layer AP BU0 / S / D | A marks S / D |
|---|---|---|---|---|---|---|---|---|---|---|
| P | O (slot1) | 1000 / 1000 | 0.1983 | 1.0000 | 0.0000 | 0 | 3066515 | 5933485 | 0.4483 / 0.4524 / 0.4497 | ▲▲▼ / ▲▼▼ |
| P | A (slot3) | 513 / 513 | 0.1102 | 0.5130 | 0.7316 | 487 | 262441 | 2153276 | 0.2151 / 0.2149 / 0.2075 | ○○○ / ▼▼○ |
| P | L (slot4) | 458 / 458 | 0.0688 | 0.4580 | 0.7951 | 542 | 123509 | 1720857 | 0.4134 / 0.4135 / 0.4113 | ○○○ / ▲▼○ |
| L | O (slot1) | 1000 / 1000 | 0.1983 | 1.0000 | 0.0000 | 0 | 3066515 | 5933485 | 0.4407 / 0.4487 / 0.4480 | ○▲○ / ▲○○ |
| L | A (slot3) | 513 / 513 | 0.1102 | 0.5130 | 0.7316 | 487 | 262441 | 2153276 | 0.2138 / 0.2146 / 0.2136 | ○○▲ / ○○○ |
| L | L (slot4) | 458 / 458 | 0.0688 | 0.4580 | 0.7951 | 542 | 123509 | 1720857 | 0.4002 / 0.4076 / 0.4029 | ○▲○ / ▲○○ |

### coco P (e044)

- BU0TFS layer-1 guard: **no harm**; mean ΔmAP@R +0.0025, Δunique +0.0109, Δdead +0.0021.
- BU0TFD layer-1 guard: **no harm**; mean ΔmAP@R +0.0008, Δunique -0.0016, Δdead -0.0031.
- val mean effective k (mean over seeds): BU0TFS 2.6377, BU0 2.9662, BU0TFD 3.2180; one-slot share: BU0TFS 0.0862, BU0 0.0536, BU0TFD 0.0403

| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |
|---|---|---|---|---|---|---|---|---|
| O (slot1) | 1000 | 0.1983 | 0.4250 / 0.4369 / 0.4266 | ▲▲○ / ▲▼▼ | 0.1261 / 0.1339 / 0.1227 | 0.7974 / 0.7719 / 0.7942 | 0.0790 / 0.0753 / 0.0709 | 0.0106 / 0.0114 / 0.0094 |
| A (slot3) | 513 | 0.1102 | 0.2105 / 0.2132 / 0.2077 | ○○○ / ○▼▲ | 0.0552 / 0.0595 / 0.0559 | 0.2530 / 0.2629 / 0.2393 | 0.2031 / 0.1558 / 0.1885 | 0.0728 / 0.0544 / 0.0736 |
| L (slot4) | 458 | 0.0688 | 0.3746 / 0.4066 / 0.3985 | ▲○▲ / ▲○▲ | 0.1388 / 0.1721 / 0.1662 | 0.5552 / 0.5962 / 0.5770 | 0.3108 / 0.3674 / 0.3364 | 0.0179 / 0.0178 / 0.0179 |

### coco L (e059)

- BU0TFS layer-1 guard: **no harm**; mean ΔmAP@R +0.0052, Δunique +0.0106, Δdead -0.0010.
- BU0TFD layer-1 guard: **no harm**; mean ΔmAP@R +0.0045, Δunique -0.0094, Δdead -0.0031.
- val mean effective k (mean over seeds): BU0TFS 2.6322, BU0 2.9707, BU0TFD 3.2125; one-slot share: BU0TFS 0.0850, BU0 0.0517, BU0TFD 0.0394

| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |
|---|---|---|---|---|---|---|---|---|
| O (slot1) | 1000 | 0.1983 | 0.4174 / 0.4292 / 0.4207 | ▲▲○ / ▲○▼ | 0.1248 / 0.1295 / 0.1161 | 0.7841 / 0.7695 / 0.8052 | 0.0748 / 0.0726 / 0.0744 | 0.0107 / 0.0113 / 0.0092 |
| A (slot3) | 513 | 0.1102 | 0.2156 / 0.2113 / 0.2233 | ○▼○ / ○○▲ | 0.0617 / 0.0581 / 0.0700 | 0.2564 / 0.2587 / 0.2740 | 0.1781 / 0.1791 / 0.1816 | 0.0637 / 0.0630 / 0.0587 |
| L (slot4) | 458 | 0.0688 | 0.3686 / 0.4017 / 0.3798 | ▲▲▲ / ○○▲ | 0.1418 / 0.1711 / 0.1487 | 0.5645 / 0.5911 / 0.5684 | 0.3020 / 0.3610 / 0.3064 | 0.0168 / 0.0182 / 0.0167 |

## nus: BU0 ('0.4', '0.8'), S ('0.35', '0.75'), D ('0.45', '0.85') -> **retained** (no neighbour satisfied the fixed acceptance rule on this round (BU0TFS: not admissible, BU0TFD: not admissible))

Neighbour status: BU0TFS not admissible; BU0TFD not admissible.

Claim form: among the predeclared nearby windows, the proposed window (BU0) was retained under the fixed conservative R1–R5 validation rule, with the per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.

| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |
|---|---|---|---|---|---|---|---|---|
| BU0TFS | P | pass | pass | pass | pass | yes | — | — |
| BU0TFS | L | pass | pass | FAIL | pass | yes | — | scene: prec↓&U1↑ 2/3 |
| BU0TFD | P | pass | pass | pass | pass | yes | — | — |
| BU0TFD | L | pass | pass | FAIL | FAIL | no | — | object: prec↓&U1↑ 2/3 |

Sensitivity (reported, not used): drop R3 -> BU0TFS; drop R5 -> retained; drop R3 and R5 -> BU0TFS; P admission, P/L tie-break -> BU0TFD ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice: P, then L, then the sparser).

Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer (whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):

| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | unrelated judged pairs | A-layer AP BU0 / S / D | A marks S / D |
|---|---|---|---|---|---|---|---|---|---|---|
| P | object (slot1) | 637 / 637 | 0.1835 | 0.6067 | 0.6271 | 413 | 783812 | 2915884 | 0.4390 / 0.4268 / 0.4423 | ▲▼▼ / ▲○▼ |
| P | scene (slot4) | 844 / 844 | 0.5078 | 0.8038 | 0.3587 | 206 | 4149875 | 2213885 | 0.6099 / 0.6138 / 0.6073 | ○▲▲ / ▼▲○ |
| L | object (slot1) | 637 / 637 | 0.1835 | 0.6067 | 0.6271 | 413 | 783812 | 2915884 | 0.4203 / 0.4243 / 0.4093 | ○○○ / ▼▼▲ |
| L | scene (slot4) | 844 / 844 | 0.5078 | 0.8038 | 0.3587 | 206 | 4149875 | 2213885 | 0.6028 / 0.5978 / 0.5993 | ○○▼ / ○▼▼ |

### nus P (e009)

- BU0TFS layer-1 guard: **no harm**; mean ΔmAP@R -0.0016, Δunique -0.0039, Δdead -0.0010.
- BU0TFD layer-1 guard: **no harm**; mean ΔmAP@R +0.0003, Δunique -0.0073, Δdead -0.0021.
- val mean effective k (mean over seeds): BU0TFS 1.7589, BU0 1.9791, BU0TFD 2.1613; one-slot share: BU0TFS 0.3449, BU0 0.2368, BU0TFD 0.1864

| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 637 | 0.1835 | 0.3980 / 0.3931 / 0.4103 | ○▲▼ / ▲○▲ | 0.1071 / 0.1094 / 0.1182 | 0.6846 / 0.7142 / 0.7030 | 0.1115 / 0.1091 / 0.1308 | 0.0138 / 0.0117 / 0.0150 |
| scene (slot4) | 844 | 0.5078 | 0.5849 / 0.5827 / 0.5817 | ○○○ / ▼○○ | 0.0252 / 0.0193 / 0.0229 | 0.8240 / 0.8317 / 0.8230 | 0.0453 / 0.0443 / 0.0454 | 0.0182 / 0.0169 / 0.0184 |

### nus L (e059)

- BU0TFS layer-1 guard: **no harm**; mean ΔmAP@R -0.0014, Δunique +0.0063, Δdead +0.0010.
- BU0TFD layer-1 guard: **harm**; mean ΔmAP@R -0.0040, Δunique +0.0116, Δdead +0.0010.
- val mean effective k (mean over seeds): BU0TFS 1.6704, BU0 1.8175, BU0TFD 1.9972; one-slot share: BU0TFS 0.3999, BU0 0.3257, BU0TFD 0.2550

| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 637 | 0.1835 | 0.3801 / 0.3927 / 0.3755 | ○▲○ / ▼○▲ | 0.1047 / 0.1198 / 0.1020 | 0.6766 / 0.7116 / 0.6839 | 0.0948 / 0.0929 / 0.0946 | 0.0122 / 0.0102 / 0.0120 |
| scene (slot4) | 844 | 0.5078 | 0.5760 / 0.5843 / 0.5815 | ▲▲▲ / ▲○○ | 0.0212 / 0.0336 / 0.0296 | 0.8476 / 0.8297 / 0.8436 | 0.0445 / 0.0432 / 0.0404 | 0.0152 / 0.0167 / 0.0141 |

## flickr: BU0 ('0.6', '0.95'), S ('0.55', '0.9'), D ('0.65', '0.99') -> **retained** (no neighbour satisfied the fixed acceptance rule on this round (BU0TFS: not admissible, BU0TFD: not admissible))

Neighbour status: BU0TFS not admissible; BU0TFD not admissible.

Claim form: among the predeclared nearby windows, the proposed window (BU0) was retained under the fixed conservative R1–R5 validation rule, with the per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.

| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |
|---|---|---|---|---|---|---|---|---|
| BU0TFS | P | pass | FAIL | FAIL | pass | yes | — | condition: own AP ▼ 2/3; scene: prec↓&U1↑ 2/3 |
| BU0TFS | L | pass | pass | FAIL | pass | yes | — | object: prec↓&U1↑ 2/3 |
| BU0TFD | P | FAIL | FAIL | FAIL | FAIL | no | — | scene: own−other>0 2/3; scene: own AP ▼ 2/3; scene: prec↓&U1↑ 3/3 |
| BU0TFD | L | pass | pass | FAIL | pass | yes | — | scene: prec↓&U1↑ 3/3 |

Sensitivity (reported, not used): drop R3 -> retained; drop R5 -> retained; drop R3 and R5 -> retained; P admission, P/L tie-break -> retained ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice: P, then L, then the sparser).

Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer (whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):

| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | unrelated judged pairs | A-layer AP BU0 / S / D | A marks S / D |
|---|---|---|---|---|---|---|---|---|---|---|
| P | object (slot1) | 432 / 432 | 0.4846 | 0.8640 | 0.2489 | 68 | 817295 | 872689 | 0.6632 / 0.6594 / 0.6589 | ○▼▲ / ○▼○ |
| P | condition (slot2) | 206 / 206 | 0.7762 | 0.4120 | 0.8413 | 294 | 276760 | 80238 | 0.8654 / 0.8530 / 0.8626 | ○▼▼ / ○○▼ |
| P | scene (slot4) | 225 / 225 | 0.5999 | 0.4500 | 0.7916 | 275 | 280654 | 188246 | 0.8437 / 0.8452 / 0.8309 | ○○○ / ○○▼ |
| L | object (slot1) | 432 / 432 | 0.4846 | 0.8640 | 0.2489 | 68 | 817295 | 872689 | 0.6325 / 0.6368 / 0.6429 | ○▲○ / ○▲▲ |
| L | condition (slot2) | 206 / 206 | 0.7762 | 0.4120 | 0.8413 | 294 | 276760 | 80238 | 0.8494 / 0.8418 / 0.8564 | ▼○○ / ○▲○ |
| L | scene (slot4) | 225 / 225 | 0.5999 | 0.4500 | 0.7916 | 275 | 280654 | 188246 | 0.8084 / 0.8007 / 0.8123 | ▼○○ / ○▲○ |

### flickr P (e009)

- BU0TFS layer-1 guard: **no harm**; mean ΔmAP@R -0.0027, Δunique +0.0247, Δdead -0.0000.
- BU0TFD layer-1 guard: **harm**; mean ΔmAP@R -0.0111, Δunique -0.0109, Δdead +0.0135.
- val mean effective k (mean over seeds): BU0TFS 2.7891, BU0 3.1142, BU0TFD 3.3480; one-slot share: BU0TFS 0.0478, BU0 0.0325, BU0TFD 0.0236

| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.6184 / 0.6193 / 0.6161 | ○▼▲ / ○▼○ | 0.0407 / 0.0485 / 0.0434 | 0.8482 / 0.8606 / 0.8547 | 0.0576 / 0.0545 / 0.0519 | 0.0095 / 0.0083 / 0.0083 |
| condition (slot2) | 206 | 0.7762 | 0.8679 / 0.8630 / 0.8718 | ▲▼▼ / ▲○○ | 0.0474 / 0.0519 / 0.0573 | 0.9775 / 0.9767 / 0.9769 | 0.2201 / 0.2360 / 0.1619 | 0.0172 / 0.0156 / 0.0130 |
| scene (slot4) | 225 | 0.5999 | 0.7952 / 0.7898 / 0.7724 | ▼○▲ / ▼▼○ | 0.0455 / 0.0378 / 0.0259 | 0.9634 / 0.9418 / 0.9357 | 0.0805 / 0.0875 / 0.0865 | 0.0044 / 0.0077 / 0.0087 |

### flickr L (e059)

- BU0TFS layer-1 guard: **no harm**; mean ΔmAP@R -0.0009, Δunique +0.0156, Δdead +0.0000.
- BU0TFD layer-1 guard: **no harm**; mean ΔmAP@R +0.0092, Δunique -0.0096, Δdead +0.0000.
- val mean effective k (mean over seeds): BU0TFS 2.4358, BU0 2.6777, BU0TFD 2.9237; one-slot share: BU0TFS 0.1063, BU0 0.0771, BU0TFD 0.0575

| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.5965 / 0.5972 / 0.6044 | ○▲▼ / ▲▲▼ | 0.0440 / 0.0425 / 0.0479 | 0.8597 / 0.8410 / 0.8649 | 0.0463 / 0.0448 / 0.0457 | 0.0071 / 0.0079 / 0.0067 |
| condition (slot2) | 206 | 0.7762 | 0.8513 / 0.8418 / 0.8694 | ▼○○ / ○▲▲ | 0.0444 / 0.0362 / 0.0624 | 0.9535 / 0.9715 / 0.9587 | 0.0941 / 0.1258 / 0.1469 | 0.0158 / 0.0130 / 0.0224 |
| scene (slot4) | 225 | 0.5999 | 0.7582 / 0.7570 / 0.7441 | ○○○ / ○▼○ | 0.0515 / 0.0523 / 0.0307 | 0.9251 / 0.9062 / 0.8710 | 0.0906 / 0.0805 / 0.1019 | 0.0109 / 0.0125 / 0.0226 |

## Response curve (descriptive; TW = stored stage TW, one further step sparser): mean own AP / own−other / precision / E1 / U1; val mean effective k

| dataset | end | axis | TW | S | BU0 | D |
|---|---|---|---|---|---|---|
| coco | P | mean k | 2.1523 | 2.6377 | 2.9662 | 3.2180 |
| coco | P | O | 0.4159 / +0.1164 / 0.7594 / 0.0802 / 0.0132 | 0.4369 / +0.1339 / 0.7719 / 0.0753 / 0.0114 | 0.4250 / +0.1261 / 0.7974 / 0.0790 / 0.0106 | 0.4266 / +0.1227 / 0.7942 / 0.0709 / 0.0094 |
| coco | P | A | 0.2089 / +0.0581 / 0.2809 / 0.1908 / 0.0597 | 0.2132 / +0.0595 / 0.2629 / 0.1558 / 0.0544 | 0.2105 / +0.0552 / 0.2530 / 0.2031 / 0.0728 | 0.2077 / +0.0559 / 0.2393 / 0.1885 / 0.0736 |
| coco | P | L | 0.3963 / +0.1770 / 0.5828 / 0.3203 / 0.0165 | 0.4066 / +0.1721 / 0.5962 / 0.3674 / 0.0178 | 0.3746 / +0.1388 / 0.5552 / 0.3108 / 0.0179 | 0.3985 / +0.1662 / 0.5770 / 0.3364 / 0.0179 |
| coco | L | mean k | 2.1524 | 2.6322 | 2.9707 | 3.2125 |
| coco | L | O | 0.4110 / +0.1104 / 0.7397 / 0.0665 / 0.0121 | 0.4292 / +0.1295 / 0.7695 / 0.0726 / 0.0113 | 0.4174 / +0.1248 / 0.7841 / 0.0748 / 0.0107 | 0.4207 / +0.1161 / 0.8052 / 0.0744 / 0.0092 |
| coco | L | A | 0.2186 / +0.0670 / 0.2776 / 0.2028 / 0.0654 | 0.2113 / +0.0581 / 0.2587 / 0.1791 / 0.0630 | 0.2156 / +0.0617 / 0.2564 / 0.1781 / 0.0637 | 0.2233 / +0.0700 / 0.2740 / 0.1816 / 0.0587 |
| coco | L | L | 0.3842 / +0.1665 / 0.5508 / 0.3026 / 0.0177 | 0.4017 / +0.1711 / 0.5911 / 0.3610 / 0.0182 | 0.3686 / +0.1418 / 0.5645 / 0.3020 / 0.0168 | 0.3798 / +0.1487 / 0.5684 / 0.3064 / 0.0167 |
| nus | P | mean k | 1.5902 | 1.7589 | 1.9791 | 2.1613 |
| nus | P | object | 0.3913 / +0.1000 / 0.6939 / 0.1117 / 0.0134 | 0.3931 / +0.1094 / 0.7142 / 0.1091 / 0.0117 | 0.3980 / +0.1071 / 0.6846 / 0.1115 / 0.0138 | 0.4103 / +0.1182 / 0.7030 / 0.1308 / 0.0150 |
| nus | P | scene | 0.5879 / +0.0286 / 0.8206 / 0.0447 / 0.0183 | 0.5827 / +0.0193 / 0.8317 / 0.0443 / 0.0169 | 0.5849 / +0.0252 / 0.8240 / 0.0453 / 0.0182 | 0.5817 / +0.0229 / 0.8230 / 0.0454 / 0.0184 |
| nus | L | mean k | 1.5125 | 1.6704 | 1.8175 | 1.9972 |
| nus | L | object | 0.3808 / +0.1078 / 0.6824 / 0.0892 / 0.0112 | 0.3927 / +0.1198 / 0.7116 / 0.0929 / 0.0102 | 0.3801 / +0.1047 / 0.6766 / 0.0948 / 0.0122 | 0.3755 / +0.1020 / 0.6839 / 0.0946 / 0.0120 |
| nus | L | scene | 0.5890 / +0.0358 / 0.8247 / 0.0464 / 0.0186 | 0.5843 / +0.0336 / 0.8297 / 0.0432 / 0.0167 | 0.5760 / +0.0212 / 0.8476 / 0.0445 / 0.0152 | 0.5815 / +0.0296 / 0.8436 / 0.0404 / 0.0141 |
| flickr | P | mean k | 2.2499 | 2.7891 | 3.1142 | 3.3480 |
| flickr | P | object | 0.6283 / +0.0566 / 0.8785 / 0.0574 / 0.0074 | 0.6193 / +0.0485 / 0.8606 / 0.0545 / 0.0083 | 0.6184 / +0.0407 / 0.8482 / 0.0576 / 0.0095 | 0.6161 / +0.0434 / 0.8547 / 0.0519 / 0.0083 |
| flickr | P | condition | 0.8664 / +0.0492 / 0.9738 / 0.1773 / 0.0148 | 0.8630 / +0.0519 / 0.9767 / 0.2360 / 0.0156 | 0.8679 / +0.0474 / 0.9775 / 0.2201 / 0.0172 | 0.8718 / +0.0573 / 0.9769 / 0.1619 / 0.0130 |
| flickr | P | scene | 0.7967 / +0.0509 / 0.9460 / 0.0779 / 0.0064 | 0.7898 / +0.0378 / 0.9418 / 0.0875 / 0.0077 | 0.7952 / +0.0455 / 0.9634 / 0.0805 / 0.0044 | 0.7724 / +0.0259 / 0.9357 / 0.0865 / 0.0087 |
| flickr | L | mean k | 1.9101 | 2.4358 | 2.6777 | 2.9237 |
| flickr | L | object | 0.6155 / +0.0607 / 0.8879 / 0.0461 / 0.0054 | 0.5972 / +0.0425 / 0.8410 / 0.0448 / 0.0079 | 0.5965 / +0.0440 / 0.8597 / 0.0463 / 0.0071 | 0.6044 / +0.0479 / 0.8649 / 0.0457 / 0.0067 |
| flickr | L | condition | 0.8462 / +0.0419 / 0.9604 / 0.1125 / 0.0160 | 0.8418 / +0.0362 / 0.9715 / 0.1258 / 0.0130 | 0.8513 / +0.0444 / 0.9535 / 0.0941 / 0.0158 | 0.8694 / +0.0624 / 0.9587 / 0.1469 / 0.0224 |
| flickr | L | scene | 0.7513 / +0.0276 / 0.8692 / 0.0906 / 0.0206 | 0.7570 / +0.0523 / 0.9062 / 0.0805 / 0.0125 | 0.7582 / +0.0515 / 0.9251 / 0.0906 / 0.0109 | 0.7441 / +0.0307 / 0.8710 / 0.1019 / 0.0226 |

BU0 cross-check vs stored stage-TW / Q2 values (report only): 192 compared, 0 mismatches.
