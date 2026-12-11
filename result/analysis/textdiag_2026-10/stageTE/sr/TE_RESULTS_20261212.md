# Stage TE results: confidence-adaptive top-p window, ONE end moved by one step (AD a down, AU a up, BD b down, BU b up) around the proposed window

Pre-registered rule R1–R5 (PREREGISTRATION_TE.md §3 = stage TF AMEND1 wording) per dataset, neighbour and endpoint; admissible = R1–R5 at P AND at L. Selection uses validation labels (SR v2.2, validation query vs opt_train gallery); n = 3 seeds; P and L are two endpoints of the same runs, not independent replications; bootstrap marks uncorrected; pair statistics are point values without intervals; four neighbours per dataset, multiplicity not corrected. No adoption.

How to read the choice: a chosen neighbour is rule-preferred among the tested windows (single-end .05 steps; the COCO / Flickr b-up end clipped at .99), not an optimized or certified optimum. 'retained' means no alternative window was selected; read each neighbour's status and the 'why' text (the reason can be that no neighbour was admissible, or that a tie-break input was missing). It does not show a local optimum, absence of harm, or that the neighbours are worse. 'not admissible' = inputs complete, rule failed; 'NOT ESTABLISHED' = some input missing.

Known rule limits: R1 is own-slot AP minus the mean of the other three local slots (not superiority over every slot, not improvement vs BU0); R2 is an uncorrected bootstrap sign count, not formal non-inferiority; R3 is the conjunction precision down AND U1 up; R5 can be met by one own axis while another metric trades off; E1 and the A-layer AP are not selection gates and are shown below.

## coco: BU0 ('0.6', '0.95'), AD ('0.55', '0.95'), AU ('0.65', '0.95'), BD ('0.6', '0.9'), BU ('0.6', '0.99') -> **retained** (no neighbour satisfied the fixed acceptance rule on this round (BU0TEAD: not admissible, BU0TEAU: not admissible, BU0TEBD: not admissible, BU0TEBU: not admissible))

Neighbour status: BU0TEAD not admissible; BU0TEAU not admissible; BU0TEBD not admissible; BU0TEBU not admissible.

Claim form: among the predeclared nearby windows, the proposed window (BU0) was retained under the fixed conservative R1–R5 validation rule, with the per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.

| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |
|---|---|---|---|---|---|---|---|---|
| BU0TEAD | P | pass | FAIL | FAIL | pass | yes | — | O: own AP ▼ 2/3; O: prec↓&U1↑ 2/3 |
| BU0TEAD | L | pass | FAIL | FAIL | pass | yes | — | O: prec↓&U1↑ 3/3; A: own AP ▼ 2/3; L: prec↓&U1↑ 2/3 |
| BU0TEAU | P | pass | pass | FAIL | pass | no | — | O: prec↓&U1↑ 3/3 |
| BU0TEAU | L | pass | pass | FAIL | pass | yes | — | L: prec↓&U1↑ 2/3 |
| BU0TEBD | P | pass | FAIL | pass | pass | yes | — | O: own AP ▼ 2/3 |
| BU0TEBD | L | pass | FAIL | FAIL | pass | yes | — | O: prec↓&U1↑ 2/3; A: own AP ▼ 2/3 |
| BU0TEBU | P | pass | FAIL | pass | pass | yes | — | O: own AP ▼ 2/3 |
| BU0TEBU | L | pass | FAIL | pass | pass | yes | — | O: own AP ▼ 2/3 |

Sensitivity (reported, not used): drop R3 -> retained; drop R5 -> retained; drop R3 and R5 -> BU0TEAU; P admission, P/L tie-break -> retained ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice).

Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer (whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):

| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | unrelated judged pairs | A-layer AP BU0 / AD / AU / BD / BU | A marks AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|---|---|
| P | O (slot1) | 1000 / 1000 | 0.1983 | 1.0000 | 0.0000 | 0 | 3066515 | 5933485 | 0.4483 / 0.4501 / 0.4573 / 0.4507 / 0.4554 | ▲▼▼ / ▲▲○ / ▲▲▼ / ▲○▲ |
| P | A (slot3) | 513 / 513 | 0.1102 | 0.5130 | 0.7316 | 487 | 262441 | 2153276 | 0.2151 / 0.2109 / 0.2130 / 0.2168 / 0.2106 | ▼○○ / ▼○▲ / ▼○▲ / ▼▼○ |
| P | L (slot4) | 458 / 458 | 0.0688 | 0.4580 | 0.7951 | 542 | 123509 | 1720857 | 0.4134 / 0.4004 / 0.4093 / 0.4176 / 0.4056 | ○▼▼ / ○▼○ / ○○○ / ○▼○ |
| L | O (slot1) | 1000 / 1000 | 0.1983 | 1.0000 | 0.0000 | 0 | 3066515 | 5933485 | 0.4407 / 0.4399 / 0.4427 / 0.4485 / 0.4504 | ▲○▼ / ▲▼▲ / ▲▲▼ / ▲▲○ |
| L | A (slot3) | 513 / 513 | 0.1102 | 0.5130 | 0.7316 | 487 | 262441 | 2153276 | 0.2138 / 0.2152 / 0.2138 / 0.2157 / 0.2103 | ○○▲ / ○▼▲ / ▼○▲ / ▼▼○ |
| L | L (slot4) | 458 / 458 | 0.0688 | 0.4580 | 0.7951 | 542 | 123509 | 1720857 | 0.4002 / 0.4061 / 0.4113 / 0.4190 / 0.4024 | ▲○▼ / ▲○○ / ▲▲▲ / ○▲▼ |

### coco P (e044)

- BU0TEAD layer-1 guard: **no harm**; mean ΔmAP@R -0.0006, Δunique +0.0110, Δdead -0.0010.
- BU0TEAU layer-1 guard: **no harm**; mean ΔmAP@R +0.0044, Δunique -0.0026, Δdead -0.0031.
- BU0TEBD layer-1 guard: **no harm**; mean ΔmAP@R -0.0030, Δunique +0.0096, Δdead +0.0000.
- BU0TEBU layer-1 guard: **no harm**; mean ΔmAP@R +0.0066, Δunique -0.0103, Δdead +0.0010.
- val mean effective k (mean over seeds): BU0TEAD 2.8082, BU0 2.9662, BU0TEAU 3.0269, BU0TEBD 2.7738, BU0TEBU 3.0743; one-slot share: BU0TEAD 0.0728, BU0 0.0536, BU0TEAU 0.0470, BU0TEBD 0.0665, BU0TEBU 0.0523

| axis (slot) | n | chance | own AP BU0 / AD / AU / BD / BU | marks AD / AU / BD / BU | own−other BU0 / AD / AU / BD / BU | precision BU0 / AD / AU / BD / BU | E1 BU0 / AD / AU / BD / BU | U1 BU0 / AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|
| O (slot1) | 1000 | 0.1983 | 0.4250 / 0.4141 / 0.4318 / 0.4160 / 0.4089 | ○▼▼ / ○○○ / ▲▼▼ / ○▼▼ | 0.1261 / 0.1115 / 0.1333 / 0.1101 / 0.1034 | 0.7974 / 0.7604 / 0.7745 / 0.7761 / 0.7908 | 0.0790 / 0.0743 / 0.1027 / 0.0702 / 0.0779 | 0.0106 / 0.0120 / 0.0154 / 0.0108 / 0.0107 |
| A (slot3) | 513 | 0.1102 | 0.2105 / 0.2072 / 0.2118 / 0.2161 / 0.2112 | ▼○▲ / ▼○▲ / ▼○▲ / ▼○▲ | 0.0552 / 0.0545 / 0.0587 / 0.0608 / 0.0590 | 0.2530 / 0.2631 / 0.2567 / 0.2770 / 0.2767 | 0.2031 / 0.1788 / 0.1825 / 0.1789 / 0.1755 | 0.0728 / 0.0620 / 0.0640 / 0.0568 / 0.0584 |
| L (slot4) | 458 | 0.0688 | 0.3746 / 0.3774 / 0.3811 / 0.3998 / 0.3995 | ○○○ / ▲▼○ / ▲▲▲ / ▲▲○ | 0.1388 / 0.1502 / 0.1455 / 0.1620 / 0.1713 | 0.5552 / 0.5453 / 0.5487 / 0.5987 / 0.5886 | 0.3108 / 0.3035 / 0.3138 / 0.3304 / 0.3337 | 0.0179 / 0.0183 / 0.0187 / 0.0159 / 0.0168 |

### coco L (e059)

- BU0TEAD layer-1 guard: **no harm**; mean ΔmAP@R -0.0023, Δunique +0.0055, Δdead -0.0021.
- BU0TEAU layer-1 guard: **no harm**; mean ΔmAP@R -0.0007, Δunique -0.0026, Δdead -0.0031.
- BU0TEBD layer-1 guard: **no harm**; mean ΔmAP@R -0.0010, Δunique +0.0097, Δdead -0.0010.
- BU0TEBU layer-1 guard: **no harm**; mean ΔmAP@R +0.0062, Δunique +0.0048, Δdead -0.0021.
- val mean effective k (mean over seeds): BU0TEAD 2.8004, BU0 2.9707, BU0TEAU 3.0248, BU0TEBD 2.7766, BU0TEBU 3.0536; one-slot share: BU0TEAD 0.0724, BU0 0.0517, BU0TEAU 0.0456, BU0TEBD 0.0643, BU0TEBU 0.0542

| axis (slot) | n | chance | own AP BU0 / AD / AU / BD / BU | marks AD / AU / BD / BU | own−other BU0 / AD / AU / BD / BU | precision BU0 / AD / AU / BD / BU | E1 BU0 / AD / AU / BD / BU | U1 BU0 / AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|
| O (slot1) | 1000 | 0.1983 | 0.4174 / 0.4054 / 0.4169 / 0.4011 / 0.4025 | ○○▼ / ▲▼○ / ○○▼ / ▲▼▼ | 0.1248 / 0.1064 / 0.1218 / 0.0940 / 0.1004 | 0.7841 / 0.7358 / 0.7808 / 0.7494 / 0.7730 | 0.0748 / 0.0702 / 0.0831 / 0.0701 / 0.0687 | 0.0107 / 0.0130 / 0.0121 / 0.0120 / 0.0105 |
| A (slot3) | 513 | 0.1102 | 0.2156 / 0.2098 / 0.2160 / 0.2114 / 0.2120 | ▼▼○ / ○○▲ / ▼▼▲ / ▼○○ | 0.0617 / 0.0556 / 0.0640 / 0.0567 / 0.0602 | 0.2564 / 0.2847 / 0.2654 / 0.2817 / 0.2871 | 0.1781 / 0.1877 / 0.1995 / 0.1925 / 0.1821 | 0.0637 / 0.0574 / 0.0679 / 0.0598 / 0.0558 |
| L (slot4) | 458 | 0.0688 | 0.3686 / 0.3876 / 0.3975 / 0.4043 / 0.3964 | ○▲▲ / ▲○▲ / ▲▲▲ / ▲▲▲ | 0.1418 / 0.1600 / 0.1658 / 0.1693 / 0.1726 | 0.5645 / 0.5658 / 0.5806 / 0.5947 / 0.6099 | 0.3020 / 0.3256 / 0.3220 / 0.3369 / 0.3222 | 0.0168 / 0.0180 / 0.0167 / 0.0165 / 0.0148 |

## nus: BU0 ('0.4', '0.8'), AD ('0.35', '0.8'), AU ('0.45', '0.8'), BD ('0.4', '0.75'), BU ('0.4', '0.85') -> **BU0TEAD** (only admissible neighbour)

Neighbour status: BU0TEAD admissible; BU0TEAU not admissible; BU0TEBD not admissible; BU0TEBU not admissible.

Claim form: among the predeclared nearby windows, BU0TEAD ('0.35', '0.8') was preferred under the fixed conservative R1–R5 validation rule, with the per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.

| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |
|---|---|---|---|---|---|---|---|---|
| BU0TEAD | P | pass | pass | pass | pass | yes | — | — |
| BU0TEAD | L | pass | pass | pass | pass | yes | — | — |
| BU0TEAU | P | pass | FAIL | FAIL | pass | no | — | object: prec↓&U1↑ 2/3; scene: own AP ▼ 3/3 |
| BU0TEAU | L | pass | pass | pass | pass | yes | — | — |
| BU0TEBD | P | pass | pass | pass | pass | yes | — | — |
| BU0TEBD | L | pass | pass | FAIL | pass | yes | — | scene: prec↓&U1↑ 2/3 |
| BU0TEBU | P | pass | pass | FAIL | pass | no | — | object: prec↓&U1↑ 2/3; scene: prec↓&U1↑ 2/3 |
| BU0TEBU | L | pass | pass | FAIL | FAIL | yes | — | scene: prec↓&U1↑ 2/3 |

Sensitivity (reported, not used): drop R3 -> BU0TEBD; drop R5 -> BU0TEAD; drop R3 and R5 -> BU0TEBD; P admission, P/L tie-break -> BU0TEBD ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice).

Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer (whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):

| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | unrelated judged pairs | A-layer AP BU0 / AD / AU / BD / BU | A marks AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|---|---|
| P | object (slot1) | 637 / 637 | 0.1835 | 0.6067 | 0.6271 | 413 | 783812 | 2915884 | 0.4390 / 0.4394 / 0.4312 / 0.4502 / 0.4363 | ▲▲▼ / ○○▼ / ▲▲○ / ○○▼ |
| P | scene (slot4) | 844 / 844 | 0.5078 | 0.8038 | 0.3587 | 206 | 4149875 | 2213885 | 0.6099 / 0.6106 / 0.6054 / 0.6113 / 0.6088 | ▼▲▼ / ▼▲▲ / ▼▲▲ / ▼▲▲ |
| L | object (slot1) | 637 / 637 | 0.1835 | 0.6067 | 0.6271 | 413 | 783812 | 2915884 | 0.4203 / 0.4175 / 0.4228 / 0.4230 / 0.4224 | ▼○▲ / ○▼▲ / ▼○▲ / ○○▲ |
| L | scene (slot4) | 844 / 844 | 0.5078 | 0.8038 | 0.3587 | 206 | 4149875 | 2213885 | 0.6028 / 0.5949 / 0.6009 / 0.5997 / 0.5935 | ▼○▼ / ▲▼○ / ▼○○ / ○▼▼ |

### nus P (e009)

- BU0TEAD layer-1 guard: **no harm**; mean ΔmAP@R +0.0004, Δunique -0.0019, Δdead -0.0010.
- BU0TEAU layer-1 guard: **no harm**; mean ΔmAP@R -0.0032, Δunique -0.0024, Δdead +0.0031.
- BU0TEBD layer-1 guard: **no harm**; mean ΔmAP@R +0.0034, Δunique -0.0088, Δdead +0.0000.
- BU0TEBU layer-1 guard: **no harm**; mean ΔmAP@R -0.0002, Δunique -0.0102, Δdead +0.0052.
- val mean effective k (mean over seeds): BU0TEAD 1.8520, BU0 1.9791, BU0TEAU 2.0741, BU0TEBD 1.8753, BU0TEBU 2.1190; one-slot share: BU0TEAD 0.3061, BU0 0.2368, BU0TEAU 0.1982, BU0TEBD 0.2699, BU0TEBU 0.1999

| axis (slot) | n | chance | own AP BU0 / AD / AU / BD / BU | marks AD / AU / BD / BU | own−other BU0 / AD / AU / BD / BU | precision BU0 / AD / AU / BD / BU | E1 BU0 / AD / AU / BD / BU | U1 BU0 / AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 637 | 0.1835 | 0.3980 / 0.4060 / 0.3908 / 0.4071 / 0.3960 | ▲▲○ / ○○▼ / ▲▲○ / ○▲▼ | 0.1071 / 0.1129 / 0.0991 / 0.1050 / 0.1011 | 0.6846 / 0.6883 / 0.6775 / 0.6953 / 0.6969 | 0.1115 / 0.1097 / 0.1182 / 0.1079 / 0.1135 | 0.0138 / 0.0134 / 0.0151 / 0.0127 / 0.0132 |
| scene (slot4) | 844 | 0.5078 | 0.5849 / 0.5847 / 0.5722 / 0.5857 / 0.5871 | ○○○ / ▼▼▼ / ○○○ / ▼○▲ | 0.0252 / 0.0243 / 0.0143 / 0.0267 / 0.0279 | 0.8240 / 0.8268 / 0.8193 / 0.8350 / 0.8205 | 0.0453 / 0.0465 / 0.0404 / 0.0468 / 0.0455 | 0.0182 / 0.0182 / 0.0167 / 0.0173 / 0.0188 |

### nus L (e059)

- BU0TEAD layer-1 guard: **no harm**; mean ΔmAP@R -0.0075, Δunique +0.0086, Δdead +0.0010.
- BU0TEAU layer-1 guard: **no harm**; mean ΔmAP@R +0.0021, Δunique +0.0020, Δdead +0.0000.
- BU0TEBD layer-1 guard: **no harm**; mean ΔmAP@R +0.0022, Δunique +0.0047, Δdead +0.0000.
- BU0TEBU layer-1 guard: **harm**; mean ΔmAP@R -0.0056, Δunique +0.0201, Δdead +0.0000.
- val mean effective k (mean over seeds): BU0TEAD 1.7386, BU0 1.8175, BU0TEAU 1.9267, BU0TEBD 1.7496, BU0TEBU 1.9474; one-slot share: BU0TEAD 0.3740, BU0 0.3257, BU0TEAU 0.2664, BU0TEBD 0.3466, BU0TEBU 0.2757

| axis (slot) | n | chance | own AP BU0 / AD / AU / BD / BU | marks AD / AU / BD / BU | own−other BU0 / AD / AU / BD / BU | precision BU0 / AD / AU / BD / BU | E1 BU0 / AD / AU / BD / BU | U1 BU0 / AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 637 | 0.1835 | 0.3801 / 0.3960 / 0.3945 / 0.3929 / 0.3969 | ▲○▲ / ▲○○ / ○▲○ / ▲▲○ | 0.1047 / 0.1231 / 0.1229 / 0.1190 / 0.1248 | 0.6766 / 0.7107 / 0.6750 / 0.7177 / 0.6696 | 0.0948 / 0.0909 / 0.0967 / 0.0895 / 0.0952 | 0.0122 / 0.0100 / 0.0127 / 0.0096 / 0.0128 |
| scene (slot4) | 844 | 0.5078 | 0.5760 / 0.5816 / 0.5817 / 0.5875 / 0.5805 | ▲○▲ / ▲○▲ / ○▲▲ / ▲○○ | 0.0212 / 0.0319 / 0.0308 / 0.0366 / 0.0349 | 0.8476 / 0.8331 / 0.8398 / 0.8327 / 0.8014 | 0.0445 / 0.0401 / 0.0425 / 0.0387 / 0.0402 | 0.0152 / 0.0151 / 0.0153 / 0.0145 / 0.0187 |

## flickr: BU0 ('0.6', '0.95'), AD ('0.55', '0.95'), AU ('0.65', '0.95'), BD ('0.6', '0.9'), BU ('0.6', '0.99') -> **retained** (no neighbour satisfied the fixed acceptance rule on this round (BU0TEAD: not admissible, BU0TEAU: not admissible, BU0TEBD: not admissible, BU0TEBU: not admissible))

Neighbour status: BU0TEAD not admissible; BU0TEAU not admissible; BU0TEBD not admissible; BU0TEBU not admissible.

Claim form: among the predeclared nearby windows, the proposed window (BU0) was retained under the fixed conservative R1–R5 validation rule, with the per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.

| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |
|---|---|---|---|---|---|---|---|---|
| BU0TEAD | P | pass | pass | FAIL | FAIL | yes | — | scene: prec↓&U1↑ 3/3 |
| BU0TEAD | L | pass | FAIL | FAIL | pass | yes | — | object: prec↓&U1↑ 3/3; scene: own AP ▼ 2/3; scene: prec↓&U1↑ 3/3 |
| BU0TEAU | P | pass | FAIL | FAIL | pass | no | — | condition: prec↓&U1↑ 2/3; scene: own AP ▼ 2/3; scene: prec↓&U1↑ 3/3 |
| BU0TEAU | L | pass | pass | FAIL | pass | no | — | object: prec↓&U1↑ 2/3; scene: prec↓&U1↑ 3/3 |
| BU0TEBD | P | FAIL | FAIL | FAIL | FAIL | no | — | object: prec↓&U1↑ 2/3; condition: own AP ▼ 2/3; scene: own−other>0 2/3; scene: own AP ▼ 2/3; scene: prec↓&U1↑ 3/3 |
| BU0TEBD | L | FAIL | FAIL | FAIL | pass | yes | — | scene: own−other>0 2/3; scene: own AP ▼ 2/3; scene: prec↓&U1↑ 2/3 |
| BU0TEBU | P | FAIL | FAIL | FAIL | FAIL | no | — | object: own AP ▼ 2/3; object: prec↓&U1↑ 2/3; scene: own−other>0 2/3 |
| BU0TEBU | L | FAIL | FAIL | FAIL | pass | yes | — | scene: own−other>0 2/3; scene: own AP ▼ 2/3; scene: prec↓&U1↑ 3/3 |

Sensitivity (reported, not used): drop R3 -> retained; drop R5 -> retained; drop R3 and R5 -> retained; P admission, P/L tie-break -> retained ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice).

Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer (whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):

| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | unrelated judged pairs | A-layer AP BU0 / AD / AU / BD / BU | A marks AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|---|---|
| P | object (slot1) | 432 / 432 | 0.4846 | 0.8640 | 0.2489 | 68 | 817295 | 872689 | 0.6632 / 0.6602 / 0.6646 / 0.6616 / 0.6560 | ○▼○ / ○○▲ / ○▼○ / ▼▼○ |
| P | condition (slot2) | 206 / 206 | 0.7762 | 0.4120 | 0.8413 | 294 | 276760 | 80238 | 0.8654 / 0.8626 / 0.8618 / 0.8563 / 0.8590 | ▼○▼ / ○○▼ / ○▼▼ / ○▼▼ |
| P | scene (slot4) | 225 / 225 | 0.5999 | 0.4500 | 0.7916 | 275 | 280654 | 188246 | 0.8437 / 0.8449 / 0.8446 / 0.8401 / 0.8309 | ▲○○ / ○○▲ / ○○▼ / ▼▼○ |
| L | object (slot1) | 432 / 432 | 0.4846 | 0.8640 | 0.2489 | 68 | 817295 | 872689 | 0.6325 / 0.6298 / 0.6366 / 0.6383 / 0.6380 | ▼○○ / ○○▲ / ○○▲ / ○▲○ |
| L | condition (slot2) | 206 / 206 | 0.7762 | 0.4120 | 0.8413 | 294 | 276760 | 80238 | 0.8494 / 0.8514 / 0.8540 / 0.8496 / 0.8546 | ▼▲○ / ○▲○ / ○○○ / ▲▲○ |
| L | scene (slot4) | 225 / 225 | 0.5999 | 0.4500 | 0.7916 | 275 | 280654 | 188246 | 0.8084 / 0.8083 / 0.8082 / 0.8205 / 0.8259 | ▼▲○ / ○○○ / ○▲○ / ▲▲▲ |

### flickr P (e009)

- BU0TEAD layer-1 guard: **harm**; mean ΔmAP@R -0.0090, Δunique +0.0230, Δdead +0.0000.
- BU0TEAU layer-1 guard: **no harm**; mean ΔmAP@R +0.0006, Δunique -0.0054, Δdead +0.0031.
- BU0TEBD layer-1 guard: **harm**; mean ΔmAP@R -0.0083, Δunique +0.0241, Δdead +0.0021.
- BU0TEBU layer-1 guard: **harm**; mean ΔmAP@R -0.0076, Δunique +0.0048, Δdead -0.0000.
- val mean effective k (mean over seeds): BU0TEAD 2.9370, BU0 3.1142, BU0TEAU 3.1898, BU0TEBD 2.8744, BU0TEBU 3.1893; one-slot share: BU0TEAD 0.0485, BU0 0.0325, BU0TEAU 0.0285, BU0TEBD 0.0423, BU0TEBU 0.0343

| axis (slot) | n | chance | own AP BU0 / AD / AU / BD / BU | marks AD / AU / BD / BU | own−other BU0 / AD / AU / BD / BU | precision BU0 / AD / AU / BD / BU | E1 BU0 / AD / AU / BD / BU | U1 BU0 / AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.6184 / 0.6170 / 0.6276 / 0.6249 / 0.6058 | ▲▼○ / ○○▲ / ▲○○ / ▼▼○ | 0.0407 / 0.0431 / 0.0557 / 0.0480 / 0.0304 | 0.8482 / 0.8559 / 0.8578 / 0.8570 / 0.8314 | 0.0576 / 0.0554 / 0.0604 / 0.0605 / 0.0525 | 0.0095 / 0.0086 / 0.0094 / 0.0095 / 0.0100 |
| condition (slot2) | 206 | 0.7762 | 0.8679 / 0.8745 / 0.8717 / 0.8622 / 0.8730 | ▲○○ / ▲○○ / ▲▼▼ / ▲○○ | 0.0474 / 0.0628 / 0.0578 / 0.0469 / 0.0631 | 0.9775 / 0.9808 / 0.9722 / 0.9738 / 0.9723 | 0.2201 / 0.2096 / 0.1968 / 0.1237 / 0.1506 | 0.0172 / 0.0140 / 0.0193 / 0.0115 / 0.0146 |
| scene (slot4) | 225 | 0.5999 | 0.7952 / 0.7899 / 0.7790 / 0.7780 / 0.7727 | ▼○▲ / ▼▼▲ / ▼○▼ / ▼○▲ | 0.0455 / 0.0368 / 0.0192 / 0.0295 / 0.0343 | 0.9634 / 0.9249 / 0.9294 / 0.9325 / 0.9467 | 0.0805 / 0.0858 / 0.0960 / 0.0879 / 0.0963 | 0.0044 / 0.0104 / 0.0112 / 0.0093 / 0.0083 |

### flickr L (e059)

- BU0TEAD layer-1 guard: **no harm**; mean ΔmAP@R -0.0037, Δunique +0.0059, Δdead -0.0010.
- BU0TEAU layer-1 guard: **no harm**; mean ΔmAP@R +0.0025, Δunique -0.0007, Δdead +0.0000.
- BU0TEBD layer-1 guard: **no harm**; mean ΔmAP@R +0.0035, Δunique +0.0147, Δdead +0.0031.
- BU0TEBU layer-1 guard: **no harm**; mean ΔmAP@R +0.0093, Δunique -0.0014, Δdead +0.0042.
- val mean effective k (mean over seeds): BU0TEAD 2.5666, BU0 2.6777, BU0TEAU 2.8144, BU0TEBD 2.5535, BU0TEBU 2.7812; one-slot share: BU0TEAD 0.0984, BU0 0.0771, BU0TEAU 0.0619, BU0TEBD 0.0838, BU0TEBU 0.0776

| axis (slot) | n | chance | own AP BU0 / AD / AU / BD / BU | marks AD / AU / BD / BU | own−other BU0 / AD / AU / BD / BU | precision BU0 / AD / AU / BD / BU | E1 BU0 / AD / AU / BD / BU | U1 BU0 / AD / AU / BD / BU |
|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.5965 / 0.5936 / 0.6019 / 0.6077 / 0.6003 | ▲○▼ / ○▲○ / ▲▲○ / ▲○▼ | 0.0440 / 0.0421 / 0.0509 / 0.0549 / 0.0455 | 0.8597 / 0.8415 / 0.8555 / 0.8780 / 0.8472 | 0.0463 / 0.0441 / 0.0449 / 0.0486 / 0.0459 | 0.0071 / 0.0078 / 0.0071 / 0.0063 / 0.0079 |
| condition (slot2) | 206 | 0.7762 | 0.8513 / 0.8546 / 0.8608 / 0.8636 / 0.8658 | ○▲○ / ○▲○ / ▲▲▲ / ▲○▲ | 0.0444 / 0.0475 / 0.0515 / 0.0606 / 0.0580 | 0.9535 / 0.9715 / 0.9637 / 0.9707 / 0.9628 | 0.0941 / 0.1390 / 0.1264 / 0.1207 / 0.1151 | 0.0158 / 0.0140 / 0.0162 / 0.0126 / 0.0149 |
| scene (slot4) | 225 | 0.5999 | 0.7582 / 0.7324 / 0.7452 / 0.7372 / 0.7463 | ▼▼○ / ○▼○ / ▼○▼ / ▼▼▲ | 0.0515 / 0.0188 / 0.0324 / 0.0087 / 0.0188 | 0.9251 / 0.8755 / 0.8912 / 0.8924 / 0.8581 | 0.0906 / 0.0957 / 0.0814 / 0.0967 / 0.1040 | 0.0109 / 0.0205 / 0.0143 / 0.0178 / 0.0267 |

## Response curves (descriptive): mean own AP / own−other / precision / E1 / U1; val mean effective k. a-line AD -> BU0 -> AU, b-line BD -> BU0 -> BU; stored reference points: stage-TF S / D (both ends moved), stage TW (a further sparser window)

| dataset | end | axis | TW | TF S | AD | BD | BU0 | AU | BU | TF D |
|---|---|---|---|---|---|---|---|---|---|---|
| coco | P | mean k | 2.1523 | 2.6377 | 2.8082 | 2.7738 | 2.9662 | 3.0269 | 3.0743 | 3.2180 |
| coco | P | O | 0.4159 / +0.1164 / 0.7594 / 0.0802 / 0.0132 | 0.4369 / +0.1339 / 0.7719 / 0.0753 / 0.0114 | 0.4141 / +0.1115 / 0.7604 / 0.0743 / 0.0120 | 0.4160 / +0.1101 / 0.7761 / 0.0702 / 0.0108 | 0.4250 / +0.1261 / 0.7974 / 0.0790 / 0.0106 | 0.4318 / +0.1333 / 0.7745 / 0.1027 / 0.0154 | 0.4089 / +0.1034 / 0.7908 / 0.0779 / 0.0107 | 0.4266 / +0.1227 / 0.7942 / 0.0709 / 0.0094 |
| coco | P | A | 0.2089 / +0.0581 / 0.2809 / 0.1908 / 0.0597 | 0.2132 / +0.0595 / 0.2629 / 0.1558 / 0.0544 | 0.2072 / +0.0545 / 0.2631 / 0.1788 / 0.0620 | 0.2161 / +0.0608 / 0.2770 / 0.1789 / 0.0568 | 0.2105 / +0.0552 / 0.2530 / 0.2031 / 0.0728 | 0.2118 / +0.0587 / 0.2567 / 0.1825 / 0.0640 | 0.2112 / +0.0590 / 0.2767 / 0.1755 / 0.0584 | 0.2077 / +0.0559 / 0.2393 / 0.1885 / 0.0736 |
| coco | P | L | 0.3963 / +0.1770 / 0.5828 / 0.3203 / 0.0165 | 0.4066 / +0.1721 / 0.5962 / 0.3674 / 0.0178 | 0.3774 / +0.1502 / 0.5453 / 0.3035 / 0.0183 | 0.3998 / +0.1620 / 0.5987 / 0.3304 / 0.0159 | 0.3746 / +0.1388 / 0.5552 / 0.3108 / 0.0179 | 0.3811 / +0.1455 / 0.5487 / 0.3138 / 0.0187 | 0.3995 / +0.1713 / 0.5886 / 0.3337 / 0.0168 | 0.3985 / +0.1662 / 0.5770 / 0.3364 / 0.0179 |
| coco | L | mean k | 2.1524 | 2.6322 | 2.8004 | 2.7766 | 2.9707 | 3.0248 | 3.0536 | 3.2125 |
| coco | L | O | 0.4110 / +0.1104 / 0.7397 / 0.0665 / 0.0121 | 0.4292 / +0.1295 / 0.7695 / 0.0726 / 0.0113 | 0.4054 / +0.1064 / 0.7358 / 0.0702 / 0.0130 | 0.4011 / +0.0940 / 0.7494 / 0.0701 / 0.0120 | 0.4174 / +0.1248 / 0.7841 / 0.0748 / 0.0107 | 0.4169 / +0.1218 / 0.7808 / 0.0831 / 0.0121 | 0.4025 / +0.1004 / 0.7730 / 0.0687 / 0.0105 | 0.4207 / +0.1161 / 0.8052 / 0.0744 / 0.0092 |
| coco | L | A | 0.2186 / +0.0670 / 0.2776 / 0.2028 / 0.0654 | 0.2113 / +0.0581 / 0.2587 / 0.1791 / 0.0630 | 0.2098 / +0.0556 / 0.2847 / 0.1877 / 0.0574 | 0.2114 / +0.0567 / 0.2817 / 0.1925 / 0.0598 | 0.2156 / +0.0617 / 0.2564 / 0.1781 / 0.0637 | 0.2160 / +0.0640 / 0.2654 / 0.1995 / 0.0679 | 0.2120 / +0.0602 / 0.2871 / 0.1821 / 0.0558 | 0.2233 / +0.0700 / 0.2740 / 0.1816 / 0.0587 |
| coco | L | L | 0.3842 / +0.1665 / 0.5508 / 0.3026 / 0.0177 | 0.4017 / +0.1711 / 0.5911 / 0.3610 / 0.0182 | 0.3876 / +0.1600 / 0.5658 / 0.3256 / 0.0180 | 0.4043 / +0.1693 / 0.5947 / 0.3369 / 0.0165 | 0.3686 / +0.1418 / 0.5645 / 0.3020 / 0.0168 | 0.3975 / +0.1658 / 0.5806 / 0.3220 / 0.0167 | 0.3964 / +0.1726 / 0.6099 / 0.3222 / 0.0148 | 0.3798 / +0.1487 / 0.5684 / 0.3064 / 0.0167 |
| nus | P | mean k | 1.5902 | 1.7589 | 1.8520 | 1.8753 | 1.9791 | 2.0741 | 2.1190 | 2.1613 |
| nus | P | object | 0.3913 / +0.1000 / 0.6939 / 0.1117 / 0.0134 | 0.3931 / +0.1094 / 0.7142 / 0.1091 / 0.0117 | 0.4060 / +0.1129 / 0.6883 / 0.1097 / 0.0134 | 0.4071 / +0.1050 / 0.6953 / 0.1079 / 0.0127 | 0.3980 / +0.1071 / 0.6846 / 0.1115 / 0.0138 | 0.3908 / +0.0991 / 0.6775 / 0.1182 / 0.0151 | 0.3960 / +0.1011 / 0.6969 / 0.1135 / 0.0132 | 0.4103 / +0.1182 / 0.7030 / 0.1308 / 0.0150 |
| nus | P | scene | 0.5879 / +0.0286 / 0.8206 / 0.0447 / 0.0183 | 0.5827 / +0.0193 / 0.8317 / 0.0443 / 0.0169 | 0.5847 / +0.0243 / 0.8268 / 0.0465 / 0.0182 | 0.5857 / +0.0267 / 0.8350 / 0.0468 / 0.0173 | 0.5849 / +0.0252 / 0.8240 / 0.0453 / 0.0182 | 0.5722 / +0.0143 / 0.8193 / 0.0404 / 0.0167 | 0.5871 / +0.0279 / 0.8205 / 0.0455 / 0.0188 | 0.5817 / +0.0229 / 0.8230 / 0.0454 / 0.0184 |
| nus | L | mean k | 1.5125 | 1.6704 | 1.7386 | 1.7496 | 1.8175 | 1.9267 | 1.9474 | 1.9972 |
| nus | L | object | 0.3808 / +0.1078 / 0.6824 / 0.0892 / 0.0112 | 0.3927 / +0.1198 / 0.7116 / 0.0929 / 0.0102 | 0.3960 / +0.1231 / 0.7107 / 0.0909 / 0.0100 | 0.3929 / +0.1190 / 0.7177 / 0.0895 / 0.0096 | 0.3801 / +0.1047 / 0.6766 / 0.0948 / 0.0122 | 0.3945 / +0.1229 / 0.6750 / 0.0967 / 0.0127 | 0.3969 / +0.1248 / 0.6696 / 0.0952 / 0.0128 | 0.3755 / +0.1020 / 0.6839 / 0.0946 / 0.0120 |
| nus | L | scene | 0.5890 / +0.0358 / 0.8247 / 0.0464 / 0.0186 | 0.5843 / +0.0336 / 0.8297 / 0.0432 / 0.0167 | 0.5816 / +0.0319 / 0.8331 / 0.0401 / 0.0151 | 0.5875 / +0.0366 / 0.8327 / 0.0387 / 0.0145 | 0.5760 / +0.0212 / 0.8476 / 0.0445 / 0.0152 | 0.5817 / +0.0308 / 0.8398 / 0.0425 / 0.0153 | 0.5805 / +0.0349 / 0.8014 / 0.0402 / 0.0187 | 0.5815 / +0.0296 / 0.8436 / 0.0404 / 0.0141 |
| flickr | P | mean k | 2.2499 | 2.7891 | 2.9370 | 2.8744 | 3.1142 | 3.1898 | 3.1893 | 3.3480 |
| flickr | P | object | 0.6283 / +0.0566 / 0.8785 / 0.0574 / 0.0074 | 0.6193 / +0.0485 / 0.8606 / 0.0545 / 0.0083 | 0.6170 / +0.0431 / 0.8559 / 0.0554 / 0.0086 | 0.6249 / +0.0480 / 0.8570 / 0.0605 / 0.0095 | 0.6184 / +0.0407 / 0.8482 / 0.0576 / 0.0095 | 0.6276 / +0.0557 / 0.8578 / 0.0604 / 0.0094 | 0.6058 / +0.0304 / 0.8314 / 0.0525 / 0.0100 | 0.6161 / +0.0434 / 0.8547 / 0.0519 / 0.0083 |
| flickr | P | condition | 0.8664 / +0.0492 / 0.9738 / 0.1773 / 0.0148 | 0.8630 / +0.0519 / 0.9767 / 0.2360 / 0.0156 | 0.8745 / +0.0628 / 0.9808 / 0.2096 / 0.0140 | 0.8622 / +0.0469 / 0.9738 / 0.1237 / 0.0115 | 0.8679 / +0.0474 / 0.9775 / 0.2201 / 0.0172 | 0.8717 / +0.0578 / 0.9722 / 0.1968 / 0.0193 | 0.8730 / +0.0631 / 0.9723 / 0.1506 / 0.0146 | 0.8718 / +0.0573 / 0.9769 / 0.1619 / 0.0130 |
| flickr | P | scene | 0.7967 / +0.0509 / 0.9460 / 0.0779 / 0.0064 | 0.7898 / +0.0378 / 0.9418 / 0.0875 / 0.0077 | 0.7899 / +0.0368 / 0.9249 / 0.0858 / 0.0104 | 0.7780 / +0.0295 / 0.9325 / 0.0879 / 0.0093 | 0.7952 / +0.0455 / 0.9634 / 0.0805 / 0.0044 | 0.7790 / +0.0192 / 0.9294 / 0.0960 / 0.0112 | 0.7727 / +0.0343 / 0.9467 / 0.0963 / 0.0083 | 0.7724 / +0.0259 / 0.9357 / 0.0865 / 0.0087 |
| flickr | L | mean k | 1.9101 | 2.4358 | 2.5666 | 2.5535 | 2.6777 | 2.8144 | 2.7812 | 2.9237 |
| flickr | L | object | 0.6155 / +0.0607 / 0.8879 / 0.0461 / 0.0054 | 0.5972 / +0.0425 / 0.8410 / 0.0448 / 0.0079 | 0.5936 / +0.0421 / 0.8415 / 0.0441 / 0.0078 | 0.6077 / +0.0549 / 0.8780 / 0.0486 / 0.0063 | 0.5965 / +0.0440 / 0.8597 / 0.0463 / 0.0071 | 0.6019 / +0.0509 / 0.8555 / 0.0449 / 0.0071 | 0.6003 / +0.0455 / 0.8472 / 0.0459 / 0.0079 | 0.6044 / +0.0479 / 0.8649 / 0.0457 / 0.0067 |
| flickr | L | condition | 0.8462 / +0.0419 / 0.9604 / 0.1125 / 0.0160 | 0.8418 / +0.0362 / 0.9715 / 0.1258 / 0.0130 | 0.8546 / +0.0475 / 0.9715 / 0.1390 / 0.0140 | 0.8636 / +0.0606 / 0.9707 / 0.1207 / 0.0126 | 0.8513 / +0.0444 / 0.9535 / 0.0941 / 0.0158 | 0.8608 / +0.0515 / 0.9637 / 0.1264 / 0.0162 | 0.8658 / +0.0580 / 0.9628 / 0.1151 / 0.0149 | 0.8694 / +0.0624 / 0.9587 / 0.1469 / 0.0224 |
| flickr | L | scene | 0.7513 / +0.0276 / 0.8692 / 0.0906 / 0.0206 | 0.7570 / +0.0523 / 0.9062 / 0.0805 / 0.0125 | 0.7324 / +0.0188 / 0.8755 / 0.0957 / 0.0205 | 0.7372 / +0.0087 / 0.8924 / 0.0967 / 0.0178 | 0.7582 / +0.0515 / 0.9251 / 0.0906 / 0.0109 | 0.7452 / +0.0324 / 0.8912 / 0.0814 / 0.0143 | 0.7463 / +0.0188 / 0.8581 / 0.1040 / 0.0267 | 0.7441 / +0.0307 / 0.8710 / 0.1019 / 0.0226 |

BU0 cross-check vs stored stage-TW / Q2 values (report only): 192 compared, 0 mismatches.
