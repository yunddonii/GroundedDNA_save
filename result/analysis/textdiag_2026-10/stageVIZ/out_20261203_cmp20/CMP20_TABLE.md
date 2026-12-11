# CMP20 — CURRENT P vs CPD+RO L (validation, seed 42): aggregate and per-query table

prenote PRENOTE_CMP20.md sha256 a3e3113c3686f28e7fc50d17f74831e6f0ce567fd6aa686b171985533abd6a45; script fig3cmp.py sha256 4c2dda05dac7d27383637e53fee08a882f078bd7edb0cc2a21a9a17193afdaf4; generated 2026-12-03 13:52:38 KST.
Descriptive only; conditional on these validation queries and training seed 42; the query bootstrap (B 2000, default_rng(20261203), cs_score.boot_diff) is not training-seed uncertainty; not an adoption test; no threshold decides anything.

Models: CURRENT P = CURRENT_{ds}_s42 (COCO e044 / NUS e009, fig3ro's CURRENT); CPD+RO L = CPDXBRO e059; context CURRENT L = CURB e059, CPD L = CPDXB e059, CPD+RO P = CPDXBRO (COCO e044 / NUS e009).

## COCO — eligible validation queries n = 225

| measure | CURRENT P | CPD+RO L | CURRENT L | CPD L | CPD+RO P |
|---|---|---|---|---|---|
| s@10 (caption sim., tie-aware) | 0.3834 (n 225) | 0.3904 (n 225) | 0.3781 (n 225) | 0.3868 (n 225) | 0.3968 (n 225) |
| label P@10 | 0.9240 (n 225) | 0.9089 (n 225) | 0.9080 (n 225) | 0.9147 (n 225) | 0.9311 (n 225) |
| label Jaccard@10 | 0.4960 (n 225) | 0.4866 (n 225) | 0.4860 (n 225) | 0.4977 (n 225) | 0.5082 (n 225) |
| d1 (nearest d) | 0.6400 (n 225) | 0.5067 (n 225) | 0.7333 (n 225) | 0.5156 (n 225) | 0.6622 (n 225) |
| n_d0@10 (#top-10 at d=0) | 4.1244 (n 225) | 4.3244 (n 225) | 4.0222 (n 225) | 4.4578 (n 225) | 4.7244 (n 225) |
| s@10 over all 1000 queries (secondary) | 0.3952 (n 1000) | 0.3987 (n 1000) | 0.3959 (n 1000) | 0.3943 (n 1000) | 0.4039 (n 1000) |
| shown-10 mean caption sim. (secondary) | 0.3838 (n 225) | 0.3913 (n 225) | 0.3782 (n 225) | 0.3867 (n 225) | 0.3973 (n 225) |

| comparison | kind | measure | n paired | mean X | mean ref | diff X - ref | 95 % interval | lower / equal / higher |
|---|---|---|---|---|---|---|---|---|
| CPD+RO L - CURRENT P | main | s@10 (caption sim., tie-aware) | 225 | 0.3904 | 0.3834 | +0.0070 | [-0.0034, +0.0171] | 0.436 / 0.000 / 0.564 |
| CPD+RO L - CURRENT P | main | label P@10 | 225 | 0.9089 | 0.9240 | -0.0151 | [-0.0387, +0.0084] | 0.169 / 0.671 / 0.160 |
| CPD+RO L - CURRENT P | main | label Jaccard@10 | 225 | 0.4866 | 0.4960 | -0.0094 | [-0.0306, +0.0112] | 0.440 / 0.093 / 0.467 |
| CPD+RO L - CURRENT P | main | d1 (nearest d) | 225 | 0.5067 | 0.6400 | -0.1333 | [-0.2533, -0.0133] | 0.218 / 0.636 / 0.147 |
| CPD+RO L - CURRENT P | main | n_d0@10 (#top-10 at d=0) | 225 | 4.3244 | 4.1244 | +0.2000 | [-0.2712, +0.6801] | 0.227 / 0.458 / 0.316 |
| CPD+RO L - CURRENT P | main | s@10 over all 1000 queries (secondary) | 1000 | 0.3987 | 0.3952 | +0.0034 | [-0.0016, +0.0080] | 0.471 / 0.000 / 0.529 |
| CPD+RO L - CURRENT P | main | shown-10 mean caption sim. (secondary) | 225 | 0.3913 | 0.3838 | +0.0075 | [-0.0033, +0.0181] | 0.453 / 0.000 / 0.547 |
| CURRENT L - CURRENT P | context | s@10 (caption sim., tie-aware) | 225 | 0.3781 | 0.3834 | -0.0053 | [-0.0138, +0.0024] | 0.524 / 0.000 / 0.476 |
| CURRENT L - CURRENT P | context | label P@10 | 225 | 0.9080 | 0.9240 | -0.0160 | [-0.0342, +0.0004] | 0.160 / 0.702 / 0.138 |
| CURRENT L - CURRENT P | context | label Jaccard@10 | 225 | 0.4860 | 0.4960 | -0.0100 | [-0.0238, +0.0033] | 0.440 / 0.142 / 0.418 |
| CURRENT L - CURRENT P | context | d1 (nearest d) | 225 | 0.7333 | 0.6400 | +0.0933 | [-0.0179, +0.2089] | 0.151 / 0.636 / 0.213 |
| CURRENT L - CURRENT P | context | n_d0@10 (#top-10 at d=0) | 225 | 4.0222 | 4.1244 | -0.1022 | [-0.4844, +0.3068] | 0.258 / 0.507 / 0.236 |
| CURRENT L - CURRENT P | context | s@10 over all 1000 queries (secondary) | 1000 | 0.3959 | 0.3952 | +0.0006 | [-0.0029, +0.0043] | 0.491 / 0.000 / 0.509 |
| CURRENT L - CURRENT P | context | shown-10 mean caption sim. (secondary) | 225 | 0.3782 | 0.3838 | -0.0056 | [-0.0143, +0.0031] | 0.533 / 0.044 / 0.422 |
| CPD L - CURRENT P | context | s@10 (caption sim., tie-aware) | 225 | 0.3868 | 0.3834 | +0.0034 | [-0.0073, +0.0136] | 0.471 / 0.000 / 0.529 |
| CPD L - CURRENT P | context | label P@10 | 225 | 0.9147 | 0.9240 | -0.0093 | [-0.0302, +0.0124] | 0.156 / 0.680 / 0.164 |
| CPD L - CURRENT P | context | label Jaccard@10 | 225 | 0.4977 | 0.4960 | +0.0017 | [-0.0173, +0.0203] | 0.413 / 0.098 / 0.489 |
| CPD L - CURRENT P | context | d1 (nearest d) | 225 | 0.5156 | 0.6400 | -0.1244 | [-0.2533, +0.0000] | 0.249 / 0.587 / 0.164 |
| CPD L - CURRENT P | context | n_d0@10 (#top-10 at d=0) | 225 | 4.4578 | 4.1244 | +0.3333 | [-0.1557, +0.8046] | 0.209 / 0.484 / 0.307 |
| CPD L - CURRENT P | context | s@10 over all 1000 queries (secondary) | 1000 | 0.3943 | 0.3952 | -0.0009 | [-0.0056, +0.0037] | 0.506 / 0.000 / 0.494 |
| CPD L - CURRENT P | context | shown-10 mean caption sim. (secondary) | 225 | 0.3867 | 0.3838 | +0.0029 | [-0.0080, +0.0137] | 0.484 / 0.000 / 0.516 |
| CPD+RO P - CURRENT P | context | s@10 (caption sim., tie-aware) | 225 | 0.3968 | 0.3834 | +0.0134 | [+0.0046, +0.0218] | 0.427 / 0.000 / 0.573 |
| CPD+RO P - CURRENT P | context | label P@10 | 225 | 0.9311 | 0.9240 | +0.0071 | [-0.0111, +0.0258] | 0.142 / 0.689 / 0.169 |
| CPD+RO P - CURRENT P | context | label Jaccard@10 | 225 | 0.5082 | 0.4960 | +0.0122 | [-0.0025, +0.0283] | 0.422 / 0.080 / 0.498 |
| CPD+RO P - CURRENT P | context | d1 (nearest d) | 225 | 0.6622 | 0.6400 | +0.0222 | [-0.1068, +0.1511] | 0.191 / 0.604 / 0.204 |
| CPD+RO P - CURRENT P | context | n_d0@10 (#top-10 at d=0) | 225 | 4.7244 | 4.1244 | +0.6000 | [+0.0710, +1.1467] | 0.231 / 0.444 / 0.324 |
| CPD+RO P - CURRENT P | context | s@10 over all 1000 queries (secondary) | 1000 | 0.4039 | 0.3952 | +0.0086 | [+0.0041, +0.0130] | 0.461 / 0.000 / 0.539 |
| CPD+RO P - CURRENT P | context | shown-10 mean caption sim. (secondary) | 225 | 0.3973 | 0.3838 | +0.0135 | [+0.0046, +0.0222] | 0.427 / 0.000 / 0.573 |
| CPD L - CURRENT L | stepwise (base) | s@10 (caption sim., tie-aware) | 225 | 0.3868 | 0.3781 | +0.0087 | [+0.0003, +0.0174] | 0.431 / 0.000 / 0.569 |
| CPD L - CURRENT L | stepwise (base) | label P@10 | 225 | 0.9147 | 0.9080 | +0.0067 | [-0.0120, +0.0267] | 0.116 / 0.702 / 0.182 |
| CPD L - CURRENT L | stepwise (base) | label Jaccard@10 | 225 | 0.4977 | 0.4860 | +0.0117 | [-0.0032, +0.0275] | 0.418 / 0.080 / 0.502 |
| CPD L - CURRENT L | stepwise (base) | d1 (nearest d) | 225 | 0.5156 | 0.7333 | -0.2178 | [-0.3468, -0.0932] | 0.284 / 0.556 / 0.160 |
| CPD L - CURRENT L | stepwise (base) | n_d0@10 (#top-10 at d=0) | 225 | 4.4578 | 4.0222 | +0.4356 | [-0.0533, +0.9156] | 0.200 / 0.467 / 0.333 |
| CPD L - CURRENT L | stepwise (base) | s@10 over all 1000 queries (secondary) | 1000 | 0.3943 | 0.3959 | -0.0015 | [-0.0060, +0.0025] | 0.496 / 0.000 / 0.504 |
| CPD L - CURRENT L | stepwise (base) | shown-10 mean caption sim. (secondary) | 225 | 0.3867 | 0.3782 | +0.0085 | [-0.0001, +0.0173] | 0.436 / 0.000 / 0.564 |
| CPD+RO L - CPD L | stepwise (RO) | s@10 (caption sim., tie-aware) | 225 | 0.3904 | 0.3868 | +0.0036 | [-0.0030, +0.0114] | 0.498 / 0.000 / 0.502 |
| CPD+RO L - CPD L | stepwise (RO) | label P@10 | 225 | 0.9089 | 0.9147 | -0.0058 | [-0.0204, +0.0084] | 0.133 / 0.769 / 0.098 |
| CPD+RO L - CPD L | stepwise (RO) | label Jaccard@10 | 225 | 0.4866 | 0.4977 | -0.0111 | [-0.0279, +0.0035] | 0.493 / 0.120 / 0.387 |
| CPD+RO L - CPD L | stepwise (RO) | d1 (nearest d) | 225 | 0.5067 | 0.5156 | -0.0089 | [-0.1111, +0.0889] | 0.147 / 0.720 / 0.133 |
| CPD+RO L - CPD L | stepwise (RO) | n_d0@10 (#top-10 at d=0) | 225 | 4.3244 | 4.4578 | -0.1333 | [-0.4622, +0.2133] | 0.244 / 0.560 / 0.196 |
| CPD+RO L - CPD L | stepwise (RO) | s@10 over all 1000 queries (secondary) | 1000 | 0.3987 | 0.3943 | +0.0043 | [+0.0011, +0.0076] | 0.468 / 0.000 / 0.532 |
| CPD+RO L - CPD L | stepwise (RO) | shown-10 mean caption sim. (secondary) | 225 | 0.3913 | 0.3867 | +0.0046 | [-0.0025, +0.0125] | 0.484 / 0.022 / 0.493 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | s@10 (caption sim., tie-aware) | 225 | 0.3904 | 0.3968 | -0.0064 | [-0.0146, +0.0014] | 0.520 / 0.000 / 0.480 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | label P@10 | 225 | 0.9089 | 0.9311 | -0.0222 | [-0.0422, -0.0022] | 0.178 / 0.711 / 0.111 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | label Jaccard@10 | 225 | 0.4866 | 0.5082 | -0.0215 | [-0.0400, -0.0031] | 0.511 / 0.102 / 0.387 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | d1 (nearest d) | 225 | 0.5067 | 0.6622 | -0.1556 | [-0.2667, -0.0489] | 0.182 / 0.733 / 0.084 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | n_d0@10 (#top-10 at d=0) | 225 | 4.3244 | 4.7244 | -0.4000 | [-0.8134, +0.0356] | 0.227 / 0.564 / 0.209 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | s@10 over all 1000 queries (secondary) | 1000 | 0.3987 | 0.4039 | -0.0052 | [-0.0085, -0.0020] | 0.528 / 0.001 / 0.471 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | shown-10 mean caption sim. (secondary) | 225 | 0.3913 | 0.3973 | -0.0060 | [-0.0144, +0.0026] | 0.507 / 0.009 / 0.484 |

### COCO — the 20 drawn queries (draw order; CURRENT P | CPD+RO L)

| # | q | first caption | P@10 CUR | P@10 RO | s@10 CUR | s@10 RO | Jac CUR | Jac RO | d1 CUR | d1 RO | nd0 CUR | nd0 RO |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 773 | A beautiful woman standing on the side of a rad next to a street. | 1.00 | 0.90 | 0.283 | 0.269 | 0.256 | 0.220 | 0 | 0 | 6 | 10 |
| 2 | 624 | A man in a black wetsuit riding on a surfboard. | 1.00 | 1.00 | 0.612 | 0.642 | 1.000 | 1.000 | 0 | 0 | 10 | 10 |
| 3 | 40 | A small plane flying through a gray sky. | 1.00 | 1.00 | 0.581 | 0.571 | 0.950 | 1.000 | 0 | 0 | 4 | 10 |
| 4 | 733 | A surfer riding a large wave looks ahead | 1.00 | 1.00 | 0.556 | 0.585 | 1.000 | 1.000 | 0 | 0 | 10 | 10 |
| 5 | 22 | A man catches some air and kicks up snow while snowboarding down a snowy slope. | 1.00 | 1.00 | 0.511 | 0.507 | 0.800 | 0.750 | 0 | 0 | 10 | 10 |
| 6 | 922 | Several birds standing in a road with campers nearby. | 0.90 | 0.60 | 0.265 | 0.138 | 0.178 | 0.108 | 1 | 3 | 0 | 0 |
| 7 | 993 | Snowboarder in a red jacket moving near a row of trees. | 0.90 | 1.00 | 0.404 | 0.476 | 0.333 | 0.508 | 0 | 0 | 3 | 10 |
| 8 | 913 | A man who is performing a trick on a skateboard. | 1.00 | 1.00 | 0.526 | 0.523 | 0.883 | 0.917 | 0 | 0 | 10 | 10 |
| 9 | 986 | A boy in ski gear standing in snow next to tree. | 1.00 | 0.90 | 0.395 | 0.408 | 0.620 | 0.567 | 1 | 1 | 0 | 0 |
| 10 | 491 | A black and white dog sitting inside a boat watching a yellow and white boat in the water. | 1.00 | 1.00 | 0.396 | 0.381 | 0.533 | 0.508 | 1 | 1 | 0 | 0 |
| 11 | 223 | A young male sitting on a park bench typing on a laptop. | 1.00 | 1.00 | 0.264 | 0.269 | 0.402 | 0.415 | 1 | 0 | 0 | 2 |
| 12 | 404 | A couple of people standing in a field playing with a frisbee. | 1.00 | 1.00 | 0.314 | 0.330 | 0.457 | 0.478 | 1 | 0 | 0 | 1 |
| 13 | 574 | A WOMAN IS SITTING PULLING SOMETHING IN A BATHROOM | 1.00 | 0.90 | 0.234 | 0.332 | 0.263 | 0.295 | 1 | 1 | 0 | 0 |
| 14 | 195 | A black and white duck swims in the water. | 1.00 | 1.00 | 0.368 | 0.388 | 0.900 | 0.900 | 0 | 0 | 1 | 10 |
| 15 | 459 | A couple of people carrying luggage down a walkway. | 1.00 | 0.90 | 0.348 | 0.466 | 0.443 | 0.593 | 0 | 0 | 1 | 7 |
| 16 | 959 | A herd of horses walking across a snow covered field. | 0.80 | 0.20 | 0.259 | 0.314 | 0.383 | 0.067 | 2 | 3 | 0 | 0 |
| 17 | 612 | A white kitten standing in front of a water bowl. | 1.00 | 1.00 | 0.420 | 0.471 | 0.351 | 0.500 | 0 | 0 | 5 | 2 |
| 18 | 357 | A herd of horses standing on top of a dirt field. | 1.00 | 1.00 | 0.441 | 0.469 | 0.625 | 0.692 | 0 | 0 | 10 | 10 |
| 19 | 540 | Two teddy bears are sitting on a rocky beach watching the waves. | 1.00 | 0.80 | 0.487 | 0.352 | 0.425 | 0.342 | 0 | 0 | 2 | 2 |
| 20 | 673 | A person is walking with a surfboard outside | 1.00 | 1.00 | 0.475 | 0.497 | 1.000 | 0.867 | 1 | 0 | 0 | 1 |

## NUS — eligible validation queries n = 433

| measure | CURRENT P | CPD+RO L | CURRENT L | CPD L | CPD+RO P |
|---|---|---|---|---|---|
| label P@10 | 0.9141 (n 433) | 0.9178 (n 433) | 0.9196 (n 433) | 0.9109 (n 433) | 0.9259 (n 433) |
| label Jaccard@10 | 0.4040 (n 433) | 0.4170 (n 433) | 0.4127 (n 433) | 0.4153 (n 433) | 0.4243 (n 433) |
| d1 (nearest d) | 1.0762 (n 433) | 0.9654 (n 433) | 1.0855 (n 433) | 0.9169 (n 433) | 0.8845 (n 433) |
| n_d0@10 (#top-10 at d=0) | 2.5612 (n 433) | 2.4550 (n 433) | 2.1778 (n 433) | 2.5866 (n 433) | 3.1848 (n 433) |

| comparison | kind | measure | n paired | mean X | mean ref | diff X - ref | 95 % interval | lower / equal / higher |
|---|---|---|---|---|---|---|---|---|
| CPD+RO L - CURRENT P | main | label P@10 | 433 | 0.9178 | 0.9141 | +0.0037 | [-0.0097, +0.0159] | 0.219 / 0.559 / 0.222 |
| CPD+RO L - CURRENT P | main | label Jaccard@10 | 433 | 0.4170 | 0.4040 | +0.0130 | [+0.0016, +0.0233] | 0.446 / 0.005 / 0.550 |
| CPD+RO L - CURRENT P | main | d1 (nearest d) | 433 | 0.9654 | 1.0762 | -0.1109 | [-0.2425, +0.0069] | 0.303 / 0.434 / 0.263 |
| CPD+RO L - CURRENT P | main | n_d0@10 (#top-10 at d=0) | 433 | 2.4550 | 2.5612 | -0.1062 | [-0.4665, +0.2564] | 0.275 / 0.469 / 0.256 |
| CURRENT L - CURRENT P | context | label P@10 | 433 | 0.9196 | 0.9141 | +0.0055 | [-0.0053, +0.0166] | 0.187 / 0.591 / 0.222 |
| CURRENT L - CURRENT P | context | label Jaccard@10 | 433 | 0.4127 | 0.4040 | +0.0087 | [-0.0011, +0.0182] | 0.450 / 0.005 / 0.545 |
| CURRENT L - CURRENT P | context | d1 (nearest d) | 433 | 1.0855 | 1.0762 | +0.0092 | [-0.1270, +0.1386] | 0.268 / 0.443 / 0.289 |
| CURRENT L - CURRENT P | context | n_d0@10 (#top-10 at d=0) | 433 | 2.1778 | 2.5612 | -0.3834 | [-0.7090, -0.0901] | 0.300 / 0.478 / 0.222 |
| CPD L - CURRENT P | context | label P@10 | 433 | 0.9109 | 0.9141 | -0.0032 | [-0.0169, +0.0097] | 0.233 / 0.524 / 0.242 |
| CPD L - CURRENT P | context | label Jaccard@10 | 433 | 0.4153 | 0.4040 | +0.0114 | [-0.0001, +0.0224] | 0.467 / 0.002 / 0.531 |
| CPD L - CURRENT P | context | d1 (nearest d) | 433 | 0.9169 | 1.0762 | -0.1594 | [-0.2910, -0.0300] | 0.333 / 0.416 / 0.252 |
| CPD L - CURRENT P | context | n_d0@10 (#top-10 at d=0) | 433 | 2.5866 | 2.5612 | +0.0254 | [-0.3350, +0.3788] | 0.261 / 0.448 / 0.291 |
| CPD+RO P - CURRENT P | context | label P@10 | 433 | 0.9259 | 0.9141 | +0.0118 | [+0.0005, +0.0229] | 0.194 / 0.568 / 0.238 |
| CPD+RO P - CURRENT P | context | label Jaccard@10 | 433 | 0.4243 | 0.4040 | +0.0204 | [+0.0106, +0.0302] | 0.432 / 0.005 / 0.564 |
| CPD+RO P - CURRENT P | context | d1 (nearest d) | 433 | 0.8845 | 1.0762 | -0.1917 | [-0.3141, -0.0785] | 0.307 / 0.492 / 0.201 |
| CPD+RO P - CURRENT P | context | n_d0@10 (#top-10 at d=0) | 433 | 3.1848 | 2.5612 | +0.6236 | [+0.3233, +0.9284] | 0.192 / 0.501 / 0.307 |
| CPD L - CURRENT L | stepwise (base) | label P@10 | 433 | 0.9109 | 0.9196 | -0.0088 | [-0.0229, +0.0051] | 0.247 / 0.547 / 0.206 |
| CPD L - CURRENT L | stepwise (base) | label Jaccard@10 | 433 | 0.4153 | 0.4127 | +0.0027 | [-0.0088, +0.0136] | 0.494 / 0.005 / 0.501 |
| CPD L - CURRENT L | stepwise (base) | d1 (nearest d) | 433 | 0.9169 | 1.0855 | -0.1686 | [-0.2933, -0.0462] | 0.335 / 0.443 / 0.222 |
| CPD L - CURRENT L | stepwise (base) | n_d0@10 (#top-10 at d=0) | 433 | 2.5866 | 2.1778 | +0.4088 | [+0.0808, +0.7599] | 0.226 / 0.457 / 0.316 |
| CPD+RO L - CPD L | stepwise (RO) | label P@10 | 433 | 0.9178 | 0.9109 | +0.0069 | [-0.0035, +0.0178] | 0.162 / 0.651 / 0.187 |
| CPD+RO L - CPD L | stepwise (RO) | label Jaccard@10 | 433 | 0.4170 | 0.4153 | +0.0016 | [-0.0060, +0.0097] | 0.457 / 0.046 / 0.497 |
| CPD+RO L - CPD L | stepwise (RO) | d1 (nearest d) | 433 | 0.9654 | 0.9169 | +0.0485 | [-0.0439, +0.1409] | 0.189 / 0.605 / 0.206 |
| CPD+RO L - CPD L | stepwise (RO) | n_d0@10 (#top-10 at d=0) | 433 | 2.4550 | 2.5866 | -0.1316 | [-0.3765, +0.1133] | 0.201 / 0.617 / 0.182 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | label P@10 | 433 | 0.9178 | 0.9259 | -0.0081 | [-0.0206, +0.0039] | 0.247 / 0.568 / 0.185 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | label Jaccard@10 | 433 | 0.4170 | 0.4243 | -0.0074 | [-0.0181, +0.0026] | 0.529 / 0.002 / 0.469 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | d1 (nearest d) | 433 | 0.9654 | 0.8845 | +0.0808 | [-0.0277, +0.1917] | 0.233 / 0.478 / 0.289 |
| CPD+RO L - CPD+RO P | stepwise (length within CPD+RO) | n_d0@10 (#top-10 at d=0) | 433 | 2.4550 | 3.1848 | -0.7298 | [-1.0739, -0.3648] | 0.309 / 0.490 / 0.201 |

### NUS — the 20 drawn queries (draw order; CURRENT P | CPD+RO L)

| # | q | labels | P@10 CUR | P@10 RO | Jac CUR | Jac RO | d1 CUR | d1 RO | nd0 CUR | nd0 RO |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 237 | animal, water | 0.80 | 1.00 | 0.199 | 0.600 | 3 | 2 | 0 | 0 |
| 2 | 871 | clouds, flowers, grass, plants, sky | 1.00 | 1.00 | 0.700 | 0.517 | 0 | 0 | 5 | 2 |
| 3 | 884 | flowers, grass, plants | 1.00 | 1.00 | 0.575 | 0.800 | 0 | 0 | 10 | 5 |
| 4 | 233 | grass, plants, water | 0.90 | 0.80 | 0.165 | 0.150 | 0 | 0 | 1 | 4 |
| 5 | 320 | road, rocks, sky, sunset, tree, water | 0.90 | 1.00 | 0.255 | 0.245 | 2 | 0 | 0 | 1 |
| 6 | 569 | clouds, lake, reflection, sky, water, window | 1.00 | 1.00 | 0.390 | 0.420 | 3 | 1 | 0 | 0 |
| 7 | 102 | animal, clouds, sky | 1.00 | 0.70 | 0.317 | 0.242 | 4 | 2 | 0 | 0 |
| 8 | 913 | buildings, clouds, lake, sky | 0.70 | 0.80 | 0.222 | 0.360 | 1 | 1 | 0 | 0 |
| 9 | 32 | clouds, grass, plants, sky, vehicle | 0.90 | 0.90 | 0.337 | 0.293 | 0 | 0 | 10 | 3 |
| 10 | 523 | beach, clouds, ocean, person, sky, water | 1.00 | 1.00 | 0.542 | 0.571 | 0 | 2 | 3 | 0 |
| 11 | 634 | person, reflection, road | 0.90 | 0.70 | 0.288 | 0.245 | 0 | 0 | 10 | 3 |
| 12 | 1026 | road, vehicle, window | 1.00 | 1.00 | 0.423 | 0.458 | 1 | 0 | 0 | 1 |
| 13 | 533 | clouds, vehicle | 0.30 | 1.00 | 0.062 | 0.387 | 5 | 2 | 0 | 0 |
| 14 | 1004 | buildings, ocean, water | 0.40 | 0.70 | 0.073 | 0.203 | 3 | 1 | 0 | 0 |
| 15 | 930 | buildings, clouds, sky, window | 1.00 | 0.90 | 0.660 | 0.420 | 2 | 2 | 0 | 0 |
| 16 | 379 | person, road, vehicle | 1.00 | 1.00 | 0.423 | 0.442 | 0 | 2 | 2 | 0 |
| 17 | 970 | buildings, clouds, person, road, sky | 0.90 | 1.00 | 0.347 | 0.430 | 2 | 2 | 0 | 0 |
| 18 | 79 | sky, vehicle, water | 1.00 | 1.00 | 0.407 | 0.369 | 1 | 0 | 0 | 1 |
| 19 | 809 | clouds, road, sky, vehicle | 1.00 | 0.80 | 0.290 | 0.322 | 0 | 1 | 4 | 0 |
| 20 | 457 | animal, grass, sky | 1.00 | 1.00 | 0.488 | 0.532 | 0 | 0 | 2 | 2 |

## Controls

| control | result |
|---|---|
| coco/a_top10_q541_CURRENT_P_equals_fig3ro | True |
| coco/a_top10_q541_CPDRO_L_equals_fig3ro | True |
| coco/c_P10_eligible_CURRENT_P_equals_fig3ro | True |
| coco/c_P10_eligible_CPDRO_L_equals_fig3ro | True |
| coco/b_s10_all1000_CPDRO_L_rounds_to_0.3987 | True |
| coco/b_s10_all1000_CURRENT_P_rounds_to_0.3952 | True |
| coco/b_s10_all1000_CURRENT_L_rounds_to_0.3959 | True |
| coco/b_s10_all1000_CPD_L_rounds_to_0.3943 | True |
| coco/b_s10_all1000_CPDRO_P_rounds_to_0.4039 | True |
| nus/a_top10_q579_CURRENT_P_equals_fig3ro | True |
| nus/a_top10_q579_CPDRO_L_equals_fig3ro | True |
| nus/c_P10_eligible_CURRENT_P_equals_fig3ro | True |
| nus/c_P10_eligible_CPDRO_L_equals_fig3ro | True |
| coco/CURB e044 equals CURRENT_coco_s42 (sha / all arrays) | True / True |
| nus/CURB e009 equals CURRENT_nus_s42 (sha / all arrays) | True / True |

s@10 control values (all 1000 COCO queries): CPD+RO L 0.398655 (table 0.3987, |diff vs stored json| 0.00e+00); CURRENT P 0.395227 (table 0.3952, |diff vs stored json| 0.00e+00); CURRENT L 0.395869 (table 0.3959, |diff vs stored json| 0.00e+00); CPD L 0.394336 (table 0.3943, |diff vs stored json| 0.00e+00); CPD+RO P 0.403854 (table 0.4039, |diff vs stored json| 0.00e+00)
