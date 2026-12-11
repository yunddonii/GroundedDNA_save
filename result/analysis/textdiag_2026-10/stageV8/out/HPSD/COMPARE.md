# Stage V8 — HPSD: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | HPSD s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5773 | -0.0488 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.8141 | +0.3504 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.394e-04 | x0.10 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 1.616e-05 | x0.16 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.6087 | +0.0151 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.1549 | -0.0487 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4197 | -0.0649 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 1.650e-02 | x0.64 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5474 | -0.0084 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1337 | -0.0809 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.3533 | -0.0660 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 3.247e-02 | x0.84 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6030 | -0.0549 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9990 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.1644 | -0.1022 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.3950 | -0.1361 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 4.731e-02 | x0.69 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5048 | -0.0749 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 0.9990 | -0.0010 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.1682 | -0.0191 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4388 | +0.0248 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 1.783e-02 | x0.74 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.5848 | +0.0009 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9990 | +0.0000 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | HPSD s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 7934 -> 7454 -> 7327 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 58 / 56 / 52 / 43 / 50 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; HPSD 64 / 64 / 63 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm ok (U1 ratios ['0.637', '0.843', '0.688', '0.742'], no-label ratio 0.163); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | HPSD s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6822 | -0.0106 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.7358 | +0.1874 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 2.621e-04 | x0.20 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 3.690e-05 | x0.19 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.6351 | -0.0651 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.2855 | +0.0850 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.5632 | +0.1000 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 4.060e-02 | x1.52 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.3863 | -0.0389 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 0.9990 | -0.0010 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.2242 | +0.0542 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.4392 | +0.0659 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 4.337e-02 | x1.37 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7543 | +0.0068 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9962 | -0.0038 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.2214 | -0.1656 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.4417 | -0.0692 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 8.068e-02 | x2.01 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.5665 | -0.0763 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 1.0000 | +0.0038 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.2099 | +0.0128 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.4420 | -0.0838 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 3.625e-02 | x1.28 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.4990 | -0.0144 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9971 | -0.0019 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | HPSD s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 8238 -> 7188 -> 6953 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 62 / 64 / 50 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 54 / 33 / 27 / 30 / 34 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; HPSD 57 / 60 / 44 / 57
- reference screen items: (a) E1 up >= Delta_gain on 1 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.518', '1.371', '2.015', '1.280'], no-label ratio 0.185); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | HPSD s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7597 | +0.0172 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.6289 | +0.0924 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 8.291e-04 | x0.42 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 4.780e-05 | x0.32 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.5235 | +0.0765 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.6562 | +0.4729 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.8477 | +0.4169 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 9.388e-02 | x3.56 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.3834 | -0.0250 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 0.9940 | -0.0060 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.7490 | +0.5912 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.8978 | +0.5095 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 4.496e-01 | x7.34 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6426 | -0.0375 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9900 | -0.0100 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.1632 | -0.0350 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.3334 | -0.1288 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 5.766e-02 | x1.40 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.4626 | -0.0719 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.2296 | +0.1300 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.5904 | +0.2943 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 6.722e-02 | x2.66 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4751 | -0.0677 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9940 | +0.0000 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | HPSD s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 4152 -> 2981 -> 2830 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 64 / 52 / 60 / 63 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 44 / 27 / 12 / 29 / 20 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; HPSD 61 / 49 / 56 / 60
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['3.564', '7.335', '1.403', '2.663'], no-label ratio 0.318); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 1 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
