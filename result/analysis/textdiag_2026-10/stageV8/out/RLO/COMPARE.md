# Stage V8 — RLO: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | RLO s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5689 | -0.0571 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.5759 | +0.1122 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 9.632e-04 | x0.66 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 9.875e-05 | x0.99 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.2599 | -0.3337 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.1835 | -0.0200 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4223 | -0.0622 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 3.679e-02 | x1.42 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5199 | -0.0359 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1200 | -0.0947 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.2738 | -0.1455 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 3.495e-02 | x0.91 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6042 | -0.0537 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9990 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.2103 | -0.0563 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4663 | -0.0648 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 7.902e-02 | x1.15 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.4767 | -0.1030 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 1.0000 | +0.0000 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.2216 | +0.0343 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.5370 | +0.1230 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 2.512e-02 | x1.05 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.5837 | -0.0002 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9980 | -0.0010 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLO s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 6324 -> 5303 -> 5183 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 62 / 62 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 59 / 39 / 43 / 35 / 42 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; RLO 63 / 59 / 60 / 62
- reference screen items: (a) E1 up >= Delta_gain on 1 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.421', '0.907', '1.149', '1.046'], no-label ratio 0.994); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | RLO s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6878 | -0.0051 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.8025 | +0.2542 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 1.386e-04 | x0.10 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.555e-05 | x0.08 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.7740 | +0.0738 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.2793 | +0.0787 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.4894 | +0.0262 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 3.736e-02 | x1.40 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4100 | -0.0151 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1886 | +0.0186 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.4555 | +0.0822 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 4.848e-02 | x1.53 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7343 | -0.0132 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9971 | -0.0029 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.3292 | -0.0577 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.4113 | -0.0995 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 5.013e-02 | x1.25 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.5753 | -0.0675 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9971 | +0.0009 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.1849 | -0.0122 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.4505 | -0.0753 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 3.048e-02 | x1.08 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5047 | -0.0087 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9962 | -0.0028 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLO s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 8803 -> 7679 -> 7584 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 62 / 60 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 55 / 32 / 28 / 30 / 39 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; RLO 62 / 60 / 53 / 63
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.397', '1.532', '1.252', '1.076'], no-label ratio 0.078); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | RLO s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7496 | +0.0072 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.6411 | +0.1047 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 6.116e-04 | x0.31 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 4.737e-05 | x0.32 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.4352 | -0.0118 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.4116 | +0.2283 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.6665 | +0.2357 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 6.726e-02 | x2.55 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.3777 | -0.0307 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.3145 | +0.1568 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.5063 | +0.1181 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 1.274e-01 | x2.08 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6744 | -0.0057 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | +0.0000 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.2030 | +0.0048 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.4440 | -0.0182 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 9.046e-02 | x2.20 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.4802 | -0.0543 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.2200 | +0.1204 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.5566 | +0.2606 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 8.573e-02 | x3.40 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4454 | -0.0974 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9980 | +0.0040 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLO s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 3958 -> 2968 -> 2885 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 63 / 59 / 59 / 55 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 49 / 25 / 16 / 25 / 22 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; RLO 63 / 56 / 56 / 54
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['2.553', '2.078', '2.201', '3.397'], no-label ratio 0.315); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 1 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
