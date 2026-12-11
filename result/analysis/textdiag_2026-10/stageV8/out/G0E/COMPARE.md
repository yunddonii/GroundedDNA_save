# Stage V8 — G0E: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | G0E s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5677 | -0.0583 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.1786 | -0.2851 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 6.995e-03 | x4.77 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 2.055e-03 | x20.69 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.3161 | -0.2775 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.6308 | +0.4272 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.8052 | +0.3206 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 1.951e-01 | x7.54 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.3982 | -0.1576 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.2356 | +0.0210 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.3621 | -0.0572 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 1.294e-01 | x3.36 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.5351 | -0.1229 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9970 | -0.0020 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.5932 | +0.3266 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.7476 | +0.2165 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 1.872e-01 | x2.72 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.4442 | -0.1355 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 1.0000 | +0.0000 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.3506 | +0.1632 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.5768 | +0.1629 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 1.072e-01 | x4.46 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.4400 | -0.1439 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 1.0000 | +0.0010 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | G0E s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 2548 -> 2159 -> 1607 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 12 / 18 / 15 / 16 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 51 / 7 / 7 / 7 / 7 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; G0E 11 / 13 / 12 / 15
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['7.536', '3.359', '2.724', '4.462'], no-label ratio 20.687); (e) mAP floor FAIL, usage floor FAIL

## nus_base

| reading | CURRENT s42 (before) | G0E s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.7126 | +0.0197 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.2314 | -0.3169 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 4.680e-03 | x3.51 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 7.605e-04 | x3.82 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.5642 | -0.1360 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.7641 | +0.5635 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.7660 | +0.3028 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 2.149e-01 | x8.04 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.3318 | -0.0933 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.5617 | +0.3917 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.6079 | +0.2346 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 2.076e-01 | x6.56 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7287 | -0.0189 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.6626 | +0.2757 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.7582 | +0.2474 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 1.715e-01 | x4.28 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.5467 | -0.0961 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9971 | +0.0009 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.6076 | +0.4105 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.6264 | +0.1006 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 2.577e-01 | x9.10 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.4095 | -0.1039 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9962 | -0.0028 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | G0E s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 2643 -> 2369 -> 2187 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 50 / 9 / 20 / 18 / 11 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 39 / 7 / 8 / 8 / 5 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; G0E 8 / 14 / 12 / 8
- reference screen items: (a) E1 up >= Delta_gain on 4 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['8.037', '6.562', '4.281', '9.100'], no-label ratio 3.816); (e) mAP floor ok, usage floor FAIL

## flickr25k_base

| reading | CURRENT s42 (before) | G0E s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7568 | +0.0143 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.1744 | -0.3620 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 1.192e-02 | x6.09 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 1.951e-03 | x12.98 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.4375 | -0.0095 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.7802 | +0.5969 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.8010 | +0.3701 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 2.775e-01 | x10.53 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.3014 | -0.1071 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.7055 | +0.5478 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.7076 | +0.3194 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 3.468e-01 | x5.66 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6519 | -0.0281 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9980 | -0.0020 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.6193 | +0.4211 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.7439 | +0.2818 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 2.224e-01 | x5.41 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.4746 | -0.0599 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.3466 | +0.2470 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.5071 | +0.2111 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 1.044e-01 | x4.14 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4865 | -0.0563 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 1.0000 | +0.0060 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | G0E s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 1283 -> 1053 -> 785 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 45 / 10 / 12 / 11 / 8 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 31 / 6 / 3 / 6 / 7 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; G0E 6 / 7 / 9 / 8
- reference screen items: (a) E1 up >= Delta_gain on 4 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['10.533', '5.658', '5.413', '4.138'], no-label ratio 12.984); (e) mAP floor ok, usage floor FAIL

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 3 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
