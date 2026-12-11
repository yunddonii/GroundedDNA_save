# Stage V8 — HPL: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | HPL s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5997 | -0.0264 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.5106 | +0.0469 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.221e-03 | x0.83 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 6.025e-05 | x0.61 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.5918 | -0.0018 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.2013 | -0.0022 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4286 | -0.0559 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 2.596e-02 | x1.00 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5568 | +0.0010 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1420 | -0.0726 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.3166 | -0.1027 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 3.473e-02 | x0.90 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6629 | +0.0050 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9980 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.2922 | +0.0256 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4268 | -0.1043 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 6.764e-02 | x0.98 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5313 | -0.0484 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 0.9960 | -0.0040 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.2163 | +0.0290 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4923 | +0.0783 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 2.150e-02 | x0.89 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.5850 | +0.0011 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9980 | -0.0010 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | HPL s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 5225 -> 4700 -> 4595 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 59 / 53 / 49 / 34 / 44 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; HPL 63 / 63 / 63 / 63
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm ok (U1 ratios ['1.003', '0.902', '0.984', '0.895'], no-label ratio 0.606); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | HPL s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6768 | -0.0161 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.5713 | +0.0230 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 1.022e-03 | x0.77 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.413e-04 | x0.71 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.6646 | -0.0356 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.2070 | +0.0064 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.4728 | +0.0097 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 2.158e-02 | x0.81 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4504 | +0.0253 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1427 | -0.0273 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.4105 | +0.0372 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 3.056e-02 | x0.97 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7521 | +0.0046 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9990 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.3192 | -0.0677 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.4812 | -0.0296 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 5.209e-02 | x1.30 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.6223 | -0.0205 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9933 | -0.0029 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.2025 | +0.0054 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.4759 | -0.0499 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 2.059e-02 | x0.73 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5380 | +0.0246 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9990 | +0.0000 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | HPL s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 6028 -> 5581 -> 5399 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 56 / 50 / 40 / 36 / 41 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; HPL 64 / 64 / 63 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.807', '0.966', '1.301', '0.727'], no-label ratio 0.709); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | HPL s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7369 | -0.0056 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.6320 | +0.0956 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 9.978e-04 | x0.51 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 1.012e-04 | x0.67 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.5437 | +0.0967 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.1814 | -0.0019 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.4161 | -0.0148 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 2.576e-02 | x0.98 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.3979 | -0.0105 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.1619 | +0.0042 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.4438 | +0.0556 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 4.999e-02 | x0.82 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6824 | +0.0023 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9980 | -0.0020 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.1637 | -0.0345 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.3723 | -0.0898 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 3.288e-02 | x0.80 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.5126 | -0.0220 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.1356 | +0.0359 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.4053 | +0.1093 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 3.455e-02 | x1.37 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4956 | -0.0472 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9940 | +0.0000 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | HPL s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 3285 -> 2919 -> 2844 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 64 / 64 / 63 / 64 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 46 / 46 / 27 / 38 / 34 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; HPL 64 / 63 / 63 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.978', '0.816', '0.800', '1.369'], no-label ratio 0.673); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 0 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
