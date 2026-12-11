# Stage V8 — CWQ: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | CWQ s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5855 | -0.0405 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.4216 | -0.0421 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 3.040e-03 | x2.07 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 5.652e-04 | x5.69 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.2885 | -0.3051 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.1580 | -0.0456 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4120 | -0.0725 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 2.325e-02 | x0.90 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.4921 | -0.0637 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 0.9980 | -0.0020 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1089 | -0.1057 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.2579 | -0.1614 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 2.696e-02 | x0.70 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6415 | -0.0165 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9990 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.2460 | -0.0206 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4632 | -0.0679 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 4.262e-02 | x0.62 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5151 | -0.0646 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 0.9950 | -0.0050 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.1963 | +0.0090 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4960 | +0.0820 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 1.858e-02 | x0.77 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.5964 | +0.0125 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9960 | -0.0030 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | CWQ s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 4404 -> 3949 -> 3794 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 63 / 63 / 63 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 55 / 44 / 47 / 41 / 44 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; CWQ 61 / 60 / 62 / 61
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.898', '0.700', '0.620', '0.773'], no-label ratio 5.689); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | CWQ s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6916 | -0.0013 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.6668 | +0.1184 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 8.224e-04 | x0.62 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.672e-04 | x0.84 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.3861 | -0.3141 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.1709 | -0.0296 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.4065 | -0.0566 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 3.949e-02 | x1.48 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.3300 | -0.0951 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1178 | -0.0522 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.3370 | -0.0363 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 4.810e-02 | x1.52 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.6947 | -0.0528 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9990 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.3973 | +0.0104 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.6440 | +0.1332 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 6.335e-02 | x1.58 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.5771 | -0.0657 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9962 | +0.0000 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.1446 | -0.0525 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.3721 | -0.1537 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 3.025e-02 | x1.07 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.4561 | -0.0573 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9971 | -0.0019 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | CWQ s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 7268 -> 6528 -> 6301 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 59 / 57 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 50 / 44 / 35 / 34 / 46 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; CWQ 63 / 53 / 51 / 60
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.477', '1.520', '1.582', '1.068'], no-label ratio 0.839); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | CWQ s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7456 | +0.0031 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.3720 | -0.1644 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 2.359e-03 | x1.20 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 3.544e-04 | x2.36 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.1533 | -0.2937 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.2035 | +0.0202 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.4591 | +0.0283 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 8.171e-02 | x3.10 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.2997 | -0.1088 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.3586 | +0.2009 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.6593 | +0.2711 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 1.619e-01 | x2.64 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6532 | -0.0269 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9980 | -0.0020 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.2603 | +0.0621 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.5278 | +0.0657 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 8.677e-02 | x2.11 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.4749 | -0.0597 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 1.0000 | +0.0020 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.2603 | +0.1607 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.5915 | +0.2955 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 1.220e-01 | x4.83 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4336 | -0.1092 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9980 | +0.0040 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | CWQ s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 3386 -> 1765 -> 1674 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 57 / 57 / 57 / 52 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 38 / 20 / 14 / 16 / 13 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; CWQ 53 / 56 / 54 / 49
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['3.102', '2.641', '2.111', '4.834'], no-label ratio 2.358); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 1 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
