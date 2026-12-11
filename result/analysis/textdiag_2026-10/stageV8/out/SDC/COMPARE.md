# Stage V8 — SDC: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | SDC s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.6149 | -0.0111 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.3936 | -0.0701 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 2.727e-03 | x1.86 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 2.733e-04 | x2.75 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.3443 | -0.2493 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.2069 | +0.0034 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.5028 | +0.0183 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 3.126e-02 | x1.21 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5024 | -0.0534 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 0.9990 | -0.0010 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1368 | -0.0778 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.3910 | -0.0283 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 3.255e-02 | x0.85 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6462 | -0.0118 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9990 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.2978 | +0.0313 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.6059 | +0.0748 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 4.886e-02 | x0.71 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5460 | -0.0337 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 0.9980 | -0.0020 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.2044 | +0.0171 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4698 | +0.0558 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 2.289e-02 | x0.95 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.5758 | -0.0081 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9940 | -0.0050 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | SDC s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 4204 -> 3599 -> 3542 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 60 / 39 / 38 / 30 / 41 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; SDC 64 / 64 / 64 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.207', '0.845', '0.711', '0.953'], no-label ratio 2.750); (e) mAP floor ok, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | SDC s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6943 | +0.0014 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.7473 | +0.1989 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 2.151e-04 | x0.16 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.999e-05 | x0.10 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.6805 | -0.0197 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.2255 | +0.0249 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.5836 | +0.1204 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 2.727e-02 | x1.02 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4400 | +0.0149 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1956 | +0.0256 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.4904 | +0.1171 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 2.979e-02 | x0.94 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7769 | +0.0293 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9990 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.2324 | -0.1546 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.5114 | +0.0005 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 5.113e-02 | x1.28 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.6392 | -0.0035 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9971 | +0.0009 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.2186 | +0.0215 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.4795 | -0.0463 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 2.737e-02 | x0.97 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5372 | +0.0238 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9971 | -0.0019 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | SDC s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 7986 -> 7167 -> 7062 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 53 / 43 / 36 / 36 / 41 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; SDC 63 / 63 / 62 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding ok; (d) harm FAIL (U1 ratios ['1.020', '0.942', '1.277', '0.966'], no-label ratio 0.100); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | SDC s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7733 | +0.0308 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.4544 | -0.0820 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 2.992e-03 | x1.53 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 6.135e-04 | x4.08 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.3791 | -0.0679 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.3366 | +0.1533 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.7285 | +0.2977 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 6.282e-02 | x2.38 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.3663 | -0.0422 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.3740 | +0.2163 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.7347 | +0.3464 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 1.569e-01 | x2.56 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6954 | +0.0153 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | +0.0000 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.4417 | +0.2435 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.7498 | +0.2877 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 1.299e-01 | x3.16 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.4789 | -0.0557 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 1.0000 | +0.0020 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.1835 | +0.0839 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.4903 | +0.1943 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 6.793e-02 | x2.69 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4759 | -0.0669 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9960 | +0.0020 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | SDC s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 3177 -> 2136 -> 2045 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 64 / 64 / 64 / 64 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 44 / 32 / 12 / 23 / 25 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; SDC 63 / 64 / 63 / 63
- reference screen items: (a) E1 up >= Delta_gain on 4 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['2.385', '2.559', '3.160', '2.692'], no-label ratio 4.082); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 1 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
