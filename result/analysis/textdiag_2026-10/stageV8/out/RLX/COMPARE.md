# Stage V8 — RLX: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | RLX s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5878 | -0.0382 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.5537 | +0.0900 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.140e-03 | x0.78 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 1.428e-04 | x1.44 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.5122 | -0.0814 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.2090 | +0.0054 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4370 | -0.0476 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 2.549e-02 | x0.98 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5481 | -0.0077 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1577 | -0.0569 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.2981 | -0.1212 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 4.604e-02 | x1.20 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.5857 | -0.0723 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 1.0000 | +0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.3087 | +0.0421 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4610 | -0.0701 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 5.300e-02 | x0.77 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5207 | -0.0590 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 1.0000 | +0.0000 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.1991 | +0.0118 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4944 | +0.0804 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 2.426e-02 | x1.01 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.6003 | +0.0164 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9990 | +0.0000 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLX s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 6034 -> 5066 -> 4983 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 62 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 59 / 46 / 45 / 40 / 43 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; RLX 64 / 61 / 56 / 61
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.985', '1.195', '0.771', '1.010'], no-label ratio 1.438); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | RLX s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6833 | -0.0095 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.7816 | +0.2332 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 3.988e-04 | x0.30 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 3.698e-05 | x0.19 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.9857 | +0.2855 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.3459 | +0.1454 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.6280 | +0.1648 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 3.113e-02 | x1.16 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4702 | +0.0450 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 0.9962 | -0.0038 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.2260 | +0.0561 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.4255 | +0.0522 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 3.570e-02 | x1.13 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7686 | +0.0210 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9990 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.3069 | -0.0801 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.4846 | -0.0262 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 4.359e-02 | x1.09 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.6075 | -0.0353 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9933 | -0.0029 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.3202 | +0.1231 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.5578 | +0.0320 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 3.463e-02 | x1.22 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5333 | +0.0199 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 1.0000 | +0.0010 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLX s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 8609 -> 7501 -> 7386 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 59 / 62 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 54 / 44 / 31 / 35 / 37 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; RLX 62 / 57 / 56 / 62
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.164', '1.128', '1.089', '1.223'], no-label ratio 0.186); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | RLX s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7712 | +0.0287 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.6613 | +0.1249 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 7.359e-04 | x0.38 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 4.629e-05 | x0.31 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.7338 | +0.2868 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.3916 | +0.2083 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.6829 | +0.2520 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 3.793e-02 | x1.44 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.4147 | +0.0062 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.3470 | +0.1893 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.5758 | +0.1876 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 1.078e-01 | x1.76 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6867 | +0.0066 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9940 | -0.0060 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.2098 | +0.0115 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.4931 | +0.0310 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 3.815e-02 | x0.93 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.5314 | -0.0031 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.1606 | +0.0609 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.4745 | +0.1784 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 3.326e-02 | x1.32 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.5285 | -0.0143 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 1.0000 | +0.0060 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLX s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 3678 -> 3020 -> 2976 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 63 / 58 / 57 / 62 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 46 / 37 / 27 / 33 / 33 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; RLX 60 / 54 / 55 / 62
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding ok; (d) harm FAIL (U1 ratios ['1.440', '1.759', '0.928', '1.318'], no-label ratio 0.308); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 2 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
