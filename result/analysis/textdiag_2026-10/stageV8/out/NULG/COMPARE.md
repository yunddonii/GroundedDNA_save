# Stage V8 — NULG: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | NULG s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.6185 | -0.0075 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.4511 | -0.0126 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.644e-03 | x1.12 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 9.497e-05 | x0.96 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.4471 | -0.1465 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.1673 | -0.0362 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4355 | -0.0491 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 2.597e-02 | x1.00 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5571 | +0.0013 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 0.9980 | -0.0020 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1739 | -0.0407 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.3049 | -0.1144 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 3.314e-02 | x0.86 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6069 | -0.0511 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 1.0000 | +0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.3002 | +0.0337 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4958 | -0.0353 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 1.044e-01 | x1.52 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5684 | -0.0113 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 0.9980 | -0.0020 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.1664 | -0.0209 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4597 | +0.0458 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 2.220e-02 | x0.92 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.5927 | +0.0088 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9960 | -0.0030 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | NULG s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 4496 -> 4194 -> 4060 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 57 / 54 / 47 / 38 / 53 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; NULG 64 / 64 / 62 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.003', '0.861', '1.518', '0.924'], no-label ratio 0.956); (e) mAP floor ok, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | NULG s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6907 | -0.0021 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.5319 | -0.0165 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 1.211e-03 | x0.91 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.806e-04 | x0.91 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.6737 | -0.0265 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.1972 | -0.0033 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.4643 | +0.0011 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 2.426e-02 | x0.91 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4410 | +0.0158 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 0.9981 | -0.0019 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1762 | +0.0062 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.3575 | -0.0157 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 3.368e-02 | x1.06 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7333 | -0.0142 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9990 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.3439 | -0.0430 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.5498 | +0.0390 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 5.061e-02 | x1.26 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.6324 | -0.0104 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9962 | +0.0000 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.1455 | -0.0516 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.4366 | -0.0892 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 2.300e-02 | x0.81 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5172 | +0.0039 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 1.0000 | +0.0010 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | NULG s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 5670 -> 5152 -> 5026 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 53 / 49 / 31 / 34 / 44 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; NULG 64 / 64 / 63 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding ok; (d) harm FAIL (U1 ratios ['0.907', '1.065', '1.264', '0.812'], no-label ratio 0.906); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | NULG s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7305 | -0.0120 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.5780 | +0.0416 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 1.508e-03 | x0.77 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 1.247e-04 | x0.83 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.4497 | +0.0027 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.1311 | -0.0522 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.4010 | -0.0298 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 2.192e-02 | x0.83 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.4014 | -0.0071 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.1529 | -0.0048 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.4342 | +0.0459 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 4.586e-02 | x0.75 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.7249 | +0.0449 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9960 | -0.0040 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.2202 | +0.0220 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.5065 | +0.0444 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 4.678e-02 | x1.14 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.5577 | +0.0231 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.1296 | +0.0300 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.4060 | +0.1099 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 3.133e-02 | x1.24 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.5175 | -0.0252 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9920 | -0.0020 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | NULG s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 2999 -> 2699 -> 2601 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 64 / 64 / 64 / 64 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 48 / 49 / 30 / 29 / 37 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; NULG 64 / 64 / 64 / 64
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.832', '0.748', '1.138', '1.241'], no-label ratio 0.830); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 0 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
