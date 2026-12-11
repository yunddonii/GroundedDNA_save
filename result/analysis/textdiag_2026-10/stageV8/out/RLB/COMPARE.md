# Stage V8 — RLB: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | RLB s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5981 | -0.0279 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.5441 | +0.0804 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.286e-03 | x0.88 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 1.445e-04 | x1.45 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.5237 | -0.0699 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.2287 | +0.0251 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4912 | +0.0066 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 2.325e-02 | x0.90 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5477 | -0.0081 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.1230 | -0.0916 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.2532 | -0.1661 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 2.689e-02 | x0.70 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6213 | -0.0367 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 1.0000 | +0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.2609 | -0.0057 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4279 | -0.1032 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 6.195e-02 | x0.90 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5299 | -0.0498 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 0.9990 | -0.0010 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.2244 | +0.0371 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.5941 | +0.1802 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 1.727e-02 | x0.72 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.6139 | +0.0300 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9980 | -0.0010 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLB s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 5562 -> 5001 -> 4897 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 62 / 63 / 63 / 63 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 58 / 49 / 49 / 39 / 44 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; RLB 61 / 62 / 62 / 63
- reference screen items: (a) E1 up >= Delta_gain on 2 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.898', '0.698', '0.901', '0.719'], no-label ratio 1.454); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | RLB s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6814 | -0.0114 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.7610 | +0.2126 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 7.563e-04 | x0.57 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.008e-04 | x0.51 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.7813 | +0.0811 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.3337 | +0.1331 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.5151 | +0.0519 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 3.519e-02 | x1.32 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4202 | -0.0049 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 0.9990 | -0.0010 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1007 | -0.0693 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.3687 | -0.0045 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 2.117e-02 | x0.67 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7624 | +0.0149 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.3966 | +0.0096 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.5730 | +0.0622 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 4.922e-02 | x1.23 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.5760 | -0.0667 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9981 | +0.0019 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.1904 | -0.0067 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.5056 | -0.0203 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 2.429e-02 | x0.86 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5355 | +0.0221 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9962 | -0.0028 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLB s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 7996 -> 7305 -> 7191 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 62 / 62 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 52 / 39 / 38 / 33 / 40 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; RLB 63 / 62 / 58 / 64
- reference screen items: (a) E1 up >= Delta_gain on 1 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.316', '0.669', '1.229', '0.858'], no-label ratio 0.506); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | RLB s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7583 | +0.0158 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.6776 | +0.1411 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 7.874e-04 | x0.40 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 1.501e-04 | x1.00 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.4883 | +0.0413 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.2216 | +0.0384 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.5842 | +0.1534 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 3.656e-02 | x1.39 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.3802 | -0.0283 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 0.9940 | -0.0060 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.2090 | +0.0513 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.3758 | -0.0124 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 6.482e-02 | x1.06 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6757 | -0.0043 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 0.9960 | -0.0040 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.1601 | -0.0382 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.4246 | -0.0375 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 5.559e-02 | x1.35 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.5069 | -0.0277 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9940 | -0.0040 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.1653 | +0.0657 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.4855 | +0.1894 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 4.183e-02 | x1.66 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.5126 | -0.0302 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 1.0000 | +0.0060 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLB s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 3569 -> 3109 -> 3049 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 61 / 59 / 56 / 61 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 48 / 34 / 27 / 28 / 31 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; RLB 60 / 57 / 50 / 58
- reference screen items: (a) E1 up >= Delta_gain on 3 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.388', '1.057', '1.353', '1.657'], no-label ratio 0.999); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 1 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
