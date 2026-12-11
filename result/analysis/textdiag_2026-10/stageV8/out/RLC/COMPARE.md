# Stage V8 — RLC: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | RLC s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.5808 | -0.0452 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.0412 | -0.4224 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.662e-02 | x11.34 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 4.128e-03 | x41.54 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.0885 | -0.5051 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.9512 | +0.7477 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.9512 | +0.4667 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 6.036e-01 | x23.31 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.3154 | -0.2404 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.9254 | +0.7108 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 1.0000 | +0.5807 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 7.892e-01 | x20.49 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.4522 | -0.2057 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 1.0000 | +0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.8715 | +0.6049 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 1.0000 | +0.4689 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 8.009e-01 | x11.65 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.3297 | -0.2500 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 1.0000 | +0.0000 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.4366 | +0.2492 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.7387 | +0.3248 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 3.360e-01 | x13.99 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.2826 | -0.3013 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 0.9990 | +0.0000 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLC s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 882 -> 427 -> 371 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 13 / 10 / 10 / 14 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 51 / 7 / 3 / 5 / 2 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; RLC 8 / 6 / 7 / 6
- reference screen items: (a) E1 up >= Delta_gain on 4 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['23.314', '20.493', '11.650', '13.986'], no-label ratio 41.543); (e) mAP floor FAIL, usage floor FAIL

## nus_base

| reading | CURRENT s42 (before) | RLC s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6264 | -0.0665 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.0386 | -0.5097 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 1.586e-02 | x11.88 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 5.214e-03 | x26.16 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.0260 | -0.6742 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.9719 | +0.7713 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.9719 | +0.5087 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 9.833e-01 | x36.77 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.1983 | -0.2268 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.8307 | +0.6607 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.8447 | +0.4714 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 7.899e-01 | x24.97 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.5612 | -0.1863 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9971 | -0.0029 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.5646 | +0.1777 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.6464 | +0.1355 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 4.967e-01 | x12.40 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.4572 | -0.1856 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 1.0000 | +0.0038 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.8861 | +0.6890 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.8861 | +0.3603 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 7.406e-01 | x26.15 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.2811 | -0.2322 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 1.0000 | +0.0010 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLC s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 510 -> 384 -> 365 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 50 / 8 / 7 / 10 / 8 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 39 / 2 / 6 / 7 / 4 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; RLC 4 / 4 / 7 / 4
- reference screen items: (a) E1 up >= Delta_gain on 4 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['36.767', '24.969', '12.402', '26.153'], no-label ratio 26.160); (e) mAP floor FAIL, usage floor FAIL

## flickr25k_base

| reading | CURRENT s42 (before) | RLC s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.6583 | -0.0842 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.0073 | -0.5291 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 5.532e-02 | x28.24 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 1.921e-02 | x127.81 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.0004 | -0.4466 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 1.0000 | +0.8167 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 1.0000 | +0.5692 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 1.000e+00 | x37.96 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.2515 | -0.1569 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 1.0000 | +0.8423 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 1.0000 | +0.6117 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 1.000e+00 | x16.31 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.4572 | -0.2229 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | +0.0000 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.9674 | +0.7692 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 1.0000 | +0.5378 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 9.423e-01 | x22.93 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.3689 | -0.1657 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 1.0000 | +0.0020 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.9975 | +0.8979 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 1.0000 | +0.7040 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 9.991e-01 | x39.58 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.3602 | -0.1826 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 1.0000 | +0.0060 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | RLC s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 103 -> 39 -> 33 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 45 / 2 / 3 / 3 / 2 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 31 / 1 / 1 / 2 / 1 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; RLC 1 / 2 / 3 / 2
- reference screen items: (a) E1 up >= Delta_gain on 4 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['37.959', '16.314', '22.929', '39.585'], no-label ratio 127.808); (e) mAP floor FAIL, usage floor FAIL

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 3 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
