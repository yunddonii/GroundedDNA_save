# Stage V8 — TXD: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)

Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; a change inside it is not established.


## coco_T10W15

| reading | CURRENT s42 (before) | TXD s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6260 | 0.6044 | -0.0216 | 0.6074 – 0.6260 |
| U/N final DNA | 0.4637 | 0.4663 | +0.0027 | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.613e-03 | x1.10 | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 9.955e-05 | x1.00 | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | 0.6610 | +0.0674 | 0.4964 – 0.6004 |
| E1 primary (same codon | shared element) | 0.2036 | 0.1952 | -0.0084 | 0.1997 – 0.2036 |
| N1 primary (distance <= 1 | shared element) | 0.4846 | 0.4278 | -0.0568 | 0.4426 – 0.4846 |
| U1 primary (same codon | no shared element) | 2.589e-02 | 2.327e-02 | x0.90 | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.5516 | -0.0042 | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 0.9990 | -0.0010 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.2146 | 0.2392 | +0.0246 | 0.1587 – 0.2146 |
| N1 slot 2 (distance <= 1 | shared element) | 0.4193 | 0.3594 | -0.0598 | 0.3250 – 0.4193 |
| U1 slot 2 (same codon | no shared element) | 3.851e-02 | 3.394e-02 | x0.88 | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.6690 | +0.0110 | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9990 | +0.0000 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.2666 | 0.2423 | -0.0242 | 0.2666 – 0.3144 |
| N1 action (distance <= 1 | shared element) | 0.5311 | 0.4834 | -0.0477 | 0.5097 – 0.5384 |
| U1 action (same codon | no shared element) | 6.875e-02 | 5.256e-02 | x0.76 | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.5628 | -0.0169 | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 1.0000 | +0.0000 | 0.9980 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1873 | 0.2090 | +0.0216 | 0.1654 – 0.1975 |
| N1 scene (distance <= 1 | shared element) | 0.4140 | 0.4559 | +0.0419 | 0.4140 – 0.4584 |
| U1 scene (same codon | no shared element) | 2.403e-02 | 1.558e-02 | x0.65 | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.6019 | +0.0181 | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 1.0000 | +0.0010 | 0.9980 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | TXD s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9000) | 4594 -> 4233 -> 4173 | 4639 -> 4287 -> 4197 | 4517 -> 4258 -> 4158 ; 4531 -> 4131 -> 4058 |
| codewords used of 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 63 / 64 / 64 ; 64 / 64 / 64 / 64 / 64 |
| distinct RAW codons (before the bio projection) | 58 / 52 / 48 / 39 / 51 | 58 / 53 / 48 / 37 / 46 | 60 / 49 / 51 / 39 / 51 ; 55 / 52 / 50 / 38 / 48 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 63; TXD 64 / 62 / 64 / 63
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0559', '0.0478', '0.0321']); (b) N1 FAIL; (c) decoding ok; (d) harm ok (U1 ratios ['0.899', '0.881', '0.764', '0.649'], no-label ratio 1.002); (e) mAP floor FAIL, usage floor ok

## nus_base

| reading | CURRENT s42 (before) | TXD s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.6929 | 0.6796 | -0.0133 | 0.6924 – 0.6937 |
| U/N final DNA | 0.5484 | 0.5486 | +0.0002 | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 1.081e-03 | x0.81 | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 1.969e-04 | x0.99 | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.6928 | -0.0074 | 0.6705 – 0.7964 |
| E1 primary (same codon | shared element) | 0.2006 | 0.2657 | +0.0651 | 0.1696 – 0.2548 |
| N1 primary (distance <= 1 | shared element) | 0.4632 | 0.4865 | +0.0233 | 0.4632 – 0.5311 |
| U1 primary (same codon | no shared element) | 2.674e-02 | 2.634e-02 | x0.98 | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4533 | +0.0282 | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1699 | 0.1706 | +0.0006 | 0.1699 – 0.2037 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3733 | 0.4338 | +0.0605 | 0.3733 – 0.4545 |
| U1 slot 2 (same codon | no shared element) | 3.164e-02 | 3.637e-02 | x1.15 | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7547 | +0.0072 | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9990 | -0.0010 | 0.9990 – 1.0000 |
| E1 action (same codon | shared element) | 0.3869 | 0.2729 | -0.1141 | 0.2493 – 0.3869 |
| N1 action (distance <= 1 | shared element) | 0.5108 | 0.5196 | +0.0087 | 0.4460 – 0.5108 |
| U1 action (same codon | no shared element) | 4.005e-02 | 3.512e-02 | x0.88 | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.6185 | -0.0243 | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 0.9971 | +0.0009 | 0.9962 – 1.0000 |
| E1 scene (same codon | shared element) | 0.1971 | 0.2171 | +0.0200 | 0.1482 – 0.2131 |
| N1 scene (distance <= 1 | shared element) | 0.5258 | 0.4796 | -0.0462 | 0.4073 – 0.5258 |
| U1 scene (same codon | no shared element) | 2.832e-02 | 2.428e-02 | x0.86 | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5391 | +0.0258 | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9971 | -0.0019 | 0.9971 – 0.9990 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | TXD s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 9450) | 5871 -> 5347 -> 5182 | 5808 -> 5287 -> 5184 | 5772 -> 5304 -> 5161 ; 5699 -> 5277 -> 5145 |
| codewords used of 64 | 64 / 64 / 63 / 64 / 64 | 64 / 64 / 64 / 64 / 64 | 64 / 64 / 64 / 64 / 64 ; 64 / 64 / 63 / 63 / 64 |
| distinct RAW codons (before the bio projection) | 55 / 45 / 36 / 37 / 41 | 55 / 43 / 32 / 37 / 47 | 53 / 46 / 33 / 40 / 42 ; 55 / 44 / 36 / 45 / 45 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 64 / 63 / 64 / 64; TXD 64 / 62 / 63 / 63
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0853', '0.0338', '0.1376', '0.0649']); (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.985', '1.150', '0.877', '0.857'], no-label ratio 0.988); (e) mAP floor ok, usage floor ok

## flickr25k_base

| reading | CURRENT s42 (before) | TXD s42 (after) | change | CURRENT 42-44 range |
|---|---|---|---|---|
| mAP@R (validation queries vs opt_train DB) | 0.7425 | 0.7379 | -0.0046 | 0.7323 – 0.7425 |
| U/N final DNA | 0.5364 | 0.5538 | +0.0173 | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 1.621e-03 | x0.83 | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 1.296e-04 | x0.86 | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.4899 | +0.0429 | 0.4434 – 0.5505 |
| E1 primary (same codon | shared element) | 0.1833 | 0.1904 | +0.0072 | 0.1699 – 0.1833 |
| N1 primary (distance <= 1 | shared element) | 0.4308 | 0.4838 | +0.0529 | 0.4308 – 0.5408 |
| U1 primary (same codon | no shared element) | 2.634e-02 | 2.407e-02 | x0.91 | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.4030 | -0.0055 | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | +0.0000 | 1.0000 – 1.0000 |
| E1 slot 2 (same codon | shared element) | 0.1577 | 0.1589 | +0.0012 | 0.1577 – 0.1960 |
| N1 slot 2 (distance <= 1 | shared element) | 0.3883 | 0.4459 | +0.0576 | 0.3883 – 0.4882 |
| U1 slot 2 (same codon | no shared element) | 6.130e-02 | 5.164e-02 | x0.84 | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.6849 | +0.0048 | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | +0.0000 | 0.9960 – 1.0000 |
| E1 action (same codon | shared element) | 0.1982 | 0.1638 | -0.0344 | 0.1982 – 0.2647 |
| N1 action (distance <= 1 | shared element) | 0.4622 | 0.3845 | -0.0776 | 0.4514 – 0.5056 |
| U1 action (same codon | no shared element) | 4.110e-02 | 3.874e-02 | x0.94 | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.5083 | -0.0263 | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 0.9980 | +0.0000 | 0.9940 – 1.0000 |
| E1 scene (same codon | shared element) | 0.0996 | 0.1370 | +0.0374 | 0.0996 – 0.1484 |
| N1 scene (distance <= 1 | shared element) | 0.2960 | 0.3727 | +0.0766 | 0.2960 – 0.3916 |
| U1 scene (same codon | no shared element) | 2.524e-02 | 3.555e-02 | x1.41 | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.5041 | -0.0386 | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9920 | -0.0020 | 0.9940 – 0.9960 |

| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | TXD s42 | CURRENT s43 / s44 |
|---|---|---|---|
| unique codes K -> RAW -> final (N 4500) | 2850 -> 2509 -> 2414 | 2876 -> 2563 -> 2492 | 2994 -> 2661 -> 2617 ; 2892 -> 2582 -> 2527 |
| codewords used of 64 | 64 / 62 / 60 / 60 / 62 | 64 / 63 / 60 / 60 / 60 | 64 / 63 / 61 / 61 / 62 ; 64 / 62 / 59 / 60 / 61 |
| distinct RAW codons (before the bio projection) | 45 / 44 / 31 / 36 / 41 | 46 / 44 / 30 / 32 / 38 | 50 / 40 / 29 / 35 / 37 ; 44 / 45 / 29 / 33 / 35 |

- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT 60 / 59 / 57 / 61; TXD 62 / 58 / 58 / 60
- reference screen items: (a) E1 up >= Delta_gain on 0 / 4 axes (Delta_gain ['0.0200', '0.0383', '0.0665', '0.0488']); (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.914', '0.842', '0.943', '1.409'], no-label ratio 0.862); (e) mAP floor ok, usage floor ok

## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)

- (a) met on 0 / 3 datasets; screen FAIL; without the final-usage part of (e): FAIL (reported)
- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'.
