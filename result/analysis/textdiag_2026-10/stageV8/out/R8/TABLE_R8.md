# Stage V8 R8 — HPSD (hard pooling + slot decoder together), seed 42, beside CURRENT, HPL and SDC

PREREGISTRATION_R8_HPSD.md section 3. Final global-first DNA, existing scorers, validation rows only; one seed per arm; a before / after measurement, not a test and not an adoption. E1 / precision / U1: held-out element pairs (Flickr incl. non-training caption-file rows). Decoding: fitted on opt_train, read on held-out rows. Collisions and code counts: opt_train DB. HPL and SDC are the stored round-7 results (FAIL, not adopted); they are shown for comparison and are not re-judged. Every difference is a whole-arm difference at one seed.

## Reference screen (unchanged PREREGISTRATION_U2 rule)

- HPL: (a) met on 0 / 3 datasets; screen FAIL (round 7, stored)
- SDC: (a) met on 1 / 3 datasets; screen FAIL (round 7, stored)
- HPSD: (a) met on 1 / 3 datasets; screen FAIL

## Per dataset x axis (CURRENT / HPL / SDC / HPSD)

| dataset | axis | E1 | precision | U1 | decoding AP | coverage |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.2036 / 0.2013 / 0.2069 / 0.1549 | 0.2487 / 0.2461 / 0.2180 / 0.2833 | 2.589e-02 / 2.596e-02 / 3.126e-02 / 1.650e-02 | 0.5558 / 0.5568 / 0.5024 / 0.5474 | 1.0000 / 1.0000 / 0.9990 / 1.0000 |
| coco_T10W15 | slot 2 | 0.2146 / 0.1420 / 0.1368 / 0.1337 | 0.1176 / 0.0890 / 0.0913 / 0.0896 | 3.851e-02 / 3.473e-02 / 3.255e-02 / 3.247e-02 | 0.6580 / 0.6629 / 0.6462 / 0.6030 | 0.9990 / 0.9980 / 0.9990 / 0.9990 |
| coco_T10W15 | action | 0.2666 / 0.2922 / 0.2978 / 0.1644 | 0.0588 / 0.0651 / 0.0895 / 0.0531 | 6.875e-02 / 6.764e-02 / 4.886e-02 / 4.731e-02 | 0.5797 / 0.5313 / 0.5460 / 0.5048 | 1.0000 / 0.9960 / 0.9980 / 0.9990 |
| coco_T10W15 | scene | 0.1873 / 0.2163 / 0.2044 / 0.1682 | 0.3840 / 0.4458 / 0.4166 / 0.4300 | 2.403e-02 / 2.150e-02 / 2.289e-02 / 1.783e-02 | 0.5839 / 0.5850 / 0.5758 / 0.5848 | 0.9990 / 0.9980 / 0.9940 / 0.9990 |
| nus_base | primary | 0.2006 / 0.2070 / 0.2255 / 0.2855 | 0.1624 / 0.1986 / 0.1761 / 0.1538 | 2.674e-02 / 2.158e-02 / 2.727e-02 / 4.060e-02 | 0.4251 / 0.4504 / 0.4400 / 0.3863 | 1.0000 / 1.0000 / 1.0000 / 0.9990 |
| nus_base | slot 2 | 0.1699 / 0.1427 / 0.1956 / 0.2242 | 0.4721 / 0.4373 / 0.5222 / 0.4625 | 3.164e-02 / 3.056e-02 / 2.979e-02 / 4.337e-02 | 0.7475 / 0.7521 / 0.7769 / 0.7543 | 1.0000 / 0.9990 / 0.9990 / 0.9962 |
| nus_base | action | 0.3869 / 0.3192 / 0.2324 / 0.2214 | 0.1943 / 0.1327 / 0.1019 / 0.0641 | 4.005e-02 / 5.209e-02 / 5.113e-02 / 8.068e-02 | 0.6428 / 0.6223 / 0.6392 / 0.5665 | 0.9962 / 0.9933 / 0.9971 / 1.0000 |
| nus_base | scene | 0.1971 / 0.2025 / 0.2186 / 0.2099 | 0.3166 / 0.3955 / 0.3471 / 0.2782 | 2.832e-02 / 2.059e-02 / 2.737e-02 / 3.625e-02 | 0.5134 / 0.5380 / 0.5372 / 0.4990 | 0.9990 / 0.9990 / 0.9971 / 0.9971 |
| flickr25k_base | primary | 0.1833 / 0.1814 / 0.3366 / 0.6562 | 0.1701 / 0.1718 / 0.1363 / 0.1708 | 2.634e-02 / 2.576e-02 / 6.282e-02 / 9.388e-02 | 0.4085 / 0.3979 / 0.3663 / 0.3834 | 1.0000 / 1.0000 / 1.0000 / 0.9940 |
| flickr25k_base | slot 2 | 0.1577 / 0.1619 / 0.3740 / 0.7490 | 0.2005 / 0.2399 / 0.1886 / 0.1397 | 6.130e-02 / 4.999e-02 / 1.569e-01 / 4.496e-01 | 0.6801 / 0.6824 / 0.6954 / 0.6426 | 1.0000 / 0.9980 / 1.0000 / 0.9900 |
| flickr25k_base | action | 0.1982 / 0.1637 / 0.4417 / 0.1632 | 0.0747 / 0.0769 / 0.0539 / 0.0453 | 4.110e-02 / 3.288e-02 / 1.299e-01 / 5.766e-02 | 0.5346 / 0.5126 / 0.4789 / 0.4626 | 0.9980 / 0.9980 / 1.0000 / 0.9980 |
| flickr25k_base | scene | 0.0996 / 0.1356 / 0.1835 / 0.2296 | 0.1468 / 0.1461 / 0.1054 / 0.1296 | 2.524e-02 / 3.455e-02 / 6.793e-02 / 6.722e-02 | 0.5428 / 0.4956 / 0.4759 / 0.4751 | 0.9940 / 0.9940 / 0.9960 / 0.9940 |

## HPSD − CURRENT, per cell (the verdict side)

| dataset | axis | E1 HPSD − CURRENT | precision HPSD − CURRENT | U1 ratio HPSD / CURRENT | decoding AP HPSD − CURRENT | coverage HPSD − CURRENT |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | -0.0487 | +0.0346 | x0.637 | -0.0084 | +0.0000 |
| coco_T10W15 | slot 2 | -0.0809 | -0.0280 | x0.843 | -0.0549 | +0.0000 |
| coco_T10W15 | action | -0.1022 | -0.0058 | x0.688 | -0.0749 | -0.0010 |
| coco_T10W15 | scene | -0.0191 | +0.0460 | x0.742 | +0.0009 | +0.0000 |
| nus_base | primary | +0.0850 | -0.0085 | x1.518 | -0.0389 | -0.0010 |
| nus_base | slot 2 | +0.0542 | -0.0096 | x1.371 | +0.0068 | -0.0038 |
| nus_base | action | -0.1656 | -0.1302 | x2.015 | -0.0763 | +0.0038 |
| nus_base | scene | +0.0128 | -0.0383 | x1.280 | -0.0144 | -0.0019 |
| flickr25k_base | primary | +0.4729 | +0.0007 | x3.564 | -0.0250 | -0.0060 |
| flickr25k_base | slot 2 | +0.5912 | -0.0608 | x7.335 | -0.0375 | -0.0100 |
| flickr25k_base | action | -0.0350 | -0.0295 | x1.403 | -0.0719 | +0.0000 |
| flickr25k_base | scene | +0.1300 | -0.0172 | x2.663 | -0.0677 | +0.0000 |

## HPSD − HPL, per cell (reported: which part moved what)

| dataset | axis | E1 HPSD − HPL | precision HPSD − HPL | U1 ratio HPSD / HPL | decoding AP HPSD − HPL | coverage HPSD − HPL |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | -0.0464 | +0.0371 | x0.636 | -0.0094 | +0.0000 |
| coco_T10W15 | slot 2 | -0.0083 | +0.0006 | x0.935 | -0.0599 | +0.0010 |
| coco_T10W15 | action | -0.1278 | -0.0121 | x0.699 | -0.0265 | +0.0030 |
| coco_T10W15 | scene | -0.0481 | -0.0158 | x0.829 | -0.0002 | +0.0010 |
| nus_base | primary | +0.0786 | -0.0448 | x1.881 | -0.0642 | -0.0010 |
| nus_base | slot 2 | +0.0815 | +0.0252 | x1.419 | +0.0022 | -0.0028 |
| nus_base | action | -0.0979 | -0.0686 | x1.549 | -0.0557 | +0.0067 |
| nus_base | scene | +0.0075 | -0.1173 | x1.760 | -0.0390 | -0.0019 |
| flickr25k_base | primary | +0.4748 | -0.0010 | x3.644 | -0.0145 | -0.0060 |
| flickr25k_base | slot 2 | +0.5871 | -0.1002 | x8.994 | -0.0398 | -0.0080 |
| flickr25k_base | action | -0.0005 | -0.0317 | x1.753 | -0.0500 | +0.0000 |
| flickr25k_base | scene | +0.0940 | -0.0164 | x1.945 | -0.0204 | +0.0000 |

## HPSD − SDC, per cell (reported: which part moved what)

| dataset | axis | E1 HPSD − SDC | precision HPSD − SDC | U1 ratio HPSD / SDC | decoding AP HPSD − SDC | coverage HPSD − SDC |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | -0.0520 | +0.0653 | x0.528 | +0.0450 | +0.0010 |
| coco_T10W15 | slot 2 | -0.0032 | -0.0017 | x0.997 | -0.0431 | +0.0000 |
| coco_T10W15 | action | -0.1335 | -0.0364 | x0.968 | -0.0412 | +0.0010 |
| coco_T10W15 | scene | -0.0362 | +0.0134 | x0.779 | +0.0090 | +0.0050 |
| nus_base | primary | +0.0600 | -0.0223 | x1.489 | -0.0538 | -0.0010 |
| nus_base | slot 2 | +0.0286 | -0.0597 | x1.456 | -0.0225 | -0.0028 |
| nus_base | action | -0.0110 | -0.0378 | x1.578 | -0.0727 | +0.0029 |
| nus_base | scene | -0.0087 | -0.0689 | x1.324 | -0.0382 | +0.0000 |
| flickr25k_base | primary | +0.3196 | +0.0345 | x1.494 | +0.0171 | -0.0060 |
| flickr25k_base | slot 2 | +0.3750 | -0.0489 | x2.866 | -0.0528 | -0.0100 |
| flickr25k_base | action | -0.2785 | -0.0086 | x0.444 | -0.0162 | -0.0020 |
| flickr25k_base | scene | +0.0460 | +0.0242 | x0.989 | -0.0008 | -0.0020 |

## Per dataset (CURRENT / HPL / SDC / HPSD)

| dataset | mAP@R | U/N final DNA | pair collision | P(collision given no shared label) | S4 | unique K → RAW → final (N) | codon-stage share | codons used, slots 1-4 (full DB) |
|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | 0.6260 / 0.5997 / 0.6149 / 0.5773 | 0.4637 / 0.5106 / 0.3936 / 0.8141 | 1.466e-03 / 1.221e-03 / 2.727e-03 / 1.394e-04 | 9.936e-05 / 6.025e-05 / 2.733e-04 / 1.616e-05 | 0.5936 / 0.5918 / 0.3443 / 0.6087 | 4594→4233→4173 ; 5225→4700→4595 ; 4204→3599→3542 ; 7934→7454→7327 (9000) | 0.0748 / 0.1192 / 0.1108 / 0.2869 | 52,48,39,51 ; 53,49,34,44 ; 39,38,30,41 ; 56,52,43,50 |
| nus_base | 0.6929 / 0.6768 / 0.6943 / 0.6822 | 0.5484 / 0.5713 / 0.7473 / 0.7358 | 1.335e-03 / 1.022e-03 / 2.151e-04 / 2.621e-04 | 1.993e-04 / 1.413e-04 / 1.999e-05 / 3.690e-05 | 0.7002 / 0.6646 / 0.6805 / 0.6351 | 5871→5347→5182 ; 6028→5581→5399 ; 7986→7167→7062 ; 8238→7188→6953 (9450) | 0.1228 / 0.1103 / 0.3430 / 0.4205 | 45,36,37,41 ; 50,40,36,41 ; 43,36,36,41 ; 33,27,30,34 |
| flickr25k_base | 0.7425 / 0.7369 / 0.7733 / 0.7597 | 0.5364 / 0.6320 / 0.4544 / 0.6289 | 1.959e-03 / 9.978e-04 / 2.992e-03 / 8.291e-04 | 1.503e-04 / 1.012e-04 / 6.135e-04 / 4.780e-05 | 0.4470 / 0.5437 / 0.3791 / 0.5235 | 2850→2509→2414 ; 3285→2919→2844 ; 3177→2136→2045 ; 4152→2981→2830 (4500) | 0.1635 / 0.2210 / 0.4240 / 0.7012 | 44,31,36,41 ; 46,27,38,34 ; 32,12,23,25 ; 27,12,29,20 |

| dataset | HPSD − CURRENT: mAP@R | mean decoding AP | no-label ratio | U/N | S4 |
|---|---|---|---|---|---|
| coco_T10W15 | -0.0488 | -0.0343 | x0.163 | +0.3504 | +0.0151 |
| nus_base | -0.0106 | -0.0307 | x0.185 | +0.1874 | -0.0651 |
| flickr25k_base | +0.0172 | -0.0505 | x0.318 | +0.0924 | +0.0765 |

## Mechanism, final epoch of each cell's own log (validation pass)

Slots per patch = number of slots that keep positive plan weight for a patch (4 = every slot); it does not by itself show a uniform plan, equal pooled content or a small argmax margin, and moved mass does not either. Patches are exclusive only among slots that won a patch; a fallback slot re-reads patches, and the teacher's and the student's winners can differ. A slot with its own patches is not thereby correctly grounded. Agreement = pre-mask teacher / student top-1 (training).

| dataset | arm | slots per patch val (train) | pre-mask agreement | val fallback per axis | val patch share | range of val patch share over the epochs | val moved mass | val L_rec / L0 | val L_shuf − L_rec | readings |
|---|---|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | CURRENT | 2.889 (1.920) | 0.445 | NA | NA | NA | NA | NA | NA |  |
| coco_T10W15 | HPL | 3.073 (1.993) | 0.411 | 0.000 / 0.000 / 0.000 / 0.000 | 0.263 / 0.209 / 0.241 / 0.288 | 0.135 / 0.106 / 0.123 / 0.128 | 0.544 | NA | NA | pool ok |
| coco_T10W15 | SDC | 3.965 (3.852) | 0.399 | NA | NA | NA | NA | 0.8498 | +0.2956 | recon ok |
| coco_T10W15 | HPSD | 4.000 (3.975) | 0.517 | 0.000 / 0.002 / 0.000 / 0.000 | 0.278 / 0.183 / 0.202 / 0.336 | 0.305 / 0.456 / 0.282 / 0.506 | 0.738 | 0.8204 | +0.3313 | pool ok; recon ok |
| nus_base | CURRENT | 1.929 (1.547) | 0.517 | NA | NA | NA | NA | NA | NA |  |
| nus_base | HPL | 1.986 (1.522) | 0.509 | 0.000 / 0.000 / 0.000 / 0.000 | 0.246 / 0.239 / 0.215 / 0.300 | 0.028 / 0.055 / 0.043 / 0.029 | 0.353 | NA | NA | pool ok |
| nus_base | SDC | 2.532 (2.549) | 0.542 | NA | NA | NA | NA | 0.8106 | +0.3491 | recon ok |
| nus_base | HPSD | 2.287 (1.814) | 0.520 | 0.002 / 0.001 / 0.002 / 0.000 | 0.264 / 0.281 / 0.195 / 0.260 | 0.226 / 0.237 / 0.254 / 0.191 | 0.455 | 0.7984 | +0.3787 | pool ok; recon ok |
| flickr25k_base | CURRENT | 3.185 (2.334) | 0.440 | NA | NA | NA | NA | NA | NA |  |
| flickr25k_base | HPL | 3.317 (2.284) | 0.390 | 0.000 / 0.000 / 0.000 / 0.000 | 0.259 / 0.255 / 0.212 / 0.274 | 0.183 / 0.166 / 0.141 / 0.144 | 0.603 | NA | NA | pool ok |
| flickr25k_base | SDC | 3.838 (3.739) | 0.434 | NA | NA | NA | NA | 0.9257 | +0.1530 | recon ok |
| flickr25k_base | HPSD | 3.745 (3.638) | 0.501 | 0.000 / 0.000 / 0.002 / 0.000 | 0.302 / 0.286 / 0.111 / 0.301 | 0.229 / 0.593 / 0.379 / 0.412 | 0.670 | 0.9058 | +0.1703 | pool ok; recon ok |

## Slot dependence: mean AMI between the four local slots' codeword IDs (reported; a lower value alone is not a separation of meanings)

AMI is a chance-adjusted, normalised dependence between two assignments over images; it is not a share of information. db = opt_train rows, val = held-out rows.

Pairs defined = how many of the six local-slot pairs entered the mean (a pair with a constant slot is left out by the scorer). Means over different pair sets are not compared: unless every compared arm has 6 of 6 pairs and a finite mean, the comparison is marked partial / NA.

| dataset | rows | mean AMI CURRENT / HPL / SDC / HPSD | pairs defined CURRENT / HPL / SDC / HPSD | mean NMI CURRENT / HPL / SDC / HPSD | entropy / log2 64, slots 1-4, HPSD |
|---|---|---|---|---|---|
| coco_T10W15 | db (N 9000) | 0.5009 / 0.4750 / 0.6391 / 0.2379 | 6 of 6 / 6 of 6 / 6 of 6 / 6 of 6 | 0.5312 / 0.5064 / 0.6609 / 0.2831 | 0.971, 0.958, 0.957, 0.967 |
| coco_T10W15 | val (N 1000) | 0.4068 / 0.3784 / 0.5555 / 0.1705 | 6 of 6 / 6 of 6 / 6 of 6 / 6 of 6 | 0.5860 / 0.5691 / 0.7049 / 0.4412 | 0.966, 0.952, 0.948, 0.953 |
| nus_base | db (N 9450) | 0.4797 / 0.4692 / 0.2887 / 0.2304 | 6 of 6 / 6 of 6 / 6 of 6 / 6 of 6 | 0.5095 / 0.4997 / 0.3277 / 0.2645 | 0.897, 0.919, 0.809, 0.890 |
| nus_base | val (N 1050) | 0.3958 / 0.3846 / 0.2219 / 0.1965 | 6 of 6 / 6 of 6 / 6 of 6 / 6 of 6 | 0.5888 / 0.5790 / 0.4548 / 0.3854 | 0.887, 0.916, 0.792, 0.884 |
| flickr25k_base | db (N 4500) | 0.5275 / 0.4617 / 0.5343 / 0.2435 | 6 of 6 / 6 of 6 / 6 of 6 / 6 of 6 | 0.5764 / 0.5225 / 0.5856 / 0.3062 | 0.888, 0.796, 0.880, 0.906 |
| flickr25k_base | val (N 500) | 0.4439 / 0.3529 / 0.4149 / 0.1918 | 6 of 6 / 6 of 6 / 6 of 6 / 6 of 6 | 0.6942 / 0.6537 / 0.6697 / 0.4681 | 0.881, 0.763, 0.874, 0.875 |

## Candidacy of HPSD for a later seed decision (pre-registered; ≥ 2 of 3 datasets; not an adoption)

Axis guard as fixed before the run: an axis is blocked when the stage's usage scorer (first 1,000 opt_train rows) gives fewer codewords used than CURRENT on that slot AND that axis's decoding AP or coverage is below CURRENT. The full-DB count is printed and decides nothing.

| dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ CUR − .01 | no-label ≤ CUR | mAP@R ≥ CUR − .008 | mechanism | aggregate items | used, first 1,000: CUR → HPSD | guard axes | (full DB used: CUR → HPSD) | candidacy items |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | 2 | 0 | False (0.5943 → 0.5600) | True | False (-0.0488) | pool ok; recon ok | not met | 64,63,64,63 → 64,64,63,64 | action | (64,64,64,64 → 64,64,64,64) | not met |
| nus_base | 0 | 3 | False (0.5822 → 0.5515) | True | False (-0.0106) | pool ok; recon ok | not met | 64,63,64,64 → 57,60,44,57 | primary, slot 2, action, scene | (64,63,64,64 → 62,64,50,64) | not met |
| flickr25k_base | 1 | 3 | False (0.5415 → 0.4909) | True | True (+0.0172) | pool ok; recon ok | not met | 60,59,57,61 → 61,49,56,60 | slot 2, action, scene | (62,60,60,62 → 64,52,60,63) | not met |

- Aggregate items met on 0 / 3 datasets; with the axis guard 0 / 3 → not a candidate.
- H-R8 (DB AMI below both CURRENT and SDC AND the aggregate items) holds on 0 / 3 datasets → not supported in this setting. DB AMI below both: coco_T10W15 yes, nus_base yes, flickr25k_base yes.
- Axes that fell, per dataset (not hidden in the means): coco_T10W15: E1 down on primary, slot 2, action, scene; precision up on primary, scene; nus_base: E1 down on action; precision up on none; flickr25k_base: E1 down on action; precision up on primary.
- These readings concern this one fixed setting at seed 42. They are not a general statement that feature reconstruction needs hard pooling, and not a tested interaction.

