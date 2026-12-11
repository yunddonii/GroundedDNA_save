# Stage V8 R7 — HPL (hard pooling + empty-slot soft fallback) / SDC (per-slot patch-feature decoder in place of the local instance NT-Xent), seed 42

DESIGN_R7_HARDPOOL_SLOTDEC.md section 5 + Amendments 1-4. Final global-first DNA, existing scorers, validation rows only; one seed per arm; a before / after measurement against CURRENT seed 42, not a test and not an adoption. E1 / precision / U1: held-out element pairs (Flickr incl. non-training caption-file rows). Decoding: fitted on opt_train, read on held-out rows. Collisions and code counts: opt_train DB. Each arm − CURRENT is a whole-arm difference.

## Reference screen (unchanged PREREGISTRATION_U2 rule, from the checked comparisons)

- HPL: (a) met on 0 / 3 datasets; screen FAIL
- SDC: (a) met on 1 / 3 datasets; screen FAIL

## Per dataset x axis

| dataset | axis | E1 CUR / HPL / SDC | precision CUR / HPL / SDC | U1 CUR / HPL / SDC | decoding AP CUR / HPL / SDC | coverage CUR / HPL / SDC |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | 0.2036 / 0.2013 / 0.2069 | 0.2487 / 0.2461 / 0.2180 | 2.589e-02 / 2.596e-02 / 3.126e-02 | 0.5558 / 0.5568 / 0.5024 | 1.0000 / 1.0000 / 0.9990 |
| coco_T10W15 | slot 2 | 0.2146 / 0.1420 / 0.1368 | 0.1176 / 0.0890 / 0.0913 | 3.851e-02 / 3.473e-02 / 3.255e-02 | 0.6580 / 0.6629 / 0.6462 | 0.9990 / 0.9980 / 0.9990 |
| coco_T10W15 | action | 0.2666 / 0.2922 / 0.2978 | 0.0588 / 0.0651 / 0.0895 | 6.875e-02 / 6.764e-02 / 4.886e-02 | 0.5797 / 0.5313 / 0.5460 | 1.0000 / 0.9960 / 0.9980 |
| coco_T10W15 | scene | 0.1873 / 0.2163 / 0.2044 | 0.3840 / 0.4458 / 0.4166 | 2.403e-02 / 2.150e-02 / 2.289e-02 | 0.5839 / 0.5850 / 0.5758 | 0.9990 / 0.9980 / 0.9940 |
| nus_base | primary | 0.2006 / 0.2070 / 0.2255 | 0.1624 / 0.1986 / 0.1761 | 2.674e-02 / 2.158e-02 / 2.727e-02 | 0.4251 / 0.4504 / 0.4400 | 1.0000 / 1.0000 / 1.0000 |
| nus_base | slot 2 | 0.1699 / 0.1427 / 0.1956 | 0.4721 / 0.4373 / 0.5222 | 3.164e-02 / 3.056e-02 / 2.979e-02 | 0.7475 / 0.7521 / 0.7769 | 1.0000 / 0.9990 / 0.9990 |
| nus_base | action | 0.3869 / 0.3192 / 0.2324 | 0.1943 / 0.1327 / 0.1019 | 4.005e-02 / 5.209e-02 / 5.113e-02 | 0.6428 / 0.6223 / 0.6392 | 0.9962 / 0.9933 / 0.9971 |
| nus_base | scene | 0.1971 / 0.2025 / 0.2186 | 0.3166 / 0.3955 / 0.3471 | 2.832e-02 / 2.059e-02 / 2.737e-02 | 0.5134 / 0.5380 / 0.5372 | 0.9990 / 0.9990 / 0.9971 |
| flickr25k_base | primary | 0.1833 / 0.1814 / 0.3366 | 0.1701 / 0.1718 / 0.1363 | 2.634e-02 / 2.576e-02 / 6.282e-02 | 0.4085 / 0.3979 / 0.3663 | 1.0000 / 1.0000 / 1.0000 |
| flickr25k_base | slot 2 | 0.1577 / 0.1619 / 0.3740 | 0.2005 / 0.2399 / 0.1886 | 6.130e-02 / 4.999e-02 / 1.569e-01 | 0.6801 / 0.6824 / 0.6954 | 1.0000 / 0.9980 / 1.0000 |
| flickr25k_base | action | 0.1982 / 0.1637 / 0.4417 | 0.0747 / 0.0769 / 0.0539 | 4.110e-02 / 3.288e-02 / 1.299e-01 | 0.5346 / 0.5126 / 0.4789 | 0.9980 / 0.9980 / 1.0000 |
| flickr25k_base | scene | 0.0996 / 0.1356 / 0.1835 | 0.1468 / 0.1461 / 0.1054 | 2.524e-02 / 3.455e-02 / 6.793e-02 | 0.5428 / 0.4956 / 0.4759 | 0.9940 / 0.9940 / 0.9960 |

## Differences per cell: HPL − CUR | SDC − CUR

| dataset | axis | E1 | precision | U1 ratio | decoding AP | coverage |
|---|---|---|---|---|---|---|
| coco_T10W15 | primary | -0.0022 | +0.0034 | -0.0026 | -0.0307 | x1.003 | x1.207 | +0.0010 | -0.0534 | +0.0000 | -0.0010 |
| coco_T10W15 | slot 2 | -0.0726 | -0.0778 | -0.0285 | -0.0262 | x0.902 | x0.845 | +0.0050 | -0.0118 | -0.0010 | +0.0000 |
| coco_T10W15 | action | +0.0256 | +0.0313 | +0.0063 | +0.0307 | x0.984 | x0.711 | -0.0484 | -0.0337 | -0.0040 | -0.0020 |
| coco_T10W15 | scene | +0.0290 | +0.0171 | +0.0618 | +0.0326 | x0.895 | x0.953 | +0.0011 | -0.0081 | -0.0010 | -0.0050 |
| nus_base | primary | +0.0064 | +0.0249 | +0.0363 | +0.0137 | x0.807 | x1.020 | +0.0253 | +0.0149 | +0.0000 | +0.0000 |
| nus_base | slot 2 | -0.0273 | +0.0256 | -0.0347 | +0.0501 | x0.966 | x0.942 | +0.0046 | +0.0293 | -0.0010 | -0.0010 |
| nus_base | action | -0.0677 | -0.1546 | -0.0616 | -0.0924 | x1.301 | x1.277 | -0.0205 | -0.0035 | -0.0029 | +0.0009 |
| nus_base | scene | +0.0054 | +0.0215 | +0.0789 | +0.0305 | x0.727 | x0.966 | +0.0246 | +0.0238 | +0.0000 | -0.0019 |
| flickr25k_base | primary | -0.0019 | +0.1533 | +0.0017 | -0.0338 | x0.978 | x2.385 | -0.0105 | -0.0422 | +0.0000 | +0.0000 |
| flickr25k_base | slot 2 | +0.0042 | +0.2163 | +0.0394 | -0.0119 | x0.816 | x2.559 | +0.0023 | +0.0153 | -0.0020 | +0.0000 |
| flickr25k_base | action | -0.0345 | +0.2435 | +0.0022 | -0.0208 | x0.800 | x3.160 | -0.0220 | -0.0557 | +0.0000 | +0.0020 |
| flickr25k_base | scene | +0.0359 | +0.0839 | -0.0008 | -0.0414 | x1.369 | x2.692 | -0.0472 | -0.0669 | +0.0000 | +0.0020 |

## Per dataset (CURRENT / HPL / SDC)

| dataset | mAP@R | U/N final DNA | pair collision | P(collision | no shared label) | S4 | unique K → RAW → final (N) | codon-stage share | codewords used, slots 0-4 |
|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | 0.6260 / 0.5997 / 0.6149 | 0.4637 / 0.5106 / 0.3936 | 1.466e-03 / 1.221e-03 / 2.727e-03 | 9.936e-05 / 6.025e-05 / 2.733e-04 | 0.5936 / 0.5918 / 0.3443 | 4594→4233→4173 ; 5225→4700→4595 ; 4204→3599→3542 (9000) | 0.0748 / 0.1192 / 0.1108 | 64,64,64,64,64 ; 64,64,64,64,64 ; 64,64,64,64,64 |
| nus_base | 0.6929 / 0.6768 / 0.6943 | 0.5484 / 0.5713 / 0.7473 | 1.335e-03 / 1.022e-03 / 2.151e-04 | 1.993e-04 / 1.413e-04 / 1.999e-05 | 0.7002 / 0.6646 / 0.6805 | 5871→5347→5182 ; 6028→5581→5399 ; 7986→7167→7062 (9450) | 0.1228 / 0.1103 / 0.3430 | 64,64,63,64,64 ; 64,64,64,64,64 ; 64,64,63,64,64 |
| flickr25k_base | 0.7425 / 0.7369 / 0.7733 | 0.5364 / 0.6320 / 0.4544 | 1.959e-03 / 9.978e-04 / 2.992e-03 | 1.503e-04 / 1.012e-04 / 6.135e-04 | 0.4470 / 0.5437 / 0.3791 | 2850→2509→2414 ; 3285→2919→2844 ; 3177→2136→2045 (4500) | 0.1635 / 0.2210 / 0.4240 | 64,62,60,60,62 ; 64,64,64,63,64 ; 64,64,64,64,64 |

## Mechanism, final epoch of each cell (validation pass; training beside)

HPL: fallback = share of images whose slot received no patch and kept the soft token (per axis: primary / slot 2 / action / scene); patch share = share of non-zero plan rows won by the slot; moved mass = plan mass that changed slot by hardening. Pre-registered: a final validation fallback > .05 on an axis = degenerate for that axis. An axis that is not empty is not thereby correct evidence.

| dataset | epoch | val fallback per axis | max val fallback over epochs | val patch share | val moved mass | train fallback per axis | train patch share | reading |
|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | 44 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.0090 / 0.0370 / 0.0140 / 0.0160 | 0.2628 / 0.2087 / 0.2406 / 0.2879 | 0.5444 | 0.0001 / 0.0000 / 0.0000 / 0.0000 | 0.2694 / 0.2403 / 0.2278 / 0.2626 | ok |
| nus_base | 9 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.0019 / 0.0048 / 0.0019 / 0.0010 | 0.2463 / 0.2386 / 0.2152 / 0.2999 | 0.3532 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.2753 / 0.2174 / 0.2283 / 0.2790 | ok |
| flickr25k_base | 9 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.0100 / 0.0480 / 0.0540 / 0.0140 | 0.2587 / 0.2552 / 0.2121 / 0.2740 | 0.6027 | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 0.2848 / 0.2248 / 0.2274 / 0.2630 | ok |

SDC: L_rec = reconstruction error; L0 = the same reduction for a zero output (not the best constant predictor); L_shuf = slots taken from another image. Pre-registered mechanism condition on the final validation pass, with a valid L0 and active share 1: L_rec < L0 and L_shuf > L_rec. It shows dependence on image content before quantisation, not axis separation and not information in the discrete code.

| dataset | epoch | val L_rec | val L0 | val L_rec / L0 (first epoch) | val L_shuf − L_rec | val active | train L_rec / L0 / L_shuf / active | reading |
|---|---|---|---|---|---|---|---|---|
| coco_T10W15 | 44 | 0.8524 | 1.0030 | 0.8498 (0.9492) | +0.2956 | 1.0000 | 0.8352 / 1.0031 / 1.1611 / 1.0000 | ok |
| nus_base | 9 | 0.8133 | 1.0034 | 0.8106 (0.9214) | +0.3491 | 1.0000 | 0.8127 / 1.0013 / 1.1664 / 1.0000 | ok |
| flickr25k_base | 9 | 0.9306 | 1.0053 | 0.9257 (0.9927) | +0.1530 | 1.0000 | 0.9213 / 1.0039 / 1.0849 / 1.0000 | ok |

## Slot redundancy between the four local slots' codeword indices (reported only; not a success criterion)

db = opt_train rows (the collision scorer's rows), val = held-out validation rows. AMI is chance-corrected; on the small validation sets NMI is biased upward (independent 64-way slots give NMI ~.5 at N 500). A lower value can also come from a noisier or starved slot; read with entropy and the axis table.

| dataset | rows | mean AMI of 6 pairs CUR / HPL / SDC | mean NMI CUR / HPL / SDC | entropy / log2 64 per slot 1-4: CUR ; HPL ; SDC | pairs defined |
|---|---|---|---|---|---|
| coco_T10W15 | db (N 9000) | 0.5009 / 0.4750 / 0.6391 | 0.5312 / 0.5064 / 0.6609 | 0.950,0.947,0.896,0.955 ; 0.953,0.939,0.932,0.956 ; 0.969,0.974,0.971,0.972 | 6 / 6 / 6 |
| coco_T10W15 | val (N 1000) | 0.4068 / 0.3784 / 0.5555 | 0.5860 / 0.5691 / 0.7049 | 0.929,0.920,0.871,0.937 ; 0.932,0.921,0.903,0.934 ; 0.967,0.961,0.963,0.964 | 6 / 6 / 6 |
| nus_base | db (N 9450) | 0.4797 / 0.4692 / 0.2887 | 0.5095 / 0.4997 / 0.3277 | 0.970,0.966,0.951,0.970 ; 0.975,0.958,0.956,0.963 ; 0.957,0.938,0.923,0.961 | 6 / 6 / 6 |
| nus_base | val (N 1050) | 0.3958 / 0.3846 / 0.2219 | 0.5888 / 0.5790 / 0.4548 | 0.960,0.953,0.945,0.956 ; 0.962,0.944,0.949,0.950 ; 0.952,0.927,0.914,0.953 | 6 / 6 / 6 |
| flickr25k_base | db (N 4500) | 0.5275 / 0.4617 / 0.5343 | 0.5764 / 0.5225 / 0.5856 | 0.965,0.949,0.948,0.968 ; 0.978,0.957,0.960,0.973 ; 0.964,0.910,0.945,0.961 | 6 / 6 / 6 |
| flickr25k_base | val (N 500) | 0.4439 / 0.3529 / 0.4149 | 0.6942 / 0.6537 / 0.6697 | 0.952,0.929,0.936,0.957 ; 0.965,0.947,0.945,0.960 ; 0.945,0.877,0.934,0.947 | 6 / 6 / 6 |

## Section-5 candidacy for a later seed decision (needs every item on ≥ 2 of 3 datasets; not an adoption)

| arm | dataset | precision up (≥ 3 of 4) | E1 not down (≥ 3 of 4) | mean decoding AP ≥ CUR − .01 | no-label ≤ CUR | mAP@R ≥ CUR − .008 | mechanism | axis guard | all |
|---|---|---|---|---|---|---|---|---|---|
| HPL | coco_T10W15 | 2 | 2 | False (0.5943 → 0.5840) | True | False (-0.0264) | ok | none | False |
| HPL | nus_base | 2 | 2 | True (0.5822 → 0.5907) | True | False (-0.0161) | ok | none | False |
| HPL | flickr25k_base | 3 | 2 | False (0.5415 → 0.5221) | True | True (-0.0056) | ok | none | False |
| HPL | datasets meeting all | 0 / 3 → not a candidate | | | | | | | |
| SDC | coco_T10W15 | 2 | 3 | False (0.5943 → 0.5676) | False | False (-0.0111) | ok | none | False |
| SDC | nus_base | 3 | 3 | True (0.5822 → 0.5983) | True | True (+0.0014) | ok | none | True |
| SDC | flickr25k_base | 0 | 4 | False (0.5415 → 0.5041) | False | True (+0.0308) | ok | none | False |
| SDC | datasets meeting all | 1 / 3 → not a candidate | | | | | | | |

Axis guard as evaluated: codewords used by the slot on the opt_train DB below CURRENT together with a lower decoding AP or coverage on that axis. The design named the HPL patch share for this guard; CURRENT has no patch-share reading to compare with, so the usage form is applied to both arms and the HPL patch shares are shown in the mechanism table.

