# T2C main run — tables (read-only copy of out/run1; seed 42; validation query x opt_train gallery)

Source: `/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2C/out/run1`. T2C_VERDICT.json sha256 8da6eaac9ab2a58d1d37ef09ea19ddd7226544828ec827c59c7b0c0aa076b0be.
Intervals: paired bootstrap over query rows, 1,000 draws, seed 0, uncorrected. Pair metrics bootstrap summed counts.
W = distance-weighted top-2 mix, E = equal .5/.5 (report only), R = random second codeword (3 draws pooled), K1 = original top-1.

**Reading notes (added 2026-11-29 13:21 KST after supervision review groundeddna-4b / c8; numbers unchanged; v1 of this file preserved as T2C_RESULTS_TABLES_20261129_v1_765a54c1.md; full corrections in docs/MODI_PROJECT_LOG.md, T2C main1 entry, paragraph '감독 결과 검토 반영 (12:52)').**
- (a) In the rule-E rows of the verdict tables, M1 reuses W − R (t2c_verdict.py:37). It is NOT E − R and is not independent evidence of neighbour specificity for E; read E only through its E − K1 values.
- (b) The 'between' share is the endpoint-inclusive condition d_H(mix, c(k1)) + d_H(mix, c(k2)) = d_H(c(k1), c(k2)) on the raw codons before BIOG (t2c_rules.py:66-68); a codon equal to c(k2) counts. It is not proof of a semantic interior point.
- (c) W − R changes the second candidate and the mixing weight together; the raw mix -> argmax -> BIOG stages were not separated. CURRENT COCO legacy W − K1 is a real decrease (interval below 0) although inside the G2 margin.

## CURRENT

### CURRENT_coco — judged

score_CURRENT_coco.json sha256 419056c501a568ec; pass True; n 1000 / 9000

- label legacy mAP@R K1 0.6260 -> W 0.6213; W-K1 -0.0047 [-0.0089, -0.0008]; tie-aware W-K1 +0.0001 [-0.0043, +0.0041]
- E-K1 legacy -0.0078 [-0.0125, -0.0034]; W-R legacy +0.0528 [+0.0487, +0.0569]
- gallery unique code ratio K1 0.464, W 0.571, E 0.571, R0/R1/R2 0.834/0.832/0.835

| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |
|---|---|---|---|---|---|---|---|---|---|
| O (1) | +0.0121 [+0.0062, +0.0176] | +0.0695 [+0.0629, +0.0768] | +0.0348 [+0.0183, +0.0502] | +0.0283 [+0.0214, +0.0352] | -0.0099 [-0.0124, -0.0072] | -0.0030 [-0.0039, -0.0020] | -0.0086 [-0.0111, -0.0063] | +0.0117 [+0.0072, +0.0167] | +0.0199 [+0.0147, +0.0255] |
| O-p (1) (sensitivity, not judged) | +0.0198 [+0.0138, +0.0262] | +0.0698 [+0.0629, +0.0767] | +0.0514 [+0.0376, +0.0651] | +0.0110 [+0.0082, +0.0140] | -0.0081 [-0.0115, -0.0050] | -0.0051 [-0.0063, -0.0038] | -0.0037 [-0.0062, -0.0012] | +0.0003 [-0.0042, +0.0047] | +0.0089 [+0.0036, +0.0143] |
| A (3) | -0.0103 [-0.0242, +0.0028] | +0.1026 [+0.0839, +0.1215] | +0.0098 [-0.0062, +0.0259] | -0.0027 [-0.0097, +0.0042] | -0.0118 [-0.0246, +0.0001] | -0.0063 [-0.0099, -0.0024] | -0.0018 [-0.0066, +0.0032] | +0.0073 [+0.0012, +0.0134] | +0.0054 [-0.0008, +0.0117] |
| L (4) | +0.0105 [-0.0116, +0.0300] | +0.0805 [+0.0648, +0.0968] | +0.0568 [+0.0328, +0.0808] | -0.0042 [-0.0125, +0.0032] | -0.0236 [-0.0432, -0.0042] | -0.0062 [-0.0080, -0.0044] | +0.0060 [+0.0025, +0.0095] | +0.0105 [-0.0005, +0.0214] | +0.0130 [+0.0000, +0.0252] |
- mechanism q: W changed local codon fraction per slot [0.318, 0.439, 0.345, 0.404]; 'between' share of changed [0.849, 0.825, 0.858, 0.958]; mean w1 [0.587, 0.573, 0.561, 0.581]; BIOG changed rows K1 0.388 / W 0.418
- mechanism g: W changed local codon fraction per slot [0.298, 0.429, 0.348, 0.398]; 'between' share of changed [0.825, 0.844, 0.853, 0.949]; mean w1 [0.591, 0.571, 0.56, 0.582]; BIOG changed rows K1 0.412 / W 0.415
- q changed fraction by w1 bin: [0.5,0.6) n 2862 -> 0.462, [0.6,0.7) n 755 -> 0.205, [0.7,0.8) n 328 -> 0.085, [0.8,0.9) n 55 -> 0.018, [0.9,1.0] n 0 -> NA

### CURRENT_nus — judged

score_CURRENT_nus.json sha256 f9e556b3999d1f88; pass True; n 1050 / 9450

- label legacy mAP@R K1 0.6929 -> W 0.7010; W-K1 +0.0081 [+0.0044, +0.0117]; tie-aware W-K1 +0.0117 [+0.0076, +0.0156]
- E-K1 legacy +0.0056 [+0.0018, +0.0094]; W-R legacy +0.0464 [+0.0430, +0.0500]
- gallery unique code ratio K1 0.548, W 0.670, E 0.667, R0/R1/R2 0.902/0.899/0.899

| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |
|---|---|---|---|---|---|---|---|---|---|
| object (1) | +0.0314 [+0.0207, +0.0416] | +0.0680 [+0.0594, +0.0771] | +0.0432 [+0.0211, +0.0673] | +0.0197 [+0.0085, +0.0307] | -0.0114 [-0.0156, -0.0075] | -0.0041 [-0.0056, -0.0027] | +0.0006 [-0.0038, +0.0044] | +0.0074 [-0.0009, +0.0159] | +0.0156 [+0.0068, +0.0245] |
| scene (4) | +0.0038 [-0.0017, +0.0092] | +0.0293 [+0.0246, +0.0340] | +0.0323 [+0.0208, +0.0448] | +0.0187 [+0.0118, +0.0251] | +0.0049 [+0.0020, +0.0075] | -0.0028 [-0.0046, -0.0010] | -0.0121 [-0.0168, -0.0070] | +0.0174 [+0.0132, +0.0217] | +0.0145 [+0.0099, +0.0191] |
- mechanism q: W changed local codon fraction per slot [0.453, 0.471, 0.452, 0.448]; 'between' share of changed [0.811, 0.772, 0.781, 0.86]; mean w1 [0.562, 0.55, 0.551, 0.557]; BIOG changed rows K1 0.393 / W 0.397
- mechanism g: W changed local codon fraction per slot [0.461, 0.467, 0.428, 0.45]; 'between' share of changed [0.805, 0.793, 0.804, 0.864]; mean w1 [0.565, 0.551, 0.553, 0.56]; BIOG changed rows K1 0.407 / W 0.417
- q changed fraction by w1 bin: [0.5,0.6) n 3430 -> 0.496, [0.6,0.7) n 720 -> 0.293, [0.7,0.8) n 49 -> 0.102, [0.8,0.9) n 1 -> 0.0, [0.9,1.0] n 0 -> NA

### CURRENT_flickr — report only (provisional axes)

score_CURRENT_flickr.json sha256 cbea12b6d609b0ab; pass True; n 500 / 4500

- label legacy mAP@R K1 0.7425 -> W 0.7568; W-K1 +0.0143 [+0.0091, +0.0195]; tie-aware W-K1 +0.0143 [+0.0092, +0.0194]
- E-K1 legacy +0.0133 [+0.0080, +0.0188]; W-R legacy +0.0457 [+0.0408, +0.0508]
- gallery unique code ratio K1 0.536, W 0.682, E 0.678, R0/R1/R2 0.917/0.916/0.920

| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |
|---|---|---|---|---|---|---|---|---|---|
| object (1) | +0.0310 [+0.0212, +0.0406] | +0.0398 [+0.0321, +0.0482] | -0.0103 [-0.0279, +0.0069] | +0.0150 [+0.0008, +0.0287] | -0.0049 [-0.0088, -0.0009] | +0.0001 [-0.0010, +0.0013] | +0.0046 [+0.0002, +0.0093] | +0.0164 [+0.0086, +0.0248] | +0.0144 [+0.0056, +0.0231] |
| scene (4) | +0.0390 [+0.0257, +0.0529] | +0.0467 [+0.0362, +0.0579] | -0.0252 [-0.0567, +0.0056] | +0.0367 [+0.0174, +0.0562] | +0.0086 [+0.0025, +0.0145] | +0.0037 [+0.0012, +0.0061] | -0.0041 [-0.0104, +0.0026] | +0.0295 [+0.0189, +0.0421] | +0.0159 [+0.0035, +0.0292] |
- mechanism q: W changed local codon fraction per slot [0.514, 0.462, 0.524, 0.546]; 'between' share of changed [0.79, 0.861, 0.901, 0.817]; mean w1 [0.56, 0.555, 0.557, 0.557]; BIOG changed rows K1 0.500 / W 0.482
- mechanism g: W changed local codon fraction per slot [0.504, 0.466, 0.537, 0.545]; 'between' share of changed [0.836, 0.869, 0.906, 0.836]; mean w1 [0.557, 0.55, 0.555, 0.554]; BIOG changed rows K1 0.470 / W 0.481
- q changed fraction by w1 bin: [0.5,0.6) n 1623 -> 0.542, [0.6,0.7) n 359 -> 0.39, [0.7,0.8) n 18 -> 0.222, [0.8,0.9) n 0 -> NA, [0.9,1.0] n 0 -> NA

### CURRENT verdict items (T2C_VERDICT.json)

| dataset | rule | M1 | M2 | G1 | G2 | G3 | pass | n axes M1 / M2 (h) |
|---|---|---|---|---|---|---|---|---|
| coco | W | True | False | True | True | True | False | 3 / 1 (2) |
| nus | W | True | True | True | True | True | True | 2 / 1 (1) |
| flickr_W (report only) | W | True | True | True | True | True | True | 2 / 2 (1) |
| coco_E (report only) | E | True | True | True | True | True | True | 3 / 2 (2) |
| nus_E (report only) | E | True | True | True | True | True | True | 2 / 1 (1) |
| flickr_E (report only) | E | True | True | False | True | True | False | 2 / 2 (1) |

**CURRENT label: 기제 미확인**

## CPD

### CPD_coco — judged

score_CPD_coco.json sha256 6a33b7f67c6b8658; pass True; n 1000 / 9000

- label legacy mAP@R K1 0.6171 -> W 0.6276; W-K1 +0.0105 [+0.0060, +0.0150]; tie-aware W-K1 +0.0150 [+0.0103, +0.0198]
- E-K1 legacy +0.0080 [+0.0029, +0.0128]; W-R legacy +0.0547 [+0.0500, +0.0593]
- gallery unique code ratio K1 0.422, W 0.520, E 0.527, R0/R1/R2 0.810/0.812/0.815

| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |
|---|---|---|---|---|---|---|---|---|---|
| O (1) | +0.0311 [+0.0236, +0.0383] | +0.0733 [+0.0657, +0.0815] | +0.0472 [+0.0303, +0.0658] | +0.0302 [+0.0213, +0.0393] | -0.0011 [-0.0044, +0.0027] | -0.0031 [-0.0042, -0.0021] | -0.0035 [-0.0060, -0.0008] | +0.0129 [+0.0067, +0.0191] | +0.0134 [+0.0065, +0.0206] |
| O-p (1) (sensitivity, not judged) | +0.0295 [+0.0222, +0.0374] | +0.0704 [+0.0629, +0.0781] | -0.0010 [-0.0137, +0.0109] | +0.0064 [+0.0034, +0.0096] | -0.0100 [-0.0146, -0.0055] | -0.0017 [-0.0031, -0.0003] | +0.0063 [+0.0036, +0.0093] | -0.0009 [-0.0059, +0.0045] | +0.0078 [+0.0016, +0.0143] |
| A (3) | +0.0545 [+0.0399, +0.0697] | +0.0946 [+0.0798, +0.1096] | -0.0055 [-0.0218, +0.0097] | -0.0013 [-0.0091, +0.0064] | -0.0157 [-0.0261, -0.0058] | -0.0041 [-0.0073, -0.0008] | +0.0320 [+0.0256, +0.0380] | +0.0004 [-0.0061, +0.0072] | +0.0021 [-0.0044, +0.0088] |
| L (4) | +0.0842 [+0.0628, +0.1074] | +0.1494 [+0.1272, +0.1727] | -0.0186 [-0.0368, +0.0002] | +0.0197 [+0.0105, +0.0292] | +0.0527 [+0.0325, +0.0752] | +0.0042 [+0.0031, +0.0054] | +0.0029 [-0.0018, +0.0075] | +0.0092 [-0.0027, +0.0214] | +0.0263 [+0.0136, +0.0390] |
- mechanism q: W changed local codon fraction per slot [0.325, 0.443, 0.426, 0.392]; 'between' share of changed [0.895, 0.88, 0.904, 0.931]; mean w1 [0.584, 0.573, 0.562, 0.576]; BIOG changed rows K1 0.412 / W 0.379
- mechanism g: W changed local codon fraction per slot [0.308, 0.429, 0.416, 0.382]; 'between' share of changed [0.882, 0.875, 0.893, 0.906]; mean w1 [0.584, 0.573, 0.561, 0.578]; BIOG changed rows K1 0.406 / W 0.397
- q changed fraction by w1 bin: [0.5,0.6) n 2868 -> 0.486, [0.6,0.7) n 846 -> 0.204, [0.7,0.8) n 247 -> 0.065, [0.8,0.9) n 39 -> 0.077, [0.9,1.0] n 0 -> NA

### CPD_nus — judged

score_CPD_nus.json sha256 5965133b557ba573; pass True; n 1050 / 9450

- label legacy mAP@R K1 0.7012 -> W 0.7062; W-K1 +0.0051 [+0.0012, +0.0089]; tie-aware W-K1 +0.0102 [+0.0056, +0.0147]
- E-K1 legacy +0.0042 [+0.0000, +0.0082]; W-R legacy +0.0543 [+0.0502, +0.0583]
- gallery unique code ratio K1 0.509, W 0.623, E 0.619, R0/R1/R2 0.913/0.912/0.911

| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |
|---|---|---|---|---|---|---|---|---|---|
| object (1) | +0.0473 [+0.0380, +0.0572] | +0.0799 [+0.0713, +0.0891] | +0.0435 [+0.0244, +0.0637] | +0.0357 [+0.0257, +0.0472] | +0.0088 [+0.0033, +0.0145] | -0.0014 [-0.0023, -0.0006] | -0.0018 [-0.0054, +0.0018] | +0.0370 [+0.0286, +0.0458] | +0.0495 [+0.0409, +0.0591] |
| scene (4) | +0.0067 [+0.0012, +0.0119] | +0.0255 [+0.0212, +0.0300] | +0.0404 [+0.0295, +0.0517] | +0.0091 [+0.0023, +0.0164] | +0.0055 [+0.0029, +0.0082] | -0.0040 [-0.0055, -0.0026] | -0.0027 [-0.0067, +0.0015] | +0.0061 [+0.0016, +0.0109] | +0.0020 [-0.0031, +0.0074] |
- mechanism q: W changed local codon fraction per slot [0.461, 0.555, 0.446, 0.495]; 'between' share of changed [0.917, 0.81, 0.859, 0.838]; mean w1 [0.563, 0.545, 0.557, 0.558]; BIOG changed rows K1 0.359 / W 0.436
- mechanism g: W changed local codon fraction per slot [0.455, 0.553, 0.425, 0.473]; 'between' share of changed [0.902, 0.798, 0.823, 0.814]; mean w1 [0.565, 0.548, 0.559, 0.563]; BIOG changed rows K1 0.400 / W 0.466
- q changed fraction by w1 bin: [0.5,0.6) n 3436 -> 0.531, [0.6,0.7) n 700 -> 0.32, [0.7,0.8) n 60 -> 0.083, [0.8,0.9) n 4 -> 0.0, [0.9,1.0] n 0 -> NA

### CPD_flickr — report only (provisional axes)

score_CPD_flickr.json sha256 0b3e6d1f23690dfb; pass True; n 500 / 4500

- label legacy mAP@R K1 0.7482 -> W 0.7529; W-K1 +0.0047 [+0.0000, +0.0098]; tie-aware W-K1 +0.0048 [+0.0003, +0.0095]
- E-K1 legacy +0.0046 [-0.0001, +0.0099]; W-R legacy +0.0412 [+0.0363, +0.0462]
- gallery unique code ratio K1 0.562, W 0.666, E 0.664, R0/R1/R2 0.910/0.915/0.916

| axis (own slot) | W-K1 near-E1 | W-R near-E1 | W-K1 exact precision | W-K1 near precision | W-K1 exact E1 | W-K1 exact U1 | W-K1 near U1 | W-K1 own AP | W-K1 own-slot advantage |
|---|---|---|---|---|---|---|---|---|---|
| object (1) | +0.0134 [+0.0065, +0.0209] | +0.0320 [+0.0248, +0.0401] | +0.0219 [+0.0013, +0.0426] | +0.0254 [+0.0125, +0.0401] | +0.0013 [-0.0014, +0.0040] | -0.0012 [-0.0025, +0.0001] | -0.0063 [-0.0114, -0.0017] | +0.0143 [+0.0062, +0.0219] | +0.0194 [+0.0104, +0.0281] |
| scene (4) | +0.0162 [+0.0039, +0.0288] | +0.0518 [+0.0400, +0.0636] | +0.0101 [-0.0064, +0.0278] | +0.0416 [+0.0267, +0.0590] | -0.0007 [-0.0047, +0.0037] | -0.0009 [-0.0021, +0.0004] | -0.0141 [-0.0197, -0.0091] | +0.0252 [+0.0133, +0.0371] | +0.0262 [+0.0145, +0.0389] |
- mechanism q: W changed local codon fraction per slot [0.528, 0.548, 0.55, 0.496]; 'between' share of changed [0.879, 0.807, 0.785, 0.883]; mean w1 [0.567, 0.552, 0.557, 0.557]; BIOG changed rows K1 0.426 / W 0.432
- mechanism g: W changed local codon fraction per slot [0.491, 0.53, 0.529, 0.505]; 'between' share of changed [0.881, 0.837, 0.775, 0.868]; mean w1 [0.56, 0.548, 0.556, 0.555]; BIOG changed rows K1 0.428 / W 0.462
- q changed fraction by w1 bin: [0.5,0.6) n 1603 -> 0.574, [0.6,0.7) n 369 -> 0.369, [0.7,0.8) n 28 -> 0.179, [0.8,0.9) n 0 -> NA, [0.9,1.0] n 0 -> NA

### CPD verdict items (T2C_VERDICT.json)

| dataset | rule | M1 | M2 | G1 | G2 | G3 | pass | n axes M1 / M2 (h) |
|---|---|---|---|---|---|---|---|---|
| coco | W | True | True | True | True | True | True | 3 / 3 (2) |
| nus | W | True | True | True | True | True | True | 2 / 2 (1) |
| flickr_W (report only) | W | True | True | True | True | True | True | 2 / 2 (1) |
| coco_E (report only) | E | True | True | True | True | True | True | 3 / 3 (2) |
| nus_E (report only) | E | True | True | True | True | True | True | 2 / 2 (1) |
| flickr_E (report only) | E | True | True | True | True | True | True | 2 / 2 (1) |

**CPD label: 기제 확인(학습 arm 후보)**

