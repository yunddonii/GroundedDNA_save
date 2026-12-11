# Stage V8 round 3 — RLA at seeds 42-44: change against CURRENT of the same seed (PREREGISTRATION_R3.md section 1)

Final global-first DNA, existing scorers and readers; validation rows only (no test). A reproduction count over three seeds, not a significance test, not an adoption.

## Headline statements of the seed-42 report

| statement | s42 | s43 | s44 | state |
|---|---|---|---|---|
| H1 mAP@R up on NUS and Flickr, down on COCO | yes | yes | no | partly |
| H2 P(collision | no shared label) down on NUS and Flickr | yes | yes | yes | reproduced |
| H3 item (a) holds on NUS and Flickr (E1 up >= Delta_gain on >= 3 / 4 axes) | yes | no | no | not reproduced |
| H4 item (c) decoding fails on all three | yes | no | no | not reproduced |
| H5 item (d) harm fails on all three | yes | yes | no | partly |

## Reference screen per seed (each seed against CURRENT of the same seed)

| seed | state | without usage floor | (a) datasets |
|---|---|---|---|
| 42 | FAIL | FAIL | 2 / 3 |
| 43 | FAIL | FAIL | 1 / 3 |
| 44 | FAIL | FAIL | 0 / 3 |

## coco_T10W15: change = RLA minus CURRENT, same seed

| reading | s42 | s43 | s44 | 3-seed mean | seeds 43/44 in the s42 direction |
|---|---|---|---|---|---|
| mAP@R | -0.0279 | -0.0303 | -0.0073 | -0.0218 | 2 / 2 |
| U/N final DNA | +0.0678 | +0.0956 | +0.1038 | +0.0890 | 2 / 2 |
| P(collision | no shared label) (ratio) | x1.16 | x1.62 | x0.47 | -0.0000 (diff) | 1 / 2 |
| E1 primary | +0.0334 | +0.0259 | +0.0522 | +0.0372 | 2 / 2 |
| U1 primary (ratio) | x1.00 | x0.96 | x1.00 | -0.0004 (diff) | 0 / 2 |
| decoding AP primary | -0.0080 | -0.0246 | -0.0057 | -0.0128 | 2 / 2 |
| E1 slot 2 | -0.0472 | +0.0016 | +0.0183 | -0.0091 | 0 / 2 |
| U1 slot 2 (ratio) | x1.08 | x0.99 | x0.92 | +0.0000 (diff) | 0 / 2 |
| decoding AP slot 2 | -0.0334 | -0.0360 | -0.0575 | -0.0423 | 2 / 2 |
| E1 action | +0.0344 | -0.0602 | -0.0462 | -0.0240 | 0 / 2 |
| U1 action (ratio) | x1.03 | x1.31 | x0.91 | +0.0043 (diff) | 1 / 2 |
| decoding AP action | -0.0657 | -0.0743 | -0.0474 | -0.0625 | 2 / 2 |
| E1 scene | +0.1037 | +0.0249 | +0.0245 | +0.0510 | 2 / 2 |
| U1 scene (ratio) | x1.07 | x1.06 | x0.80 | -0.0011 (diff) | 1 / 2 |
| decoding AP scene | +0.0063 | -0.0364 | +0.0084 | -0.0072 | 1 / 2 |

- s42 screen items: (a) 2 / 4 axes; (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.003', '1.084', '1.033', '1.065'], no-label 1.161); (e) mAP floor FAIL, usage ok [63, 63, 59, 61]; S4 CURRENT 0.5936 -> RLA 0.606
- s43 screen items: (a) 1 / 4 axes; (b) N1 FAIL; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.960', '0.994', '1.310', '1.061'], no-label 1.618); (e) mAP floor FAIL, usage ok [63, 60, 55, 61]; S4 CURRENT 0.6004 -> RLA 0.4857
- s44 screen items: (a) 1 / 4 axes; (b) N1 FAIL; (c) decoding FAIL; (d) harm ok (U1 ratios ['0.995', '0.922', '0.906', '0.797'], no-label 0.473); (e) mAP floor ok, usage ok [61, 59, 57, 62]; S4 CURRENT 0.4964 -> RLA 0.5852
- unique codes K -> RAW -> final (opt_train DB): s42 CURRENT 4594 -> 4233 -> 4173, RLA 5804 -> 4879 -> 4783; s43 CURRENT 4517 -> 4258 -> 4158, RLA 5955 -> 5193 -> 5018; s44 CURRENT 4531 -> 4131 -> 4058, RLA 6050 -> 5051 -> 4992

## nus_base: change = RLA minus CURRENT, same seed

| reading | s42 | s43 | s44 | 3-seed mean | seeds 43/44 in the s42 direction |
|---|---|---|---|---|---|
| mAP@R | +0.0098 | +0.0049 | -0.0029 | +0.0039 | 1 / 2 |
| U/N final DNA | +0.1979 | +0.2001 | +0.2090 | +0.2023 | 2 / 2 |
| P(collision | no shared label) (ratio) | x0.16 | x0.17 | x0.27 | -0.0001 (diff) | 2 / 2 |
| E1 primary | +0.2016 | +0.0721 | +0.2202 | +0.1646 | 2 / 2 |
| U1 primary (ratio) | x0.94 | x1.12 | x1.07 | +0.0012 (diff) | 0 / 2 |
| decoding AP primary | +0.0261 | +0.0139 | +0.0431 | +0.0277 | 2 / 2 |
| E1 slot 2 | +0.1110 | +0.0057 | +0.0135 | +0.0434 | 2 / 2 |
| U1 slot 2 (ratio) | x1.30 | x1.26 | x0.84 | +0.0043 (diff) | 1 / 2 |
| decoding AP slot 2 | +0.0360 | +0.0147 | +0.0306 | +0.0271 | 2 / 2 |
| E1 action | -0.0008 | -0.0846 | +0.1320 | +0.0155 | 1 / 2 |
| U1 action (ratio) | x1.03 | x1.40 | x1.33 | +0.0079 (diff) | 2 / 2 |
| decoding AP action | -0.0512 | -0.0119 | -0.0127 | -0.0253 | 2 / 2 |
| E1 scene | +0.0789 | +0.0249 | -0.0115 | +0.0308 | 1 / 2 |
| U1 scene (ratio) | x1.06 | x0.80 | x0.89 | -0.0018 (diff) | 0 / 2 |
| decoding AP scene | +0.0316 | +0.0118 | +0.0229 | +0.0221 | 2 / 2 |

- s42 screen items: (a) 3 / 4 axes; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['0.944', '1.303', '1.034', '1.060'], no-label 0.163); (e) mAP floor ok, usage ok [64, 59, 61, 64]; S4 CURRENT 0.7002 -> RLA 1.0561
- s43 screen items: (a) 0 / 4 axes; (b) N1 ok; (c) decoding ok; (d) harm FAIL (U1 ratios ['1.116', '1.258', '1.402', '0.797'], no-label 0.174); (e) mAP floor ok, usage ok [63, 62, 62, 61]; S4 CURRENT 0.7964 -> RLA 0.8242
- s44 screen items: (a) 1 / 4 axes; (b) N1 ok; (c) decoding ok; (d) harm FAIL (U1 ratios ['1.075', '0.840', '1.335', '0.892'], no-label 0.265); (e) mAP floor ok, usage ok [63, 63, 57, 62]; S4 CURRENT 0.6705 -> RLA 1.0142
- unique codes K -> RAW -> final (opt_train DB): s42 CURRENT 5871 -> 5347 -> 5182, RLA 8212 -> 7149 -> 7052; s43 CURRENT 5772 -> 5304 -> 5161, RLA 8342 -> 7207 -> 7052; s44 CURRENT 5699 -> 5277 -> 5145, RLA 8210 -> 7300 -> 7120

## flickr25k_base: change = RLA minus CURRENT, same seed

| reading | s42 | s43 | s44 | 3-seed mean | seeds 43/44 in the s42 direction |
|---|---|---|---|---|---|
| mAP@R | +0.0470 | +0.0263 | +0.0060 | +0.0264 | 2 / 2 |
| U/N final DNA | +0.0938 | +0.0427 | +0.1349 | +0.0904 | 2 / 2 |
| P(collision | no shared label) (ratio) | x0.22 | x0.65 | x0.22 | -0.0001 (diff) | 2 / 2 |
| E1 primary | +0.1802 | +0.1379 | +0.1026 | +0.1402 | 2 / 2 |
| U1 primary (ratio) | x1.93 | x1.04 | x1.44 | +0.0127 (diff) | 2 / 2 |
| decoding AP primary | +0.0033 | -0.0304 | -0.0108 | -0.0126 | 0 / 2 |
| E1 slot 2 | +0.2099 | +0.1582 | +0.0214 | +0.1299 | 2 / 2 |
| U1 slot 2 (ratio) | x1.86 | x1.81 | x1.21 | +0.0419 (diff) | 2 / 2 |
| decoding AP slot 2 | +0.0086 | +0.0035 | +0.0098 | +0.0073 | 2 / 2 |
| E1 action | +0.0124 | +0.0174 | -0.0708 | -0.0137 | 1 / 2 |
| U1 action (ratio) | x1.02 | x1.14 | x0.96 | +0.0013 (diff) | 1 / 2 |
| decoding AP action | -0.0084 | +0.0053 | +0.0377 | +0.0115 | 0 / 2 |
| E1 scene | +0.0989 | +0.1304 | +0.0340 | +0.0878 | 2 / 2 |
| U1 scene (ratio) | x1.50 | x1.81 | x1.04 | +0.0123 (diff) | 2 / 2 |
| decoding AP scene | -0.0370 | +0.0077 | +0.0127 | -0.0055 | 0 / 2 |

- s42 screen items: (a) 3 / 4 axes; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.933', '1.861', '1.022', '1.500'], no-label 0.223); (e) mAP floor ok, usage ok [62, 57, 56, 62]; S4 CURRENT 0.447 -> RLA 0.6709
- s43 screen items: (a) 3 / 4 axes; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['1.038', '1.808', '1.136', '1.812'], no-label 0.647); (e) mAP floor ok, usage ok [64, 58, 52, 62]; S4 CURRENT 0.4434 -> RLA 0.6937
- s44 screen items: (a) 1 / 4 axes; (b) N1 FAIL; (c) decoding ok; (d) harm FAIL (U1 ratios ['1.441', '1.206', '0.957', '1.037'], no-label 0.222); (e) mAP floor ok, usage ok [59, 57, 55, 59]; S4 CURRENT 0.5505 -> RLA 0.5531
- unique codes K -> RAW -> final (opt_train DB): s42 CURRENT 2850 -> 2509 -> 2414, RLA 3609 -> 2915 -> 2836; s43 CURRENT 2994 -> 2661 -> 2617, RLA 3697 -> 2960 -> 2809; s44 CURRENT 2892 -> 2582 -> 2527, RLA 3727 -> 3243 -> 3134
