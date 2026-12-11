# Stage V7 U2 v4 — U2ST seed-42 screen run without the usage entry gate (PREREGISTRATION_U2.md + _V3.md + _V4.md)

Arms: U2T = U2ST, U2TP = U2STP (both with --u2_sphere_local). v4: the usage entry gate was removed by the user (2026-11-16) after its v3 result was known (U2ST Flickr smoke end 7 / 12 / 6 / 14 of 64 used; a post-hoc change of the entry rule). U2ST (U2T) was run directly; U2STP (U2TP) was NOT RUN (the caption-cluster target is on hold by the same user decision).
Final global-first BIOG, existing scorers (CURRENT re-scored in this run). Rows per reading: E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; U/N, pair and no-label collisions = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed; a screen, not adoption; no test.
Verdicts below are the PREREGISTRATION_U2 screen rules. They are NOT the original r2 contribution criteria (U1 here is empty-inclusive, decoding is AP + support coverage, harm items with < 50 reference pairs are untestable, not passed). Index usage is a floor, not a contribution.

## Positive controls

- [PASS] decoding coco_T10W15 s42 = stored hash-0 file
- [PASS] decoding nus_base s42 = stored hash-0 file
- [PASS] decoding flickr25k_base s42 = stored hash-0 file
- [PASS] decoding coco_T10W15 s43 = stored hash-0 file
- [PASS] decoding coco_T10W15 s44 = stored hash-0 file
- [PASS] decoding nus_base s43 = stored hash-0 file
- [PASS] decoding nus_base s44 = stored hash-0 file
- [PASS] decoding flickr25k_base s43 = stored hash-0 file
- [PASS] decoding flickr25k_base s44 = stored hash-0 file
- [PASS] near coco s42 = stored curnear
- [PASS] near coco s43 = stored curnear
- [PASS] near coco s44 = stored curnear
- [PASS] coco_T10W15 s42 printed values (mAP .4f, U/N .3f, pair / no-label 3 s.f.)
- [PASS] nus_base s42 printed values (mAP .4f, U/N .3f, pair / no-label 3 s.f.)
- [PASS] flickr25k_base s42 printed values (mAP .4f, U/N .3f, pair / no-label 3 s.f.)

## coco_T10W15

Delta_gain (max(.02, CURRENT 42-44 range)) E1 ['0.0200', '0.0559', '0.0478', '0.0321'], N1 ['0.0419', '0.0943', '0.0288', '0.0444'], AP ['0.0200', '0.0200', '0.0200', '0.0342']

| reading | CURRENT s42 | U2T (U2ST) | U2TP (U2STP) | CURRENT range 42-44 |
|---|---|---|---|---|
| mAP@R | 0.6260 | 0.4950 | not run | 0.6074 – 0.6260 |
| U/N | 0.4637 | 0.0660 | not run | 0.4509 – 0.4637 |
| pair collision | 1.466e-03 | 1.039e-02 | not run | 1.466e-03 – 1.760e-03 |
| P(collision | no shared label) | 9.936e-05 | 2.902e-03 | not run | 7.878e-05 – 1.493e-04 |
| S4 (reported) | 0.5936 | -0.0072 | not run | 0.4964 – 0.6004 |
| E1 primary | 0.2036 | 0.5056 | not run | 0.1997 – 0.2036 |
| N1 primary | 0.4846 | 0.5258 | not run | 0.4426 – 0.4846 |
| U1 primary | 2.589e-02 | 4.866e-01 | not run | 2.589e-02 – 3.101e-02 |
| decoding AP primary | 0.5558 | 0.2834 | not run | 0.5558 – 0.5707 |
| decoding coverage primary | 1.0000 | 1.0000 | not run | 1.0000 – 1.0000 |
| E1 slot 2 | 0.2146 | 0.7313 | not run | 0.1587 – 0.2146 |
| N1 slot 2 | 0.4193 | 0.8154 | not run | 0.3250 – 0.4193 |
| U1 slot 2 | 3.851e-02 | 6.730e-01 | not run | 3.499e-02 – 3.851e-02 |
| decoding AP slot 2 | 0.6580 | 0.4671 | not run | 0.6580 – 0.6688 |
| decoding coverage slot 2 | 0.9990 | 0.9990 | not run | 0.9990 – 1.0000 |
| E1 action | 0.2666 | 0.7423 | not run | 0.2666 – 0.3144 |
| N1 action | 0.5311 | 0.8630 | not run | 0.5097 – 0.5384 |
| U1 action | 6.875e-02 | 7.134e-01 | not run | 5.815e-02 – 7.713e-02 |
| decoding AP action | 0.5797 | 0.3340 | not run | 0.5682 – 0.5797 |
| decoding coverage action | 1.0000 | 1.0000 | not run | 0.9980 – 1.0000 |
| E1 scene | 0.1873 | 0.6939 | not run | 0.1654 – 0.1975 |
| N1 scene | 0.4140 | 0.7132 | not run | 0.4140 – 0.4584 |
| U1 scene | 2.403e-02 | 7.029e-01 | not run | 2.011e-02 – 2.936e-02 |
| decoding AP scene | 0.5839 | 0.3065 | not run | 0.5839 – 0.6181 |
| decoding coverage scene | 0.9990 | 1.0000 | not run | 0.9980 – 0.9990 |
| usage U2T (used of 64, slots 1-4) | | 12 / 11 / 9 / 20 | | |
- U2T: (a) E1 up >= Delta_gain on 4 / 4 axes; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['18.793', '17.475', '10.377', '29.254'], no-label ratio 29.212); (e) floors FAIL

## nus_base

Delta_gain (max(.02, CURRENT 42-44 range)) E1 ['0.0853', '0.0338', '0.1376', '0.0649'], N1 ['0.0679', '0.0812', '0.0649', '0.1185'], AP ['0.0200', '0.0200', '0.0236', '0.0200']

| reading | CURRENT s42 | U2T (U2ST) | U2TP (U2STP) | CURRENT range 42-44 |
|---|---|---|---|---|
| mAP@R | 0.6929 | 0.7144 | not run | 0.6924 – 0.6937 |
| U/N | 0.5484 | 0.4289 | not run | 0.5444 – 0.5484 |
| pair collision | 1.335e-03 | 2.448e-03 | not run | 9.832e-04 – 1.335e-03 |
| P(collision | no shared label) | 1.993e-04 | 4.192e-04 | not run | 1.707e-04 – 1.993e-04 |
| S4 (reported) | 0.7002 | 0.8474 | not run | 0.6705 – 0.7964 |
| E1 primary | 0.2006 | 0.5094 | not run | 0.1696 – 0.2548 |
| N1 primary | 0.4632 | 0.6207 | not run | 0.4632 – 0.5311 |
| U1 primary | 2.674e-02 | 6.144e-02 | not run | 2.609e-02 – 2.674e-02 |
| decoding AP primary | 0.4251 | 0.4105 | not run | 0.4194 – 0.4363 |
| decoding coverage primary | 1.0000 | 0.9990 | not run | 1.0000 – 1.0000 |
| E1 slot 2 | 0.1699 | 0.3045 | not run | 0.1699 – 0.2037 |
| N1 slot 2 | 0.3733 | 0.4673 | not run | 0.3733 – 0.4545 |
| U1 slot 2 | 3.164e-02 | 5.903e-02 | not run | 3.164e-02 – 3.952e-02 |
| decoding AP slot 2 | 0.7475 | 0.7472 | not run | 0.7443 – 0.7475 |
| decoding coverage slot 2 | 1.0000 | 0.9962 | not run | 0.9990 – 1.0000 |
| E1 action | 0.3869 | 0.5223 | not run | 0.2493 – 0.3869 |
| N1 action | 0.5108 | 0.6454 | not run | 0.4460 – 0.5108 |
| U1 action | 4.005e-02 | 6.764e-02 | not run | 3.009e-02 – 4.005e-02 |
| decoding AP action | 0.6428 | 0.6075 | not run | 0.6192 – 0.6428 |
| decoding coverage action | 0.9962 | 1.0000 | not run | 0.9962 – 1.0000 |
| E1 scene | 0.1971 | 0.3889 | not run | 0.1482 – 0.2131 |
| N1 scene | 0.5258 | 0.5358 | not run | 0.4073 – 0.5258 |
| U1 scene | 2.832e-02 | 5.125e-02 | not run | 2.268e-02 – 2.832e-02 |
| decoding AP scene | 0.5134 | 0.5241 | not run | 0.5134 – 0.5216 |
| decoding coverage scene | 0.9990 | 0.9981 | not run | 0.9971 – 0.9990 |
| usage U2T (used of 64, slots 1-4) | | 17 / 22 / 14 / 22 | | |
- U2T: (a) E1 up >= Delta_gain on 3 / 4 axes; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['2.297', '1.866', '1.689', '1.810'], no-label ratio 2.103); (e) floors FAIL

## flickr25k_base

Delta_gain (max(.02, CURRENT 42-44 range)) E1 ['0.0200', '0.0383', '0.0665', '0.0488'], N1 ['0.1100', '0.0999', '0.0542', '0.0956'], AP ['0.0200', '0.0254', '0.0200', '0.0309']

| reading | CURRENT s42 | U2T (U2ST) | U2TP (U2STP) | CURRENT range 42-44 |
|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7216 | not run | 0.7323 – 0.7425 |
| U/N | 0.5364 | 0.2133 | not run | 0.5364 – 0.5816 |
| pair collision | 1.959e-03 | 7.670e-03 | not run | 1.712e-03 – 1.959e-03 |
| P(collision | no shared label) | 1.503e-04 | 8.385e-04 | not run | 1.219e-04 – 2.112e-04 |
| S4 (reported) | 0.4470 | 0.1107 | not run | 0.4434 – 0.5505 |
| E1 primary | 0.1833 | 0.4450 | not run | 0.1699 – 0.1833 |
| N1 primary | 0.4308 | 0.9804 | not run | 0.4308 – 0.5408 |
| U1 primary | 2.634e-02 | 3.670e-01 | not run | 2.634e-02 – 3.138e-02 |
| decoding AP primary | 0.4085 | 0.2804 | not run | 0.4085 – 0.4210 |
| decoding coverage primary | 1.0000 | 1.0000 | not run | 1.0000 – 1.0000 |
| E1 slot 2 | 0.1577 | 0.4128 | not run | 0.1577 – 0.1960 |
| N1 slot 2 | 0.3883 | 0.9543 | not run | 0.3883 – 0.4882 |
| U1 slot 2 | 6.130e-02 | 2.401e-01 | not run | 5.544e-02 – 7.612e-02 |
| decoding AP slot 2 | 0.6801 | 0.5867 | not run | 0.6762 – 0.7016 |
| decoding coverage slot 2 | 1.0000 | 1.0000 | not run | 0.9960 – 1.0000 |
| E1 action | 0.1982 | 0.9383 | not run | 0.1982 – 0.2647 |
| N1 action | 0.4622 | 0.9495 | not run | 0.4514 – 0.5056 |
| U1 action | 4.110e-02 | 9.071e-01 | not run | 3.736e-02 – 4.707e-02 |
| decoding AP action | 0.5346 | 0.3938 | not run | 0.5207 – 0.5346 |
| decoding coverage action | 0.9980 | 1.0000 | not run | 0.9940 – 1.0000 |
| E1 scene | 0.0996 | 0.3215 | not run | 0.0996 – 0.1484 |
| N1 scene | 0.2960 | 0.5958 | not run | 0.2960 – 0.3916 |
| U1 scene | 2.524e-02 | 1.196e-01 | not run | 2.524e-02 – 3.776e-02 |
| decoding AP scene | 0.5428 | 0.4464 | not run | 0.5119 – 0.5428 |
| decoding coverage scene | 0.9940 | 0.9980 | not run | 0.9940 – 0.9960 |
| usage U2T (used of 64, slots 1-4) | | 12 / 14 / 9 / 17 | | |
- U2T: (a) E1 up >= Delta_gain on 4 / 4 axes; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL (U1 ratios ['13.933', '3.917', '22.073', '4.740'], no-label ratio 5.579); (e) floors FAIL

## Verdict (PREREGISTRATION_U2 screen vs CURRENT, seed 42; not the original r2 contribution criteria)

- U2T: (a) met on 3 / 3 datasets; screen FAIL
- U2TP: NOT RUN (caption-cluster target on hold, user decision 2026-11-16); no cell, no reading; neither a pass nor a zero gain
- Candidate: none (the arm that was run has no verified PASS)
- Added effect U2TP - U2T: NOT ESTABLISHED (U2TP was not run); not a zero gain and not a passed control

## Reported only (v4): floor (e) split, and the screen without its final-usage part

The verdict above is the unchanged PREREGISTRATION_U2 rule, whose floor (e) includes '>= 32 of 64 codewords used on every local slot' on the final checkpoint. The lines below are reported, not a verdict.

- U2T coco_T10W15: mAP@R 0.4950 vs CURRENT 0.6260 (delta -0.1310; floor -.02 FAIL); final usage 12 / 11 / 9 / 20 of 64 (floor 32 FAIL)
- U2T nus_base: mAP@R 0.7144 vs CURRENT 0.6929 (delta +0.0216; floor -.02 ok); final usage 17 / 22 / 14 / 22 of 64 (floor 32 FAIL)
- U2T flickr25k_base: mAP@R 0.7216 vs CURRENT 0.7425 (delta -0.0209; floor -.02 FAIL); final usage 12 / 14 / 9 / 17 of 64 (floor 32 FAIL)
- U2T: screen items (a)-(d) + mAP floor, without the final-usage floor: FAIL (reported; not the pre-registered verdict, not a candidate rule)
