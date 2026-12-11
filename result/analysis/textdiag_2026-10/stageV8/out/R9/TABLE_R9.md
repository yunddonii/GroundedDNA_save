# Stage V8 R9 — CPD (CURRENT + Plan Detach), the user's new default control, seed 42, beside CURRENT seed 42

PREREGISTRATION_R9_CPD.md (+ AMEND1). Final global-first DNA, existing scorers, validation rows only; one seed; a before / after measurement, not a test. The reference screen is printed but is not an adoption gate in this round (adopting Plan Detach as the default is the user's decision). CURRENT's 42-44 range is an aid for reading, not CPD's variance.

**Reference screen (unchanged PREREGISTRATION_U2 rule, against CURRENT seed 42): FAIL** — item (a) met on 0 / 3 datasets.

## Per dataset

| reading | COCO CURRENT → CPD (change; CURRENT 42-44 range) | NUS CURRENT → CPD (change; CURRENT 42-44 range) | Flickr CURRENT → CPD (change; CURRENT 42-44 range) |
|---|---|---|---|
| mAP@R | 0.6260 → 0.6171 (-0.0089; 0.607–0.626) | 0.6929 → 0.7012 (+0.0083; 0.692–0.694) | 0.7425 → 0.7482 (+0.0057; 0.732–0.742) |
| U/N final DNA | 0.464 → 0.422 (-0.042; 0.451–0.464) | 0.548 → 0.509 (-0.040; 0.544–0.548) | 0.536 → 0.562 (+0.026; 0.536–0.582) |
| unique K → RAW → final | 4594 → 4233 → 4173  ⇒  4174 → 3884 → 3799 | 5871 → 5347 → 5182  ⇒  5441 → 4932 → 4806 | 2850 → 2509 → 2414  ⇒  2902 → 2622 → 2529 |
| P(collision, no shared label), ratio | ×1.37 | ×1.29 | ×1.11 |
| Mean Slot Specificity (S4) | 0.594 → 0.429 (-0.164; 0.496–0.600) | 0.700 → 0.676 (-0.024; 0.670–0.796) | 0.447 → 0.347 (-0.100; 0.443–0.550) |
| mean decoding AP, own slot (4 axes) | 0.594 → 0.596 (+0.002) | 0.582 → 0.585 (+0.003) | 0.541 → 0.538 (-0.004) |
| mean decoding AP, other slots | 0.503 → 0.504 (+0.001) | 0.489 → 0.499 (+0.010) | 0.478 → 0.478 (-0.000) |
| own-slot advantage (mean) | +0.092 → +0.093 (+0.001) | +0.094 → +0.086 (-0.008) | +0.063 → +0.060 (-0.004) |
| slot AMI, DB (pairs defined) | 0.501 → 0.561 (6 / 6 of 6) | 0.480 → 0.524 (6 / 6 of 6) | 0.528 → 0.534 (6 / 6 of 6) |
| slot AMI, validation rows | 0.407 → 0.454 (6 / 6 of 6) | 0.396 → 0.431 (6 / 6 of 6) | 0.444 → 0.469 (6 / 6 of 6) |
| slots per patch, validation pass (final epoch) | 2.889 → 2.781 | 1.929 → 1.888 | 3.185 → 2.920 |
| pre-mask teacher / student agreement, training (final epoch) | 0.445 → 0.479 | 0.517 → 0.564 | 0.440 → 0.489 |
| screen items | (a) E1 up on 1 / 4; (b) N1 ok; (c) decoding FAIL; (d) harm FAIL; (e) floors ok | (a) E1 up on 0 / 4; (b) N1 ok; (c) decoding ok; (d) harm FAIL; (e) floors ok | (a) E1 up on 0 / 4; (b) N1 FAIL; (c) decoding ok; (d) harm FAIL; (e) floors ok |

## Per dataset × axis (CPD − CURRENT seed 42; U1 as a ratio)

| dataset | axis | E1 | precision | U1 ratio | decoding AP own | decoding AP other slots | own-slot advantage |
|---|---|---|---|---|---|---|---|
| COCO | primary | +0.023 | -0.005 | ×1.14 | +0.011 | +0.008 | +0.003 |
| COCO | slot 2 | -0.102 | -0.017 | ×0.62 | -0.001 | -0.021 | +0.019 |
| COCO | action | -0.036 | +0.011 | ×0.72 | -0.036 | -0.001 | -0.035 |
| COCO | scene | -0.018 | +0.058 | ×0.71 | +0.034 | +0.017 | +0.017 |
| NUS | primary | -0.036 | +0.003 | ×0.81 | +0.007 | -0.002 | +0.009 |
| NUS | slot 2 | -0.006 | -0.023 | ×1.06 | -0.010 | +0.015 | -0.025 |
| NUS | action | +0.026 | -0.016 | ×1.18 | +0.004 | +0.019 | -0.014 |
| NUS | scene | +0.002 | +0.035 | ×0.86 | +0.011 | +0.010 | +0.000 |
| Flickr | primary | -0.050 | -0.035 | ×0.96 | +0.006 | -0.003 | +0.008 |
| Flickr | slot 2 | -0.050 | +0.002 | ×0.67 | -0.004 | -0.007 | +0.004 |
| Flickr | action | -0.043 | +0.004 | ×0.74 | -0.002 | +0.001 | -0.003 |
| Flickr | scene | +0.007 | -0.008 | ×1.15 | -0.016 | +0.007 | -0.023 |

## Counts (descriptive)

- COCO: E1 up on 1 / 4 axes, precision up on 2 / 4 axes.
- NUS: E1 up on 2 / 4 axes, precision up on 2 / 4 axes.
- Flickr: E1 up on 1 / 4 axes, precision up on 2 / 4 axes.

## Limits

- One seed, validation rows, descriptive. CURRENT's seed range is not CPD's variance; the differences are not shown to reproduce.
- On NUS the CURRENT seed-42 action E1 (.387) is the top of CURRENT's seed range (.249–.387).
- Per-axis Slot Specificity is not produced by this chain; only the mean (S4) is reported.
- The 2026-10-29 Plan Detach results were on the v6 base (COCO without T10W15) with three seeds; they are not this recipe and are not merged with this table.
- Adoption of Plan Detach as the default is the user's decision; this table states what the default changes on the present recipe at seed 42.

