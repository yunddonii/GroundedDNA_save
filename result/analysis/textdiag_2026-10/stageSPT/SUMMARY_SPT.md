# SPT — soft visual target + Plan Detach with the dynamic temperature kept on the local slots, vs CURRENT (seed 42 screen)

SPT = the SVPD command and args, with one loss branch changed by a pinned overlay: the local visual logits divide by the instance branch's tau_ij instead of static .3. Slot 0 stays static.
PD = CURRENT + Plan Detach, SVPD = soft target + Plan Detach at static temperature (stagePDS); SV = soft target, NDT = CURRENT at static temperature (stageSVT): stored, not rescored; PD exists on NUS and Flickr only. Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0.

## coco_T10W15

| reading | CURRENT | SVPD | SV | NDT | SPT |
|---|---|---|---|---|---|
| mAP@R | 0.6260 | 0.5877 | 0.5745 | 0.6061 | 0.6139 |
| U/N BIOG | 0.4637 | 0.5117 | 0.5389 | 0.4567 | 0.5096 |
| U/N tuple | 0.5104 | 0.6212 | 0.6272 | 0.5106 | 0.6017 |
| pair | 1.466e-03 | 1.067e-03 | 1.144e-03 | 1.390e-03 | 1.370e-03 |
| S4 | 0.5936 | 0.4925 | 0.4215 | 0.4948 | 0.4438 |
| P(collision given no shared label) | 9.936e-05 | 7.493e-05 | 6.784e-05 | 8.884e-05 | 7.649e-05 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 4.616 / 4.004 / 2.871 / 6.068 | 5.976 / 2.892 / 3.404 / 4.830 | 4.497 / 3.135 / 3.045 / 4.258 | 5.399 / 3.403 / 4.480 / 6.512 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.526 / 0.640 / 0.570 / 0.591 | 0.537 / 0.623 / 0.541 / 0.590 | 0.548 / 0.647 / 0.582 / 0.580 | 0.532 / 0.647 / 0.562 / 0.615 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.071 / 0.028 / 0.022 / 0.133 | 0.051 / 0.021 / 0.018 / 0.133 | 0.072 / 0.025 / 0.038 / 0.149 | 0.077 / 0.044 / 0.026 / 0.167 |

**SPT vs CURRENT.** mAP -0.0121; U/N +0.0459; pair -6.6%; P(collision given no shared label) 9.936e-05 -> 7.649e-05 (-23.0%); largest bucket 105 -> 109; S4 -0.1498; own rel -12.3% / -32.4% / +20.8% / +25.5%; AP -0.0240 / -0.0112 / -0.0180 / +0.0315; near rel +0.7% / +22.4% / -18.6% / +24.6%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**SPT − SVPD (the temperature step: same target, same Plan Detach).** mAP +0.0263; U/N -0.0021; pair +28.4%; P(collision given no shared label) +2.1%; S4 -0.0487; own rel +17.0% / -15.0% / +56.0% / +7.3%; AP +0.0061 / +0.0070 / -0.0084 / +0.0242; near rel +7.9% / +53.9% / +19.7% / +25.5%.

**Readings (pre-registered, descriptive).** Recovered from SVPD's shortfall: mAP 0.68; S4 -0.48. Kept from SVPD's collision drop: pair 0.24; P(collision given no shared label) 0.94.

Trainer final mAP@R before bio projection: CURRENT 0.6386; SVPD 0.6011; SPT 0.6298.

## nus_base

| reading | CURRENT | PD | SVPD | SV | NDT | SPT |
|---|---|---|---|---|---|---|
| mAP@R | 0.6929 | 0.7012 | 0.6729 | 0.6653 | 0.6740 | 0.6753 |
| U/N BIOG | 0.5484 | 0.5086 | 0.7022 | 0.7097 | 0.5185 | 0.7238 |
| U/N tuple | 0.6213 | 0.5758 | 0.8493 | 0.8361 | 0.5768 | 0.8584 |
| pair | 1.335e-03 | 1.393e-03 | 6.542e-04 | 3.616e-04 | 1.327e-03 | 5.722e-04 |
| S4 | 0.7002 | 0.6759 | 0.8963 | 0.8141 | 0.5095 | 0.8214 |
| P(collision given no shared label) | 1.993e-04 | 2.575e-04 | 8.368e-05 | 4.036e-05 | 2.449e-04 | 6.766e-05 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 6.558 / 3.148 / 7.340 / 5.634 | 7.010 / 3.542 / 6.280 / 6.791 | 6.013 / 3.443 / 5.864 / 5.621 | 5.913 / 2.740 / 4.402 / 5.746 | 7.067 / 3.735 / 6.415 / 5.682 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.432 / 0.737 / 0.647 / 0.524 | 0.433 / 0.777 / 0.633 / 0.534 | 0.417 / 0.781 / 0.632 / 0.513 | 0.406 / 0.722 / 0.621 / 0.517 | 0.426 / 0.783 / 0.632 / 0.536 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.059 / 0.220 / 0.030 / 0.129 | 0.047 / 0.285 / 0.027 / 0.122 | 0.050 / 0.232 / 0.038 / 0.109 | 0.051 / 0.214 / 0.045 / 0.120 | 0.043 / 0.251 / 0.022 / 0.139 |

**SPT vs CURRENT.** mAP -0.0175; U/N +0.1754; pair -57.1%; P(collision given no shared label) 1.993e-04 -> 6.766e-05 (-66.1%); largest bucket 212 -> 158; S4 +0.1212; own rel +9.7% / +12.9% / -19.6% / +12.0%; AP +0.0012 / +0.0357 / -0.0112 / +0.0227; near rel -14.9% / -0.0% / -16.4% / -4.5%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**SPT − SVPD (the temperature step: same target, same Plan Detach).** mAP +0.0024; U/N +0.0216; pair -12.5%; P(collision given no shared label) -19.1%; S4 -0.0749; own rel +0.8% / +5.4% / +2.1% / -16.3%; AP -0.0065 / +0.0058 / -0.0016 / +0.0023; near rel -8.0% / -12.0% / -18.9% / +13.6%.

**Readings (pre-registered, descriptive).** Recovered from SVPD's shortfall: mAP 0.12; S4 undefined (SVPD not below CURRENT). Kept from SVPD's collision drop: pair 1.12; P(collision given no shared label) 1.14.

**SPT − PD (the target step at the same dynamic temperature, both with Plan Detach).** mAP -0.0259; U/N +0.2152; pair -58.9%; P(collision given no shared label) -73.7%; S4 +0.1455; own rel +7.8% / +18.6% / -12.6% / +0.9%; AP -0.0059 / +0.0459 / -0.0155 / +0.0120; near rel -26.6% / +13.9% / -26.6% / +7.8%.

Trainer final mAP@R before bio projection: CURRENT 0.7010; SVPD 0.6890; SPT 0.6890.

## flickr25k_base

| reading | CURRENT | PD | SVPD | SV | NDT | SPT |
|---|---|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7482 | 0.7442 | 0.7161 | 0.7295 | 0.7269 |
| U/N BIOG | 0.5364 | 0.5620 | 0.6556 | 0.6700 | 0.5618 | 0.6769 |
| U/N tuple | 0.6333 | 0.6449 | 0.8027 | 0.8267 | 0.6418 | 0.8160 |
| pair | 1.959e-03 | 1.920e-03 | 7.902e-04 | 7.664e-04 | 1.754e-03 | 7.899e-04 |
| S4 | 0.4470 | 0.3474 | 0.3842 | 0.3362 | 0.4720 | 0.3800 |
| P(collision given no shared label) | 1.503e-04 | 1.671e-04 | 4.888e-05 | 5.577e-05 | 1.540e-04 | 4.651e-05 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 4.720 / 2.285 / 4.769 / 3.316 | 4.906 / 2.902 / 2.757 / 2.608 | 4.829 / 3.009 / 3.958 / 1.255 | 5.094 / 2.648 / 5.006 / 3.543 | 4.949 / 3.365 / 4.256 / 1.938 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.414 / 0.676 / 0.533 / 0.527 | 0.367 / 0.730 / 0.524 / 0.537 | 0.365 / 0.713 / 0.505 / 0.537 | 0.414 / 0.685 / 0.537 / 0.528 | 0.383 / 0.743 / 0.524 / 0.525 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.057 / 0.146 / 0.027 / 0.072 | 0.062 / 0.168 / 0.020 / 0.081 | 0.059 / 0.116 / 0.024 / 0.086 | 0.043 / 0.127 / 0.033 / 0.055 | 0.050 / 0.159 / 0.023 / 0.076 |

**SPT vs CURRENT.** mAP -0.0156; U/N +0.1404; pair -59.7%; P(collision given no shared label) 1.503e-04 -> 4.651e-05 (-69.1%); largest bucket 72 -> 66; S4 -0.0670; own rel -16.7% / +49.1% / -6.2% / -44.8%; AP -0.0252 / +0.0632 / -0.0109 / -0.0176; near rel -4.5% / +24.5% / -25.0% / +24.2%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**SPT − SVPD (the temperature step: same target, same Plan Detach).** mAP -0.0174; U/N +0.0213; pair -0.0%; P(collision given no shared label) -4.8%; S4 -0.0042; own rel +0.9% / +16.0% / +54.4% / -25.7%; AP +0.0159 / +0.0132 / -0.0001 / -0.0122; near rel -18.6% / -5.4% / +13.4% / -5.8%.

**Readings (pre-registered, descriptive).** Recovered from SVPD's shortfall: mAP undefined (SVPD not below CURRENT); S4 -0.07. Kept from SVPD's collision drop: pair 1.00; P(collision given no shared label) 1.02.

**SPT − PD (the target step at the same dynamic temperature, both with Plan Detach).** mAP -0.0214; U/N +0.1149; pair -58.9%; P(collision given no shared label) -72.2%; S4 +0.0326; own rel +4.9% / +47.3% / -10.8% / -41.6%; AP -0.0308 / +0.0668 / -0.0093 / -0.0015; near rel -11.3% / +9.1% / -14.6% / +5.4%.

Trainer final mAP@R before bio projection: CURRENT 0.7538; SVPD 0.7487; SPT 0.7385.

Seed-42 screen: SPT 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the hypotheses, soft labels in general, or other temperatures. The differences are one seed, not interaction tests, and run-to-run noise is not measured. The soft target shares vocabulary with S4, own and AP, so mAP and P(collision given no shared label) are the readings that do not depend on it. Train-Deploy Agreement, Slot Similarity and Slot CLIPScore are not scored here. Nothing starts automatically from this result.
