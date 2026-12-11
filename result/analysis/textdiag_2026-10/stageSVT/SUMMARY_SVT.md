# SVT — soft visual target without Plan Detach (SV) and CURRENT with the local dynamic temperature off (NDT), vs CURRENT (seed 42 screen)

SV = CURRENT + --cibhash_local_target axis_soft --cibhash_local_target_tau 0.1. NDT = CURRENT without --cibhash_dynamic_tau. Slot 0 is static in every arm (skip_global), so SV and NDT have the same temperature on every slot and differ only in the local target.
SVPD = SV + Plan Detach, PD = CURRENT + Plan Detach: stored in stagePDS, not rescored; PD exists on NUS and Flickr only. Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0.

## coco_T10W15

| reading | CURRENT | SVPD | SV | NDT |
|---|---|---|---|---|
| mAP@R | 0.6260 | 0.5877 | 0.5745 | 0.6061 |
| U/N BIOG | 0.4637 | 0.5117 | 0.5389 | 0.4567 |
| U/N tuple | 0.5104 | 0.6212 | 0.6272 | 0.5106 |
| pair | 1.466e-03 | 1.067e-03 | 1.144e-03 | 1.390e-03 |
| S4 | 0.5936 | 0.4925 | 0.4215 | 0.4948 |
| P(collision given no shared label) | 9.936e-05 | 7.493e-05 | 6.784e-05 | 8.884e-05 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 4.616 / 4.004 / 2.871 / 6.068 | 5.976 / 2.892 / 3.404 / 4.830 | 4.497 / 3.135 / 3.045 / 4.258 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.526 / 0.640 / 0.570 / 0.591 | 0.537 / 0.623 / 0.541 / 0.590 | 0.548 / 0.647 / 0.582 / 0.580 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.071 / 0.028 / 0.022 / 0.133 | 0.051 / 0.021 / 0.018 / 0.133 | 0.072 / 0.025 / 0.038 / 0.149 |

**SV vs CURRENT.** mAP -0.0515; U/N +0.0752; pair -22.0%; P(collision given no shared label) 9.936e-05 -> 6.784e-05 (-31.7%); largest bucket 105 -> 110; S4 -0.1721; own rel -2.9% / -42.6% / -8.2% / -6.9%; AP -0.0191 / -0.0355 / -0.0389 / +0.0060; near rel -33.6% / -41.9% / -43.2% / -0.4%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**NDT vs CURRENT.** mAP -0.0199; U/N -0.0070; pair -5.2%; P(collision given no shared label) 9.936e-05 -> 8.884e-05 (-10.6%); largest bucket 105 -> 109; S4 -0.0988; own rel -26.9% / -37.7% / -17.9% / -17.9%; AP -0.0078 / -0.0109 / +0.0026 / -0.0043; near rel -6.2% / -31.0% / +19.3% / +11.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible.

**SV − NDT (the target step: same temperature, instance -> soft target).** mAP -0.0316; U/N +0.0822; pair -17.7%; P(collision given no shared label) -23.6%; S4 -0.0733; own rel +32.9% / -7.8% / +11.8% / +13.4%; AP -0.0114 / -0.0246 / -0.0415 / +0.0103; near rel -29.2% / -15.8% / -52.4% / -10.8%.

**Separating reading (pre-registered, descriptive).** Share of SV's drop that NDT alone gives: pair 0.24 (target step gives the larger part); P(collision given no shared label) 0.33 (target step gives the larger part).

**SVPD − SV (adding Plan Detach to the soft visual target).** mAP +0.0131; U/N -0.0272; pair -6.7%; P(collision given no shared label) +10.4%; S4 +0.0710; own rel -22.8% / +38.5% / -15.7% / +25.6%; AP -0.0110 / +0.0173 / +0.0293 / +0.0013; near rel +40.5% / +36.8% / +19.7% / -0.3%.

Trainer final mAP@R before bio projection: CURRENT 0.6386; SVPD 0.6011; SV 0.5929; NDT 0.6193.

## nus_base

| reading | CURRENT | PD | SVPD | SV | NDT |
|---|---|---|---|---|---|
| mAP@R | 0.6929 | 0.7012 | 0.6729 | 0.6653 | 0.6740 |
| U/N BIOG | 0.5484 | 0.5086 | 0.7022 | 0.7097 | 0.5185 |
| U/N tuple | 0.6213 | 0.5758 | 0.8493 | 0.8361 | 0.5768 |
| pair | 1.335e-03 | 1.393e-03 | 6.542e-04 | 3.616e-04 | 1.327e-03 |
| S4 | 0.7002 | 0.6759 | 0.8963 | 0.8141 | 0.5095 |
| P(collision given no shared label) | 1.993e-04 | 2.575e-04 | 8.368e-05 | 4.036e-05 | 2.449e-04 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 6.558 / 3.148 / 7.340 / 5.634 | 7.010 / 3.542 / 6.280 / 6.791 | 6.013 / 3.443 / 5.864 / 5.621 | 5.913 / 2.740 / 4.402 / 5.746 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.432 / 0.737 / 0.647 / 0.524 | 0.433 / 0.777 / 0.633 / 0.534 | 0.417 / 0.781 / 0.632 / 0.513 | 0.406 / 0.722 / 0.621 / 0.517 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.059 / 0.220 / 0.030 / 0.129 | 0.047 / 0.285 / 0.027 / 0.122 | 0.050 / 0.232 / 0.038 / 0.109 | 0.051 / 0.214 / 0.045 / 0.120 |

**SV vs CURRENT.** mAP -0.0275; U/N +0.1614; pair -72.9%; P(collision given no shared label) 1.993e-04 -> 4.036e-05 (-79.7%); largest bucket 212 -> 63; S4 +0.1139; own rel -6.7% / +4.1% / -26.5% / +10.8%; AP -0.0077 / +0.0337 / -0.0111 / -0.0001; near rel -0.6% / -7.7% / +45.0% / -25.1%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**NDT vs CURRENT.** mAP -0.0188; U/N -0.0298; pair -0.6%; P(collision given no shared label) 1.993e-04 -> 2.449e-04 (+22.9%); largest bucket 212 -> 95; S4 -0.1907; own rel -8.2% / -17.2% / -44.8% / +13.3%; AP -0.0193 / -0.0257 / -0.0214 / +0.0032; near rel +0.8% / -14.7% / +70.9% / -17.7%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✓ -> not advance-eligible.

**SV − NDT (the target step: same temperature, instance -> soft target).** mAP -0.0087; U/N +0.1912; pair -72.8%; P(collision given no shared label) -83.5%; S4 +0.3046; own rel +1.7% / +25.7% / +33.2% / -2.2%; AP +0.0116 / +0.0594 / +0.0103 / -0.0033; near rel -1.4% / +8.2% / -15.2% / -8.9%.

**Separating reading (pre-registered, descriptive).** Share of SV's drop that NDT alone gives: pair 0.01 (target step gives the larger part); P(collision given no shared label) -0.29 (static temperature alone does not lower it).

**SVPD − SV (adding Plan Detach to the soft visual target).** mAP +0.0075; U/N -0.0075; pair +80.9%; P(collision given no shared label) +107.3%; S4 +0.0822; own rel +16.6% / +2.9% / +7.1% / +20.8%; AP +0.0154 / -0.0039 / +0.0015 / +0.0205; near rel -6.9% / +23.1% / -28.8% / +12.3%.

**PD vs CURRENT (stored).** mAP +0.0083; U/N -0.0398; pair +4.4%; P(collision given no shared label) +29.2%; S4 -0.0243.

Trainer final mAP@R before bio projection: CURRENT 0.7010; SVPD 0.6890; SV 0.6797; NDT 0.6895.

## flickr25k_base

| reading | CURRENT | PD | SVPD | SV | NDT |
|---|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7482 | 0.7442 | 0.7161 | 0.7295 |
| U/N BIOG | 0.5364 | 0.5620 | 0.6556 | 0.6700 | 0.5618 |
| U/N tuple | 0.6333 | 0.6449 | 0.8027 | 0.8267 | 0.6418 |
| pair | 1.959e-03 | 1.920e-03 | 7.902e-04 | 7.664e-04 | 1.754e-03 |
| S4 | 0.4470 | 0.3474 | 0.3842 | 0.3362 | 0.4720 |
| P(collision given no shared label) | 1.503e-04 | 1.671e-04 | 4.888e-05 | 5.577e-05 | 1.540e-04 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 4.720 / 2.285 / 4.769 / 3.316 | 4.906 / 2.902 / 2.757 / 2.608 | 4.829 / 3.009 / 3.958 / 1.255 | 5.094 / 2.648 / 5.006 / 3.543 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.414 / 0.676 / 0.533 / 0.527 | 0.367 / 0.730 / 0.524 / 0.537 | 0.365 / 0.713 / 0.505 / 0.537 | 0.414 / 0.685 / 0.537 / 0.528 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.057 / 0.146 / 0.027 / 0.072 | 0.062 / 0.168 / 0.020 / 0.081 | 0.059 / 0.116 / 0.024 / 0.086 | 0.043 / 0.127 / 0.033 / 0.055 |

**SV vs CURRENT.** mAP -0.0264; U/N +0.1336; pair -60.9%; P(collision given no shared label) 1.503e-04 -> 5.577e-05 (-62.9%); largest bucket 72 -> 57; S4 -0.1108; own rel -18.8% / +33.3% / -12.8% / -64.3%; AP -0.0439 / +0.0328 / -0.0296 / -0.0055; near rel +12.5% / -9.5% / -23.8% / +40.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**NDT vs CURRENT.** mAP -0.0130; U/N +0.0253; pair -10.4%; P(collision given no shared label) 1.503e-04 -> 1.540e-04 (+2.4%); largest bucket 72 -> 80; S4 +0.0250; own rel -14.3% / +17.3% / +10.3% / +0.8%; AP +0.0050 / +0.0046 / +0.0028 / -0.0152; near rel -17.2% / -0.5% / +5.2% / -9.4%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**SV − NDT (the target step: same temperature, instance -> soft target).** mAP -0.0134; U/N +0.1082; pair -56.3%; P(collision given no shared label) -63.8%; S4 -0.1358; own rel -5.2% / +13.6% / -20.9% / -64.6%; AP -0.0490 / +0.0282 / -0.0323 / +0.0098; near rel +35.9% / -9.1% / -27.6% / +55.5%.

**Separating reading (pre-registered, descriptive).** Share of SV's drop that NDT alone gives: pair 0.17 (target step gives the larger part); P(collision given no shared label) -0.04 (static temperature alone does not lower it).

**SVPD − SV (adding Plan Detach to the soft visual target).** mAP +0.0282; U/N -0.0144; pair +3.1%; P(collision given no shared label) -12.4%; S4 +0.0480; own rel +1.6% / -3.6% / -30.3% / +107.8%; AP +0.0028 / +0.0172 / +0.0187 / +0.0001; near rel +4.4% / +45.5% / -13.2% / -6.4%.

**PD vs CURRENT (stored).** mAP +0.0057; U/N +0.0256; pair -2.0%; P(collision given no shared label) +11.2%; S4 -0.0996.

Trainer final mAP@R before bio projection: CURRENT 0.7538; SVPD 0.7487; SV 0.7303; NDT 0.7373.

Seed-42 screen: SV 0 / 3 pass, advance-eligible 0 / 3; NDT 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the hypotheses, soft labels in general, or other soft-target temperatures. The differences are one seed, not interaction tests, and run-to-run noise is not measured. The soft target shares vocabulary with S4, own and AP, so mAP and P(collision given no shared label) are the readings that do not depend on it. Train-Deploy Agreement, Slot Similarity and Slot CLIPScore are not scored here. Nothing starts automatically from this result.
