# Addendum LAM — loss-weight grid on the v6 base of each dataset (seed-paired vs that base; deployed codes, codon level)

own Δ% = mean relative change of the axis's own-slot lift (all pairs); S4 BIOG = on the adopted global-first DNA. n = 3, descriptive, no test.

## coco (anchor recipe − .008 = 0.6276)

| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| T05W05 V6c1fK64apG0PSLT05W05 | +4.5 / +22.1 / +11.4 / -1.2 | +3.3 / +5.1 / +1.1 / +1.0 | -0.045 / -0.049 | +0.0060 (0.6130) | -0.073 | +0.057 | -0.010 | +0.008 | ✗ | not promising |
| T05W15 V6c1fK64apG0PSLT05W15 | -0.0 / +17.5 / +6.8 / -9.7 | -6.8 / +9.8 / -9.6 / -10.9 | -0.153 / -0.156 | +0.0094 (0.6164) | -0.108 | +0.088 | -0.011 | -0.017 | ✗ | not promising |
| T10W15 V6c1fK64apG0PSLT10W15 | +15.3 / +32.9 / +15.3 / +1.7 | +14.9 / +26.8 / +11.6 / +3.4 | +0.003 / +0.008 | +0.0179 (0.6248) | -0.036 | +0.031 | +0.006 | -0.008 | ✗ | PROMISING |

## nus (anchor recipe − .008 = 0.7175)

| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| T05W05 V6fK64apG0PSLT05W05 | +7.7 / -13.5 / -34.5 / -0.4 | +17.9 / -11.2 / -37.5 / -1.3 | -0.065 / -0.071 | -0.0032 (0.6990) | -0.014 | -0.003 | -0.009 | -0.010 | ✗ | not promising |
| T10W05 V6fK64apG0PSLT10W05 | +23.5 / -11.7 / -7.6 / +12.0 | +40.7 / -10.7 / +2.4 / +16.0 | +0.063 / +0.074 | +0.0043 (0.7065) | +0.019 | -0.060 | +0.007 | -0.004 | ✗ | not promising |
| T10W15 V6fK64apG0PSLT10W15 | +13.4 / +0.2 / -32.8 / +13.0 | +24.0 / +0.6 / -28.7 / +13.2 | +0.016 / +0.003 | -0.0046 (0.6976) | +0.034 | -0.053 | +0.007 | -0.002 | ✗ | not promising |

## flickr25k (anchor recipe − .008 = 0.7399)

| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| T05W05 V6fK64apG0PSLT05W05 | -9.0 / +0.6 / -5.1 / -6.6 | -9.8 / -0.9 / -4.2 / -7.5 | -0.054 / -0.027 | -0.0135 (0.7344) | +0.024 | -0.009 | -0.006 | -0.006 | ✗ | not promising |
| T10W05 V6fK64apG0PSLT10W05 | -7.2 / +16.8 / +4.3 / -0.3 | -7.2 / +15.8 / +8.4 / +1.9 | +0.037 / +0.055 | +0.0013 (0.7492) | +0.070 | -0.051 | +0.004 | -0.021 | ✓ | not promising |
| T10W15 V6fK64apG0PSLT10W15 | +1.3 / +11.5 / +6.8 / -28.8 | +2.3 / +11.5 / +8.6 / -27.0 | -0.001 / -0.003 | -0.0085 (0.7394) | +0.042 | -0.050 | +0.013 | -0.022 | ✗ | not promising |

Base grid points: coco T10W05, nus T05W15, flickr25k T05W15.
Screen only: 'promising' mixes RAW own lift, RAW val mAP@R and RAW unique with S4 on the global-first DNA; a surviving grid point is a screen
pass, not a final pass. Survivors alone get the same-output global-first evaluation (retrieval, diversity, decoding, near-codon). No grid extension.
Reading (pre-registered): NO grid point is the base or promising on all three datasets — keep each dataset's base weights
