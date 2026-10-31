# Addendum CB2 — SG / P / SGP on all three datasets (seed-paired vs each v6 base; deployed codes, codon level)

own Δ% = mean relative change of the axis's own-slot lift (all pairs); S4 BIOG = on the adopted global-first DNA. n = 3, descriptive, no test.

## coco (anchor recipe − .008 = 0.6276)

| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| SG V6c1fK64apG0PSAe15LA02 | +21.1 / +8.0 / +26.9 / -4.6 | +21.4 / +9.9 / +1.8 / -0.6 | +0.033 / +0.024 | +0.0262 (0.6332) | -0.007 | -0.030 | +0.016 | +0.223 | ✓ | PROMISING |
| P V6c1fK64apG0PSKN | +21.7 / +49.9 / +19.7 / +0.3 | +16.9 / +45.7 / +11.8 / +4.4 | +0.032 / +0.019 | +0.0173 (0.6243) | -0.030 | +0.046 | +0.001 | +0.008 | ✗ | PROMISING |
| SGP V6c1fK64apG0PSAe15LA02KN | +16.6 / +2.9 / +29.1 / -13.1 | +19.7 / +1.8 / +4.8 / -11.3 | +0.023 / +0.024 | +0.0275 (0.6345) | -0.025 | -0.019 | +0.010 | +0.223 | ✓ | not promising |

## nus (anchor recipe − .008 = 0.7175)

| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| SG V6fK64apG0PSAe15LA02 | +22.6 / -14.0 / -27.4 / -6.8 | +36.1 / -16.2 / -30.1 / -7.5 | -0.062 / -0.093 | +0.0085 (0.7107) | -0.032 | +0.036 | +0.004 | +0.182 | ✗ | not promising |
| P V6fK64apG0PSKN | +12.7 / -5.7 / -15.7 / -6.6 | +24.1 / -6.6 / -18.4 / -8.6 | -0.046 / -0.062 | +0.0008 (0.7031) | -0.027 | +0.030 | -0.000 | +0.009 | ✗ | not promising |
| SGP V6fK64apG0PSAe15LA02KN | +19.8 / -9.9 / -25.2 / -15.0 | +26.2 / -12.7 / -32.9 / -17.5 | -0.124 / -0.132 | +0.0098 (0.7120) | -0.034 | +0.039 | +0.005 | +0.182 | ✗ | not promising |

## flickr25k (anchor recipe − .008 = 0.7399)

| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| SG V6fK64apG0PSAe15LA02 | +11.3 / +0.0 / -13.8 / +9.3 | +15.1 / -2.0 / -18.8 / +10.5 | -0.000 / +0.016 | +0.0029 (0.7508) | +0.037 | -0.066 | +0.004 | +0.199 | ✓ | not promising |
| P V6fK64apG0PSKN | -0.9 / +1.4 / +4.4 / -8.0 | -0.5 / -0.2 / +6.1 / -8.8 | -0.048 / -0.044 | +0.0001 (0.7480) | -0.006 | +0.015 | +0.005 | +0.004 | ✓ | not promising |
| SGP V6fK64apG0PSAe15LA02KN | +13.5 / -6.2 / -3.8 / +12.7 | +16.9 / -7.2 / -7.3 / +13.4 | +0.050 / +0.072 | +0.0095 (0.7575) | +0.023 | -0.065 | -0.001 | +0.199 | ✓ | not promising |

Reading (pre-registered): NO arm is promising on all three datasets
