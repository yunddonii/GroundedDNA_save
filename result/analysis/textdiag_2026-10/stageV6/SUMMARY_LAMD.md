# Addendum LAMD — per-dataset loss-weight selection (v6 base + one weight change; seed-paired; final checkpoints)

own Δ% = mean relative change of the axis's own-slot lift; ΔS4 / decoding on the adopted global-first DNA; 'val mAP@R BIOG' = offline_mideval
through the global-first projection (the selection input); 'Δ val mAP@R log' = the trainer's RAW mid-eval (screen input). n = 3, no test.

## coco (base val mAP@R BIOG 0.5935)

| candidate | own Δ% primary / slot 2 / action / scene | ΔS4 BIOG | Δ val mAP@R log | val mAP@R BIOG (Δ) | Δ unique | Δ decoding AP BIOG | Δ slot cos | eligible |
|---|---|---|---|---|---|---|---|---|
| T05W05 | +4.5 / +22.1 / +11.4 / -1.2 | -0.049 | +0.0060 | 0.6031 (+0.0097) | -0.073 | -0.010 | +0.057 | ✗ |
| T05W15 | -0.0 / +17.5 / +6.8 / -9.7 | -0.156 | +0.0094 | 0.6051 (+0.0116) | -0.108 | -0.011 | +0.088 | ✗ |
| T10W15 | +15.3 / +32.9 / +15.3 / +1.7 | +0.008 | +0.0179 | 0.6145 (+0.0210) | -0.036 | +0.006 | +0.031 | ✓ |
| CBH | -3.9 / +13.5 / -8.2 / +0.4 | -0.044 | +0.0078 | 0.6077 (+0.0143) | -0.042 | -0.003 | +0.034 | ✗ |
| CBL | +23.5 / +17.6 / +3.5 / +1.5 | +0.013 | -0.0044 | 0.5909 (-0.0025) | +0.030 | +0.006 | -0.026 | ✓ |
| THH | +20.7 / +42.4 / +16.9 / +1.4 | +0.035 | +0.0080 | 0.6016 (+0.0081) | +0.010 | +0.003 | -0.047 | ✓ |
| TMH | +25.5 / +13.4 / -20.8 / -25.2 | -0.077 | -0.0117 | 0.5813 (-0.0121) | +0.049 | -0.005 | -0.032 | ✗ |

Selection (coco): T10W15 (V6c1fK64apG0PSLT10W15)

## nus (base val mAP@R BIOG 0.6930)

| candidate | own Δ% primary / slot 2 / action / scene | ΔS4 BIOG | Δ val mAP@R log | val mAP@R BIOG (Δ) | Δ unique | Δ decoding AP BIOG | Δ slot cos | eligible |
|---|---|---|---|---|---|---|---|---|
| T05W05 | +7.7 / -13.5 / -34.5 / -0.4 | -0.071 | -0.0032 | 0.6909 (-0.0021) | -0.014 | -0.009 | -0.003 | ✗ |
| T10W05 | +23.5 / -11.7 / -7.6 / +12.0 | +0.074 | +0.0043 | 0.6963 (+0.0033) | +0.019 | +0.007 | -0.060 | ✗ |
| T10W15 | +13.4 / +0.2 / -32.8 / +13.0 | +0.003 | -0.0046 | 0.6872 (-0.0058) | +0.034 | +0.007 | -0.053 | ✗ |
| CBH | -12.7 / -14.5 / -26.6 / -10.3 | -0.204 | -0.0031 | 0.6861 (-0.0069) | -0.032 | -0.014 | +0.037 | ✗ |
| CBL | +8.6 / -3.7 / -29.7 / +6.1 | -0.037 | -0.0066 | 0.6854 (-0.0076) | +0.028 | +0.007 | -0.026 | ✗ |
| THH | +1.3 / -3.6 / -6.4 / +7.7 | -0.016 | +0.0071 | 0.6957 (+0.0027) | -0.011 | +0.002 | -0.028 | ✗ |
| TMH | +12.3 / -3.8 / -12.3 / +6.2 | +0.010 | -0.0097 | 0.6787 (-0.0143) | +0.057 | +0.004 | -0.044 | ✗ |

Selection (nus): keep the base weights

## flickr25k (base val mAP@R BIOG 0.7382)

| candidate | own Δ% primary / slot 2 / action / scene | ΔS4 BIOG | Δ val mAP@R log | val mAP@R BIOG (Δ) | Δ unique | Δ decoding AP BIOG | Δ slot cos | eligible |
|---|---|---|---|---|---|---|---|---|
| T05W05 | -9.0 / +0.6 / -5.1 / -6.6 | -0.027 | -0.0135 | 0.7286 (-0.0096) | +0.024 | -0.006 | -0.009 | ✗ |
| T10W05 | -7.2 / +16.8 / +4.3 / -0.3 | +0.055 | +0.0013 | 0.7424 (+0.0042) | +0.070 | +0.004 | -0.051 | ✗ |
| T10W15 | +1.3 / +11.5 / +6.8 / -28.8 | -0.003 | -0.0085 | 0.7331 (-0.0052) | +0.042 | +0.013 | -0.050 | ✗ |
| CBH | -4.1 / -7.8 / +4.6 / -8.1 | -0.063 | -0.0070 | 0.7338 (-0.0045) | -0.006 | -0.003 | +0.022 | ✗ |
| CBL | +14.3 / +1.5 / +5.3 / -37.1 | -0.028 | -0.0115 | 0.7257 (-0.0125) | +0.018 | +0.013 | -0.020 | ✗ |
| THH | -8.7 / +8.2 / +4.2 / -1.4 | +0.029 | +0.0039 | 0.7439 (+0.0056) | +0.020 | +0.005 | -0.018 | ✗ |
| TMH | -4.0 / +5.1 / -11.9 / -10.9 | -0.024 | -0.0022 | 0.7374 (-0.0009) | +0.058 | +0.006 | -0.031 | ✗ |

Selection (flickr25k): keep the base weights

LAM points were seen before this rule was written (disclosed). A second stage combining single changes is not automatic.
Official-test floor (best 30-bit baseline + .01) is checked only on the official test of a final setting; validation gains are not converted.
