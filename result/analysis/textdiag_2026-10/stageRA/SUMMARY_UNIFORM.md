# Addendum UA — uniform deployment screen (no training)

Seed-paired against each dataset's v6 base D; val split; n = 3, descriptive, no test. Rule pre-registered in addendum UA.

D3 mode-D positive control (logged eval mAP@R / unique, existing S4 / slot cosine): PASS

| training + deployment | coco | nus | flickr25k | uniform candidate | min mean ΔS4 |
|---|---|---|---|---|---|
| base + Q10 | fail: guard (na): mean mAP@R >= B0 - .008; axis (b) C_action (ΔS4 +0.063, ΔmAP +0.0025) | fail: guard (na): mean mAP@R >= B0 - .008 (ΔS4 +0.014, ΔmAP +0.0014) | PASS (ΔS4 +0.054, ΔmAP +0.0035) | no | +0.014 |
| base + Q20 | fail: guard (na): mean mAP@R >= B0 - .008; axis (b) C_action (ΔS4 +0.053, ΔmAP +0.0038) | fail: guard (na): mean mAP@R >= B0 - .008 (ΔS4 +0.006, ΔmAP +0.0013) | PASS (ΔS4 +0.044, ΔmAP +0.0024) | no | +0.006 |
| base + Q40 | fail: guard (na): mean mAP@R >= B0 - .008 (ΔS4 +0.031, ΔmAP +0.0036) | fail: S4 up (mean > 0, >= 2/3 seeds); guard (na): mean mAP@R >= B0 - .008 (ΔS4 -0.013, ΔmAP +0.0005) | PASS (ΔS4 +0.022, ΔmAP +0.0016) | no | -0.013 |
| D3 + D | fail: guard (na): mean mAP@R >= B0 - .008; axis (b) C_action (ΔS4 +0.060, ΔmAP +0.0114) | fail: S4 up (mean > 0, >= 2/3 seeds); guard (na): mean mAP@R >= B0 - .008 (ΔS4 -0.003, ΔmAP +0.0038) | PASS (ΔS4 +0.047, ΔmAP +0.0019) | no | -0.003 |
| D3 + Q10 | fail: guard (na): mean mAP@R >= B0 - .008; axis (b) C_action (ΔS4 +0.093, ΔmAP +0.0102) | fail: guard (na): mean mAP@R >= B0 - .008 (ΔS4 +0.003, ΔmAP +0.0042) | PASS (ΔS4 +0.061, ΔmAP +0.0055) | no | +0.003 |
| D3 + Q20 | fail: guard (na): mean mAP@R >= B0 - .008; axis (b) C_action (ΔS4 +0.094, ΔmAP +0.0107) | fail: guard (na): mean mAP@R >= B0 - .008 (ΔS4 +0.002, ΔmAP +0.0045) | PASS (ΔS4 +0.061, ΔmAP +0.0043) | no | +0.002 |
| D3 + Q40 | fail: guard (na): mean mAP@R >= B0 - .008; axis (b) C_action (ΔS4 +0.083, ΔmAP +0.0126) | fail: S4 up (mean > 0, >= 2/3 seeds); guard (na): mean mAP@R >= B0 - .008 (ΔS4 -0.010, ΔmAP +0.0041) | PASS (ΔS4 +0.050, ΔmAP +0.0023) | no | -0.010 |

Per-dataset mean differences vs the base D (Δ mAP@R / unique / S4 / slot cos / axes R in order primary, slot 2, action, scene):

- coco D3+D: +0.0114 / +0.032 / +0.060 / -0.108 / +0.230 / +0.180 / -0.196 / +0.024; per-seed axis Δ {'C_primary_object': [0.259, 0.15, 0.28], 'C_other_object': [0.303, 0.001, 0.236], 'C_action': [-0.233, -0.116, -0.239], 'C_scene_type': [0.103, 0.034, -0.065]}
- coco D3+Q10: +0.0102 / +0.063 / +0.093 / -0.216 / +0.296 / +0.204 / -0.232 / +0.106; per-seed axis Δ {'C_primary_object': [0.324, 0.241, 0.322], 'C_other_object': [0.21, 0.116, 0.286], 'C_action': [-0.185, -0.214, -0.298], 'C_scene_type': [0.173, 0.069, 0.076]}
- coco D3+Q20: +0.0107 / +0.053 / +0.094 / -0.192 / +0.283 / +0.233 / -0.228 / +0.087; per-seed axis Δ {'C_primary_object': [0.312, 0.22, 0.319], 'C_other_object': [0.26, 0.115, 0.322], 'C_action': [-0.179, -0.218, -0.288], 'C_scene_type': [0.17, 0.04, 0.05]}
- coco D3+Q40: +0.0126 / +0.037 / +0.083 / -0.145 / +0.235 / +0.227 / -0.200 / +0.068; per-seed axis Δ {'C_primary_object': [0.27, 0.183, 0.253], 'C_other_object': [0.313, 0.021, 0.348], 'C_action': [-0.241, -0.111, -0.248], 'C_scene_type': [0.159, 0.045, 0.001]}
- coco base+Q10: +0.0025 / +0.063 / +0.063 / -0.168 / +0.240 / +0.195 / -0.234 / +0.049; per-seed axis Δ {'C_primary_object': [0.256, 0.193, 0.27], 'C_other_object': [0.208, 0.126, 0.252], 'C_action': [-0.172, -0.22, -0.31], 'C_scene_type': [0.119, -0.017, 0.045]}
- coco base+Q20: +0.0038 / +0.047 / +0.053 / -0.129 / +0.221 / +0.133 / -0.176 / +0.035; per-seed axis Δ {'C_primary_object': [0.235, 0.173, 0.255], 'C_other_object': [0.157, 0.098, 0.144], 'C_action': [-0.155, -0.138, -0.234], 'C_scene_type': [0.108, -0.037, 0.032]}
- coco base+Q40: +0.0036 / +0.021 / +0.031 / -0.063 / +0.128 / +0.089 / -0.099 / +0.007; per-seed axis Δ {'C_primary_object': [0.131, 0.104, 0.148], 'C_other_object': [0.172, 0.009, 0.086], 'C_action': [-0.076, -0.066, -0.155], 'C_scene_type': [0.038, -0.042, 0.024]}
- flickr25k D3+D: +0.0019 / +0.035 / +0.047 / -0.069 / +0.083 / -0.010 / +0.041 / +0.074; per-seed axis Δ {'C_primary_object': [0.092, 0.144, 0.012], 'C_condition': [0.0, -0.009, -0.021], 'C_action': [0.058, 0.015, 0.051], 'C_scene_type': [0.087, 0.105, 0.028]}
- flickr25k D3+Q10: +0.0055 / +0.077 / +0.061 / -0.144 / +0.125 / -0.011 / +0.043 / +0.088; per-seed axis Δ {'C_primary_object': [0.124, 0.191, 0.061], 'C_condition': [0.024, 0.003, -0.061], 'C_action': [0.04, 0.039, 0.05], 'C_scene_type': [0.12, 0.13, 0.015]}
- flickr25k D3+Q20: +0.0043 / +0.064 / +0.061 / -0.122 / +0.116 / -0.014 / +0.049 / +0.091; per-seed axis Δ {'C_primary_object': [0.123, 0.181, 0.044], 'C_condition': [0.015, -0.006, -0.051], 'C_action': [0.062, 0.031, 0.056], 'C_scene_type': [0.109, 0.133, 0.033]}
- flickr25k D3+Q40: +0.0023 / +0.043 / +0.050 / -0.089 / +0.091 / -0.009 / +0.041 / +0.077; per-seed axis Δ {'C_primary_object': [0.105, 0.149, 0.021], 'C_condition': [0.006, -0.01, -0.024], 'C_action': [0.07, 0.008, 0.044], 'C_scene_type': [0.097, 0.108, 0.026]}
- flickr25k base+Q10: +0.0035 / +0.062 / +0.054 / -0.104 / +0.088 / +0.027 / +0.048 / +0.050; per-seed axis Δ {'C_primary_object': [0.096, 0.056, 0.112], 'C_condition': [0.041, 0.024, 0.017], 'C_action': [0.005, 0.098, 0.043], 'C_scene_type': [0.085, 0.036, 0.03]}
- flickr25k base+Q20: +0.0024 / +0.044 / +0.044 / -0.075 / +0.081 / +0.026 / +0.034 / +0.037; per-seed axis Δ {'C_primary_object': [0.066, 0.067, 0.11], 'C_condition': [0.026, 0.032, 0.019], 'C_action': [-0.005, 0.067, 0.04], 'C_scene_type': [0.063, 0.016, 0.031]}
- flickr25k base+Q40: +0.0016 / +0.019 / +0.022 / -0.033 / +0.043 / +0.020 / +0.022 / +0.005; per-seed axis Δ {'C_primary_object': [0.035, 0.034, 0.058], 'C_condition': [0.014, 0.014, 0.031], 'C_action': [0.005, 0.033, 0.028], 'C_scene_type': [0.016, -0.002, 0.0]}
- nus D3+D: +0.0038 / +0.016 / -0.003 / -0.067 / -0.012 / -0.050 / -0.009 / +0.060; per-seed axis Δ {'C_primary_object': [0.105, -0.199, 0.057], 'C_condition': [-0.03, -0.119, -0.001], 'C_action': [-0.1, 0.041, 0.033], 'C_scene_type': [0.075, 0.094, 0.011]}
- nus D3+Q10: +0.0042 / +0.019 / +0.003 / -0.088 / +0.033 / -0.053 / -0.044 / +0.077; per-seed axis Δ {'C_primary_object': [0.142, -0.178, 0.135], 'C_condition': [-0.017, -0.148, 0.006], 'C_action': [-0.19, 0.054, 0.005], 'C_scene_type': [0.099, 0.114, 0.019]}
- nus D3+Q20: +0.0045 / +0.013 / +0.002 / -0.073 / +0.015 / -0.051 / -0.038 / +0.081; per-seed axis Δ {'C_primary_object': [0.114, -0.173, 0.105], 'C_condition': [-0.007, -0.136, -0.01], 'C_action': [-0.166, 0.054, -0.003], 'C_scene_type': [0.103, 0.117, 0.023]}
- nus D3+Q40: +0.0041 / +0.003 / -0.010 / -0.042 / -0.023 / -0.049 / -0.020 / +0.051; per-seed axis Δ {'C_primary_object': [0.088, -0.221, 0.065], 'C_condition': [-0.027, -0.13, 0.01], 'C_action': [-0.104, 0.072, -0.028], 'C_scene_type': [0.046, 0.095, 0.012]}
- nus base+Q10: +0.0014 / +0.014 / +0.014 / -0.048 / +0.035 / -0.006 / +0.006 / +0.021; per-seed axis Δ {'C_primary_object': [0.091, -0.046, 0.059], 'C_condition': [0.007, -0.017, -0.007], 'C_action': [-0.061, 0.055, 0.023], 'C_scene_type': [0.048, -0.001, 0.015]}
- nus base+Q20: +0.0013 / +0.005 / +0.006 / -0.024 / +0.028 / -0.005 / -0.004 / +0.004; per-seed axis Δ {'C_primary_object': [0.064, -0.042, 0.063], 'C_condition': [-0.002, -0.006, -0.008], 'C_action': [-0.02, 0.017, -0.009], 'C_scene_type': [0.038, -0.019, -0.007]}
- nus base+Q40: +0.0005 / -0.010 / -0.013 / +0.020 / -0.014 / -0.007 / -0.013 / -0.018; per-seed axis Δ {'C_primary_object': [-0.013, -0.046, 0.017], 'C_condition': [-0.028, 0.011, -0.003], 'C_action': [0.018, -0.003, -0.053], 'C_scene_type': [-0.022, -0.041, 0.008]}

Reading (pre-registered): NO (t, m) passes all three datasets
