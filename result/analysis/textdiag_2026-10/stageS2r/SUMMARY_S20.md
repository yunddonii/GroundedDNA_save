# S2-0 summary: slot 4 = existing scene captions (S20) vs colour captions (S1b)

Both arms scored with the scene-axis A3 wrapper (slots 1-3 identical to a3_v2). Deployed codes. Descriptive, n = 3 seeds, no test.

## flickr25k

| seed | mAP@R S1b / S20 | unique S1b / S20 | dead S1b / S20 | R scene codon S1b / S20 | R scene codeword S1b / S20 | S_obj codon S1b / S20 |
|---|---|---|---|---|---|---|
| 42 | 0.7614 / 0.7558 | 0.518 / 0.550 | 0.184 / 0.216 | -0.042 / +0.004 | -0.060 / +0.147 | +0.013 / -0.067 |
| 43 | 0.7507 / 0.7510 | 0.521 / 0.524 | 0.208 / 0.206 | -0.149 / +0.063 | -0.007 / +0.077 | +0.256 / +0.097 |
| 44 | 0.7402 / 0.7569 | 0.560 / 0.560 | 0.194 / 0.166 | -0.268 / +0.073 | -0.553 / -0.028 | +0.360 / +0.297 |

- P_RET: {'mAP_S1b': 0.7508, 'mAP_S20': 0.7546, 'diff': 0.0038, 'expected': '>= 0', 'verdict': 'pass'}
- P_SCENE: {'delta_R_scene_codon': [0.0463, 0.2119, 0.3407], 'pass': True}
- P_HEALTH: {'per_seed': [True, True, True], 'pass': True}
- delta_S_obj_codon: [-0.0798, -0.1591, -0.0626]

## nus

| seed | mAP@R S1b / S20 | unique S1b / S20 | dead S1b / S20 | R scene codon S1b / S20 | R scene codeword S1b / S20 | S_obj codon S1b / S20 |
|---|---|---|---|---|---|---|
| 42 | 0.7265 / 0.7199 | 0.556 / 0.559 | 0.025 / 0.042 | +0.068 / -0.026 | +0.099 / -0.188 | -0.030 / +0.118 |
| 43 | 0.7355 / 0.7189 | 0.544 / 0.552 | 0.048 / 0.037 | +0.128 / +0.045 | +0.112 / -0.118 | +0.069 / +0.098 |
| 44 | 0.7367 / 0.7237 | 0.550 / 0.557 | 0.048 / 0.048 | +0.104 / -0.042 | +0.093 / -0.137 | +0.019 / +0.053 |

- P_RET: {'mAP_S1b': 0.7329, 'mAP_S20': 0.7208, 'diff': -0.0121, 'expected': '>= 0', 'verdict': 'user zone'}
- P_SCENE: {'delta_R_scene_codon': [-0.0939, -0.0827, -0.1457], 'pass': False}
- P_HEALTH: {'per_seed': [True, True, True], 'pass': True}
- delta_S_obj_codon: [0.1489, 0.0296, 0.0343]

## coco

| seed | mAP@R S1b / S20 | unique S1b / S20 | dead S1b / S20 | R scene codon S1b / S20 | R scene codeword S1b / S20 | S_obj codon S1b / S20 |
|---|---|---|---|---|---|---|
| 42 | 0.6186 / 0.6229 | 0.377 / 0.404 | 0.006 / 0.014 | -0.044 / -0.388 | -0.194 / -0.169 | +0.051 / +0.174 |
| 43 | 0.6290 / 0.6141 | 0.385 / 0.394 | 0.011 / 0.014 | -0.031 / -0.209 | +0.255 / -0.270 | +0.066 / +0.091 |
| 44 | 0.6270 / 0.6251 | 0.376 / 0.371 | 0.006 / 0.025 | +0.077 / -0.388 | +0.085 / -0.222 | -0.132 / +0.131 |

- P_RET: {'mAP_S1b': 0.6249, 'mAP_S20': 0.6207, 'diff': -0.0041, 'expected': 'may be <= 0', 'verdict': 'pass'}
- P_SCENE: {'delta_R_scene_codon': [-0.344, -0.1787, -0.4652], 'pass': False}
- P_HEALTH: {'per_seed': [True, True, True], 'pass': True}
- delta_S_obj_codon: [0.1225, 0.0246, 0.2631]

**Verdict (pre-registered):** P-RET pass on ['flickr25k'] of Flickr/NUS; P-SCENE on ['flickr25k']; axis swap supported for the full S2: False
