# Codon-only decoding and codon-distance sharing on the adopted global-first DNA (validation, 3 seeds)

Decoder: dictionary fitted on opt_train captions, evaluated on held-out train rows, input = one slot's codon only; the dictionary is refitted
separately for RAW and for BIOG (each on its own train codons). AP = own-slot codon AP, averaged over the held-out queries that have at least one
positive word in the train-selected vocabulary. Shuffled-codon control = the same fitted dictionary applied to held-out codons permuted across
images (breaks the image-codon link; it is not a prior-only or label-shuffle baseline). Codon support coverage = share of held-out queries whose
codon has train support >= min_support (heldout_codon_decoding.py:168); a different denominator from the AP's. Descriptive, no test.

## coco — decoding (codon own-slot AP per axis: primary_object / other_object / action / scene_type)

| model | BIOG AP (mean ± SD per axis) | RAW AP (own refit) | BIOG − RAW | shuffled-codon control (BIOG) | codon support coverage (min) | ON − OFF (BIOG) |
|---|---|---|---|---|---|---|
| base | 0.560±0.012 / 0.660±0.008 / 0.569±0.008 / 0.587±0.006 | 0.562 / 0.661 / 0.574 / 0.602 | -0.002 / -0.001 / -0.005 / -0.015 | 0.202 / 0.297 / 0.227 / 0.141 | 0.996 | — |
| OFF | 0.444±0.003 / 0.579±0.009 / 0.471±0.009 / 0.478±0.011 | 0.444 / 0.582 / 0.475 / 0.480 | -0.000 / -0.003 / -0.004 / -0.002 | 0.227 / 0.341 / 0.256 / 0.175 | 0.997 | — |
| SG | 0.603±0.018 / 0.676±0.016 / 0.554±0.013 / 0.596±0.008 | 0.605 / 0.683 / 0.560 / 0.616 | -0.002 / -0.007 / -0.007 / -0.019 | 0.191 / 0.290 / 0.218 / 0.142 | 0.997 | +0.159 / +0.096 / +0.082 / +0.118 |
| P | 0.564±0.004 / 0.650±0.005 / 0.571±0.015 / 0.596±0.003 | 0.564 / 0.657 / 0.576 / 0.606 | +0.000 / -0.006 / -0.005 / -0.009 | 0.203 / 0.283 / 0.212 / 0.137 | 0.997 | +0.120 / +0.071 / +0.099 / +0.118 |
| SGP | 0.588±0.011 / 0.662±0.005 / 0.556±0.006 / 0.582±0.005 | 0.590 / 0.673 / 0.567 / 0.608 | -0.002 / -0.012 / -0.011 / -0.026 | 0.194 / 0.295 / 0.226 / 0.135 | 0.995 | +0.144 / +0.082 / +0.085 / +0.104 |
| base − OFF (BIOG, per seed mean) | +0.116 / +0.081 / +0.098 / +0.109 | | | | | |

## coco — sharing by codon base-Hamming distance (BIOG, all pairs; P(share|d) and lift_d, seed means)

| model | axis | P(share) | d=0 P / lift | d=1 P / lift | d=2 P / lift | d=3 P / lift | monotone d0>d1>d2 (seeds) | global-differs lift d0 / d1 |
|---|---|---|---|---|---|---|---|---|
| base | primary_object | 0.0404 | 0.213 / 5.28 | 0.066 / 1.64 | 0.033 / 0.81 | 0.021 / 0.53 | 3/3 | 4.42 / 1.74 |
| base | other_object | 0.0233 | 0.079 / 3.37 | 0.028 / 1.21 | 0.020 / 0.85 | 0.018 / 0.76 | 3/3 | 3.19 / 1.21 |
| base | action | 0.0159 | 0.059 / 3.70 | 0.025 / 1.56 | 0.012 / 0.78 | 0.008 / 0.51 | 3/3 | 3.39 / 1.65 |
| base | scene_type | 0.0740 | 0.368 / 4.97 | 0.147 / 1.98 | 0.064 / 0.87 | 0.036 / 0.48 | 3/3 | 4.59 / 2.03 |
| OFF | primary_object | 0.0404 | 0.057 / 1.40 | 0.039 / 0.97 | 0.039 / 0.97 | 0.035 / 0.87 | 1/3 | 1.24 / 0.91 |
| OFF | other_object | 0.0233 | 0.029 / 1.26 | 0.025 / 1.07 | 0.023 / 0.97 | 0.021 / 0.91 | 2/3 | 1.14 / 1.07 |
| OFF | action | 0.0159 | 0.021 / 1.35 | 0.022 / 1.41 | 0.015 / 0.94 | 0.013 / 0.82 | 0/3 | 1.11 / 1.44 |
| OFF | scene_type | 0.0740 | 0.106 / 1.43 | 0.078 / 1.06 | 0.074 / 1.00 | 0.061 / 0.82 | 2/3 | 1.31 / 1.06 |

Pre-registered PB-NEAR reading (per axis): close codons carry meaning iff base P(share|d) monotone d0>d1>d2 on 3/3 seeds AND mean lift_1 > 1 AND mean(base − OFF) lift_1 > 0:
- C_primary_object: monotone 3/3, lift_1 1.64 (OFF 0.97) -> SUPPORTED
- C_other_object: monotone 3/3, lift_1 1.21 (OFF 1.07) -> SUPPORTED
- C_action: monotone 3/3, lift_1 1.56 (OFF 1.41) -> SUPPORTED
- C_scene_type: monotone 3/3, lift_1 1.98 (OFF 1.06) -> SUPPORTED

## nus — decoding (codon own-slot AP per axis: primary_object / condition / action / scene_type)

| model | BIOG AP (mean ± SD per axis) | RAW AP (own refit) | BIOG − RAW | shuffled-codon control (BIOG) | codon support coverage (min) | ON − OFF (BIOG) |
|---|---|---|---|---|---|---|
| base | 0.427±0.009 / 0.746±0.002 / 0.633±0.012 / 0.518±0.004 | 0.427 / 0.748 / 0.636 / 0.529 | -0.001 / -0.003 / -0.003 / -0.010 | 0.131 / 0.443 / 0.300 / 0.159 | 0.996 | — |
| OFF | 0.391±0.004 / 0.638±0.008 / 0.585±0.008 / 0.461±0.004 | 0.392 / 0.642 / 0.588 / 0.465 | -0.001 / -0.004 / -0.003 / -0.004 | 0.145 / 0.477 / 0.336 / 0.172 | 0.995 | — |
| SG | 0.476±0.007 / 0.720±0.011 / 0.614±0.010 / 0.519±0.018 | 0.477 / 0.727 / 0.621 / 0.533 | -0.001 / -0.008 / -0.007 / -0.014 | 0.125 / 0.449 / 0.316 / 0.153 | 0.995 | +0.085 / +0.081 / +0.029 / +0.058 |
| P | 0.435±0.010 / 0.743±0.005 / 0.621±0.008 / 0.526±0.012 | 0.436 / 0.747 / 0.627 / 0.530 | -0.001 / -0.004 / -0.006 / -0.003 | 0.131 / 0.446 / 0.306 / 0.160 | 0.994 | +0.044 / +0.105 / +0.036 / +0.066 |
| SGP | 0.477±0.005 / 0.720±0.002 / 0.626±0.001 / 0.521±0.010 | 0.477 / 0.725 / 0.629 / 0.530 | -0.000 / -0.005 / -0.003 / -0.009 | 0.127 / 0.450 / 0.312 / 0.158 | 0.996 | +0.086 / +0.082 / +0.041 / +0.060 |
| base − OFF (BIOG, per seed mean) | +0.036 / +0.107 / +0.048 / +0.058 | | | | | |

## nus — sharing by codon base-Hamming distance (BIOG, all pairs; P(share|d) and lift_d, seed means)

| model | axis | P(share) | d=0 P / lift | d=1 P / lift | d=2 P / lift | d=3 P / lift | monotone d0>d1>d2 (seeds) | global-differs lift d0 / d1 |
|---|---|---|---|---|---|---|---|---|
| base | primary_object | 0.0252 | 0.169 / 6.71 | 0.053 / 2.10 | 0.020 / 0.79 | 0.011 / 0.42 | 3/3 | 6.19 / 2.20 |
| base | condition | 0.1427 | 0.468 / 3.28 | 0.232 / 1.63 | 0.129 / 0.90 | 0.085 / 0.59 | 3/3 | 3.34 / 1.64 |
| base | action | 0.0244 | 0.191 / 7.84 | 0.033 / 1.36 | 0.016 / 0.67 | 0.013 / 0.55 | 3/3 | 7.67 / 1.42 |
| base | scene_type | 0.0624 | 0.333 / 5.34 | 0.126 / 2.02 | 0.054 / 0.87 | 0.027 / 0.44 | 3/3 | 5.35 / 2.05 |
| OFF | primary_object | 0.0252 | 0.069 / 2.76 | 0.040 / 1.60 | 0.023 / 0.93 | 0.018 / 0.70 | 3/3 | 1.92 / 1.61 |
| OFF | condition | 0.1427 | 0.198 / 1.39 | 0.158 / 1.11 | 0.145 / 1.01 | 0.130 / 0.91 | 2/3 | 1.31 / 1.10 |
| OFF | action | 0.0244 | 0.062 / 2.56 | 0.037 / 1.53 | 0.025 / 1.03 | 0.016 / 0.67 | 3/3 | 1.75 / 1.54 |
| OFF | scene_type | 0.0624 | 0.161 / 2.58 | 0.089 / 1.42 | 0.061 / 0.98 | 0.047 / 0.75 | 3/3 | 2.26 / 1.41 |

Pre-registered PB-NEAR reading (per axis): close codons carry meaning iff base P(share|d) monotone d0>d1>d2 on 3/3 seeds AND mean lift_1 > 1 AND mean(base − OFF) lift_1 > 0:
- C_primary_object: monotone 3/3, lift_1 2.10 (OFF 1.60) -> SUPPORTED
- C_condition: monotone 3/3, lift_1 1.63 (OFF 1.11) -> SUPPORTED
- C_action: monotone 3/3, lift_1 1.36 (OFF 1.53) -> not supported (exact-match association only)
- C_scene_type: monotone 3/3, lift_1 2.02 (OFF 1.42) -> SUPPORTED

## flickr25k — decoding (codon own-slot AP per axis: primary_object / condition / action / scene_type)

| model | BIOG AP (mean ± SD per axis) | RAW AP (own refit) | BIOG − RAW | shuffled-codon control (BIOG) | codon support coverage (min) | ON − OFF (BIOG) |
|---|---|---|---|---|---|---|
| base | 0.413±0.007 / 0.686±0.014 / 0.526±0.007 / 0.524±0.016 | 0.415 / 0.688 / 0.527 / 0.538 | -0.001 / -0.002 / -0.001 / -0.014 | 0.190 / 0.387 / 0.258 / 0.212 | 0.994 | — |
| OFF | 0.375±0.008 / 0.624±0.006 / 0.512±0.010 / 0.494±0.011 | 0.375 / 0.626 / 0.516 / 0.497 | -0.000 / -0.002 / -0.004 / -0.003 | 0.196 / 0.410 / 0.273 / 0.229 | 0.996 | — |
| SG | 0.438±0.011 / 0.690±0.004 / 0.520±0.017 / 0.522±0.010 | 0.441 / 0.690 / 0.521 / 0.529 | -0.003 / -0.000 / -0.002 / -0.007 | 0.183 / 0.395 / 0.276 / 0.207 | 0.986 | +0.063 / +0.066 / +0.008 / +0.028 |
| P | 0.411±0.004 / 0.703±0.009 / 0.525±0.011 / 0.535±0.010 | 0.413 / 0.706 / 0.525 / 0.545 | -0.002 / -0.003 / +0.000 / -0.010 | 0.181 / 0.381 / 0.249 / 0.218 | 0.990 | +0.036 / +0.079 / +0.013 / +0.041 |
| SGP | 0.433±0.011 / 0.670±0.006 / 0.525±0.013 / 0.524±0.027 | 0.432 / 0.672 / 0.530 / 0.530 | +0.001 / -0.002 / -0.006 / -0.006 | 0.180 / 0.390 / 0.252 / 0.202 | 0.994 | +0.058 / +0.046 / +0.013 / +0.030 |
| base − OFF (BIOG, per seed mean) | +0.039 / +0.062 / +0.014 / +0.030 | | | | | |

## flickr25k — sharing by codon base-Hamming distance (BIOG, all pairs; P(share|d) and lift_d, seed means)

| model | axis | P(share) | d=0 P / lift | d=1 P / lift | d=2 P / lift | d=3 P / lift | monotone d0>d1>d2 (seeds) | global-differs lift d0 / d1 |
|---|---|---|---|---|---|---|---|---|
| base | primary_object | 0.0286 | 0.155 / 5.41 | 0.061 / 2.12 | 0.024 / 0.83 | 0.013 / 0.44 | 3/3 | 5.07 / 2.17 |
| base | condition | 0.0888 | 0.212 / 2.39 | 0.147 / 1.65 | 0.088 / 0.99 | 0.045 / 0.51 | 3/3 | 2.39 / 1.67 |
| base | action | 0.0165 | 0.082 / 4.97 | 0.029 / 1.74 | 0.014 / 0.82 | 0.008 / 0.49 | 3/3 | 4.52 / 1.82 |
| base | scene_type | 0.0418 | 0.146 / 3.50 | 0.067 / 1.59 | 0.040 / 0.95 | 0.027 / 0.64 | 3/3 | 3.39 / 1.60 |
| OFF | primary_object | 0.0286 | 0.099 / 3.46 | 0.036 / 1.25 | 0.027 / 0.94 | 0.024 / 0.83 | 3/3 | 2.66 / 1.25 |
| OFF | condition | 0.0888 | 0.166 / 1.87 | 0.108 / 1.21 | 0.092 / 1.04 | 0.074 / 0.84 | 3/3 | 1.78 / 1.21 |
| OFF | action | 0.0165 | 0.067 / 4.09 | 0.023 / 1.40 | 0.016 / 0.96 | 0.012 / 0.70 | 3/3 | 3.05 / 1.43 |
| OFF | scene_type | 0.0418 | 0.125 / 2.99 | 0.055 / 1.31 | 0.041 / 0.98 | 0.033 / 0.80 | 3/3 | 2.84 / 1.31 |

Pre-registered PB-NEAR reading (per axis): close codons carry meaning iff base P(share|d) monotone d0>d1>d2 on 3/3 seeds AND mean lift_1 > 1 AND mean(base − OFF) lift_1 > 0:
- C_primary_object: monotone 3/3, lift_1 2.12 (OFF 1.25) -> SUPPORTED
- C_condition: monotone 3/3, lift_1 1.65 (OFF 1.21) -> SUPPORTED
- C_action: monotone 3/3, lift_1 1.74 (OFF 1.40) -> SUPPORTED
- C_scene_type: monotone 3/3, lift_1 1.59 (OFF 1.31) -> SUPPORTED

