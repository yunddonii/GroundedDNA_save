# Stage PD addendum M: NUS N14 — K64apG0 vs its matched text-OFF (N9 from addendum L for the stability rule)

Deployed codes. Means of seeds 42–44; per seed in brackets. Descriptive, n = 3, no test.

## P-TXT (S_obj: COCO = primary + secondary object R, NUS = primary object R)

| dataset | arm (epoch) | OFF reference | level | arm S_obj | OFF S_obj | Δ per seed | ≥ T on | ΔS4 per seed |
|---|---|---|---|---|---|---|---|---|
| nus | S2cK64apG0_N14 (e14) | S2cK64G0OFF_N14 e14 (matched) | codon | +0.489 | +0.077 | +0.350 / +0.367 / +0.519 | 3/3 (T 0.15) | +0.324 / +0.311 / +0.174 |
| nus | S2cK64apG0_N14 (e14) | S2cK64G0OFF_N14 e14 (matched) | codeword | +0.479 | +0.047 | +0.386 / +0.286 / +0.625 | 3/3 (T 0.15) | +0.321 / +0.199 / +0.194 |
| nus | S2cK64apG0_N9 (e9) | S2cK64G0OFF_N9 e9 (matched (addendum L)) | codon | +0.430 | -0.020 | +0.444 / +0.526 / +0.381 | 3/3 (T 0.15) | +0.208 / +0.287 / +0.152 |
| nus | S2cK64apG0_N9 (e9) | S2cK64G0OFF_N9 e9 (matched (addendum L)) | codeword | +0.424 | -0.088 | +0.331 / +0.671 / +0.533 | 3/3 (T 0.15) | +0.183 / +0.196 / +0.153 |

## P-A3 (per seed: S4 [CI], axes with R > 0) and within-network student − codebook-mean (S_obj)

| dataset | arm (epoch) | level | S4 per seed | CI excludes 0 | axes R > 0 | student − cbmean S_obj per seed |
|---|---|---|---|---|---|---|
| nus | S2cK64apG0_N14 (e14) | codon | +0.331 / +0.321 / +0.197 | 3/3 | 4, 4, 2 | +0.547 / +0.695 / +1.125 |
| nus | S2cK64apG0_N14 (e14) | codeword | +0.329 / +0.211 / +0.208 | 3/3 | 3, 4, 2 | +0.663 / +0.703 / +1.295 |
| nus | S2cK64G0OFF_N14 (e14) | codon | +0.007 / +0.009 / +0.023 | 0/3 | 3, 2, 2 | — (no student) |
| nus | S2cK64G0OFF_N14 (e14) | codeword | +0.008 / +0.011 / +0.015 | 0/3 | 3, 2, 2 | — (no student) |
| nus | S2cK64apG0_N9 (e9) | codon | +0.205 / +0.247 / +0.256 | 3/3 | 2, 4, 4 | +0.950 / +0.867 / +0.742 |
| nus | S2cK64apG0_N9 (e9) | codeword | +0.181 / +0.112 / +0.178 | 3/3 | 2, 2, 3 | +0.865 / +0.919 / +0.971 |
| nus | S2cK64G0OFF_N9 (e9) | codon | -0.003 / -0.040 / +0.105 | 1/3 | 2, 2, 3 | — (no student) |
| nus | S2cK64G0OFF_N9 (e9) | codeword | -0.002 / -0.084 / +0.026 | 0/3 | 2, 2, 2 | — (no student) |

## Retrieval and per-axis codon R (epoch N; mean [per seed])

| dataset | arm (epoch) | mAP@R | unique | dead | codon R primary / secondary / activity / scene | slot cos | label lift slot 1 |
|---|---|---|---|---|---|---|---|
| nus | S2cK64apG0_N14 (e14) | 0.709 [0.7082 / 0.7090 / 0.7084] | 0.521 | 0.000 | +0.489 / +0.104 / +0.148 / +0.391 | 0.597 | 1.615 |
| nus | S2cK64G0OFF_N14 (e14) | 0.635 [0.6320 / 0.6378 / 0.6349] | 0.321 | 0.000 | +0.077 / -0.049 / +0.012 / +0.014 | 0.957 | 1.273 |
| nus | S2cK64apG0_N9 (e9) | 0.712 [0.7087 / 0.7141 / 0.7137] | 0.515 | 0.000 | +0.430 / +0.070 / +0.131 / +0.313 | 0.633 | 1.614 |
| nus | S2cK64G0OFF_N9 (e9) | 0.660 [0.6622 / 0.6647 / 0.6517] | 0.355 | 0.000 | -0.020 / +0.011 / +0.057 / +0.035 | 0.956 | 1.373 |

## Codon map (final checkpoint; local slots; means over seeds)

| dataset | arm | codewords per used codon | codons per used codeword | H(codon∣codeword) | unique codeword tuples | unique codon codes |
|---|---|---|---|---|---|---|
| nus | S2cK64apG0_N14 | 1.40 | 1.00 | 0.000 | 0.780 | 0.751 |
| nus | S2cK64G0OFF_N14 | 1.23 | 1.00 | 0.000 | 0.609 | 0.596 |
| nus | S2cK64apG0_N9 | 1.46 | 1.00 | 0.000 | 0.784 | 0.747 |
| nus | S2cK64G0OFF_N9 | 1.23 | 1.00 | 0.000 | 0.655 | 0.639 |

## Epoch curves (means over seeds): mAP@R / unique / codon S_obj / codeword S_obj / slot cos

- nus S2cK64apG0_N14 [student]: e4: 0.716/0.489/+0.36/+0.22/0.648; e9: 0.716/0.500/+0.48/+0.37/0.601; e14: 0.709/0.521/+0.49/+0.48/0.597
- nus S2cK64apG0_N14 [codebook-mean]: e4: 0.710/0.468/-0.01/-0.11/0.780; e9: 0.690/0.465/-0.09/-0.13/0.717; e14: 0.678/0.489/-0.30/-0.41/0.647
- nus S2cK64G0OFF_N14 [OFF]: e4: 0.676/0.376/+0.00/+0.01/0.973; e9: 0.651/0.342/+0.04/+0.03/0.969; e14: 0.635/0.321/+0.08/+0.05/0.957
