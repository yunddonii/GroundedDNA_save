# Addendum X — COCO: C1 on the filled cache (primary / C_other_object / action / scene)

Readings pre-registered in addendum X (n = 3 seeds, descriptive, no test; T = 0.18). Deployed codes, codon level unless stated; OFF = the reused matched text-OFF re-scored with the new axis.

Unfilled C1 runs V6c1K64apG0PS (addendum V; 1 caption row fewer; descriptive) per seed: S_obj / R primary / slot 2 / scene / mAP@R: 42 +0.918 / +0.987 / +0.849 / +0.688 / 0.612; 43 +0.807 / +0.734 / +0.881 / +0.931 / 0.603; 44 +0.559 / +0.760 / +0.358 / +1.039 / 0.610

## N44 (V6c1fK64apG0PS_N44 vs S2cK64G0OFF_N44; matched (reused; OFF smoke on the v6c1f cache checked))

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(other_object) text / OFF | R primary / other_object / action / scene | mAP@R text / OFF / unfilled C1 | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.512 [+0.435, +0.575] | 4 | +0.560 / +0.073 / +0.487 | +0.462 / +0.109 | +0.659 / +0.462 / +0.096 / +0.834 | 0.603 / 0.515 / 0.612 | 0.502 / 0.221 | 0.741 / 0.944 |
| 43 | +0.593 [+0.519, +0.663] | 3 | +0.669 / +0.010 / +0.659 | +0.482 / -0.011 | +0.856 / +0.482 / -0.134 / +1.166 | 0.604 / 0.520 / 0.603 | 0.499 / 0.219 | 0.731 / 0.946 |
| 44 | +0.555 [+0.480, +0.625] | 4 | +0.559 / -0.025 / +0.584 | +0.121 / -0.106 | +0.996 / +0.121 / +0.391 / +0.713 | 0.614 / 0.517 / 0.610 | 0.510 / 0.213 | 0.746 / 0.943 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.18): PASS — Δ codon +0.487, +0.659, +0.584; Δ codeword +0.345, +0.508, +0.414
- P3 (R(other_object) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.0876, +0.0842, +0.0974; text − unfilled C1 (addendum V): -0.0089, +0.0008, +0.0044
- codebook-mean sibling S_obj: -0.071, -0.107, +0.073; S4: +0.059, +0.249, +0.082

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.562 / 0.444; advantage +0.150 / -0.002; text > OFF (own) 3/3
- other_object: own 0.661 / 0.582; advantage +0.060 / -0.003; text > OFF (own) 3/3
- action: own 0.574 / 0.475; advantage +0.080 / -0.001; text > OFF (own) 3/3
- scene: own 0.602 / 0.480; advantage +0.147 / -0.000; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / other_object / action / scene), mean over seeds:

- text slot 1: +0.837 -0.083 -0.020 -0.413
- text slot 2: -0.382 +0.355 -0.434 -0.238
- text slot 3: -0.615 -0.573 +0.117 -0.579
- text slot 4: -0.147 +0.154 +0.251 +0.904
- OFF  slot 1: +0.042 +0.076 +0.046 +0.014
- OFF  slot 2: -0.054 -0.003 -0.071 -0.030
- OFF  slot 3: +0.033 -0.016 -0.013 -0.015
- OFF  slot 4: -0.026 -0.064 +0.035 +0.030

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(other_object), slot cos

- e004: mAP 0.603 / 0.575; codon_S4 +0.156 / -0.013; codon_Sobj +0.136 / -0.001; codon_R_C_other_object -0.005 / +0.028; cos 0.955 / 0.997
- e009: mAP 0.611 / 0.559; codon_S4 +0.236 / -0.010; codon_Sobj +0.284 / +0.006; codon_R_C_other_object +0.145 / +0.013; cos 0.948 / 0.997
- e014: mAP 0.628 / 0.544; codon_S4 +0.364 / -0.024; codon_Sobj +0.386 / -0.059; codon_R_C_other_object +0.292 / -0.099; cos 0.916 / 0.997
- e019: mAP 0.626 / 0.532; codon_S4 +0.402 / -0.041; codon_Sobj +0.430 / -0.053; codon_R_C_other_object +0.267 / -0.086; cos 0.881 / 0.997
- e024: mAP 0.624 / 0.525; codon_S4 +0.466 / -0.021; codon_Sobj +0.556 / -0.016; codon_R_C_other_object +0.408 / -0.071; cos 0.817 / 0.995
- e029: mAP 0.629 / 0.519; codon_S4 +0.535 / -0.005; codon_Sobj +0.628 / +0.001; codon_R_C_other_object +0.410 / -0.018; cos 0.777 / 0.990
- e034: mAP 0.619 / 0.517; codon_S4 +0.545 / -0.005; codon_Sobj +0.618 / -0.001; codon_R_C_other_object +0.384 / -0.026; cos 0.752 / 0.975
- e039: mAP 0.615 / 0.519; codon_S4 +0.586 / +0.009; codon_Sobj +0.622 / +0.013; codon_R_C_other_object +0.399 / -0.055; cos 0.746 / 0.957
- e044: mAP 0.607 / 0.517; codon_S4 +0.553 / +0.014; codon_Sobj +0.596 / +0.019; codon_R_C_other_object +0.355 / -0.003; cos 0.739 / 0.944

Unfilled C1 runs V6c1K64apG0PS (addendum V; 1 caption row fewer; descriptive) per seed: S_obj / R primary / slot 2 / scene / mAP@R: 

## N39 (V6c1fK64apG0PS_N39 vs S2cK64G0OFF_N44; OFF = the N44 run's e039 (N44 epsilon schedule), as addenda L / P)

| seed | S4 [CI] | axes R>0 | S_obj text / OFF / Δ | R(other_object) text / OFF | R primary / other_object / action / scene | mAP@R text / OFF / unfilled C1 | unique text / OFF | slot cos text / OFF |
|---|---|---|---|---|---|---|---|---|
| 42 | +0.649 [+0.554, +0.732] | 4 | +0.707 / -0.004 / +0.711 | +0.709 / -0.113 | +0.704 / +0.709 / +0.214 / +0.968 | 0.628 / 0.523 / — | 0.487 / 0.209 | 0.761 / 0.956 |
| 43 | +0.573 [+0.478, +0.643] | 4 | +0.599 / -0.000 / +0.599 | +0.432 / -0.102 | +0.765 / +0.432 / +0.399 / +0.695 | 0.620 / 0.515 / — | 0.493 / 0.200 | 0.743 / 0.961 |
| 44 | +0.549 [+0.471, +0.614] | 3 | +0.781 / +0.043 / +0.738 | +0.342 / +0.049 | +1.220 / +0.342 / -0.241 / +0.876 | 0.607 / 0.518 / — | 0.492 / 0.206 | 0.740 / 0.955 |

- P1 (P-A3): PASS {42: True, 43: True, 44: True}
- P2 (P-TXT, Δ S_obj ≥ 0.18): PASS — Δ codon +0.711, +0.599, +0.738; Δ codeword +0.519, +0.579, +0.601
- P3 (R(other_object) > 0 and > OFF): PASS
- retrieval Δ mAP@R text − OFF: +0.1048, +0.1047, +0.0891; text − unfilled C1 (addendum V): +nan, +nan, +nan
- codebook-mean sibling S_obj: +0.072, +0.079, -0.055; S4: +0.205, +0.093, +0.117

Codon → word decoding (concept mAP, held-out rows): own-slot D[j, j] text / OFF, mean over seeds; own-slot advantage text / OFF; seeds with text > OFF

- primary: own 0.562 / 0.447; advantage +0.148 / -0.001; text > OFF (own) 3/3
- other_object: own 0.652 / 0.583; advantage +0.060 / -0.014; text > OFF (own) 3/3
- action: own 0.554 / 0.482; advantage +0.065 / +0.000; text > OFF (own) 3/3
- scene: own 0.605 / 0.485; advantage +0.147 / +0.006; text > OFF (own) 3/3

Slot × axis matrix R[slot, axis] (rows slots 1–4, columns primary / other_object / action / scene), mean over seeds:

- text slot 1: +0.896 +0.002 -0.084 -0.342
- text slot 2: -0.286 +0.494 -0.272 -0.162
- text slot 3: -0.686 -0.674 +0.124 -0.649
- text slot 4: -0.270 -0.016 +0.168 +0.847
- OFF  slot 1: +0.081 +0.034 +0.020 +0.059
- OFF  slot 2: -0.095 -0.055 -0.050 -0.070
- OFF  slot 3: -0.012 +0.021 +0.019 +0.015
- OFF  slot 4: +0.019 -0.009 +0.008 -0.007

Epoch sensitivity (mean over seeds; text student / OFF): mAP@R, codon S4, S_obj, R(other_object), slot cos

- e004: mAP 0.607 / 0.575; codon_S4 +0.187 / -0.013; codon_Sobj +0.141 / -0.001; codon_R_C_other_object -0.027 / +0.028; cos 0.959 / 0.997
- e009: mAP 0.619 / 0.559; codon_S4 +0.234 / -0.010; codon_Sobj +0.251 / +0.006; codon_R_C_other_object +0.136 / +0.013; cos 0.945 / 0.997
- e014: mAP 0.627 / 0.544; codon_S4 +0.353 / -0.024; codon_Sobj +0.389 / -0.059; codon_R_C_other_object +0.239 / -0.099; cos 0.912 / 0.997
- e019: mAP 0.630 / 0.532; codon_S4 +0.453 / -0.041; codon_Sobj +0.489 / -0.053; codon_R_C_other_object +0.286 / -0.086; cos 0.848 / 0.997
- e024: mAP 0.629 / 0.525; codon_S4 +0.465 / -0.021; codon_Sobj +0.620 / -0.016; codon_R_C_other_object +0.374 / -0.071; cos 0.792 / 0.995
- e029: mAP 0.626 / 0.519; codon_S4 +0.613 / -0.005; codon_Sobj +0.740 / +0.001; codon_R_C_other_object +0.544 / -0.018; cos 0.767 / 0.990
- e034: mAP 0.623 / 0.517; codon_S4 +0.630 / -0.005; codon_Sobj +0.806 / -0.001; codon_R_C_other_object +0.641 / -0.026; cos 0.750 / 0.975
- e039: mAP 0.618 / 0.519; codon_S4 +0.590 / +0.009; codon_Sobj +0.695 / +0.013; codon_R_C_other_object +0.494 / -0.055; cos 0.748 / 0.957

## P4 label information of each slot's codon (nMI minus shuffled; evaluation-only labels)

- N44: mean over 80 categories, slot 2 text 0.2245, 0.2158, 0.2267 / OFF 0.1783, 0.1866, 0.1743 → P4 PASS
- N39: mean over 80 categories, slot 2 text 0.2270, 0.2254, 0.2184 / OFF 0.1849, 0.1720, 0.1746 → P4 PASS

## P5 axis permutation (1,2,3,0) at N44

- R[slot 4, primary] +0.842, +0.995, +0.898; R[slot 1, primary] -0.493, -0.361, -0.189 → FOLLOWS
- R[slot 1, other_object] +0.277, +0.469, +0.675 vs R[slot 2, other_object] -0.483, -0.544, -0.875 → new axis moves: True
- permuted matrix (mean): -0.348 +0.474 -0.259 -0.110 | -0.650 -0.634 +0.196 -0.509 | -0.252 +0.044 +0.045 +0.786 | +0.912 -0.062 -0.026 -0.433
- permuted val mAP@R: 0.631, 0.603, 0.618

