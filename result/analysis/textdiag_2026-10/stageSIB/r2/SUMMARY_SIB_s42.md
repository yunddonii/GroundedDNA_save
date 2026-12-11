# SIB r2 (corrected negative-relation contract) — semantic-neighbourhood conditional-IB surrogate (SIB0 beta 0, SIBb01 beta .1) vs the working parent (seed 42)

Same command as the parent through sib_entry.py: the local instance NT-Xent and the diagonal text-DNA NT-Xent are replaced by graph
multi-positive contrastives (clean pre-VQ local tokens; RAW 64-codon distributions vs captions), global keeps the aug0/aug1 visual-token
NT-Xent at lambda/5 (a retrieval surrogate, not full-DNA sufficiency), R = pair JS / log 2 on trusted pseudo-caption edges (beta 0 / .1).
UOT teacher / student kept; balanced batches; clean main forward (EMA once), caption-free aux forwards (no EMA). Readings: validation
queries -> full opt_train DB, final BIOG, existing scorers (default path). CURRENT is an extra benchmark; SIBb01 vs SIB0 is the beta
control. Seed 42 = screening only; no test.

## coco_T10W15

Graph coverage (rows with >= 1 trusted edge / valid rows): C_primary_object 0.639 (15635 edges); C_other_object 0.224 (5548 edges); C_action 0.050 (1502 edges); C_scene_type 0.354 (7194 edges)

### SIB0r2 (seed 42)

| reading | CURRENT -> arm |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.5640 (Δ -0.0620) |
| U/N | 0.4637 -> 0.5553 (Δ +0.0917) |
| pair collision | 1.466e-03 -> 1.481e-03 |
| singleton fraction / largest bucket | 0.351 / 105 -> 0.457 / 160 |
| S4 | 0.5936 -> 0.3367 (Δ -0.2569) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 3.816 / 3.825 / 4.066 / 5.578 (rel -38.0% / -24.0% / +9.7% / +7.5%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.499 / 0.622 / 0.469 / 0.560 |
| near: absolute P(share given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.053 / 0.032 / 0.020 / 0.124 |
| validity / length | 1.0 / 15 |
| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | 0.438 / 0.484 / 0.457 -> 0.148 / 0.234 / 0.230 |
| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | 0.0528 / 0.664 / 0.346 / 2.011; 9.7 / 9.2 / 8.5 / 9.0 |
| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | 1.379 / 1.492 / 1.761 / 1.498 / 3.812 / 3.849 / 3.739 / 3.847; 0.881 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved: no; useful collision claim: no

### SIBb01r2 (seed 42)

| reading | CURRENT -> arm |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.5648 (Δ -0.0612) |
| U/N | 0.4637 -> 0.5263 (Δ +0.0627) |
| pair collision | 1.466e-03 -> 1.746e-03 |
| singleton fraction / largest bucket | 0.351 / 105 -> 0.424 / 134 |
| S4 | 0.5936 -> 0.3225 (Δ -0.2711) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 4.473 / 3.877 / 4.020 / 4.950 (rel -27.3% / -23.0% / +8.4% / -4.6%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.492 / 0.633 / 0.465 / 0.562 |
| near: absolute P(share given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.056 / 0.036 / 0.030 / 0.106 |
| validity / length | 1.0 / 15 |
| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | 0.438 / 0.484 / 0.457 -> 0.148 / 0.293 / 0.285 |
| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | 0.0378 / 0.665 / 0.323 / 2.011; 9.7 / 9.2 / 8.5 / 9.0 |
| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | 1.513 / 1.539 / 1.732 / 1.452 / 3.858 / 3.813 / 3.748 / 3.737; 0.911 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved: no; useful collision claim: no

Beta effect (SIBb01r2 − SIB0r2): mAP +0.0008, U/N -0.0290, pair +2.65e-04, S4 -0.0142, own rel +17.2% / +1.4% / -1.1% / -11.3%.

## nus_base

Graph coverage (rows with >= 1 trusted edge / valid rows): C_primary_object 0.769 (19266 edges); C_condition 0.032 (856 edges); C_action 0.122 (3296 edges); C_scene_type 0.296 (6089 edges)

### SIB0r2 (seed 42)

| reading | CURRENT -> arm |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.7001 (Δ +0.0072) |
| U/N | 0.5484 -> 0.7801 (Δ +0.2317) |
| pair collision | 1.335e-03 -> 1.677e-04 |
| singleton fraction / largest bucket | 0.435 / 212 -> 0.680 / 43 |
| S4 | 0.7002 -> 0.5986 (Δ -0.1016) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 5.389 / 3.040 / 4.997 / 4.962 (rel -16.4% / -8.1% / -37.4% / -2.2%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.389 / 0.736 / 0.578 / 0.499 |
| near: absolute P(share given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.039 / 0.232 / 0.038 / 0.101 |
| validity / length | 1.0 / 15 |
| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | 0.336 / 0.402 / 0.371 -> 0.059 / 0.109 / 0.102 |
| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | 0.1593 / 0.747 / 0.701 / 2.081; 10.4 / 8.1 / 8.6 / 8.8 |
| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | 2.030 / 2.351 / 2.221 / 2.002 / 3.971 / 3.991 / 3.993 / 4.009; 0.550 |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved: yes; useful collision claim: no

### SIBb01r2 (seed 42)

| reading | CURRENT -> arm |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6969 (Δ +0.0041) |
| U/N | 0.5484 -> 0.7194 (Δ +0.1710) |
| pair collision | 1.335e-03 -> 3.019e-04 |
| singleton fraction / largest bucket | 0.435 / 212 -> 0.606 / 57 |
| S4 | 0.7002 -> 0.6787 (Δ -0.0215) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 5.556 / 3.019 / 6.302 / 4.315 (rel -13.8% / -8.7% / -21.0% / -14.9%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.378 / 0.724 / 0.584 / 0.478 |
| near: absolute P(share given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.046 / 0.194 / 0.018 / 0.079 |
| validity / length | 1.0 / 15 |
| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | 0.336 / 0.402 / 0.371 -> 0.059 / 0.164 / 0.141 |
| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | 0.0869 / 0.750 / 0.709 / 2.081; 10.4 / 8.1 / 8.6 / 8.8 |
| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | 2.234 / 2.511 / 2.704 / 2.339 / 4.023 / 3.992 / 4.047 / 4.029; 0.643 |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved: yes; useful collision claim: no

Beta effect (SIBb01r2 − SIB0r2): mAP -0.0031, U/N -0.0607, pair +1.34e-04, S4 +0.0801, own rel +3.1% / -0.7% / +26.1% / -13.0%.

## flickr25k_base

Graph coverage (rows with >= 1 trusted edge / valid rows): C_primary_object 0.870 (9444 edges); C_condition 0.006 (83 edges); C_action 0.057 (675 edges); C_scene_type 0.087 (754 edges)

### SIB0r2 (seed 42)

| reading | CURRENT -> arm |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7704 (Δ +0.0279) |
| U/N | 0.5364 -> 0.5887 (Δ +0.0522) |
| pair collision | 1.959e-03 -> 1.956e-03 |
| singleton fraction / largest bucket | 0.428 / 72 -> 0.455 / 119 |
| S4 | 0.4470 -> 0.3449 (Δ -0.1021) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 3.998 / 2.360 / 2.378 / 3.357 (rel -32.7% / +4.6% / -47.6% / -4.5%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.348 / 0.682 / 0.492 / 0.464 |
| near: absolute P(share given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.052 / 0.116 / 0.019 / 0.063 |
| validity / length | 1.0 / 15 |
| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | 0.371 / 0.434 / 0.402 -> 0.145 / 0.289 / 0.266 |
| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | 0.1048 / 1.027 / 1.083 / 2.011; 13.3 / 2.3 / 10.2 / 10.2 |
| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | 1.975 / 1.863 / 2.204 / 1.550 / 3.590 / 3.257 / 3.671 / 3.282; 0.800 |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved: yes; useful collision claim: no

### SIBb01r2 (seed 42)

| reading | CURRENT -> arm |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7700 (Δ +0.0275) |
| U/N | 0.5364 -> 0.5542 (Δ +0.0178) |
| pair collision | 1.959e-03 -> 1.691e-03 |
| singleton fraction / largest bucket | 0.428 / 72 -> 0.418 / 100 |
| S4 | 0.4470 -> 0.1646 (Δ -0.2824) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 2.681 / 2.129 / 1.426 / 2.617 (rel -54.9% / -5.7% / -68.6% / -25.5%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.340 / 0.672 / 0.483 / 0.457 |
| near: absolute P(share given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.038 / 0.145 / 0.020 / 0.065 |
| validity / length | 1.0 / 15 |
| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | 0.371 / 0.434 / 0.402 -> 0.125 / 0.293 / 0.270 |
| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | 0.0732 / 1.049 / 1.096 / 2.011; 13.3 / 2.3 / 10.2 / 10.2 |
| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | 2.358 / 1.823 / 2.381 / 1.588 / 3.690 / 3.144 / 3.702 / 3.149; 0.825 |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved: yes; useful collision claim: no

Beta effect (SIBb01r2 − SIB0r2): mAP -0.0003, U/N -0.0344, pair -2.65e-04, S4 -0.1803, own rel -32.9% / -9.8% / -40.0% / -22.0%.

Seed-42 screen guard SIB0r2: FAIL (0 / 3 pass)
Seed-42 screen guard SIBb01r2: FAIL (0 / 3 pass)

Limits: R is a conditional-IB surrogate on RAW soft codons under pseudo-caption edges (not the true semantic I(X;C|S), not final-BIOG MI);
the global visual-token NT-Xent is a retrieval surrogate, not a full-DNA sufficiency objective; axes with little graph coverage are untested.
