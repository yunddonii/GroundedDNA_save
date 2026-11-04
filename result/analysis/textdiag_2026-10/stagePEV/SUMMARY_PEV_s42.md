# PEV — patch evidence before codeword selection (MEAN / LSE) vs the working parent (seeds 42)

Same command as the parent with pev_entry.py --pev mean|lse (centered-L2 patch scores; MEAN = alpha-weighted mean, LSE = tau_p log-sum-exp;
pi = softmax(e / tau_c), STE, hard = one codeword; EMA / commitment on the selected evidence mu; text-code KL / usage on pi; global and text
paths unchanged). From scratch, same seed / epochs / data order. Readings: validation queries -> full opt_train DB, final BIOG 15 nt; the
existing scorers through the entry. Guard = selection_policy final-BIOG screen guard. Seed 42 = screening only; no test.

## coco_T10W15

### PEVM seed 42 (tau source trained_parent_reference, tau_p 0.14937, tau_c 0.48764)

| reading | CURRENT -> PEVM |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.5908 (Δ -0.0352) |
| U/N (BIOG) | 0.4637 -> 0.2773 (Δ -0.1863) |
| pair collision (BIOG) | 1.466e-03 -> 3.621e-03 |
| tuple -> RAW -> BIOG U/N | 0.510 / 0.470 / 0.464 -> 0.331 / 0.299 / 0.277 |
| tuple -> RAW -> BIOG pair collision | 0.00126 / 0.00143 / 0.00147 -> 0.00300 / 0.00348 / 0.00362 |
| parent 5-tuple pairs split / newly merged tuple pairs (DB 9000) | 0.410 of 51133 / 91363 |
| parent same-BIOG pairs split / newly merged BIOG pairs | 0.402 of 59381 / 111103 |
| S4 | 0.5936 -> 0.1888 (Δ -0.4048) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 3.900 / 2.678 / 2.433 / 3.405 (rel -36.6% / -46.8% / -34.4% / -34.4%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.519 / 0.618 / 0.518 / 0.550 |
| near: P(element shared given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.046 / 0.030 / 0.025 / 0.120 |
| validity / length (PEVM) | 1.0 / 15 |
| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.438 / 0.484 / 0.457 -> 0.547 / 0.621 / 0.578 |
| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | 5.152 / 3.172 / 2.983 / 1.450 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

### PEVL seed 42 (tau source trained_parent_reference, tau_p 0.14937, tau_c 0.48764)

| reading | CURRENT -> PEVL |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6260 -> 0.6074 (Δ -0.0186) |
| U/N (BIOG) | 0.4637 -> 0.4144 (Δ -0.0492) |
| pair collision (BIOG) | 1.466e-03 -> 3.387e-03 |
| tuple -> RAW -> BIOG U/N | 0.510 / 0.470 / 0.464 -> 0.466 / 0.423 / 0.414 |
| tuple -> RAW -> BIOG pair collision | 0.00126 / 0.00143 / 0.00147 -> 0.00246 / 0.00308 / 0.00339 |
| parent 5-tuple pairs split / newly merged tuple pairs (DB 9000) | 0.493 of 51133 / 73709 |
| parent same-BIOG pairs split / newly merged BIOG pairs | 0.434 of 59381 / 103526 |
| S4 | 0.5936 -> 0.3458 (Δ -0.2478) |
| own lift per axis | 6.156 / 5.035 / 3.708 / 5.187 -> 5.543 / 5.093 / 4.890 / 5.409 (rel -10.0% / +1.2% / +31.9% / +4.3%) |
| codon-only decoding AP per axis | 0.556 / 0.658 / 0.580 / 0.584 -> 0.511 / 0.632 / 0.543 / 0.562 |
| near: P(element shared given d = 1) per axis | 0.077 / 0.036 / 0.032 / 0.134 -> 0.052 / 0.031 / 0.033 / 0.121 |
| validity / length (PEVL) | 1.0 / 15 |
| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.438 / 0.484 / 0.457 -> 0.262 / 0.344 / 0.324 |
| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | 1.426 / 1.761 / 1.262 / 1.865 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

MEAN vs LSE (seed 42): Δ(LSE − MEAN) mAP +0.0167, U/N +0.1371, pair -2.34e-04, S4 +0.1570; tuple split 0.410 vs 0.493, new merges 91363 vs 73709.

## nus_base

### PEVM seed 42 (tau source trained_parent_reference, tau_p 0.11399, tau_c 0.36663)

| reading | CURRENT -> PEVM |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6701 (Δ -0.0227) |
| U/N (BIOG) | 0.5484 -> 0.4324 (Δ -0.1160) |
| pair collision (BIOG) | 1.335e-03 -> 1.758e-03 |
| tuple -> RAW -> BIOG U/N | 0.621 / 0.566 / 0.548 -> 0.485 / 0.443 / 0.432 |
| tuple -> RAW -> BIOG pair collision | 0.00074 / 0.00128 / 0.00133 -> 0.00145 / 0.00171 / 0.00176 |
| parent 5-tuple pairs split / newly merged tuple pairs (DB 9450) | 0.501 of 32816 / 48333 |
| parent same-BIOG pairs split / newly merged BIOG pairs | 0.629 of 59602 / 56396 |
| S4 | 0.7002 -> 0.5007 (Δ -0.1995) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 5.089 / 2.313 / 5.916 / 4.077 (rel -21.0% / -30.1% / -25.9% / -19.6%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.420 / 0.696 / 0.613 / 0.494 |
| near: P(element shared given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.060 / 0.229 / 0.030 / 0.108 |
| validity / length (PEVM) | 1.0 / 15 |
| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.336 / 0.402 / 0.371 -> 0.355 / 0.453 / 0.395 |
| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | 4.786 / 3.846 / 0.606 / 0.780 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

### PEVL seed 42 (tau source trained_parent_reference, tau_p 0.11399, tau_c 0.36663)

| reading | CURRENT -> PEVL |
|---|---|
| val mAP@R (full DB, BIOG) | 0.6929 -> 0.6868 (Δ -0.0061) |
| U/N (BIOG) | 0.5484 -> 0.6197 (Δ +0.0713) |
| pair collision (BIOG) | 1.335e-03 -> 8.221e-04 |
| tuple -> RAW -> BIOG U/N | 0.621 / 0.566 / 0.548 -> 0.704 / 0.627 / 0.620 |
| tuple -> RAW -> BIOG pair collision | 0.00074 / 0.00128 / 0.00133 -> 0.00053 / 0.00081 / 0.00082 |
| parent 5-tuple pairs split / newly merged tuple pairs (DB 9450) | 0.718 of 32816 / 14577 |
| parent same-BIOG pairs split / newly merged BIOG pairs | 0.714 of 59602 / 19685 |
| S4 | 0.7002 -> 0.6836 (Δ -0.0166) |
| own lift per axis | 6.444 / 3.308 / 7.979 / 5.073 -> 6.461 / 2.624 / 6.086 / 3.743 (rel +0.3% / -20.7% / -23.7% / -26.2%) |
| codon-only decoding AP per axis | 0.425 / 0.748 / 0.643 / 0.513 -> 0.420 / 0.728 / 0.624 / 0.479 |
| near: P(element shared given d = 1) per axis | 0.051 / 0.251 / 0.026 / 0.145 -> 0.047 / 0.221 / 0.051 / 0.087 |
| validity / length (PEVL) | 1.0 / 15 |
| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.336 / 0.402 / 0.371 -> 0.199 / 0.285 / 0.262 |
| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | 1.898 / 2.769 / 1.266 / 1.618 |

guard: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): yes; useful collision-improvement claim (also needs the guard): no

MEAN vs LSE (seed 42): Δ(LSE − MEAN) mAP +0.0166, U/N +0.1873, pair -9.36e-04, S4 +0.1829; tuple split 0.501 vs 0.718, new merges 48333 vs 14577.

## flickr25k_base

### PEVM seed 42 (tau source trained_parent_reference, tau_p 0.14974, tau_c 0.31725)

| reading | CURRENT -> PEVM |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.7273 (Δ -0.0152) |
| U/N (BIOG) | 0.5364 -> 0.4662 (Δ -0.0702) |
| pair collision (BIOG) | 1.959e-03 -> 2.443e-03 |
| tuple -> RAW -> BIOG U/N | 0.633 / 0.558 / 0.536 -> 0.538 / 0.485 / 0.466 |
| tuple -> RAW -> BIOG pair collision | 0.00131 / 0.00186 / 0.00196 -> 0.00171 / 0.00228 / 0.00244 |
| parent 5-tuple pairs split / newly merged tuple pairs (DB 4500) | 0.526 of 13271 / 11052 |
| parent same-BIOG pairs split / newly merged BIOG pairs | 0.551 of 19828 / 15818 |
| S4 | 0.4470 -> 0.2902 (Δ -0.1568) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 3.800 / 2.211 / 4.110 / 3.032 (rel -36.1% / -2.0% / -9.4% / -13.7%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.392 / 0.662 / 0.513 / 0.493 |
| near: P(element shared given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.042 / 0.159 / 0.027 / 0.065 |
| validity / length (PEVM) | 1.0 / 15 |
| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.371 / 0.434 / 0.402 -> 0.484 / 0.594 / 0.523 |
| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | 5.201 / 4.009 / 1.261 / 0.565 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

### PEVL seed 42 (tau source trained_parent_reference, tau_p 0.14974, tau_c 0.31725)

| reading | CURRENT -> PEVL |
|---|---|
| val mAP@R (full DB, BIOG) | 0.7425 -> 0.6677 (Δ -0.0748) |
| U/N (BIOG) | 0.5364 -> 0.4862 (Δ -0.0502) |
| pair collision (BIOG) | 1.959e-03 -> 1.656e-03 |
| tuple -> RAW -> BIOG U/N | 0.633 / 0.558 / 0.536 -> 0.670 / 0.534 / 0.486 |
| tuple -> RAW -> BIOG pair collision | 0.00131 / 0.00186 / 0.00196 -> 0.00058 / 0.00127 / 0.00166 |
| parent 5-tuple pairs split / newly merged tuple pairs (DB 4500) | 0.817 of 13271 / 3449 |
| parent same-BIOG pairs split / newly merged BIOG pairs | 0.746 of 19828 / 11732 |
| S4 | 0.4470 -> 0.0768 (Δ -0.3702) |
| own lift per axis | 5.944 / 2.257 / 4.537 / 3.514 -> 3.445 / 1.135 / 0.969 / 1.514 (rel -42.0% / -49.7% / -78.6% / -56.9%) |
| codon-only decoding AP per axis | 0.408 / 0.680 / 0.535 / 0.543 -> 0.382 / 0.567 / 0.453 / 0.505 |
| near: P(element shared given d = 1) per axis | 0.053 / 0.128 / 0.031 / 0.061 -> 0.022 / 0.079 / 0.028 / 0.054 |
| validity / length (PEVL) | 1.0 / 15 |
| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | 0.371 / 0.434 / 0.402 -> 0.230 / 0.320 / 0.293 |
| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | 3.333 / 3.271 / 0.668 / 1.633 |

guard: mAP delta >= -.008 ✗; U/N delta >= -.05 ✗; S4 delta >= 0 ✗; own lift rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL; collision metrics improved (U/N up and pair down): no; useful collision-improvement claim (also needs the guard): no

MEAN vs LSE (seed 42): Δ(LSE − MEAN) mAP -0.0596, U/N +0.0200, pair -7.86e-04, S4 -0.2134; tuple split 0.526 vs 0.817, new merges 11052 vs 3449.

Seed-42 screen guard: PEVM FAIL (0 / 3 pass); PEVL FAIL (0 / 3 pass). Screening material only (not adoption, not a 3-seed result);
no automatic 43 / 44 or combination. No test / refit / terminal change.
