# SRB-s42 — MS-COCO A-layer comparison, CURRENT s42 vs 9 unsupervised binary baselines (15 checkpoint rows)

Sources: performance values, supports, chance, coverage and intervals from `out_s42/score/SRB_s42.json` sha256 fc74f37970fe0b99502440c2b2cf30c741dfa0c7eaf22b25e24dd06c7211713b (run 2026-11-26 14:52:38–14:53:59 KST, rc 0). Epoch, protocol-last-epoch and checkpoint sha256 from the extraction sidecars; the status of rows not scored from manifest v2. No score is recomputed.

**Status.** substitute-feature exploratory comparison; post hoc on the selection validation set (E* was chosen on the same 1,000 validation queries by the D6 raw 15-base Hamming mAP@R). A layer = whole-code semantic retrieval; not evidence of slot-level interpretability. Non-inferiority: not tested (no justified margin).

**[2026-11-29 04:27 KST 연결 — 역사적 native-bit 비교]** 이 표의 수치와 bootstrap 구간은 baseline native 30-bit bit Hamming 대 우리 15-nt nucleotide Hamming 비교의 결과로 보존한다. 같은 DNA 공간(15 nt pair-packed, 그리고 같은 GC/run 제약의 dp_base_hamming_v1 투영; 우리 BIOG global-first와 동점 규칙은 다름)의 재채점은 `../dna/out_20261129/SRB_DNA_s42_TABLE.md`(v2 d629bcf1, JSON 307994c6)에 있다. 그 표는 구간 없는 탐색 점추정이므로 이 표의 구간·판정 표시를 옮기지 않는다. 예: packbio에서 CURRENT − CIBHash E* O-p +.005568, CURRENT − CroVCA E* nDCG10 +.004168, CURRENT − SDC E* nDCG1000 +.027324. 공식 test에 대한 비교가 아니다.

- Distances: baselines use their native 30-bit code with bit Hamming (0..30); CURRENT uses the final BIOG 15-nt DNA with nucleotide Hamming (0..15). The stored bit budget is the same (30); the distance definitions are not.
- E* rows were chosen by the D6 raw-15 rule on these same 1,000 validation queries; CURRENT was also exposed to this selection-validation set. No assumption that the two selection biases are equal or cancel.
- Δ = CURRENT s42 − baseline. Intervals: paired query bootstrap (1,000, seed 0), conditional on the fixed 1,000 queries, uncorrected for the many comparisons; they do not cover checkpoint-selection or seed uncertainty.
- 15 checkpoint rows = 9 methods (E* + last-saved), not 15 independent methods. The same 30-bit storage budget is not the same distance definition.
- Features: substitute CLIP features (sha256 457da7b3…, one identity for all 15 rows). The OH e199 anchor is a comparison observed on that OH head and this fixed population; it is not a bound for other heads or populations. OH's ±1 output is not evidence of internal latent-margin stability.

## 1. Rows, roles and epochs

| method | row | epoch | protocol last epoch | is last | checkpoint sha256 (new observation unless noted) |
|---|---|---|---|---|---|
| cibhash | E* | 4 | 59 | False | 006be5615750… |
| cibhash | last-saved | 59 | 59 | True | 3fc5fc7cfd8d… |
| cimon | E* | 139 | 149 | False | 2ad77cbf69ca… |
| cimon | last-saved | 149 | 149 | True | 53a46bfbf390… |
| mls3rduh | E* | 149 | 149 | True | 53a385c3cc4d… |
| mls3rduh | last-saved | — | — | — | not scored separately: same_as_estar |
| greedyhash | E* | 59 | 59 | True | f89bc34eeb7e… |
| greedyhash | last-saved | — | — | — | not scored separately: same_as_estar |
| bihalf | E* | 119 | 149 | False | bdba803b7360… |
| bihalf | last-saved | 149 | 149 | True | df38821f10d0… |
| oh | E* | 169 | 199 | False | 26a8620a7c56… |
| oh | last-saved | 199 | 199 | True | 6dbdc9ae15dc… (matches 11-09 record) |
| sdc_paper | E* | 94 | 99 | False | dcf6eed25038… |
| sdc_paper | last-saved | 99 | 99 | True | f8692715b454… |
| hhch | E* | 64 | 79 | False | 496990c23cc0… |
| hhch | last-saved | 79 | 79 | True | e92cb48e3405… |
| crovca | E* | 4 | 4 | True | 9725fc595c28… |
| crovca | last-saved | — | — | — | not scored separately: NA; only epoch_004 saved |

## 2. AP@R (R 5000) per axis and graded nDCG — values

| row | AP O | AP O-p | AP A | AP L | AP A1 | AP L1 | ndcg10 | ndcg100 | ndcg1000 |
|---|---|---|---|---|---|---|---|---|---|
| CURRENT_s42 | 0.469 | 0.377 | 0.214 | 0.410 | 0.266 | 0.375 | 0.470 | 0.509 | 0.523 |
| cibhash_estar | 0.463 | 0.415 | 0.209 | 0.404 | 0.253 | 0.384 | 0.479 | 0.518 | 0.545 |
| cibhash_final | 0.425 | 0.375 | 0.201 | 0.374 | 0.235 | 0.335 | 0.495 | 0.528 | 0.509 |
| cimon_estar | 0.432 | 0.339 | 0.208 | 0.298 | 0.282 | 0.329 | 0.366 | 0.396 | 0.508 |
| cimon_final | 0.432 | 0.340 | 0.209 | 0.297 | 0.282 | 0.329 | 0.366 | 0.396 | 0.508 |
| mls3rduh_estar | 0.362 | 0.284 | 0.190 | 0.262 | 0.257 | 0.294 | 0.312 | 0.339 | 0.470 |
| greedyhash_estar | 0.318 | 0.179 | 0.169 | 0.187 | 0.234 | 0.208 | 0.248 | 0.268 | 0.386 |
| bihalf_estar | 0.452 | 0.358 | 0.219 | 0.298 | 0.293 | 0.329 | 0.364 | 0.411 | 0.509 |
| bihalf_final | 0.451 | 0.357 | 0.219 | 0.297 | 0.293 | 0.329 | 0.363 | 0.410 | 0.509 |
| oh_estar | 0.470 | 0.411 | 0.216 | 0.377 | 0.282 | 0.378 | 0.431 | 0.484 | 0.545 |
| oh_final | 0.469 | 0.412 | 0.217 | 0.378 | 0.283 | 0.379 | 0.433 | 0.485 | 0.545 |
| sdc_paper_estar | 0.461 | 0.428 | 0.213 | 0.401 | 0.252 | 0.363 | 0.502 | 0.553 | 0.537 |
| sdc_paper_final | 0.461 | 0.428 | 0.211 | 0.402 | 0.250 | 0.364 | 0.501 | 0.554 | 0.538 |
| hhch_estar | 0.240 | 0.096 | 0.126 | 0.119 | 0.174 | 0.133 | 0.157 | 0.181 | 0.251 |
| hhch_final | 0.238 | 0.094 | 0.128 | 0.118 | 0.174 | 0.136 | 0.157 | 0.180 | 0.251 |
| crovca_estar | 0.501 | 0.463 | 0.207 | 0.399 | 0.261 | 0.384 | 0.481 | 0.544 | 0.554 |
| chance | 0.198 | 0.048 | 0.110 | 0.069 | 0.154 | 0.085 | 0.082 | 0.101 | 0.182 |
| support (queries) | 1000 | 999 | 513 | 458 | 851 | 681 | 1000 | 1000 | 1000 |

## 3. Δ = CURRENT − baseline, AP@R per axis and nDCG (paired bootstrap 95 % interval, uncorrected)

Class from the exact interval ends: ▲ lower end > 0, ▼ upper end < 0, ○ contains 0. A printed +0.000 / −0.000 end is rounding; read the class mark (e.g. SDC O: E* lo +0.000336 ▲, last-saved lo −0.000077 ○). Each row is its own fixed checkpoint; the E* and last-saved rows are reported separately and neither is a new selection.

| row | Δ AP O | Δ AP O-p | Δ AP A | Δ AP L | Δ AP A1 | Δ AP L1 | Δ ndcg10 | Δ ndcg100 | Δ ndcg1000 |
|---|---|---|---|---|---|---|---|---|---|
| cibhash_estar | +0.006 [-0.001, +0.014] ○ | -0.038 [-0.048, -0.028] ▼ | +0.004 [-0.002, +0.010] ○ | +0.005 [-0.010, +0.020] ○ | +0.013 [+0.008, +0.018] ▲ | -0.009 [-0.020, +0.001] ○ | -0.009 [-0.020, +0.000] ○ | -0.008 [-0.018, +0.001] ○ | -0.023 [-0.029, -0.016] ▼ |
| cibhash_final | +0.045 [+0.037, +0.052] ▲ | +0.002 [-0.008, +0.010] ○ | +0.013 [+0.006, +0.019] ▲ | +0.036 [+0.021, +0.048] ▲ | +0.031 [+0.025, +0.036] ▲ | +0.039 [+0.029, +0.050] ▲ | -0.026 [-0.036, -0.016] ▼ | -0.018 [-0.027, -0.011] ▼ | +0.014 [+0.007, +0.020] ▲ |
| cimon_estar | +0.037 [+0.027, +0.048] ▲ | +0.039 [+0.027, +0.050] ▲ | +0.006 [-0.001, +0.011] ○ | +0.112 [+0.095, +0.130] ▲ | -0.016 [-0.022, -0.010] ▼ | +0.046 [+0.033, +0.058] ▲ | +0.103 [+0.091, +0.115] ▲ | +0.113 [+0.102, +0.125] ▲ | +0.014 [+0.007, +0.022] ▲ |
| cimon_final | +0.038 [+0.028, +0.048] ▲ | +0.037 [+0.026, +0.049] ▲ | +0.005 [-0.001, +0.011] ○ | +0.113 [+0.095, +0.130] ▲ | -0.016 [-0.022, -0.010] ▼ | +0.046 [+0.033, +0.058] ▲ | +0.104 [+0.091, +0.116] ▲ | +0.113 [+0.102, +0.125] ▲ | +0.015 [+0.007, +0.022] ▲ |
| mls3rduh_estar | +0.107 [+0.097, +0.118] ▲ | +0.093 [+0.082, +0.105] ▲ | +0.024 [+0.017, +0.031] ▲ | +0.148 [+0.130, +0.166] ▲ | +0.009 [+0.003, +0.014] ▲ | +0.081 [+0.069, +0.094] ▲ | +0.158 [+0.146, +0.170] ▲ | +0.170 [+0.158, +0.182] ▲ | +0.053 [+0.044, +0.060] ▲ |
| greedyhash_estar | +0.151 [+0.139, +0.163] ▲ | +0.198 [+0.186, +0.209] ▲ | +0.045 [+0.038, +0.052] ▲ | +0.223 [+0.205, +0.241] ▲ | +0.032 [+0.026, +0.037] ▲ | +0.167 [+0.154, +0.180] ▲ | +0.221 [+0.208, +0.234] ▲ | +0.242 [+0.229, +0.254] ▲ | +0.137 [+0.128, +0.145] ▲ |
| bihalf_estar | +0.017 [+0.006, +0.029] ▲ | +0.020 [+0.007, +0.032] ▲ | -0.005 [-0.011, +0.001] ○ | +0.112 [+0.093, +0.131] ▲ | -0.028 [-0.034, -0.022] ▼ | +0.045 [+0.032, +0.058] ▲ | +0.106 [+0.092, +0.120] ▲ | +0.099 [+0.085, +0.112] ▲ | +0.014 [+0.006, +0.022] ▲ |
| bihalf_final | +0.018 [+0.006, +0.029] ▲ | +0.020 [+0.007, +0.032] ▲ | -0.005 [-0.011, +0.001] ○ | +0.112 [+0.094, +0.132] ▲ | -0.028 [-0.034, -0.022] ▼ | +0.046 [+0.032, +0.058] ▲ | +0.107 [+0.092, +0.120] ▲ | +0.099 [+0.086, +0.112] ▲ | +0.014 [+0.006, +0.022] ▲ |
| oh_estar | -0.001 [-0.009, +0.008] ○ | -0.034 [-0.044, -0.025] ▼ | -0.002 [-0.008, +0.003] ○ | +0.033 [+0.017, +0.048] ▲ | -0.016 [-0.022, -0.011] ▼ | -0.003 [-0.015, +0.008] ○ | +0.038 [+0.027, +0.049] ▲ | +0.025 [+0.015, +0.035] ▲ | -0.022 [-0.029, -0.015] ▼ |
| oh_final | -0.000 [-0.009, +0.009] ○ | -0.035 [-0.045, -0.026] ▼ | -0.003 [-0.009, +0.003] ○ | +0.032 [+0.017, +0.047] ▲ | -0.017 [-0.023, -0.012] ▼ | -0.004 [-0.016, +0.007] ○ | +0.036 [+0.025, +0.047] ▲ | +0.024 [+0.014, +0.034] ▲ | -0.022 [-0.029, -0.015] ▼ |
| sdc_paper_estar | +0.009 [+0.000, +0.017] ▲ | -0.051 [-0.061, -0.042] ▼ | +0.001 [-0.006, +0.007] ○ | +0.009 [-0.004, +0.022] ○ | +0.014 [+0.009, +0.019] ▲ | +0.012 [+0.002, +0.022] ▲ | -0.032 [-0.043, -0.022] ▼ | -0.044 [-0.053, -0.035] ▼ | -0.015 [-0.022, -0.009] ▼ |
| sdc_paper_final | +0.008 [-0.000, +0.017] ○ | -0.051 [-0.061, -0.042] ▼ | +0.003 [-0.005, +0.009] ○ | +0.007 [-0.007, +0.020] ○ | +0.016 [+0.011, +0.021] ▲ | +0.010 [+0.001, +0.021] ▲ | -0.032 [-0.042, -0.021] ▼ | -0.044 [-0.053, -0.035] ▼ | -0.016 [-0.023, -0.009] ▼ |
| hhch_estar | +0.229 [+0.218, +0.240] ▲ | +0.281 [+0.268, +0.293] ▲ | +0.088 [+0.079, +0.096] ▲ | +0.291 [+0.270, +0.311] ▲ | +0.092 [+0.085, +0.098] ▲ | +0.241 [+0.228, +0.255] ▲ | +0.313 [+0.300, +0.326] ▲ | +0.328 [+0.316, +0.341] ▲ | +0.271 [+0.260, +0.282] ▲ |
| hhch_final | +0.231 [+0.220, +0.243] ▲ | +0.283 [+0.269, +0.296] ▲ | +0.086 [+0.077, +0.094] ▲ | +0.291 [+0.271, +0.312] ▲ | +0.091 [+0.085, +0.098] ▲ | +0.239 [+0.225, +0.254] ▲ | +0.313 [+0.300, +0.326] ▲ | +0.330 [+0.317, +0.342] ▲ | +0.271 [+0.260, +0.282] ▲ |
| crovca_estar | -0.032 [-0.041, -0.023] ▼ | -0.086 [-0.097, -0.077] ▼ | +0.007 [+0.000, +0.013] ▲ | +0.011 [-0.005, +0.026] ○ | +0.005 [-0.001, +0.010] ○ | -0.009 [-0.021, +0.001] ○ | -0.011 [-0.023, -0.000] ▼ | -0.035 [-0.044, -0.025] ▼ | -0.031 [-0.039, -0.024] ▼ |

### 3b. Where the E* and last-saved rows of the same method fall in a different interval class

| method | metric | E* Δ [interval] | last-saved Δ [interval] |
|---|---|---|---|
| cibhash | A/O/ap | +0.006244 [-0.001200, +0.014404] ○ | +0.044605 [+0.036811, +0.052247] ▲ |
| cibhash | A/O/p10 | +0.002972 [-0.010347, +0.015212] ○ | -0.014012 [-0.025501, -0.002740] ▼ |
| cibhash | A/O-p/ap | -0.038095 [-0.047629, -0.028411] ▼ | +0.001695 [-0.007549, +0.010398] ○ |
| cibhash | A/A/ap | +0.004439 [-0.001762, +0.010199] ○ | +0.012839 [+0.006323, +0.018908] ▲ |
| cibhash | A/L/ap | +0.005268 [-0.009988, +0.020239] ○ | +0.035655 [+0.021151, +0.048340] ▲ |
| cibhash | A/L/p10 | +0.031896 [+0.008658, +0.055443] ▲ | +0.012542 [-0.008667, +0.034395] ○ |
| cibhash | A/L1/ap | -0.009177 [-0.019587, +0.001331] ○ | +0.039336 [+0.029414, +0.050092] ▲ |
| cibhash | A/L1/p100 | +0.007547 [-0.006236, +0.022104] ○ | +0.014621 [+0.001891, +0.027561] ▲ |
| cibhash | A/graded/ndcg10 | -0.009378 [-0.020327, +0.000053] ○ | -0.025510 [-0.035850, -0.016233] ▼ |
| cibhash | A/graded/ndcg100 | -0.008098 [-0.017758, +0.000809] ○ | -0.018405 [-0.026502, -0.010904] ▼ |
| cibhash | A/graded/ndcg1000 | -0.022579 [-0.029352, -0.016430] ▼ | +0.013812 [+0.007328, +0.019776] ▲ |
| sdc_paper | A/O/ap | +0.008567 [+0.000336, +0.016572] ▲ | +0.008398 [-0.000077, +0.016759] ○ |

12 metric(s) differ; methods with both rows scored: cibhash, cimon, bihalf, oh, sdc_paper, hhch (mls3rduh / greedyhash final = same_as_estar, crovca final NA). A statement about a method's E* row does not carry over to its last-saved row.

## 4. Secondary: P@10 / P@100 per axis (values)

| row | P@10 O | P@10 O-p | P@10 A | P@10 L | P@10 A1 | P@10 L1 | P@100 O | P@100 O-p | P@100 A | P@100 L | P@100 A1 | P@100 L1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CURRENT_s42 | 0.878 | 0.730 | 0.377 | 0.596 | 0.556 | 0.655 | 0.813 | 0.637 | 0.308 | 0.501 | 0.498 | 0.584 |
| cibhash_estar | 0.875 | 0.752 | 0.374 | 0.565 | 0.552 | 0.640 | 0.817 | 0.665 | 0.294 | 0.490 | 0.494 | 0.577 |
| cibhash_final | 0.892 | 0.778 | 0.375 | 0.584 | 0.566 | 0.649 | 0.821 | 0.670 | 0.290 | 0.488 | 0.493 | 0.570 |
| cimon_estar | 0.755 | 0.591 | 0.314 | 0.431 | 0.500 | 0.524 | 0.698 | 0.510 | 0.278 | 0.362 | 0.468 | 0.471 |
| cimon_final | 0.755 | 0.589 | 0.317 | 0.430 | 0.501 | 0.530 | 0.697 | 0.511 | 0.280 | 0.361 | 0.468 | 0.472 |
| mls3rduh_estar | 0.699 | 0.507 | 0.276 | 0.365 | 0.451 | 0.462 | 0.646 | 0.437 | 0.244 | 0.316 | 0.428 | 0.414 |
| greedyhash_estar | 0.613 | 0.381 | 0.249 | 0.295 | 0.416 | 0.370 | 0.568 | 0.313 | 0.213 | 0.243 | 0.391 | 0.317 |
| bihalf_estar | 0.754 | 0.604 | 0.325 | 0.420 | 0.512 | 0.520 | 0.717 | 0.544 | 0.292 | 0.368 | 0.482 | 0.475 |
| bihalf_final | 0.754 | 0.604 | 0.324 | 0.419 | 0.511 | 0.520 | 0.716 | 0.544 | 0.292 | 0.367 | 0.482 | 0.474 |
| oh_estar | 0.834 | 0.687 | 0.335 | 0.521 | 0.513 | 0.587 | 0.787 | 0.623 | 0.293 | 0.460 | 0.479 | 0.540 |
| oh_final | 0.832 | 0.690 | 0.336 | 0.522 | 0.517 | 0.588 | 0.789 | 0.626 | 0.292 | 0.464 | 0.482 | 0.540 |
| sdc_paper_estar | 0.906 | 0.800 | 0.390 | 0.578 | 0.572 | 0.644 | 0.855 | 0.717 | 0.311 | 0.498 | 0.509 | 0.579 |
| sdc_paper_final | 0.906 | 0.803 | 0.387 | 0.577 | 0.574 | 0.643 | 0.855 | 0.717 | 0.309 | 0.499 | 0.509 | 0.578 |
| hhch_estar | 0.456 | 0.215 | 0.165 | 0.185 | 0.308 | 0.246 | 0.442 | 0.195 | 0.152 | 0.168 | 0.298 | 0.230 |
| hhch_final | 0.458 | 0.215 | 0.166 | 0.196 | 0.309 | 0.263 | 0.442 | 0.194 | 0.155 | 0.166 | 0.297 | 0.236 |
| crovca_estar | 0.902 | 0.796 | 0.345 | 0.541 | 0.537 | 0.611 | 0.855 | 0.729 | 0.287 | 0.486 | 0.488 | 0.566 |
| chance | 0.341 | 0.084 | 0.109 | 0.067 | 0.237 | 0.104 | 0.341 | 0.084 | 0.109 | 0.067 | 0.237 | 0.104 |

## 5. Coverage (same for every row)

| axis | query coverage (support) | queries without judged gallery | judged query-gallery pairs (of 9,000,000) | elements / observed row |
|---|---|---|---|---|
| O | 1.000 (1000) | 0 | 100.0000 % | 2.85 |
| O-p | 0.999 (999) | 1 | 99.5892 % | 2.32 |
| A | 0.513 (513) | 487 | 26.8413 % | 1.18 |
| L | 0.458 (458) | 542 | 20.4930 % | 1.26 |
| A1 | 0.851 (851) | 149 | 73.0536 % | 2.18 |
| L1 | 0.681 (681) | 319 | 46.9663 % | 1.94 |

Judged-pair share = 1 − judged_exclusion_rate_mean, where the json's rate is the mean over the full 1,000 × 9,000 judged mask. An unobserved pair means the axis was not judged for that pair; it does not mean the element is absent.

Graded nDCG: all 1,000 queries are scored (axes O, A, L), but over the 9,000,000 pairs the number of observed axes is 1: 57.6657 %, 2: 37.3343 %, 3: 5.0000 %. Graded coverage 100 % therefore does not mean that action and location were judged for every pair.

O-p is the sensitivity of O; A1 / L1 are ≥1-caption sensitivities of A / L (not independent axes).

## 6. Direction counts over the 15 rows (uncorrected descriptive counts, not a test)

| metric | interval above 0 | contains 0 | below 0 |
|---|---|---|---|
| A/O/ap | 10 | 4 | 1 |
| A/O/p10 | 10 | 1 | 4 |
| A/O/p100 | 10 | 2 | 3 |
| A/O-p/ap | 8 | 1 | 6 |
| A/O-p/p10 | 10 | 0 | 5 |
| A/O-p/p100 | 8 | 2 | 5 |
| A/A/ap | 6 | 9 | 0 |
| A/A/p10 | 11 | 4 | 0 |
| A/A/p100 | 13 | 2 | 0 |
| A/L/ap | 11 | 4 | 0 |
| A/L/p10 | 12 | 3 | 0 |
| A/L/p100 | 10 | 5 | 0 |
| A/A1/ap | 8 | 1 | 6 |
| A/A1/p10 | 11 | 2 | 2 |
| A/A1/p100 | 11 | 2 | 2 |
| A/L1/ap | 11 | 4 | 0 |
| A/L1/p10 | 11 | 4 | 0 |
| A/L1/p100 | 12 | 3 | 0 |
| A/graded/ndcg10 | 10 | 1 | 4 |
| A/graded/ndcg100 | 10 | 1 | 4 |
| A/graded/ndcg1000 | 9 | 0 | 6 |
