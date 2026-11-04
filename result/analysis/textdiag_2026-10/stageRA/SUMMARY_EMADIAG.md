# EMA codebook diagnosis (2026-11-01) — v6 base finals, opt_train rows, validation, per-dataset means over seeds 42-44; no training

Paths (quantizer EMA frozen): Ta = train mode + captions + aug0 view at the FINAL checkpoint (a sample of what the EMA is written from; it does not
replay the EMA's aug0 / aug1 history over training); Tp = train mode + captions + plain view; D = eval, no captions, plain view (deployment). Tp vs D
changes captions / router AND train / eval mode together. Recentring (RC) = one euclidean mean step on half A (seed 0) of opt_train, local slots;
it changes centres, assignments, codon-head outputs and the BIOG DNA together. Retrieval: held-out val queries, global-first DNA, configured R 5000,
effective min(R, DB size). Offset = usage-weighted ||cell mean - c_k|| / slot pooled within-cell RMS spread (replaces the pre-registered per-cell
spread, undefined for 1-token cells — deviation recorded); 1/sqrt(tokens per cell) ≈ .08 (COCO / NUS), .12 (Flickr) is a simple reference scale under an
assumption, not a validated noise floor; the path-specific denominators differ, so offsets are not absolute distance increases.

## coco (n = 3; DB half sizes 4500 / 4500)

| path | relative quantisation error (slots 1-4) | centre offset / pooled spread | cells with < 2 tokens |
|---|---|---|---|
| Ta | 0.442 / 0.504 / 0.516 / 0.487 | 0.093 / 0.090 / 0.089 / 0.091 | 0.0 / 0.0 / 0.0 / 0.0 |
| Tp | 0.454 / 0.506 / 0.523 / 0.483 | 0.122 / 0.112 / 0.115 / 0.121 | 0.0 / 0.0 / 0.0 / 0.0 |
| D | 0.476 / 0.609 / 0.636 / 0.530 | 0.274 / 0.355 / 0.358 / 0.280 | 0.0 / 0.0 / 0.0 / 0.0 |

codeword agreement Ta-D 0.653 / 0.531 / 0.529 / 0.653; Tp-D 0.676 / 0.545 / 0.551 / 0.677; Ta-Tp 0.903 / 0.890 / 0.882 / 0.896

| DB | CURRENT | RC-Ta Δ (per seed) | RC-D Δ (per seed) |
|---|---|---|---|
| half B (not used for the fit) | 0.5595 | +0.0003 (+0.0026 / +0.0037 / -0.0053) | +0.0241 (+0.0256 / +0.0345 / +0.0121) |
| half A (fit half) | 0.5529 | +0.0001 (+0.0038 / +0.0030 / -0.0064) | +0.0244 (+0.0251 / +0.0353 / +0.0128) |

## nus (n = 3; DB half sizes 4725 / 4725)

| path | relative quantisation error (slots 1-4) | centre offset / pooled spread | cells with < 2 tokens |
|---|---|---|---|
| Ta | 0.456 / 0.498 / 0.482 / 0.465 | 0.184 / 0.185 / 0.189 / 0.187 | 0.0 / 0.0 / 0.0 / 0.0 |
| Tp | 0.470 / 0.500 / 0.488 / 0.465 | 0.198 / 0.199 / 0.199 / 0.203 | 0.0 / 0.0 / 0.0 / 0.0 |
| D | 0.474 / 0.539 / 0.512 / 0.478 | 0.274 / 0.287 / 0.322 / 0.276 | 0.0 / 1.0 / 0.3 / 0.0 |

codeword agreement Ta-D 0.660 / 0.581 / 0.544 / 0.657; Tp-D 0.705 / 0.631 / 0.580 / 0.718; Ta-Tp 0.844 / 0.824 / 0.821 / 0.829

| DB | CURRENT | RC-Ta Δ (per seed) | RC-D Δ (per seed) |
|---|---|---|---|
| half B (not used for the fit) | 0.6460 | -0.0007 (-0.0003 / -0.0007 / -0.0010) | +0.0107 (+0.0086 / +0.0129 / +0.0107) |
| half A (fit half) | 0.6470 | -0.0001 (-0.0001 / +0.0001 / -0.0004) | +0.0101 (+0.0078 / +0.0118 / +0.0107) |

## flickr25k (n = 3; DB half sizes 2250 / 2250)

| path | relative quantisation error (slots 1-4) | centre offset / pooled spread | cells with < 2 tokens |
|---|---|---|---|
| Ta | 0.421 / 0.474 / 0.459 / 0.444 | 0.226 / 0.235 / 0.219 / 0.222 | 0.0 / 0.0 / 0.0 / 0.0 |
| Tp | 0.432 / 0.477 / 0.466 / 0.446 | 0.233 / 0.250 / 0.226 / 0.235 | 0.0 / 0.0 / 0.0 / 0.0 |
| D | 0.441 / 0.494 / 0.466 / 0.461 | 0.269 / 0.294 / 0.303 / 0.285 | 2.7 / 6.3 / 3.7 / 3.0 |

codeword agreement Ta-D 0.678 / 0.566 / 0.591 / 0.640; Tp-D 0.746 / 0.635 / 0.628 / 0.718; Ta-Tp 0.817 / 0.765 / 0.787 / 0.797

| DB | CURRENT | RC-Ta Δ (per seed) | RC-D Δ (per seed) |
|---|---|---|---|
| half B (not used for the fit) | 0.7380 | -0.0011 (-0.0002 / -0.0007 / -0.0024) | +0.0127 (+0.0158 / +0.0101 / +0.0120) |
| half A (fit half) | 0.7389 | -0.0014 (-0.0026 / +0.0011 / -0.0027) | +0.0135 (+0.0142 / +0.0127 / +0.0137) |

Controls: CURRENT with DB = all opt_train reproduces the existing BIOG offline_mideval on 9 / 9; the rerun with the corrected offset reproduces the
first run's retrieval and agreement exactly (owner report). Reading: RC-Ta's mean retrieval change is small (individual COCO seeds +.0037 / −.0053;
centres and assignments were not shown to be unchanged) and Ta's relative offset is smaller than D's; deployment tokens show higher relative error,
larger relative offset and 53-75 % codeword agreement (that this is mainly the routing is a hypothesis: Tp vs D also changes train / eval mode), and centres re-fitted to deployment tokens on one half
raise retrieval on the other half on 9 / 9 checkpoints. This shows that re-fitting centres to the deployment input is useful; it does not prove the
EMA algorithm itself is unsuitable (the base model saw both halves in training). Interpretability of RC-D (decoding / own lift / S4) not measured.
