# P5W — axis-permutation control (slot ← axis 1,2,3,0) on the SELECTED recipe, global-first BIOG

Permuted arm = the selected parent's exact command + new tag + --text_slot_permutation 1,2,3,0 (from scratch, same seed / epochs / caches).
Matrix = stagePD/slot_axis_matrix.py under stageRA/postbio_score.py --mode BIOG with the P15B arguments; canonical reference axes; codon
lexical R (log ratio of own-slot to other-slot sharing; rows = slots 1-4, columns = axes). Under the permutation the primary-object caption
trains slot 4 and the slot-2 caption trains slot 1. Rule (P15B, unchanged): primary R[slot4, primary] >= T and > R[slot1, primary] on all
three seeds; secondary R[slot1, slot-2 axis] > R[slot2, slot-2 axis] on all three seeds. Non-finite / missing -> not a pass. n = 3; no test.

## coco_T10W15

Axes (columns): primary / other object / action / scene; T = 0.18.

Inputs: permuted 3 / 3 finite; selected parent 3 / 3 finite.

| seed | R[slot4, primary] | R[slot1, primary] | primary rule | R[slot1, slot-2 axis] | R[slot2, slot-2 axis] | secondary |
|---|---|---|---|---|---|---|
| 42 | +1.113 | -0.509 | ✓ | +0.255 | -0.585 | ✓ |
| 43 | +0.945 | -0.262 | ✓ | +0.545 | -0.872 | ✓ |
| 44 | +0.951 | -0.127 | ✓ | +0.851 | -0.934 | ✓ |

P5 primary: FOLLOWS (3 / 3 required); secondary slot-2 axis move: yes.

Full 4 × 4 matrices (rows slot 1..4; columns primary / slot 2 / action / scene):

- permuted s42: slot1: -0.509 / +0.255 / -0.342 / -0.262 | slot2: -0.758 / -0.585 / -0.005 / -0.439 | slot3: -0.323 / +0.035 / +0.017 / +0.648 | slot4: +1.113 / +0.184 / +0.281 / -0.111
- permuted s43: slot1: -0.262 / +0.545 / +0.021 / -0.039 | slot2: -1.101 / -0.872 / -0.654 / -0.821 | slot3: -0.085 / +0.102 / +0.324 / +0.871 | slot4: +0.945 / -0.038 / +0.169 / -0.378
- permuted s44: slot1: -0.127 / +0.851 / -0.115 / +0.133 | slot2: -0.883 / -0.934 / -0.266 / -0.669 | slot3: -0.360 / -0.187 / +0.141 / +0.593 | slot4: +0.951 / -0.114 / +0.203 / -0.274
- selected parent s42: slot1: +0.935 / -0.208 / +0.124 / -0.363 | slot2: -0.214 / +0.710 / -0.156 / -0.004 | slot3: -0.746 / -0.815 / +0.054 / -0.509 | slot4: -0.337 / +0.022 / -0.033 / +0.675
- selected parent s43: slot1: +0.884 / +0.108 / +0.030 / -0.319 | slot2: -0.203 / +0.508 / -0.389 / -0.110 | slot3: -0.680 / -0.674 / +0.302 / -0.478 | slot4: -0.318 / -0.123 / -0.004 / +0.708
- selected parent s44: slot1: +0.831 / -0.088 / -0.006 / -0.428 | slot2: -0.120 / +0.547 / +0.017 / +0.217 | slot3: -0.633 / -0.674 / +0.028 / -0.594 | slot4: -0.364 / +0.029 / -0.039 / +0.580

## flickr25k_base_N9

Axes (columns): primary / condition / action / scene; T = 0.1.

Inputs: permuted 3 / 3 finite; selected parent 3 / 3 finite.

| seed | R[slot4, primary] | R[slot1, primary] | primary rule | R[slot1, slot-2 axis] | R[slot2, slot-2 axis] | secondary |
|---|---|---|---|---|---|---|
| 42 | +0.704 | -0.997 | ✓ | +0.482 | -0.340 | ✓ |
| 43 | +0.676 | -0.759 | ✓ | +0.283 | -0.113 | ✓ |
| 44 | +0.881 | -0.864 | ✓ | +0.392 | -0.211 | ✓ |

P5 primary: FOLLOWS (3 / 3 required); secondary slot-2 axis move: yes.

Full 4 × 4 matrices (rows slot 1..4; columns primary / slot 2 / action / scene):

- permuted s42: slot1: -0.997 / +0.482 / -0.590 / -0.197 | slot2: +0.211 / -0.340 / +0.361 / -0.361 | slot3: -0.311 / +0.080 / -0.223 / +0.595 | slot4: +0.704 / -0.337 / +0.298 / -0.168
- permuted s43: slot1: -0.759 / +0.283 / -0.729 / -0.044 | slot2: +0.377 / -0.113 / +0.559 / +0.036 | slot3: -0.700 / -0.136 / -0.372 / +0.113 | slot4: +0.676 / -0.063 / +0.281 / -0.112
- permuted s44: slot1: -0.864 / +0.392 / -0.745 / -0.219 | slot2: +0.037 / -0.211 / +0.495 / -0.155 | slot3: -0.458 / -0.013 / -0.221 / +0.380 | slot4: +0.881 / -0.229 / +0.247 / -0.059
- selected parent s42: slot1: +0.809 / -0.171 / +0.450 / -0.154 | slot2: -1.012 / +0.197 / -0.745 / -0.155 | slot3: +0.074 / -0.170 / +0.284 / -0.278 | slot4: -0.290 / +0.116 / -0.206 / +0.498
- selected parent s43: slot1: +0.558 / -0.195 / +0.287 / -0.163 | slot2: -1.105 / +0.233 / -0.962 / -0.200 | slot3: +0.351 / -0.118 / +0.454 / -0.264 | slot4: -0.220 / +0.053 / -0.080 / +0.528
- selected parent s44: slot1: +0.816 / -0.196 / +0.354 / -0.088 | slot2: -0.718 / +0.401 / -0.627 / -0.206 | slot3: +0.021 / -0.216 / +0.485 / -0.300 | slot4: -0.441 / -0.049 / -0.448 / +0.500

## nus_base_N9 (reused, P15B) — REUSED from P15B (no retraining)

Axes (columns): primary / condition / action / scene; T = 0.15.

Inputs: permuted 3 / 3 finite; no parent matrix in the reused P15B branch.

| seed | R[slot4, primary] | R[slot1, primary] | primary rule | R[slot1, slot-2 axis] | R[slot2, slot-2 axis] | secondary |
|---|---|---|---|---|---|---|
| 42 | +0.772 | -0.767 | ✓ | +0.777 | -0.376 | ✓ |
| 43 | +0.441 | -0.673 | ✓ | +0.752 | -0.401 | ✓ |
| 44 | +0.787 | -0.783 | ✓ | +0.683 | -0.335 | ✓ |

P5 primary: FOLLOWS (3 / 3 required); secondary slot-2 axis move: yes.

Full 4 × 4 matrices (rows slot 1..4; columns primary / slot 2 / action / scene):

- permuted s42: slot1: -0.767 / +0.777 / -0.946 / -0.607 | slot2: -0.164 / -0.376 / +0.746 / -0.497 | slot3: -0.130 / -0.282 / -0.362 / +0.834 | slot4: +0.772 / -0.336 / +0.175 / -0.035
- permuted s43: slot1: -0.673 / +0.752 / -0.454 / -0.509 | slot2: +0.249 / -0.401 / +0.456 / -0.297 | slot3: -0.203 / -0.192 / -0.084 / +0.868 | slot4: +0.441 / -0.368 / -0.021 / -0.339
- permuted s44: slot1: -0.783 / +0.683 / -0.876 / -0.485 | slot2: -0.033 / -0.335 / +0.779 / -0.268 | slot3: -0.280 / -0.259 / -0.569 / +0.517 | slot4: +0.787 / -0.256 / +0.245 / +0.093

Completion: 3 / 3 dataset readings complete; new cells need 6 permuted + 6 selected-parent finite matrices (all present).

Scope: a causal check of position meaning for the selected recipe's primary-object (and slot-2) axis. It does not show that every axis
follows, and it does not address unique / retrieval / weak axes / absolute decoding reliability / unseen composition. NUS is reused.
