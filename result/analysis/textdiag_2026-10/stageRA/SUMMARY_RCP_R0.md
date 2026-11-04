# Addendum RCP-R0 — teacher-membership deployment recentring, fit on opt_train half A, measured on half B (global-first DNA, validation)

RC-P: new local centre k = mean of deployment tokens (eval, no captions, plain view) of half-A rows whose caption-routed index on the original
codebook C0 is k; empty cell keeps C0. Target on half B = the caption-routed index on C0 (fixed). RC-D ref = the same step with the deployment
tokens' own C0 index. Half-B captions build only the fixed target. Not an independent generalisation test (the model trained on A and B).
INCOMPLETE = a gate input missing / non-finite or a control failed (no gate reading); HOLD = gate inputs complete but a required report value
missing / non-finite (no verdict). Seed means 42-44; descriptive, no test.

Identity controls (s42 per dataset; identity codes == CURRENT, collapsed-centre negative changes codes, CURRENT DB_all == existing BIOG offline_mideval): coco pass, nus pass, flickr25k pass

## COCO T10W15 N44

DB half B 4500 rows (configured R 5000, effective 4500); required report values: complete

| reading | CURRENT | RC-P | RC-D ref (half A) |
|---|---|---|---|
| agreement with fixed teacher target, slots 1-4 | 0.674 / 0.552 / 0.571 / 0.719 | 0.677 / 0.540 / 0.561 / 0.711 | 0.669 / 0.536 / 0.550 / 0.701 |
| val mAP@R, DB = half B | 0.5782 | 0.5914 (Δ +0.0132; +0.0106 / +0.0188 / +0.0103) | 0.5915 (Δ +0.0134) |
| U/N, half B | 0.541 | 0.490 | 0.491 |
| pair collision, half B | 1.57e-03 | 2.48e-03 | 2.28e-03 |
| teacher cells on half A with 0 / 1 / <5 members (slots 1-4) | 0.0 / 0.0 / 0.0 / 0.0 ; 0.0 / 0.0 / 0.0 / 0.0 ; 0.0 / 0.0 / 0.0 / 0.0 | | |
| codewords whose codon changes under RC-P (slots 1-4) | | 0.245 / 0.359 / 0.411 / 0.286 | |
| codewords per codon among used codewords, half B (slots 1-4) | 1.256 / 1.285 / 1.662 / 1.281 | 1.402 / 1.479 / 1.767 / 1.491 | |

gate: agreement RC-P > CURRENT on all 4 slots ✗; Δ mAP@R >= -.008 ✓ -> fail

## NUS base N9

DB half B 4725 rows (configured R 5000, effective 4725); required report values: complete

| reading | CURRENT | RC-P | RC-D ref (half A) |
|---|---|---|---|
| agreement with fixed teacher target, slots 1-4 | 0.709 / 0.634 / 0.585 / 0.719 | 0.697 / 0.619 / 0.578 / 0.702 | 0.692 / 0.613 / 0.574 / 0.703 |
| val mAP@R, DB = half B | 0.6460 | 0.6612 (Δ +0.0152; +0.0143 / +0.0148 / +0.0163) | 0.6567 (Δ +0.0107) |
| U/N, half B | 0.618 | 0.566 | 0.585 |
| pair collision, half B | 1.22e-03 | 1.37e-03 | 1.27e-03 |
| teacher cells on half A with 0 / 1 / <5 members (slots 1-4) | 0.0 / 0.0 / 0.0 / 0.0 ; 0.0 / 0.0 / 0.0 / 0.0 ; 0.0 / 0.0 / 0.0 / 0.0 | | |
| codewords whose codon changes under RC-P (slots 1-4) | | 0.255 / 0.458 / 0.469 / 0.312 | |
| codewords per codon among used codewords, half B (slots 1-4) | 1.423 / 1.804 / 1.577 / 1.502 | 1.517 / 1.955 / 1.871 / 1.703 | |

gate: agreement RC-P > CURRENT on all 4 slots ✗; Δ mAP@R >= -.008 ✓ -> fail

## Flickr base N9

DB half B 2250 rows (configured R 5000, effective 2250); required report values: complete

| reading | CURRENT | RC-P | RC-D ref (half A) |
|---|---|---|---|
| agreement with fixed teacher target, slots 1-4 | 0.743 / 0.640 / 0.634 / 0.726 | 0.708 / 0.602 / 0.610 / 0.690 | 0.710 / 0.609 / 0.606 / 0.691 |
| val mAP@R, DB = half B | 0.7380 | 0.7557 (Δ +0.0177; +0.0193 / +0.0158 / +0.0179) | 0.7506 (Δ +0.0127) |
| U/N, half B | 0.629 | 0.615 | 0.607 |
| pair collision, half B | 1.93e-03 | 2.05e-03 | 2.01e-03 |
| teacher cells on half A with 0 / 1 / <5 members (slots 1-4) | 0.0 / 0.0 / 0.0 / 0.0 ; 0.0 / 0.0 / 0.0 / 0.0 ; 0.0 / 0.0 / 0.3 / 0.0 | | |
| codewords whose codon changes under RC-P (slots 1-4) | | 0.292 / 0.474 / 0.448 / 0.323 | |
| codewords per codon among used codewords, half B (slots 1-4) | 1.449 / 1.978 / 1.749 / 1.625 | 1.643 / 2.396 / 2.029 / 1.699 | |

gate: agreement RC-P > CURRENT on all 4 slots ✗; Δ mAP@R >= -.008 ✓ -> fail

R0 gate (pre-registered): 0 of 3 datasets pass -> FAIL (this fixed candidate ends at this cost; not a refutation of the EMA or teacher-membership family)
