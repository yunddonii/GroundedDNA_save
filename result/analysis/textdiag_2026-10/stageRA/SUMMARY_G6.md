# Addendum GATE G6 — deploy-time re-quantisation in the word-score space (v6 base, global-first DNA, validation, seed means)

MAJ = each new cell takes its members' most frequent current codon (merges allowed); BIJ = one-to-one codons arranged by cell-centre similarity.
Global slot unchanged. Fits use opt_train rows only. Decoding AP denominator: held-out queries with a positive train-vocabulary word. Descriptive, no test.

## coco

| variant | val mAP@R | unique | decoding AP | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.5935 | 0.491 | 0.560 / 0.660 / 0.569 / 0.587 | 5.28 / 3.37 / 3.70 / 4.97 | 0.555 |
| MAJ | 0.5509 | 0.497 | 0.571 / 0.698 / 0.594 / 0.618 | 3.81 / 1.88 / 3.62 / 4.39 | 0.596 |
| BIJ | 0.5496 | 0.830 | 0.626 / 0.702 / 0.624 / 0.653 | 5.10 / 2.57 / 6.67 / 5.64 | 0.599 |
| MAJ − CURRENT | -0.0425 | | mean +0.026 | | |
| BIJ − CURRENT | -0.0438 | | mean +0.057 | | |

## nus

| variant | val mAP@R | unique | decoding AP | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.6930 | 0.546 | 0.427 / 0.746 / 0.633 / 0.518 | 6.71 / 3.28 / 7.84 / 5.34 | 0.722 |
| MAJ | 0.6738 | 0.642 | 0.474 / 0.786 / 0.658 / 0.551 | 4.68 / 3.14 / 5.48 / 5.58 | 0.932 |
| BIJ | 0.6512 | 0.934 | 0.534 / 0.819 / 0.683 / 0.594 | 6.24 / 4.10 / 5.89 / 6.56 | 0.952 |
| MAJ − CURRENT | -0.0192 | | mean +0.036 | | |
| BIJ − CURRENT | -0.0418 | | mean +0.076 | | |

## flickr25k

| variant | val mAP@R | unique | decoding AP | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.7382 | 0.560 | 0.413 / 0.686 / 0.526 / 0.524 | 5.41 / 2.39 / 4.97 / 3.50 | 0.480 |
| MAJ | 0.7240 | 0.769 | 0.439 / 0.733 / 0.531 / 0.582 | 3.34 / 2.58 / 4.75 / 2.65 | 0.662 |
| BIJ | 0.6615 | 0.985 | 0.482 / 0.776 / 0.552 / 0.606 | 3.35 / 3.57 / 5.03 / 3.24 | 0.756 |
| MAJ − CURRENT | -0.0143 | | mean +0.034 | | |
| BIJ − CURRENT | -0.0767 | | mean +0.067 | | |

Pre-registered reading: MAJ: retrieval within −.008 on 0 of 3, decoding +.02 on 3 of 3 -> not viable; BIJ: retrieval within −.008 on 0 of 3, decoding +.02 on 3 of 3 -> not viable
