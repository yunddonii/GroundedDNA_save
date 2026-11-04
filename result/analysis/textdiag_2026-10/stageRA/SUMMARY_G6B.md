# Addendum G6b — partition space x codon table on frozen v6 base tokens (global-first DNA, validation, per-dataset seed means)

word = G6 (ridge-predicted axis-word scores); vis = k-means on the standardised slot token (not the learned VQ); hyb = [token ; word scores], equal block
weight. MAJ = members' most frequent current codon; BIJ = one-to-one codons arranged by cell-centre cosine in that space. Router unchanged in every
variant; the global codon is unchanged before the projection only. Each row is a joint intervention. Descriptive, no test.

## coco

| variant | val mAP@R (Δ) | unique | decoding AP per axis (mean Δ) | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.5935 | 0.491 | 0.560 / 0.660 / 0.569 / 0.587 | 5.28 / 3.37 / 3.70 / 4.97 | 0.555 |
| word_MAJ | 0.5509 (-0.0425) | 0.497 | 0.571 / 0.698 / 0.594 / 0.618 (+0.026) | 3.81 / 1.88 / 3.62 / 4.39 | 0.596 |
| word_BIJ | 0.5496 (-0.0438) | 0.830 | 0.626 / 0.702 / 0.624 / 0.653 (+0.057) | 5.10 / 2.57 / 6.67 / 5.64 | 0.599 |
| vis_MAJ | 0.6055 (+0.0120) | 0.351 | 0.554 / 0.640 / 0.537 / 0.586 (-0.015) | 5.10 / 3.42 / 3.02 / 4.93 | 0.416 |
| vis_BIJ | 0.6103 (+0.0169) | 0.426 | 0.581 / 0.660 / 0.573 / 0.594 (+0.008) | 7.59 / 4.43 / 4.64 / 4.79 | 0.364 |
| hyb_MAJ | 0.5972 (+0.0037) | 0.409 | 0.569 / 0.674 / 0.579 / 0.606 (+0.013) | 5.02 / 3.48 / 3.63 / 5.24 | 0.517 |
| hyb_BIJ | 0.6116 (+0.0181) | 0.513 | 0.601 / 0.703 / 0.613 / 0.631 (+0.043) | 6.43 / 5.00 / 5.26 / 5.96 | 0.515 |

## nus

| variant | val mAP@R (Δ) | unique | decoding AP per axis (mean Δ) | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.6930 | 0.546 | 0.427 / 0.746 / 0.633 / 0.518 | 6.71 / 3.28 / 7.84 / 5.34 | 0.722 |
| word_MAJ | 0.6738 (-0.0192) | 0.642 | 0.474 / 0.786 / 0.658 / 0.551 (+0.036) | 4.68 / 3.14 / 5.48 / 5.58 | 0.932 |
| word_BIJ | 0.6512 (-0.0418) | 0.934 | 0.534 / 0.819 / 0.683 / 0.594 (+0.076) | 6.24 / 4.10 / 5.89 / 6.56 | 0.952 |
| vis_MAJ | 0.6972 (+0.0042) | 0.462 | 0.424 / 0.736 / 0.636 / 0.514 (-0.004) | 6.42 / 2.92 / 7.05 / 5.10 | 0.637 |
| vis_BIJ | 0.6762 (-0.0168) | 0.544 | 0.458 / 0.753 / 0.650 / 0.541 (+0.019) | 7.17 / 2.92 / 6.08 / 5.41 | 0.379 |
| hyb_MAJ | 0.6985 (+0.0055) | 0.510 | 0.440 / 0.765 / 0.645 / 0.541 (+0.017) | 6.37 / 3.14 / 6.77 / 5.63 | 0.776 |
| hyb_BIJ | 0.6916 (-0.0013) | 0.645 | 0.493 / 0.789 / 0.668 / 0.578 (+0.051) | 7.19 / 3.60 / 6.10 / 6.69 | 0.578 |

## flickr25k

| variant | val mAP@R (Δ) | unique | decoding AP per axis (mean Δ) | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.7382 | 0.560 | 0.413 / 0.686 / 0.526 / 0.524 | 5.41 / 2.39 / 4.97 / 3.50 | 0.480 |
| word_MAJ | 0.7240 (-0.0143) | 0.769 | 0.439 / 0.733 / 0.531 / 0.582 (+0.034) | 3.34 / 2.58 / 4.75 / 2.65 | 0.662 |
| word_BIJ | 0.6615 (-0.0767) | 0.985 | 0.482 / 0.776 / 0.552 / 0.606 (+0.067) | 3.35 / 3.57 / 5.03 / 3.24 | 0.756 |
| vis_MAJ | 0.7341 (-0.0041) | 0.507 | 0.408 / 0.679 / 0.520 / 0.510 (-0.008) | 5.00 / 2.22 / 4.25 / 2.84 | 0.399 |
| vis_BIJ | 0.7048 (-0.0335) | 0.610 | 0.422 / 0.704 / 0.539 / 0.544 (+0.015) | 5.75 / 2.66 / 4.53 / 3.96 | 0.301 |
| hyb_MAJ | 0.7469 (+0.0086) | 0.580 | 0.424 / 0.712 / 0.529 / 0.543 (+0.014) | 5.37 / 2.33 / 4.54 / 3.53 | 0.535 |
| hyb_BIJ | 0.7074 (-0.0309) | 0.732 | 0.458 / 0.756 / 0.562 / 0.561 (+0.047) | 5.45 / 3.57 / 5.34 / 3.98 | 0.467 |

Reading (a): vis+MAJ within −.008 of CURRENT on 3 of 3 datasets -> the re-quantisation procedure with a visual partition keeps retrieval (joint intervention; not proof that word partition alone causes G6's loss)
Reading (b): hyb datasets passing both (Δ mAP@R >= −.008 and Δ decoding >= +.02): MAJ 0 of 3, BIJ 2 of 3 -> a trained semantic-hybrid codebook may be PROPOSED (user decision; not adopted, no grid / training starts)
