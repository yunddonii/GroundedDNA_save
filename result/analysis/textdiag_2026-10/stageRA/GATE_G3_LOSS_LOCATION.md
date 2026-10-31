# Addendum GATE G3 — where slot meaning is lost (v6 base, validation, seed means)

codeword = before the codon head; RAW codon = codon-head output; BIOG = after the adopted projection. Each decoding level has its own dictionary.

## coco (axes primary_object / other_object / action / scene_type)

| level | decoding AP | own-slot lift |
|---|---|---|
| codeword | 0.576 / 0.668 / 0.592 / 0.613 | 5.28 / 3.30 / 3.88 / 5.77 |
| codon_raw | 0.562 / 0.661 / 0.574 / 0.602 | 5.15 / 3.33 / 3.59 / 5.26 |
| codon_biog | 0.560 / 0.660 / 0.569 / 0.587 | 5.28 / 3.37 / 3.70 / 4.97 |
| codeword -> RAW codon | -0.014 / -0.007 / -0.018 / -0.011 | -0.13 / +0.03 / -0.29 / -0.51 |
| RAW -> BIOG codon | -0.002 / -0.001 / -0.005 / -0.015 | +0.12 / +0.04 / +0.11 / -0.29 |

## nus (axes primary_object / condition / action / scene_type)

| level | decoding AP | own-slot lift |
|---|---|---|
| codeword | 0.450 / 0.757 / 0.651 / 0.552 | 7.16 / 3.22 / 6.38 / 6.15 |
| codon_raw | 0.427 / 0.748 / 0.636 / 0.529 | 6.72 / 3.32 / 7.87 / 5.49 |
| codon_biog | 0.427 / 0.746 / 0.633 / 0.518 | 6.71 / 3.28 / 7.84 / 5.34 |
| codeword -> RAW codon | -0.023 / -0.009 / -0.015 / -0.024 | -0.45 / +0.11 / +1.49 / -0.65 |
| RAW -> BIOG codon | -0.001 / -0.003 / -0.003 / -0.010 | -0.01 / -0.05 / -0.02 / -0.15 |

## flickr25k (axes primary_object / condition / action / scene_type)

| level | decoding AP | own-slot lift |
|---|---|---|
| codeword | 0.422 / 0.704 / 0.547 / 0.558 | 5.86 / 2.87 / 5.78 / 4.51 |
| codon_raw | 0.415 / 0.688 / 0.527 / 0.538 | 5.40 / 2.48 / 4.96 / 3.58 |
| codon_biog | 0.413 / 0.686 / 0.526 / 0.524 | 5.41 / 2.39 / 4.97 / 3.50 |
| codeword -> RAW codon | -0.007 / -0.017 / -0.020 / -0.020 | -0.46 / -0.39 / -0.82 / -0.94 |
| RAW -> BIOG codon | -0.001 / -0.002 / -0.001 / -0.014 | +0.01 / -0.09 / +0.02 / -0.08 |

