# Addendum BP-REPROJ — 30-bit baselines re-projected with the adopted global-first rule (official test, BIO mAP@R, 3 seeds)

old DP = recorded values (controls exact in every cell); global-first = same codes, adopted rule; Δ = global-first − old. Descriptive, no test.

| method | Flickr25k old DP | Flickr25k global-first | Flickr25k Δ | NUSWIDE old DP | NUSWIDE global-first | NUSWIDE Δ | MSCOCO old DP | MSCOCO global-first | MSCOCO Δ |
|---|---|---|---|---|---|---|---|---|---|
| bihalf | 0.8158 ± 0.0119 | 0.8189 ± 0.0130 | +0.0032 | 0.7533 ± 0.0087 | 0.7529 ± 0.0093 | -0.0004 | 0.7191 ± 0.0037 | 0.7193 ± 0.0030 | +0.0002 |
| cibhash | 0.7242 ± 0.0039 | 0.7224 ± 0.0064 | -0.0017 | 0.7449 ± 0.0085 | 0.7434 ± 0.0096 | -0.0015 | 0.7692 ± 0.0076 | 0.7652 ± 0.0052 | -0.0040 |
| cimon | 0.8141 ± 0.0034 | 0.8169 ± 0.0029 | +0.0028 | 0.7980 ± 0.0046 | 0.7994 ± 0.0049 | +0.0014 | 0.6845 ± 0.0012 | 0.6830 ± 0.0023 | -0.0015 |
| crovca | 0.7715 ± 0.0017 | 0.7723 ± 0.0034 | +0.0008 | 0.8002 ± 0.0041 | 0.8009 ± 0.0038 | +0.0007 | 0.8146 ± 0.0159 | 0.8148 ± 0.0180 | +0.0002 |
| greedyhash | 0.6484 ± 0.0062 | 0.6517 ± 0.0070 | +0.0032 | 0.6504 ± 0.0146 | 0.6527 ± 0.0163 | +0.0023 | 0.5621 ± 0.0060 | 0.5633 ± 0.0067 | +0.0011 |
| hhch | 0.6163 ± 0.0141 | 0.6127 ± 0.0174 | -0.0036 | 0.4064 ± 0.0408 | 0.4124 ± 0.0356 | +0.0060 | 0.4334 ± 0.0096 | 0.4330 ± 0.0131 | -0.0004 |
| mls3rduh | 0.7507 ± 0.0081 | 0.7490 ± 0.0106 | -0.0016 | 0.7590 ± 0.0026 | 0.7585 ± 0.0035 | -0.0005 | 0.6301 ± 0.0061 | 0.6301 ± 0.0057 | +0.0000 |
| oh | 0.8366 ± 0.0057 | 0.8379 ± 0.0072 | +0.0012 | 0.8053 ± 0.0019 | 0.8049 ± 0.0022 | -0.0004 | 0.7653 ± 0.0103 | 0.7669 ± 0.0123 | +0.0016 |
| sdc-paper | 0.7267 ± 0.0034 | 0.7303 ± 0.0030 | +0.0037 | 0.7692 ± 0.0031 | 0.7698 ± 0.0042 | +0.0006 | 0.8114 ± 0.0031 | 0.8106 ± 0.0034 | -0.0008 |
| **text path (v6 base)** | 0.8430 ± 0.0029 | 0.8438 ± 0.0034 | +0.0008 | 0.8087 ± 0.0034 | 0.8065 ± 0.0037 | -0.0022 | sealed | sealed | — |

controls (raw and old-DP mAP@R reproduce the recorded values exactly): 81 of 81 cells

- NUSWIDE: best baseline old DP oh 0.8053 (text path 0.8087, +0.0034); global-first oh 0.8049 (text path 0.8065, +0.0016)
- Flickr25k: best baseline old DP oh 0.8366 (text path 0.8430, +0.0063); global-first oh 0.8379 (text path 0.8438, +0.0059)
