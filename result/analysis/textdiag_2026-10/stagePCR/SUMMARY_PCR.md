# PCR — PCT replication on seeds 43 and 44, paired with each seed's own CURRENT

Selection-informed replication after a failed seed-42 screen: motivated by the three-dataset S4 pattern and preserved mean codeword AP, not a retroactive pass or a guarantee that failures are seed noise. Same PCT objective files; only training seed, tags and output routes change; validation rows and relation are fixed; gamma measured per run on its own first batch. The seed-42 verdict stays FAIL whatever the mean shows.
A path-level change: relation, CE vs BCE and normalization change together. Not a reproduction of PCME++. Augmentation and local false negatives are unchanged, so neither user problem is solved. S4, own and AP use caption-defined concepts on held-out rows, not held-out concepts or independent visual truth. Retrieval uses dataset labels but is still development validation. P(collision given no shared label) is a conditional proxy, kept separate from total pair. CURRENT validity is unknown (not recorded); it is never inferred from PCT.

## coco_T10W15

| seed | arm | mAP@R | U/N tuple / RAW / BIOG | total pair | P(collision given no shared label) | singleton / largest bucket | S4 | own lift | codon AP, hash 0 | exact P(share given d = 0) | near P(share given d = 1) | decoding coverage (min) | validity / length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | CURRENT | 0.6260 | 0.510 / 0.470 / 0.4637 | 1.466e-03 | 9.936e-05 | 0.351 / 105 | 0.5936 | 6.156 / 5.035 / 3.708 / 5.187 | 0.556 / 0.658 / 0.580 / 0.584 | 0.249 / 0.118 / 0.059 / 0.384 | 0.077 / 0.036 / 0.032 / 0.134 | 0.999 | unknown |
| 42 | PCT | 0.6075 | 0.531 / 0.463 / 0.4552 | 1.528e-03 | 9.749e-05 | 0.341 / 116 | 0.7488 | 7.507 / 4.279 / 5.164 / 6.043 | 0.563 / 0.658 / 0.569 / 0.594 | 0.303 / 0.100 / 0.082 / 0.447 | 0.086 / 0.026 / 0.018 / 0.211 | 0.993 | 1.0 / 15 |
| 43 | CURRENT | 0.6100 | 0.502 / 0.473 / 0.4620 | 1.502e-03 | 7.878e-05 | 0.350 / 100 | 0.6004 | 5.813 / 4.190 / 5.053 / 5.358 | 0.571 / 0.669 / 0.568 / 0.618 | 0.235 / 0.098 / 0.080 / 0.397 | 0.071 / 0.027 / 0.024 / 0.149 | 0.998 | unknown |
| 43 | PCT | 0.5969 | 0.528 / 0.468 / 0.4533 | 1.773e-03 | 1.534e-04 | 0.340 / 121 | 0.6603 | 7.059 / 3.526 / 4.301 / 5.816 | 0.546 / 0.654 / 0.545 / 0.591 | 0.285 / 0.082 / 0.068 / 0.431 | 0.087 / 0.024 / 0.023 / 0.183 | 0.999 | 1.0 / 15 |
| 44 | CURRENT | 0.6074 | 0.503 / 0.459 / 0.4509 | 1.760e-03 | 1.493e-04 | 0.342 / 113 | 0.4964 | 5.338 / 4.151 / 3.669 / 4.723 | 0.559 / 0.666 / 0.577 / 0.602 | 0.216 / 0.097 / 0.058 / 0.350 | 0.081 / 0.033 / 0.034 / 0.145 | 0.998 | unknown |
| 44 | PCT | 0.6039 | 0.527 / 0.459 / 0.4516 | 1.536e-03 | 9.566e-05 | 0.337 / 112 | 0.5672 | 6.278 / 3.082 / 3.899 / 5.735 | 0.547 / 0.652 / 0.553 / 0.578 | 0.254 / 0.072 / 0.062 / 0.425 | 0.094 / 0.027 / 0.017 / 0.183 | 0.999 | 1.0 / 15 |

**Seed 42.** mAP -0.0186; U/N -0.0084; total pair +6.16e-05; no-label -1.9%; S4 +0.1552; own rel +21.9 / -15.0 / +39.3 / +16.5 %; AP +0.0074 / -0.0004 / -0.0105 / +0.0102; near rel +12.5 / -27.9 / -43.3 / +57.5 %. Screen: FAIL (mAP, own-lift, decoding, near); advance no (U/N ✗, pair ✗).
**Seed 43.** mAP -0.0131; U/N -0.0087; total pair +2.71e-04; no-label +94.8%; S4 +0.0599; own rel +21.4 / -15.8 / -14.9 / +8.5 %; AP -0.0247 / -0.0144 / -0.0233 / -0.0273; near rel +23.4 / -10.8 / -3.3 / +23.0 %. Screen: FAIL (mAP, own-lift, decoding, near); advance no (U/N ✗, pair ✗).
**Seed 44.** mAP -0.0035; U/N +0.0007; total pair -2.24e-04; no-label -35.9%; S4 +0.0708; own rel +17.6 / -25.8 / +6.3 / +21.4 %; AP -0.0122 / -0.0138 / -0.0243 / -0.0236; near rel +16.7 / -17.8 / -50.1 / +26.4 %. Screen: FAIL (own-lift, decoding, near); advance no (U/N ✗, pair ✓).

**Paired 3-seed mean ± SD (ddof 1).** mAP -0.0117 ± 0.0076; U/N -0.0055 ± 0.0053; tuple U/N +0.0235 ± 0.0029; total pair +3.60e-05 ± 2.49e-04; S4 +0.0953 ± 0.0522.
own rel, seedwise mean +20.3 / -18.9 / +10.2 / +15.5 % (SD 2.4 / 6.0 / 27.3 / 6.5); near rel, seedwise mean +17.5 / -18.8 / -32.2 / +35.6 % (SD 5.5 / 8.6 / 25.3 / 19.0); AP mean -0.0098 / -0.0095 / -0.0194 / -0.0136 (SD 0.0162 / 0.0079 / 0.0077 / 0.0207).
P(collision given no shared label): mean absolute change +6.390e-06 ± 6.454e-05; seedwise relative mean +19.0%. U/N or total-pair gains do not establish fewer unrelated collisions when this rate rises.
3-seed-mean screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. Advance: mean U/N delta >= +.010 ✗; mean paired pair delta < 0 ✗ -> not eligible.

**New seeds only, exploratory replication check, not independent official evidence.** s43: S4 +0.060, mAP -0.0131, U/N -0.0087; s44: S4 +0.071, mAP -0.0035, U/N +0.0007. Same direction as seed 42: S4 2 / 2, mAP 2 / 2, U/N 1 / 2.

Codeword AP, mean of 4 axes, hash 0, CURRENT -> PCT by seed (post-hoc reading, not a screen item): s42 0.612 -> 0.618; s43 0.621 -> 0.614; s44 0.615 -> 0.608.

Gamma by seed (first batch of each run; post-scale ratio): s42 0.29975 (1.0000); s43 0.31645 (1.0000); s44 0.27779 (1.0000).

## nus_base

| seed | arm | mAP@R | U/N tuple / RAW / BIOG | total pair | P(collision given no shared label) | singleton / largest bucket | S4 | own lift | codon AP, hash 0 | exact P(share given d = 0) | near P(share given d = 1) | decoding coverage (min) | validity / length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | CURRENT | 0.6929 | 0.621 / 0.566 / 0.5484 | 1.335e-03 | 1.993e-04 | 0.435 / 212 | 0.7002 | 6.444 / 3.308 / 7.979 / 5.073 | 0.425 / 0.748 / 0.643 / 0.513 | 0.162 / 0.472 / 0.194 / 0.317 | 0.051 / 0.251 / 0.026 / 0.145 | 0.9962 | unknown |
| 42 | PCT | 0.7022 | 0.607 / 0.545 / 0.5350 | 1.033e-03 | 1.466e-04 | 0.422 / 113 | 0.8624 | 10.766 / 3.624 / 6.577 / 6.166 | 0.435 / 0.760 / 0.634 / 0.535 | 0.271 / 0.517 / 0.160 / 0.385 | 0.038 / 0.288 / 0.066 / 0.125 | 0.999 | 1.0 / 15 |
| 43 | CURRENT | 0.6937 | 0.611 / 0.561 / 0.5461 | 9.832e-04 | 1.878e-04 | 0.434 / 85 | 0.7964 | 8.001 / 3.324 / 8.516 / 4.858 | 0.436 / 0.746 / 0.619 / 0.522 | 0.202 / 0.474 / 0.207 / 0.303 | 0.047 / 0.204 / 0.038 / 0.114 | 0.9971 | unknown |
| 43 | PCT | 0.7018 | 0.635 / 0.566 / 0.5508 | 9.900e-04 | 1.516e-04 | 0.435 / 101 | 0.8810 | 11.322 / 3.135 / 6.228 / 5.796 | 0.453 / 0.763 / 0.605 / 0.540 | 0.285 / 0.447 / 0.152 / 0.362 | 0.044 / 0.255 / 0.025 / 0.127 | 0.9981 | 1.0 / 15 |
| 44 | CURRENT | 0.6924 | 0.603 / 0.558 / 0.5444 | 1.059e-03 | 1.707e-04 | 0.427 / 101 | 0.6705 | 5.676 / 3.200 / 7.037 / 6.094 | 0.419 / 0.744 / 0.636 / 0.520 | 0.143 / 0.457 / 0.171 / 0.380 | 0.061 / 0.242 / 0.035 / 0.118 | 0.9971 | unknown |
| 44 | PCT | 0.6960 | 0.622 / 0.580 / 0.5634 | 1.193e-03 | 1.639e-04 | 0.451 / 204 | 0.7132 | 8.885 / 3.000 / 4.658 / 6.383 | 0.451 / 0.747 / 0.637 / 0.533 | 0.224 / 0.428 / 0.113 / 0.398 | 0.061 / 0.305 / 0.044 / 0.107 | 0.9971 | 1.0 / 15 |

**Seed 42.** mAP +0.0094; U/N -0.0133; total pair -3.02e-04; no-label -26.5%; S4 +0.1622; own rel +67.1 / +9.6 / -17.6 / +21.5 %; AP +0.0094 / +0.0127 / -0.0084 / +0.0214; near rel -25.3 / +14.9 / +148.4 / -13.9 %. Screen: FAIL (own-lift, decoding, near); advance no (U/N ✗, pair ✓).
**Seed 43.** mAP +0.0081; U/N +0.0047; total pair +6.83e-06; no-label -19.3%; S4 +0.0846; own rel +41.5 / -5.7 / -26.9 / +19.3 %; AP +0.0165 / +0.0176 / -0.0137 / +0.0187; near rel -7.8 / +25.1 / -32.1 / +12.2 %. Screen: FAIL (own-lift, decoding, near); advance no (U/N ✗, pair ✗).
**Seed 44.** mAP +0.0036; U/N +0.0189; total pair +1.34e-04; no-label -4.0%; S4 +0.0427; own rel +56.5 / -6.2 / -33.8 / +4.7 %; AP +0.0313 / +0.0032 / +0.0006 / +0.0136; near rel +1.4 / +25.9 / +25.4 / -9.3 %. Screen: FAIL (own-lift, near); advance no (U/N ✓, pair ✗).

**Paired 3-seed mean ± SD (ddof 1).** mAP +0.0070 ± 0.0030; U/N +0.0034 ± 0.0162; tuple U/N +0.0098 ± 0.0207; total pair -5.37e-05 ± 2.24e-04; S4 +0.0965 ± 0.0606.
own rel, seedwise mean +55.0 / -0.8 / -26.1 / +15.2 % (SD 12.8 / 9.0 / 8.1 / 9.1); near rel, seedwise mean -10.6 / +22.0 / +47.2 / -3.7 % (SD 13.6 / 6.1 / 92.2 / 14.0); AP mean +0.0191 / +0.0112 / -0.0072 / +0.0179 (SD 0.0112 / 0.0073 / 0.0072 / 0.0040).
P(collision given no shared label): mean absolute change -3.192e-05 ± 2.327e-05; seedwise relative mean -16.6%. U/N or total-pair gains do not establish fewer unrelated collisions when this rate rises.
3-seed-mean screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. Advance: mean U/N delta >= +.010 ✗; mean paired pair delta < 0 ✓ -> not eligible.

**New seeds only, exploratory replication check, not independent official evidence.** s43: S4 +0.085, mAP +0.0081, U/N +0.0047; s44: S4 +0.043, mAP +0.0036, U/N +0.0189. Same direction as seed 42: S4 2 / 2, mAP 2 / 2, U/N 0 / 2.

Codeword AP, mean of 4 axes, hash 0, CURRENT -> PCT by seed (post-hoc reading, not a screen item): s42 0.606 -> 0.609; s43 0.604 -> 0.607; s44 0.598 -> 0.608.

Gamma by seed (first batch of each run; post-scale ratio): s42 0.24719 (1.0000); s43 0.26127 (1.0000); s44 0.19088 (1.0000).

## flickr25k_base

| seed | arm | mAP@R | U/N tuple / RAW / BIOG | total pair | P(collision given no shared label) | singleton / largest bucket | S4 | own lift | codon AP, hash 0 | exact P(share given d = 0) | near P(share given d = 1) | decoding coverage (min) | validity / length |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | CURRENT | 0.7425 | 0.633 / 0.558 / 0.5364 | 1.959e-03 | 1.503e-04 | 0.428 / 72 | 0.4470 | 5.944 / 2.257 / 4.537 / 3.514 | 0.408 / 0.680 / 0.535 / 0.543 | 0.170 / 0.201 / 0.075 / 0.147 | 0.053 / 0.128 / 0.031 / 0.061 | 0.994 | unknown |
| 42 | PCT | 0.7514 | 0.631 / 0.556 / 0.5458 | 1.903e-03 | 1.811e-04 | 0.440 / 72 | 0.6264 | 8.043 / 2.600 / 5.020 / 3.789 | 0.414 / 0.679 / 0.545 / 0.545 | 0.230 / 0.231 / 0.083 / 0.158 | 0.069 / 0.178 / 0.026 / 0.084 | 0.994 | 1.0 / 15 |
| 43 | CURRENT | 0.7399 | 0.665 / 0.591 / 0.5816 | 1.712e-03 | 1.219e-04 | 0.472 / 76 | 0.4434 | 4.807 / 2.259 / 5.160 / 3.489 | 0.421 / 0.676 / 0.524 / 0.512 | 0.138 / 0.201 / 0.085 / 0.146 | 0.058 / 0.161 / 0.029 / 0.071 | 0.994 | unknown |
| 43 | PCT | 0.7360 | 0.668 / 0.604 / 0.5907 | 1.485e-03 | 1.264e-04 | 0.477 / 74 | 0.6441 | 7.203 / 2.638 / 3.857 / 3.971 | 0.404 / 0.707 / 0.543 / 0.541 | 0.206 / 0.234 / 0.064 / 0.166 | 0.041 / 0.135 / 0.027 / 0.072 | 0.992 | 1.0 / 15 |
| 44 | CURRENT | 0.7323 | 0.643 / 0.574 / 0.5616 | 1.915e-03 | 2.112e-04 | 0.452 / 89 | 0.5505 | 5.471 / 2.643 / 5.226 / 3.502 | 0.411 / 0.702 / 0.521 / 0.518 | 0.157 / 0.235 / 0.086 / 0.146 | 0.072 / 0.151 / 0.026 / 0.068 | 0.996 | unknown |
| 44 | PCT | 0.7434 | 0.655 / 0.574 / 0.5536 | 1.659e-03 | 1.376e-04 | 0.437 / 58 | 0.6974 | 8.564 / 2.565 / 5.083 / 4.772 | 0.412 / 0.686 / 0.546 / 0.519 | 0.245 / 0.228 / 0.084 / 0.199 | 0.056 / 0.155 / 0.031 / 0.063 | 0.994 | 1.0 / 15 |

**Seed 42.** mAP +0.0090; U/N +0.0093; total pair -5.58e-05; no-label +20.5%; S4 +0.1794; own rel +35.3 / +15.2 / +10.6 / +7.8 %; AP +0.0051 / -0.0013 / +0.0108 / +0.0022; near rel +31.9 / +39.1 / -15.5 / +37.1 %. Screen: FAIL (near); advance no (U/N ✗, pair ✓).
**Seed 43.** mAP -0.0039; U/N +0.0091; total pair -2.27e-04; no-label +3.7%; S4 +0.2007; own rel +49.8 / +16.8 / -25.3 / +13.8 %; AP -0.0171 / +0.0307 / +0.0189 / +0.0295; near rel -28.7 / -15.8 / -8.9 / +2.3 %. Screen: FAIL (own-lift, decoding, near); advance no (U/N ✗, pair ✓).
**Seed 44.** mAP +0.0111; U/N -0.0080; total pair -2.56e-04; no-label -34.9%; S4 +0.1469; own rel +56.5 / -3.0 / -2.7 / +36.3 %; AP +0.0011 / -0.0153 / +0.0255 / +0.0012; near rel -21.4 / +2.5 / +20.6 / -7.1 %. Screen: FAIL (decoding, near); advance no (U/N ✗, pair ✓).

**Paired 3-seed mean ± SD (ddof 1).** mAP +0.0054 ± 0.0081; U/N +0.0035 ± 0.0099; tuple U/N +0.0043 ± 0.0076; total pair -1.80e-04 ± 1.08e-04; S4 +0.1757 ± 0.0271.
own rel, seedwise mean +47.2 / +9.7 / -5.8 / +19.3 % (SD 10.8 / 11.0 / 18.1 / 15.0); near rel, seedwise mean -6.1 / +8.6 / -1.3 / +10.8 % (SD 33.1 / 28.0 / 19.2 / 23.3); AP mean -0.0036 / +0.0047 / +0.0184 / +0.0110 (SD 0.0119 / 0.0236 / 0.0074 / 0.0161).
P(collision given no shared label): mean absolute change -1.278e-05 ± 5.432e-05; seedwise relative mean -3.6%. U/N or total-pair gains do not establish fewer unrelated collisions when this rate rises.
3-seed-mean screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✓; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. Advance: mean U/N delta >= +.010 ✗; mean paired pair delta < 0 ✓ -> not eligible.

**New seeds only, exploratory replication check, not independent official evidence.** s43: S4 +0.201, mAP -0.0039, U/N +0.0091; s44: S4 +0.147, mAP +0.0111, U/N -0.0080. Same direction as seed 42: S4 2 / 2, mAP 1 / 2, U/N 1 / 2.

Codeword AP, mean of 4 axes, hash 0, CURRENT -> PCT by seed (post-hoc reading, not a screen item): s42 0.557 -> 0.560; s43 0.560 -> 0.565; s44 0.555 -> 0.559.

Gamma by seed (first batch of each run; post-scale ratio): s42 0.19477 (1.0000); s43 0.32908 (1.0000); s44 0.19841 (1.0000).

3-seed means: 0 / 3 datasets pass the screen, 0 / 3 eligible for advance. The seed-42 verdict stays FAIL on all three.

Reading limits: three selected seeds give descriptive stability and limits, not significance or universality, and not independent official-test evidence. A mean pass is not adoption and hides per-seed misses shown above. No threshold, axis omission or per-dataset loss mixture is applied after results. Nothing starts automatically; next is a selection and contribution review.
