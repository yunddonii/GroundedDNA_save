# Addendum CTLW — COCO T10W15 (ON) vs OFF-W15 system control (global-first DNA, validation, seed-paired 42-44)

OFF-W15 = existing validation OFF command with lambda_wasserstein .15: no text supervision, no caption-taught student router, axis_center anchors,
s2cap cache, no per-slot whitening (a system control). Axes primary / other / action / scene. INCOMPLETE = missing / non-finite.

| reading | ON (T10W15) | OFF-W15 | ON − OFF (per seed) |
|---|---|---|---|
| val mAP@R | 0.6145 | 0.5180 | +0.0965 (+0.1073 / +0.0904 / +0.0917) |
| validity / length (DB rows) | not recorded for the ON outputs | 1.0000 / 15 | |
| U/N | 0.459 | 0.218 | +0.241 |
| pair collision | 1.58e-03 | 5.42e-03 | |
| U_K / U_R / U_B | 0.505 / 0.467 / 0.459 | 0.241 / 0.234 / 0.218 | |
| S4 | 0.563 | -0.009 | +0.572 |
| own lift per axis | 5.77 / 4.46 / 4.14 / 5.09 | 1.38 / 1.33 / 1.37 / 1.42 | |
| codon-only decoding AP per axis | 0.562 / 0.664 / 0.575 / 0.601 | 0.453 / 0.578 / 0.477 / 0.466 | 0.109 / 0.086 / 0.098 / 0.135 |
| shuffled-codon control | 0.202 / 0.300 / 0.214 / 0.139 | 0.226 / 0.339 / 0.255 / 0.171 | |
| coverage (min) | 0.998 | 1.000 | |
| P(share | d = 0) | 0.233 / 0.104 / 0.066 / 0.377 | 0.056 / 0.031 / 0.022 / 0.105 | |
| P(share | d = 1) | 0.076 / 0.032 / 0.030 / 0.142 | 0.046 / 0.030 / 0.022 / 0.087 | |
| lift at d = 1 | 1.882 / 1.354 / 1.883 / 1.923 | 1.138 / 1.298 / 1.405 / 1.173 | |
| base P(share) | 0.040 / 0.023 / 0.016 / 0.074 | 0.040 / 0.023 / 0.016 / 0.074 | |

P1-P4 for T10W15 against OFF-W15 (addendum P15B definitions; each 3 / 3 seeds):
- P1 (S4 CI lower bound > 0 and >= 3 axes R > 0): PASS
- P2 (S_obj − OFF-W15 >= .18): PASS (per seed +0.725 / +0.679 / +0.737)
- P3 (R(other object) > 0 and > OFF-W15): PASS
- P4 (slot-2 codon label nMI, 80-category mean, > OFF-W15): PASS (ON / OFF per seed 0.2459 / 0.1918; 0.2404 / 0.1931; 0.2483 / 0.1852)
- P5: not run (no permuted T10W15 arm).
Required report values: complete; OFF validity / 15 nt: ok
P1-P4 inputs complete: yes

System control only; the existing NUS / Flickr official tests are not used; no adoption follows from this summary.
