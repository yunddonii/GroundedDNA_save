# FIXED-FNE x lambda_text_hash_ntxent .025 (Flickr25K seed 42 pilot)

FNE-LEO full exclusion held fixed; the only varied existing hyperparameter is lambda_text_hash_ntxent .05 -> .025 (per_codebook, skip_global).
Final global-first BIOG, validation queries -> full opt_train DB. Single seed, selection-informed, no significance claim. PREREGISTRATION.md.

## Absolute readings

| arm | mAP | tuple / RAW / BIOG U/N | pair (colliding pairs) | S4 | own lift (primary / condition / action / scene) | decoding AP | near P(share given d=1) |
|---|---|---|---|---|---|---|---|
| B0 CURRENT (.05) | 0.7425 | 0.6333 / 0.5576 / 0.5364 | 1.959e-03 (19828) | 0.4470 | 5.944 / 2.257 / 4.537 / 3.514 | 0.408 / 0.680 / 0.535 / 0.543 | 0.053 / 0.128 / 0.031 / 0.061 |
| A0 FNE (.05) | 0.7477 | 0.6844 / 0.5947 / 0.5811 | 1.364e-03 (13804) | 0.6301 | 6.000 / 2.907 / 5.461 / 3.672 | 0.404 / 0.734 / 0.547 / 0.543 | 0.062 / 0.142 / 0.029 / 0.063 |
| B1 BASE (.025) | 0.7379 | 0.6220 / 0.5733 / 0.5596 | 1.723e-03 (17439) | 0.4434 | 5.604 / 2.402 / 5.572 / 3.358 | 0.419 / 0.680 / 0.547 / 0.528 | 0.058 / 0.138 / 0.032 / 0.063 |
| A1 FNE (.025) | 0.7460 | 0.6504 / 0.5778 / 0.5664 | 1.736e-03 (17573) | 0.4875 | 6.411 / 2.614 / 5.467 / 3.059 | 0.419 / 0.690 / 0.539 / 0.524 | 0.057 / 0.138 / 0.027 / 0.065 |

## Deltas

| comparison | mAP | tuple / RAW / BIOG U/N | pair | S4 | own rel | decoding AP | near rel |
|---|---|---|---|---|---|---|---|
| A1 - B1 (FNE effect at .025) | +0.0081 | +0.0284 / +0.0044 / +0.0069 | +1.32e-05 | +0.0441 | +14.4% / +8.8% / -1.9% / -8.9% | +0.0003 / +0.0102 / -0.0080 / -0.0043 | -2.7% / +0.1% / -15.1% / +3.5% |
| B1 - B0 (the h effect on BASE) | -0.0046 | -0.0113 / +0.0158 / +0.0231 | -2.36e-04 | -0.0036 | -5.7% / +6.4% / +22.8% / -4.4% | +0.0102 / -0.0001 / +0.0122 / -0.0149 | +10.7% / +7.5% / +3.4% / +2.1% |
| A1 - B0 (vs original CURRENT) | +0.0035 | +0.0171 / +0.0202 / +0.0300 | -2.23e-04 | +0.0405 | +7.9% / +15.8% / +20.5% / -12.9% | +0.0106 / +0.0101 / +0.0041 / -0.0192 | +7.7% / +7.7% / -12.2% / +5.7% |
| A0 - B0 (recorded FNE effect at .05) | +0.0052 | +0.0511 / +0.0371 / +0.0447 | -5.95e-04 | +0.1831 | +0.9% / +28.8% / +20.4% / +4.5% | -0.0040 / +0.0536 / +0.0121 / +0.0002 | +18.0% / +11.3% / -7.1% / +2.5% |

Interaction (A1 - B1) - (A0 - B0): mAP +0.0029; BIOG U/N -0.0378; pair +6.08e-04; S4 -0.1390; own rel (pp) +13.5 / -20.0 / -22.3 / -13.4; decoding AP +0.0044 / -0.0434 / -0.0201 / -0.0045; near rel (pp) -20.6 / -11.2 / -8.0 / +1.0

## Verdict (pre-registered)

- Guards A1 - B1: mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✓; own rel >= -5% each axis ✗; decoding AP >= -.005 each axis ✗; near rel >= -5% each axis ✗; A1 valid 1.0 / 15 ✓ -> FAIL
- Guards A1 - B0 (original CURRENT): mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✓; own rel >= -5% each axis ✗; decoding AP >= -.005 each axis ✗; near rel >= -5% each axis ✗; A1 valid 1.0 / 15 ✓ -> FAIL
- Advance conditions: A1 - B0 U/N >= +.010 ✓; pair(A1) < pair(B0) ✓; U/N(A1) > U/N(B1) ✓; pair(A1) < pair(B1) ✗
- Pilot: FAIL -> the .025 value stops; no other value, seed or dataset follows automatically.
- Seed 42 only; a pass does not fix the large COCO / NUS near losses of FNE.
