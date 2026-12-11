# FIXED-SGP x proj_lr .0005 (Flickr25K seed 42 pilot)

SGP held fixed (routing_space clip_dense, epsilon .15 -> .015, lambda_a .02, text_code_kl_path notext); the only varied existing hyperparameter is proj_lr .001 -> .0005.
Final global-first BIOG, validation queries -> full opt_train DB. Single seed, selection-informed, no significance claim. PREREGISTRATION.md. A0 fresh scorers = stored outputs (parity gate).
Interaction limit: A0 was trained under amend19 and A1 under amend21; the source diff is default-off by code review, and no SGP training parity run exists.
Decoding AP of ALL four arms below: PYTHONHASHSEED = 0 on the decoder only (amendment r2; fixed in advance). Other endpoints: B0 stored, A0 fresh without a hash, B1 / A1 fresh.
Diagnostic: hash 9 reproduced the stored A0 decoder output (codon max |diff| 0.0e+00, codeword 0.0e+00). A fixed hash makes this comparison reproducible; AP itself stays tie-order dependent.

## Absolute readings

| arm | mAP | tuple / RAW / BIOG U/N | pair (colliding pairs) | S4 | own lift (primary / condition / action / scene) | codon AP | near P(share given d=1) | valid / length |
|---|---|---|---|---|---|---|---|---|
| B0 CURRENT (.001) | 0.7425 | 0.6333 / 0.5576 / 0.5364 | 1.959e-03 (19828) | 0.4470 | 5.944 / 2.257 / 4.537 / 3.514 | 0.408 / 0.680 / 0.535 / 0.543 | 0.053 / 0.128 / 0.031 / 0.061 | None / None |
| A0 SGP (.001) | 0.7608 | 0.6836 / 0.5887 / 0.5667 | 1.825e-03 (18470) | 0.6312 | 6.205 / 2.685 / 4.822 / 4.151 | 0.440 / 0.676 / 0.536 / 0.524 | 0.049 / 0.131 / 0.030 / 0.073 | 1.0 / 15 |
| B1 BASE (.0005) | 0.7439 | 0.6142 / 0.5264 / 0.5118 | 2.511e-03 (25422) | 0.4698 | 4.791 / 2.637 / 5.733 / 3.188 | 0.410 / 0.685 / 0.529 / 0.537 | 0.058 / 0.143 / 0.030 / 0.061 | 1.0 / 15 |
| A1 SGP (.0005) | 0.7626 | 0.6722 / 0.5593 / 0.5500 | 2.000e-03 (20245) | 0.4601 | 6.701 / 2.222 / 4.253 / 3.291 | 0.414 / 0.696 / 0.538 / 0.507 | 0.057 / 0.162 / 0.029 / 0.064 | 1.0 / 15 |

## Decoder provenance (codon AP, 4 axes)

| arm | earlier value (B0 stored; A0 fresh, no hash) | hash 0 (used) |
|---|---|---|
| B0 | 0.40848 / 0.68006 / 0.53457 / 0.54278 | 0.40848 / 0.68006 / 0.53457 / 0.54278 |
| A0 | 0.43958 / 0.67645 / 0.53613 / 0.52433 | 0.43958 / 0.67645 / 0.53613 / 0.52433 |

## Deltas (mAP / U/N / pair / S4 / codon AP are raw differences; own and near are relative changes)

| comparison | mAP | tuple / RAW / BIOG U/N | pair | S4 | own rel | codon AP | near rel |
|---|---|---|---|---|---|---|---|
| A1 - B1 (SGP effect at .0005) | +0.0187 | +0.0580 / +0.0329 / +0.0382 | -5.11e-04 | -0.0097 | +39.9% / -15.7% / -25.8% / +3.2% | +0.0047 / +0.0105 / +0.0098 / -0.0299 | -2.1% / +13.6% / -1.5% / +3.8% |
| B1 - B0 (the h effect on BASE) | +0.0015 | -0.0191 / -0.0311 / -0.0247 | +5.53e-04 | +0.0228 | -19.4% / +16.8% / +26.4% / -9.3% | +0.0013 / +0.0053 / -0.0059 / -0.0056 | +11.2% / +11.6% / -4.2% / +0.5% |
| A1 - B0 (vs original CURRENT) | +0.0201 | +0.0389 / +0.0018 / +0.0136 | +4.12e-05 | +0.0131 | +12.7% / -1.6% / -6.3% / -6.3% | +0.0059 / +0.0158 / +0.0038 / -0.0355 | +8.8% / +26.8% / -5.6% / +4.3% |
| A0 - B0 (SGP effect at .001) | +0.0183 | +0.0502 / +0.0311 / +0.0302 | -1.34e-04 | +0.1842 | +4.4% / +19.0% / +6.3% / +18.1% | +0.0311 / -0.0036 / +0.0016 / -0.0185 | -5.9% / +2.4% / -2.9% / +19.7% |

Interaction (A1 - B1) - (A0 - B0): mAP +0.0004; BIOG U/N +0.0080; pair -3.77e-04; S4 -0.1939; own rel (pp) +35.5 / -34.7 / -32.1 / -14.9; codon AP -0.0264 / +0.0141 / +0.0082 / -0.0114; near rel (pp) +3.8 / +11.2 / +1.4 / -15.9

## Verdict (pre-registered)

- Guards A1 - B1: mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✗; own rel >= -5% each axis ✗; codon AP >= -.005 each axis ✗; near rel >= -5% each axis ✓; A1 valid 1.0 / 15 ✓ -> FAIL
- Guards A1 - B0 (original CURRENT): mAP >= -.008 ✓; U/N >= -.05 ✓; S4 >= 0 ✓; own rel >= -5% each axis ✗; codon AP >= -.005 each axis ✗; near rel >= -5% each axis ✗; A1 valid 1.0 / 15 ✓ -> FAIL
- Advance conditions: A1 - B0 U/N >= +.010 ✓; pair(A1) < pair(B0) ✗; U/N(A1) > U/N(B1) ✓; pair(A1) < pair(B1) ✓
- Pilot: FAIL -> the .0005 configuration is retired; no LR grid, extra seed or dataset, THH fallback or mixed arms.
- Flickr seed 42 only; this does not address the COCO / NUS semantic losses of SGP.
