# TCX SR flickr e009 — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44

PRIMARY endpoint. TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is tcx_verdict.py.

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6701 / 0.6776 / -0.0076 [-0.0139, -0.0005] ▼ (n=432) | 0.6763 / 0.6554 / +0.0210 [+0.0142, +0.0277] ▲ (n=432) | 0.6742 / 0.6637 / +0.0105 [+0.0040, +0.0175] ▲ (n=432) | mixed |
| scene | 0.7168 / 0.7194 / -0.0027 [-0.0123, +0.0070] ○ (n=359) | 0.7432 / 0.7346 / +0.0085 [-0.0018, +0.0187] ○ (n=359) | 0.7279 / 0.7322 / -0.0043 [-0.0151, +0.0066] ○ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6144 / 0.6244 / -0.0100 [-0.0191, -0.0015] ▼ (n=432) | 0.6240 / 0.6071 / +0.0169 [+0.0077, +0.0257] ▲ (n=432) | 0.6118 / 0.6207 / -0.0089 [-0.0169, -0.0008] ▼ (n=432) | mixed |
| slot4/scene | 0.6237 / 0.6420 / -0.0183 [-0.0314, -0.0050] ▼ (n=359) | 0.6620 / 0.6305 / +0.0315 [+0.0190, +0.0443] ▲ (n=359) | 0.6676 / 0.6790 / -0.0114 [-0.0267, +0.0042] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0565 / 0.0482 (+0.0083) | 0.0587 / 0.0522 (+0.0065) | 0.0498 / 0.0638 (-0.0140) | ++− | mixed |
| slot1/object | U1 | 0.0100 / 0.0094 (+0.0006) | 0.0115 / 0.0087 (+0.0028) | 0.0102 / 0.0083 (+0.0019) | +++ | same sign + (3/3) |
| slot1/object | precision | 0.8413 / 0.8280 (+0.0133) | 0.8274 / 0.8489 (-0.0215) | 0.8209 / 0.8785 (-0.0577) | +−− | mixed |
| slot1/object | lift | 1.7397 / 1.7121 (+0.0276) | 1.7109 / 1.7554 (-0.0445) | 1.6973 / 1.8166 (-0.1192) | +−− | mixed |
| slot1/object | supports | s42 TC S/E/J 817295/54848/1689984, BASE 817295/47540/1689984 | s43 TC S/E/J 817295/58004/1689984, BASE 817295/50294/1689984 | s44 TC S/E/J 817295/49586/1689984, BASE 817295/59354/1689984 | | |
| slot4/scene | E1 | 0.0727 / 0.0656 (+0.0071) | 0.0685 / 0.0691 (-0.0006) | 0.0775 / 0.0771 (+0.0005) | +−+ | mixed |
| slot4/scene | U1 | 0.0180 / 0.0101 (+0.0079) | 0.0141 / 0.0105 (+0.0036) | 0.0130 / 0.0133 (-0.0003) | ++− | mixed |
| slot4/scene | precision | 0.7814 / 0.8516 (-0.0702) | 0.8111 / 0.8528 (-0.0417) | 0.8405 / 0.8370 (+0.0035) | −−+ | mixed |
| slot4/scene | lift | 1.6652 / 1.8148 (-0.1496) | 1.7285 / 1.8174 (-0.0889) | 1.7911 / 1.7837 (+0.0074) | −−+ | mixed |
| slot4/scene | supports | s42 TC S/E/J 534200/49696/1138389, BASE 534200/41153/1138389 | s43 TC S/E/J 534200/45144/1138389, BASE 534200/43292/1138389 | s44 TC S/E/J 534200/49272/1138389, BASE 534200/49183/1138389 | | |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BASE_flickr_s42_e009 | True | 0.748210 | 0.748210 |
| BASE_flickr_s43_e009 | True | 0.726992 | 0.726992 |
| BASE_flickr_s44_e009 | True | 0.741114 | 0.741114 |
| CTRL_flickr_s42_e009 | True | 0.748210 | 0.748210 |
| TC_flickr_s42_e009 | True | 0.734024 | 0.734024 |
| TC_flickr_s43_e009 | True | 0.750419 | 0.750419 |
| TC_flickr_s44_e009 | True | 0.743701 | 0.743701 |
