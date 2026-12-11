# TCX SR flickr e059 — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is tcx_verdict.py.

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6567 / 0.6579 / -0.0012 [-0.0087, +0.0065] ○ (n=432) | 0.6418 / 0.6320 / +0.0098 [+0.0031, +0.0172] ▲ (n=432) | 0.6571 / 0.6430 / +0.0141 [+0.0075, +0.0206] ▲ (n=432) | mixed |
| scene | 0.7148 / 0.7134 / +0.0014 [-0.0088, +0.0131] ○ (n=359) | 0.7024 / 0.7181 / -0.0157 [-0.0262, -0.0051] ▼ (n=359) | 0.7245 / 0.7096 / +0.0149 [+0.0040, +0.0261] ▲ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6097 / 0.6100 / -0.0004 [-0.0112, +0.0096] ○ (n=432) | 0.5942 / 0.5816 / +0.0126 [+0.0036, +0.0223] ▲ (n=432) | 0.6084 / 0.6057 / +0.0026 [-0.0061, +0.0108] ○ (n=432) | mixed |
| slot4/scene | 0.6060 / 0.6459 / -0.0400 [-0.0551, -0.0255] ▼ (n=359) | 0.6099 / 0.6248 / -0.0148 [-0.0270, -0.0028] ▼ (n=359) | 0.5883 / 0.6003 / -0.0120 [-0.0244, +0.0011] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0573 / 0.0512 (+0.0061) | 0.0440 / 0.0402 (+0.0039) | 0.0664 / 0.0425 (+0.0239) | +++ | same sign + (3/3) |
| slot1/object | U1 | 0.0129 / 0.0070 (+0.0059) | 0.0076 / 0.0077 (-0.0001) | 0.0143 / 0.0067 (+0.0076) | +−+ | mixed |
| slot1/object | precision | 0.8060 / 0.8721 (-0.0662) | 0.8444 / 0.8308 (+0.0136) | 0.8130 / 0.8558 (-0.0428) | −+− | mixed |
| slot1/object | lift | 1.6666 / 1.8034 (-0.1368) | 1.7461 / 1.7179 (+0.0282) | 1.6812 / 1.7696 (-0.0885) | −+− | mixed |
| slot1/object | supports | s42 TC S/E/J 817295/58125/1689984, BASE 817295/47959/1689984 | s43 TC S/E/J 817295/42602/1689984, BASE 817295/39503/1689984 | s44 TC S/E/J 817295/66768/1689984, BASE 817295/40615/1689984 | | |
| slot4/scene | E1 | 0.0491 / 0.0613 (-0.0122) | 0.0580 / 0.0515 (+0.0065) | 0.0454 / 0.0502 (-0.0048) | −+− | mixed |
| slot4/scene | U1 | 0.0117 / 0.0098 (+0.0019) | 0.0254 / 0.0105 (+0.0149) | 0.0129 / 0.0119 (+0.0010) | +++ | same sign + (3/3) |
| slot4/scene | precision | 0.7879 / 0.8465 (-0.0586) | 0.6692 / 0.8130 (-0.1438) | 0.7565 / 0.7881 (-0.0316) | −−− | same sign − (3/3) |
| slot4/scene | lift | 1.6790 / 1.8039 (-0.1249) | 1.4260 / 1.7325 (-0.3065) | 1.6122 / 1.6795 (-0.0674) | −−− | same sign − (3/3) |
| slot4/scene | supports | s42 TC S/E/J 534200/33268/1138389, BASE 534200/38654/1138389 | s43 TC S/E/J 534200/46327/1138389, BASE 534200/33834/1138389 | s44 TC S/E/J 534200/32027/1138389, BASE 534200/34013/1138389 | | |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BASE_flickr_s42_e059 | True | 0.727118 | 0.727118 |
| BASE_flickr_s43_e059 | True | 0.715067 | 0.715067 |
| BASE_flickr_s44_e059 | True | 0.719687 | 0.719687 |
| TC_flickr_s42_e059 | True | 0.722047 | 0.722047 |
| TC_flickr_s43_e059 | True | 0.712370 | 0.712370 |
| TC_flickr_s44_e059 | True | 0.731884 | 0.731884 |
