# TCX SR flickr e004 — TC (centered dynamic tau) vs BASE (CPD), seeds 42 / 43 / 44

early endpoint (descriptive). TC − BASE. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is tcx_verdict.py.

## A layer — whole-code AP

| axis | s42 TC / BASE / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6688 / 0.6773 / -0.0086 [-0.0146, -0.0023] ▼ (n=432) | 0.6854 / 0.6814 / +0.0040 [-0.0020, +0.0104] ○ (n=432) | 0.6640 / 0.6758 / -0.0118 [-0.0181, -0.0052] ▼ (n=432) | mixed |
| scene | 0.7347 / 0.7519 / -0.0171 [-0.0252, -0.0080] ▼ (n=359) | 0.7324 / 0.7425 / -0.0101 [-0.0187, -0.0014] ▼ (n=359) | 0.7347 / 0.7525 / -0.0177 [-0.0259, -0.0092] ▼ (n=359) | consistent decrease |

## B layer — own-slot AP

| slot / axis | s42 | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6160 / 0.6354 / -0.0194 [-0.0278, -0.0110] ▼ (n=432) | 0.6435 / 0.6223 / +0.0212 [+0.0131, +0.0295] ▲ (n=432) | 0.6162 / 0.6192 / -0.0029 [-0.0119, +0.0054] ○ (n=432) | mixed |
| slot4/scene | 0.6577 / 0.6772 / -0.0195 [-0.0334, -0.0053] ▼ (n=359) | 0.6673 / 0.6668 / +0.0006 [-0.0101, +0.0112] ○ (n=359) | 0.6898 / 0.6875 / +0.0023 [-0.0111, +0.0168] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 TC / BASE (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0605 / 0.0733 (-0.0128) | 0.0868 / 0.0625 (+0.0243) | 0.0646 / 0.0680 (-0.0034) | −+− | mixed |
| slot1/object | U1 | 0.0132 / 0.0167 (-0.0035) | 0.0170 / 0.0113 (+0.0057) | 0.0176 / 0.0095 (+0.0081) | −++ | mixed |
| slot1/object | precision | 0.8110 / 0.8040 (+0.0070) | 0.8270 / 0.8384 (-0.0114) | 0.7748 / 0.8702 (-0.0954) | +−− | mixed |
| slot1/object | lift | 1.6770 / 1.6625 (+0.0145) | 1.7101 / 1.7336 (-0.0235) | 1.6022 / 1.7993 (-0.1972) | +−− | mixed |
| slot1/object | supports | s42 TC S/E/J 817295/60927/1689984, BASE 817295/74494/1689984 | s43 TC S/E/J 817295/85747/1689984, BASE 817295/60900/1689984 | s44 TC S/E/J 817295/68089/1689984, BASE 817295/63832/1689984 | | |
| slot4/scene | E1 | 0.0857 / 0.0931 (-0.0074) | 0.0758 / 0.0812 (-0.0054) | 0.0953 / 0.1040 (-0.0088) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0122 / 0.0099 (+0.0023) | 0.0134 / 0.0101 (+0.0033) | 0.0144 / 0.0172 (-0.0028) | ++− | mixed |
| slot4/scene | precision | 0.8618 / 0.8930 (-0.0312) | 0.8336 / 0.8766 (-0.0431) | 0.8540 / 0.8425 (+0.0115) | −−+ | mixed |
| slot4/scene | lift | 1.8365 / 1.9029 (-0.0665) | 1.7764 / 1.8681 (-0.0918) | 1.8200 / 1.7955 (+0.0245) | −−+ | mixed |
| slot4/scene | supports | s42 TC S/E/J 534200/53153/1138389, BASE 534200/55717/1138389 | s43 TC S/E/J 534200/48583/1138389, BASE 534200/49482/1138389 | s44 TC S/E/J 534200/59581/1138389, BASE 534200/65968/1138389 | | |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BASE_flickr_s42_e004 | True | 0.762239 | 0.762239 |
| BASE_flickr_s43_e004 | True | 0.754647 | 0.754647 |
| BASE_flickr_s44_e004 | True | 0.751135 | 0.751135 |
| TC_flickr_s42_e004 | True | 0.744250 | 0.744250 |
| TC_flickr_s43_e004 | True | 0.753462 | 0.753462 |
| TC_flickr_s44_e004 | True | 0.745002 | 0.745002 |
