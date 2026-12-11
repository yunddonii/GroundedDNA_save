# T2CT SR flickr e059 — BU0TW vs BU0, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). BU0TW − BU0. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6319 / 0.6365 / -0.0045 [-0.0120, +0.0036] ○ (n=432) | 0.6422 / 0.6294 / +0.0128 [+0.0064, +0.0194] ▲ (n=432) | 0.6437 / 0.6317 / +0.0120 [+0.0051, +0.0196] ▲ (n=432) | mixed |
| scene | 0.7227 / 0.7173 / +0.0054 [-0.0070, +0.0186] ○ (n=359) | 0.6763 / 0.6868 / -0.0105 [-0.0207, -0.0009] ▼ (n=359) | 0.6991 / 0.6896 / +0.0095 [-0.0017, +0.0195] ○ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6169 / 0.5926 / +0.0243 [+0.0156, +0.0331] ▲ (n=432) | 0.6137 / 0.5879 / +0.0258 [+0.0169, +0.0348] ▲ (n=432) | 0.6159 / 0.6092 / +0.0067 [-0.0026, +0.0162] ○ (n=432) | mixed |
| slot4/scene | 0.6039 / 0.6148 / -0.0109 [-0.0222, +0.0009] ○ (n=359) | 0.6182 / 0.6031 / +0.0151 [+0.0020, +0.0283] ▲ (n=359) | 0.5815 / 0.6058 / -0.0243 [-0.0371, -0.0119] ▼ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 BU0TW / BU0 / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0675 / 0.0352 / +0.0323 [+0.0219, +0.0427] ▲ (n=432) | 0.0583 / 0.0342 / +0.0241 [+0.0135, +0.0343] ▲ (n=432) | 0.0562 / 0.0627 / -0.0065 [-0.0171, +0.0046] ○ (n=432) | mixed |
| slot4/scene | -0.0210 / -0.0036 / -0.0174 [-0.0306, -0.0047] ▼ (n=359) | 0.0331 / 0.0103 / +0.0228 [+0.0070, +0.0378] ▲ (n=359) | -0.0337 / 0.0184 / -0.0520 [-0.0665, -0.0382] ▼ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 BU0TW / BU0 (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0459 / 0.0451 (+0.0008) | 0.0427 / 0.0445 (-0.0018) | 0.0496 / 0.0492 (+0.0004) | +−+ | mixed |
| slot1/object | U1 | 0.0045 / 0.0066 (-0.0021) | 0.0064 / 0.0077 (-0.0013) | 0.0054 / 0.0069 (-0.0015) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.9058 / 0.8650 (+0.0407) | 0.8617 / 0.8445 (+0.0172) | 0.8963 / 0.8696 (+0.0267) | +++ | same sign + (3/3) |
| slot1/object | lift | 1.8730 / 1.7887 (+0.0842) | 1.7818 / 1.7462 (+0.0356) | 1.8534 / 1.7981 (+0.0553) | +++ | same sign + (3/3) |
| slot1/object | supports | s42 BU0TW S/E/J 817295/41414/1689984, BU0 817295/42592/1689984 | s43 BU0TW S/E/J 817295/40481/1689984, BU0 817295/43074/1689984 | s44 BU0TW S/E/J 817295/45212/1689984, BU0 817295/46230/1689984 | | |
| slot4/scene | E1 | 0.0689 / 0.0632 (+0.0057) | 0.0645 / 0.0565 (+0.0080) | 0.0769 / 0.0857 (-0.0088) | ++− | mixed |
| slot4/scene | U1 | 0.0368 / 0.0147 (+0.0221) | 0.0199 / 0.0234 (-0.0035) | 0.0476 / 0.0383 (+0.0093) | +−+ | mixed |
| slot4/scene | precision | 0.6234 / 0.7918 (-0.1684) | 0.7410 / 0.6811 (+0.0598) | 0.5882 / 0.6645 (-0.0762) | −+− | mixed |
| slot4/scene | lift | 1.3285 / 1.6874 (-0.3589) | 1.5790 / 1.4515 (+0.1275) | 1.2536 / 1.4160 (-0.1624) | −+− | mixed |
| slot4/scene | supports | s42 BU0TW S/E/J 534200/59080/1138389, BU0 534200/42662/1138389 | s43 BU0TW S/E/J 534200/46467/1138389, BU0 534200/44285/1138389 | s44 BU0TW S/E/J 534200/69859/1138389, BU0 534200/68923/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2339 / 0.2127 (+0.0211) | 0.2199 / 0.2077 (+0.0122) | 0.2343 / 0.2477 (-0.0134) | ++− | mixed |
| slot1/object | near U1 | 0.1047 / 0.1167 (-0.0120) | 0.1088 / 0.1248 (-0.0160) | 0.1057 / 0.1171 (-0.0114) | −−− | same sign − (3/3) |
| slot1/object | near precision | 0.6765 / 0.6306 (+0.0459) | 0.6544 / 0.6092 (+0.0452) | 0.6749 / 0.6645 (+0.0103) | +++ | same sign + (3/3) |
| slot4/scene | near E1 | 0.2527 / 0.2612 (-0.0085) | 0.2534 / 0.2499 (+0.0035) | 0.2412 / 0.2848 (-0.0436) | −+− | mixed |
| slot4/scene | near U1 | 0.1139 / 0.1100 (+0.0039) | 0.0992 / 0.1142 (-0.0150) | 0.1246 / 0.1314 (-0.0067) | +−− | mixed |
| slot4/scene | near precision | 0.6623 / 0.6774 (-0.0151) | 0.6931 / 0.6592 (+0.0339) | 0.6312 / 0.6572 (-0.0260) | −+− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| BU0_flickr_s42_e059 | True | 0.709427 | 0.709427 |
| BU0_flickr_s43_e059 | True | 0.702230 | 0.702230 |
| BU0_flickr_s44_e059 | True | 0.702040 | 0.702040 |
| BU0TW_flickr_s42_e059 | True | 0.713477 | 0.713477 |
| BU0TW_flickr_s43_e059 | True | 0.704040 | 0.704040 |
| BU0TW_flickr_s44_e059 | True | 0.705510 | 0.705510 |
