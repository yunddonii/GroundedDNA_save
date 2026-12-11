# T2CT SR flickr e059 — CPDT2 vs CPDB, seeds 42 / 43 / 44

LONG endpoint (separately pre-registered). CPDT2 − CPDB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6309 / 0.6579 / -0.0271 [-0.0348, -0.0186] ▼ (n=432) | 0.6437 / 0.6320 / +0.0117 [+0.0043, +0.0186] ▲ (n=432) | 0.6496 / 0.6430 / +0.0066 [-0.0009, +0.0138] ○ (n=432) | mixed |
| scene | 0.7213 / 0.7134 / +0.0079 [-0.0027, +0.0179] ○ (n=359) | 0.6995 / 0.7181 / -0.0186 [-0.0276, -0.0099] ▼ (n=359) | 0.7239 / 0.7096 / +0.0142 [+0.0047, +0.0240] ▲ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6107 / 0.6100 / +0.0007 [-0.0089, +0.0109] ○ (n=432) | 0.5874 / 0.5816 / +0.0059 [-0.0040, +0.0150] ○ (n=432) | 0.6051 / 0.6057 / -0.0006 [-0.0091, +0.0075] ○ (n=432) | mixed |
| slot4/scene | 0.5935 / 0.6459 / -0.0525 [-0.0668, -0.0378] ▼ (n=359) | 0.5975 / 0.6248 / -0.0273 [-0.0395, -0.0151] ▼ (n=359) | 0.6205 / 0.6003 / +0.0202 [+0.0050, +0.0353] ▲ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0648 / 0.0389 / +0.0259 [+0.0149, +0.0362] ▲ (n=432) | 0.0333 / 0.0219 / +0.0114 [+0.0019, +0.0215] ▲ (n=432) | 0.0506 / 0.0532 / -0.0026 [-0.0126, +0.0064] ○ (n=432) | mixed |
| slot4/scene | -0.0288 / 0.0379 / -0.0668 [-0.0833, -0.0496] ▼ (n=359) | -0.0114 / 0.0113 / -0.0227 [-0.0365, -0.0092] ▼ (n=359) | 0.0001 / -0.0151 / +0.0152 [-0.0016, +0.0316] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CPDT2 / CPDB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0405 / 0.0512 (-0.0107) | 0.0339 / 0.0402 (-0.0062) | 0.0396 / 0.0425 (-0.0030) | −−− | same sign − (3/3) |
| slot1/object | U1 | 0.0049 / 0.0070 (-0.0021) | 0.0057 / 0.0077 (-0.0020) | 0.0064 / 0.0067 (-0.0003) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.8850 / 0.8721 (+0.0129) | 0.8478 / 0.8308 (+0.0170) | 0.8520 / 0.8558 (-0.0038) | ++− | mixed |
| slot1/object | lift | 1.8301 / 1.8034 (+0.0267) | 1.7530 / 1.7179 (+0.0351) | 1.7617 / 1.7696 (-0.0079) | ++− | mixed |
| slot1/object | supports | s42 CPDT2 S/E/J 817295/37362/1689984, CPDB 817295/47959/1689984 | s43 CPDT2 S/E/J 817295/32714/1689984, CPDB 817295/39503/1689984 | s44 CPDT2 S/E/J 817295/37952/1689984, CPDB 817295/40615/1689984 | | |
| slot4/scene | E1 | 0.0481 / 0.0613 (-0.0132) | 0.0451 / 0.0515 (-0.0064) | 0.0431 / 0.0502 (-0.0071) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0116 / 0.0098 (+0.0017) | 0.0095 / 0.0105 (-0.0010) | 0.0088 / 0.0119 (-0.0031) | +−− | mixed |
| slot4/scene | precision | 0.7863 / 0.8465 (-0.0602) | 0.8075 / 0.8130 (-0.0055) | 0.8126 / 0.7881 (+0.0244) | −−+ | mixed |
| slot4/scene | lift | 1.6756 / 1.8039 (-0.1284) | 1.7209 / 1.7325 (-0.0117) | 1.7316 / 1.6795 (+0.0520) | −−+ | mixed |
| slot4/scene | supports | s42 CPDT2 S/E/J 534200/32678/1138389, CPDB 534200/38654/1138389 | s43 CPDT2 S/E/J 534200/29807/1138389, CPDB 534200/33834/1138389 | s44 CPDT2 S/E/J 534200/28317/1138389, CPDB 534200/34013/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2500 / 0.2416 (+0.0083) | 0.2229 / 0.2033 (+0.0196) | 0.2294 / 0.2284 (+0.0010) | +++ | same sign + (3/3) |
| slot1/object | near U1 | 0.1139 / 0.1152 (-0.0014) | 0.1139 / 0.1177 (-0.0038) | 0.1090 / 0.1144 (-0.0054) | −−− | same sign − (3/3) |
| slot1/object | near precision | 0.6728 / 0.6626 (+0.0101) | 0.6471 / 0.6179 (+0.0291) | 0.6634 / 0.6516 (+0.0118) | +++ | same sign + (3/3) |
| slot4/scene | near E1 | 0.2427 / 0.2749 (-0.0322) | 0.2471 / 0.2545 (-0.0074) | 0.2547 / 0.2485 (+0.0062) | −−+ | mixed |
| slot4/scene | near U1 | 0.1105 / 0.0800 (+0.0305) | 0.1112 / 0.0935 (+0.0177) | 0.1006 / 0.1111 (-0.0104) | ++− | mixed |
| slot4/scene | near precision | 0.6601 / 0.7523 (-0.0922) | 0.6628 / 0.7065 (-0.0437) | 0.6912 / 0.6642 (+0.0269) | −−+ | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CPDB_flickr_s42_e059 | True | 0.727118 | 0.727118 |
| CPDB_flickr_s43_e059 | True | 0.715067 | 0.715067 |
| CPDB_flickr_s44_e059 | True | 0.719687 | 0.719687 |
| CPDT2_flickr_s42_e059 | True | 0.709951 | 0.709951 |
| CPDT2_flickr_s43_e059 | True | 0.710908 | 0.710908 |
| CPDT2_flickr_s44_e059 | True | 0.721466 | 0.721466 |
