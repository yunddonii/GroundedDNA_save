# T2CT SR flickr e009 — CPDT2 vs CPDB, seeds 42 / 43 / 44

PRIMARY endpoint. CPDT2 − CPDB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6695 / 0.6776 / -0.0082 [-0.0147, -0.0012] ▼ (n=432) | 0.6690 / 0.6554 / +0.0136 [+0.0070, +0.0209] ▲ (n=432) | 0.6760 / 0.6637 / +0.0123 [+0.0060, +0.0194] ▲ (n=432) | mixed |
| scene | 0.7300 / 0.7194 / +0.0106 [+0.0006, +0.0199] ▲ (n=359) | 0.7309 / 0.7346 / -0.0038 [-0.0134, +0.0050] ○ (n=359) | 0.7486 / 0.7322 / +0.0163 [+0.0067, +0.0258] ▲ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6277 / 0.6244 / +0.0033 [-0.0059, +0.0123] ○ (n=432) | 0.6218 / 0.6071 / +0.0147 [+0.0063, +0.0234] ▲ (n=432) | 0.6281 / 0.6207 / +0.0073 [-0.0021, +0.0163] ○ (n=432) | mixed |
| slot4/scene | 0.6399 / 0.6420 / -0.0021 [-0.0156, +0.0115] ○ (n=359) | 0.6204 / 0.6305 / -0.0101 [-0.0220, +0.0026] ○ (n=359) | 0.6405 / 0.6790 / -0.0385 [-0.0550, -0.0219] ▼ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0510 / 0.0410 / +0.0099 [-0.0005, +0.0208] ○ (n=432) | 0.0526 / 0.0384 / +0.0141 [+0.0044, +0.0236] ▲ (n=432) | 0.0507 / 0.0498 / +0.0009 [-0.0100, +0.0117] ○ (n=432) | mixed |
| slot4/scene | 0.0080 / 0.0170 / -0.0090 [-0.0237, +0.0058] ○ (n=359) | -0.0155 / -0.0046 / -0.0109 [-0.0248, +0.0035] ○ (n=359) | -0.0027 / 0.0519 / -0.0546 [-0.0721, -0.0364] ▼ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CPDT2 / CPDB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0526 / 0.0482 (+0.0044) | 0.0493 / 0.0522 (-0.0029) | 0.0504 / 0.0638 (-0.0134) | +−− | mixed |
| slot1/object | U1 | 0.0066 / 0.0094 (-0.0028) | 0.0059 / 0.0087 (-0.0028) | 0.0067 / 0.0083 (-0.0016) | −−− | same sign − (3/3) |
| slot1/object | precision | 0.8821 / 0.8280 (+0.0541) | 0.8872 / 0.8489 (+0.0383) | 0.8755 / 0.8785 (-0.0030) | ++− | mixed |
| slot1/object | lift | 1.8239 / 1.7121 (+0.1118) | 1.8346 / 1.7554 (+0.0792) | 1.8104 / 1.8166 (-0.0061) | ++− | mixed |
| slot1/object | supports | s42 CPDT2 S/E/J 817295/48713/1689984, CPDB 817295/47540/1689984 | s43 CPDT2 S/E/J 817295/45406/1689984, CPDB 817295/50294/1689984 | s44 CPDT2 S/E/J 817295/47070/1689984, CPDB 817295/59354/1689984 | | |
| slot4/scene | E1 | 0.0538 / 0.0656 (-0.0118) | 0.0563 / 0.0691 (-0.0128) | 0.0538 / 0.0771 (-0.0233) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0073 / 0.0101 (-0.0028) | 0.0075 / 0.0105 (-0.0030) | 0.0086 / 0.0133 (-0.0046) | −−− | same sign − (3/3) |
| slot4/scene | precision | 0.8666 / 0.8516 (+0.0150) | 0.8688 / 0.8528 (+0.0160) | 0.8462 / 0.8370 (+0.0091) | +++ | same sign + (3/3) |
| slot4/scene | lift | 1.8468 / 1.8148 (+0.0320) | 1.8514 / 1.8174 (+0.0340) | 1.8032 / 1.7837 (+0.0195) | +++ | same sign + (3/3) |
| slot4/scene | supports | s42 CPDT2 S/E/J 534200/33158/1138389, CPDB 534200/41153/1138389 | s43 CPDT2 S/E/J 534200/34642/1138389, CPDB 534200/43292/1138389 | s44 CPDT2 S/E/J 534200/33942/1138389, CPDB 534200/49183/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2553 / 0.2328 (+0.0225) | 0.2412 / 0.2146 (+0.0266) | 0.2405 / 0.2315 (+0.0090) | +++ | same sign + (3/3) |
| slot1/object | near U1 | 0.1066 / 0.1025 (+0.0041) | 0.1022 / 0.1080 (-0.0058) | 0.1029 / 0.0989 (+0.0039) | +−+ | mixed |
| slot1/object | near precision | 0.6916 / 0.6802 (+0.0114) | 0.6884 / 0.6504 (+0.0380) | 0.6864 / 0.6866 (-0.0002) | ++− | mixed |
| slot4/scene | near E1 | 0.2763 / 0.2845 (-0.0082) | 0.2649 / 0.2418 (+0.0230) | 0.2845 / 0.3459 (-0.0615) | −+− | mixed |
| slot4/scene | near U1 | 0.0902 / 0.0893 (+0.0009) | 0.1108 / 0.0818 (+0.0290) | 0.0975 / 0.1008 (-0.0033) | ++− | mixed |
| slot4/scene | near precision | 0.7303 / 0.7379 (-0.0076) | 0.6788 / 0.7232 (-0.0444) | 0.7205 / 0.7521 (-0.0316) | −−− | same sign − (3/3) |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CPDB_flickr_s42_e009 | True | 0.748210 | 0.748210 |
| CPDB_flickr_s43_e009 | True | 0.726992 | 0.726992 |
| CPDB_flickr_s44_e009 | True | 0.741114 | 0.741114 |
| CPDT2_flickr_s42_e009 | True | 0.737289 | 0.737289 |
| CPDT2_flickr_s43_e009 | True | 0.738665 | 0.738665 |
| CPDT2_flickr_s44_e009 | True | 0.747599 | 0.747599 |
| CTRLCPD_flickr_s42_e009 | True | 0.748210 | 0.748210 |
