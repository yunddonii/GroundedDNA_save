# T2CT SR flickr e004 — CPDT2 vs CPDB, seeds 42 / 43 / 44

early endpoint (descriptive). CPDT2 − CPDB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6706 / 0.6773 / -0.0067 [-0.0142, +0.0003] ○ (n=432) | 0.6851 / 0.6814 / +0.0037 [-0.0021, +0.0103] ○ (n=432) | 0.6679 / 0.6758 / -0.0079 [-0.0137, -0.0011] ▼ (n=432) | mixed |
| scene | 0.7487 / 0.7519 / -0.0032 [-0.0124, +0.0062] ○ (n=359) | 0.7319 / 0.7425 / -0.0107 [-0.0179, -0.0025] ▼ (n=359) | 0.7711 / 0.7525 / +0.0186 [+0.0099, +0.0275] ▲ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.6390 / 0.6354 / +0.0036 [-0.0051, +0.0121] ○ (n=432) | 0.6357 / 0.6223 / +0.0134 [+0.0026, +0.0242] ▲ (n=432) | 0.6382 / 0.6192 / +0.0191 [+0.0102, +0.0279] ▲ (n=432) | mixed |
| slot4/scene | 0.6950 / 0.6772 / +0.0178 [+0.0047, +0.0312] ▲ (n=359) | 0.6310 / 0.6668 / -0.0358 [-0.0485, -0.0217] ▼ (n=359) | 0.7061 / 0.6875 / +0.0186 [+0.0042, +0.0333] ▲ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CPDT2 / CPDB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.0485 / 0.0386 / +0.0099 [-0.0006, +0.0198] ○ (n=432) | 0.0547 / 0.0209 / +0.0338 [+0.0224, +0.0448] ▲ (n=432) | 0.0533 / 0.0134 / +0.0399 [+0.0302, +0.0502] ▲ (n=432) | mixed |
| slot4/scene | 0.0478 / 0.0073 / +0.0404 [+0.0263, +0.0538] ▲ (n=359) | -0.0102 / 0.0102 / -0.0204 [-0.0323, -0.0078] ▼ (n=359) | 0.0412 / 0.0287 / +0.0125 [-0.0032, +0.0292] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CPDT2 / CPDB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0617 / 0.0733 (-0.0116) | 0.0622 / 0.0625 (-0.0003) | 0.0701 / 0.0680 (+0.0021) | −−+ | mixed |
| slot1/object | U1 | 0.0123 / 0.0167 (-0.0044) | 0.0111 / 0.0113 (-0.0001) | 0.0145 / 0.0095 (+0.0050) | −−+ | mixed |
| slot1/object | precision | 0.8245 / 0.8040 (+0.0205) | 0.8393 / 0.8384 (+0.0009) | 0.8192 / 0.8702 (-0.0510) | ++− | mixed |
| slot1/object | lift | 1.7049 / 1.6625 (+0.0423) | 1.7355 / 1.7336 (+0.0019) | 1.6939 / 1.7993 (-0.1054) | ++− | mixed |
| slot1/object | supports | s42 CPDT2 S/E/J 817295/61169/1689984, CPDB 817295/74494/1689984 | s43 CPDT2 S/E/J 817295/60546/1689984, CPDB 817295/60900/1689984 | s44 CPDT2 S/E/J 817295/69939/1689984, CPDB 817295/63832/1689984 | | |
| slot4/scene | E1 | 0.0851 / 0.0931 (-0.0080) | 0.0693 / 0.0812 (-0.0119) | 0.0943 / 0.1040 (-0.0098) | −−− | same sign − (3/3) |
| slot4/scene | U1 | 0.0086 / 0.0099 (-0.0013) | 0.0108 / 0.0101 (+0.0007) | 0.0104 / 0.0172 (-0.0068) | −+− | mixed |
| slot4/scene | precision | 0.8973 / 0.8930 (+0.0043) | 0.8501 / 0.8766 (-0.0266) | 0.8888 / 0.8425 (+0.0463) | +−+ | mixed |
| slot4/scene | lift | 1.9122 / 1.9029 (+0.0093) | 1.8115 / 1.8681 (-0.0566) | 1.8940 / 1.7955 (+0.0986) | +−+ | mixed |
| slot4/scene | supports | s42 CPDT2 S/E/J 534200/50693/1138389, CPDB 534200/55717/1138389 | s43 CPDT2 S/E/J 534200/43567/1138389, CPDB 534200/49482/1138389 | s44 CPDT2 S/E/J 534200/56662/1138389, CPDB 534200/65968/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2609 / 0.2696 (-0.0087) | 0.2969 / 0.2905 (+0.0065) | 0.2892 / 0.2464 (+0.0428) | −++ | mixed |
| slot1/object | near U1 | 0.1071 / 0.1246 (-0.0175) | 0.1093 / 0.1342 (-0.0249) | 0.1378 / 0.1132 (+0.0246) | −−+ | mixed |
| slot1/object | near precision | 0.6952 / 0.6695 (+0.0256) | 0.7179 / 0.6696 (+0.0483) | 0.6628 / 0.6709 (-0.0081) | ++− | mixed |
| slot4/scene | near E1 | 0.3396 / 0.3261 (+0.0134) | 0.2829 / 0.3024 (-0.0195) | 0.3819 / 0.3926 (-0.0107) | +−− | mixed |
| slot4/scene | near U1 | 0.0791 / 0.0817 (-0.0026) | 0.1144 / 0.0822 (+0.0322) | 0.0921 / 0.1332 (-0.0411) | −+− | mixed |
| slot4/scene | near precision | 0.7915 / 0.7792 (+0.0122) | 0.6862 / 0.7648 (-0.0786) | 0.7857 / 0.7227 (+0.0629) | +−+ | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CPDB_flickr_s42_e004 | True | 0.762239 | 0.762239 |
| CPDB_flickr_s43_e004 | True | 0.754647 | 0.754647 |
| CPDB_flickr_s44_e004 | True | 0.751135 | 0.751135 |
| CPDT2_flickr_s42_e004 | True | 0.755753 | 0.755753 |
| CPDT2_flickr_s43_e004 | True | 0.749504 | 0.749504 |
| CPDT2_flickr_s44_e004 | True | 0.755798 | 0.755798 |
