# Native-DNA predecessors at 15 bases vs CURRENT (seed 42, validation population)

native-DNA predecessors at 15 bases, seed 42, validation queries vs opt_train gallery; stage-1 E* only (no refit, no official test), substitute train-only caches, main_protocol_eligible false; exploratory, no ranking claim.

- CURRENT s42 = our final BIOG 15-nt codes; label-free (unsupervised w.r.t. target labels) but TRAINED WITH Qwen caption text through the text path; the native baselines saw no captions.
- PRIMO-15 = the official 80-nt NUPACK-calibrated yield predictor used frozen at 15 nt (length-transfer adaptation); not a physically validated 15-mer PRIMO.
- koike2026: primary = author HP output -> GF; sensitivity = neural_raw -> GF (fixed in advance).
- GF mAP@R = tie-aware AP@R (R 5000) on the final GF codes; RAW = the trainer's stable-sort AP@R on raw codes (the E* criterion); COCO caption-similarity s@10 and SR A-layer AP are two different metrics, COCO only, never averaged over datasets; whole 15-nt codes, no slot reading; P(d10 = 0) = share_q_ge10_at_d0.

Accepted 12/12; refused 0; missing 0.

Attempts: 12 unique cells accepted from 13 recorded attempts; 1 preserved timeout(s), superseded and not scored (Amendment 2): bee2018:MSCOCO in /home/yschoi/gdna_native_runs/full/lane5 (rc 124) -> replacement from /home/yschoi/gdna_native_runs/recovery/bee2018_mscoco_once_20261203.

## Panel U0-FD (unsupervised w.r.t. target labels; pseudo-pairs from opt_train CLIP feature distances)

| dataset | method | E* | RAW sel. AP@R | GF tie mAP@R | n_q | P(d10=0) | distinct gallery | edits/code q,g | GF - CURRENT [95 % CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| MSCOCO | CURRENT s42 (captions in training) | - | - | 0.4692 | 1000 | 0.2970 | 0.4637 | - | - |
| MSCOCO | DNA24-15 analytic-transfer | 64 | 0.5381 | 0.3747 | 1000 | 0.1740 | 0.6188 | 0.61, 0.61 | -0.0945 [-0.1048, -0.0842] |
| MSCOCO | PRIMO-15 frozen-predictor length-transfer (diagnostic only) | 89 | 0.5191 | 0.3622 | 1000 | 0.5380 | 0.2501 | 0.52, 0.53 | -0.1070 [-0.1189, -0.0948] |
| NUSWIDE | CURRENT s42 (captions in training) | - | - | 0.5230 | 1050 | 0.2324 | 0.5484 | - | - |
| NUSWIDE | DNA24-15 analytic-transfer | 64 | 0.6921 | 0.5247 | 1050 | 0.0571 | 0.7650 | 0.35, 0.35 | +0.0017 [-0.0057, +0.0087] |
| NUSWIDE | PRIMO-15 frozen-predictor length-transfer (diagnostic only) | 99 | 0.6897 | 0.5422 | 1050 | 0.5200 | 0.2979 | 0.41, 0.41 | +0.0192 [+0.0109, +0.0272] |
| Flickr25k | CURRENT s42 (captions in training) | - | - | 0.7501 | 495 | 0.3140 | 0.5364 | - | - |
| Flickr25k | DNA24-15 analytic-transfer | 44 | 0.6993 | 0.7040 | 495 | 0.0060 | 0.8871 | 0.42, 0.39 | -0.0461 [-0.0537, -0.0383] |
| Flickr25k | PRIMO-15 frozen-predictor length-transfer (diagnostic only) | 99 | 0.7071 | 0.6998 | 495 | 0.4120 | 0.3598 | 0.69, 0.74 | -0.0503 [-0.0589, -0.0422] |

## Panel S (supervised: ground-truth train labels define the triplets (any shared label = positive))

| dataset | method | E* | RAW sel. AP@R | GF tie mAP@R | n_q | P(d10=0) | distinct gallery | edits/code q,g | GF - CURRENT [95 % CI] |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| MSCOCO | CURRENT s42 (captions in training) | - | - | 0.4692 | 1000 | 0.2970 | 0.4637 | - | - |
| MSCOCO | Koike DATE/DAC 2024 | 149 | 0.5491 | 0.4336 | 1000 | 0.9810 | 0.0096 | 2.99, 2.98 | -0.0356 [-0.0566, -0.0144] |
| MSCOCO | Koike TCBB 2026 | 899 | 0.5548 | 0.5067 | 1000 | 0.9710 | 0.0048 | 0.01, 0.00 | +0.0374 [+0.0120, +0.0643] |
| MSCOCO | Koike TCBB 2026, sensitivity: neural_raw -> GF | 899 | - | 0.5067 | 1000 | 0.9710 | 0.0048 | | |
| NUSWIDE | CURRENT s42 (captions in training) | - | - | 0.5230 | 1050 | 0.2324 | 0.5484 | - | - |
| NUSWIDE | Koike DATE/DAC 2024 | 149 | 0.6916 | 0.5295 | 1050 | 0.8724 | 0.0751 | 2.53, 2.45 | +0.0065 [-0.0045, +0.0169] |
| NUSWIDE | Koike TCBB 2026 | 944 | 0.7848 | 0.7050 | 1050 | 0.8181 | 0.0868 | 0.09, 0.08 | +0.1820 [+0.1701, +0.1940] |
| NUSWIDE | Koike TCBB 2026, sensitivity: neural_raw -> GF | 944 | - | 0.7050 | 1050 | 0.8181 | 0.0868 | | |
| Flickr25k | CURRENT s42 (captions in training) | - | - | 0.7501 | 495 | 0.3140 | 0.5364 | - | - |
| Flickr25k | Koike DATE/DAC 2024 | 149 | 0.7682 | 0.7378 | 495 | 0.8500 | 0.0796 | 2.39, 2.39 | -0.0123 [-0.0233, -0.0004] |
| Flickr25k | Koike TCBB 2026 | 464 | 0.8451 | 0.8533 | 495 | 0.8700 | 0.0649 | 0.00, 0.00 | +0.1032 [+0.0937, +0.1135] |
| Flickr25k | Koike TCBB 2026, sensitivity: neural_raw -> GF | 464 | - | 0.8533 | 495 | 0.8700 | 0.0651 | | |

## COCO only: two different metrics (never averaged, never pooled with other datasets)

### unsupervised feature-distance predecessors (U0-FD)

| method | caption-similarity s@10 | SR A-layer AP O | O-p | A | L |
|---|---:|---:|---:|---:|---:|
| CURRENT s42 (captions in training) | 0.3952 | 0.4692 | 0.3771 | 0.2137 | 0.4096 |
| CPD s42 | 0.3971 | 0.4621 | 0.3797 | 0.2123 | 0.4392 |
| DNA24-15 analytic-transfer [U0-FD] | 0.3013 | 0.3747 | 0.2468 | 0.1850 | 0.2105 |
| PRIMO-15 frozen-predictor length-transfer (diagnostic only) [U0-FD] | 0.2862 | 0.3622 | 0.2372 | 0.1857 | 0.2222 |

### supervised predecessors (S, train labels)

| method | caption-similarity s@10 | SR A-layer AP O | O-p | A | L |
|---|---:|---:|---:|---:|---:|
| CURRENT s42 (captions in training) | 0.3952 | 0.4692 | 0.3771 | 0.2137 | 0.4096 |
| CPD s42 | 0.3971 | 0.4621 | 0.3797 | 0.2123 | 0.4392 |
| Koike DATE/DAC 2024 [S] | 0.1663 | 0.4336 | 0.1049 | 0.1438 | 0.1065 |
| Koike TCBB 2026 [S] | 0.1369 | 0.5067 | 0.0781 | 0.1260 | 0.0813 |


## Reproduction anchor (2026-09-11 seed-42 stage 1 on the /data v6prov cache; descriptive)

| cell | E* now | E* 09-11 | RAW now | RAW 09-11 | diff |
|---|---:|---:|---:|---:|---:|
| bee2018:Flickr25k | 44 | 9 | 0.6993 | 0.6994 | -0.000115 |
| bee2018:MSCOCO | 64 | 4 | 0.5381 | 0.5347 | +0.003451 |
| bee2018:NUSWIDE | 64 | 9 | 0.6921 | 0.6893 | +0.002734 |
| bee2021:Flickr25k | 99 | 94 | 0.7071 | 0.7072 | -0.000163 |
| bee2021:MSCOCO | 89 | 99 | 0.5191 | 0.5180 | +0.001145 |
| bee2021:NUSWIDE | 99 | 99 | 0.6897 | 0.6895 | +0.000201 |
| koike2024:Flickr25k | 149 | 149 | 0.7682 | 0.7678 | +0.000331 |
| koike2024:MSCOCO | 149 | 149 | 0.5491 | 0.5490 | +0.000071 |
| koike2024:NUSWIDE | 149 | 149 | 0.6916 | 0.6916 | -0.000070 |
| koike2026:Flickr25k | 464 | 749 | 0.8451 | 0.8455 | -0.000373 |
| koike2026:MSCOCO | 899 | 864 | 0.5548 | 0.5580 | -0.003238 |
| koike2026:NUSWIDE | 944 | 849 | 0.7848 | 0.7885 | -0.003674 |
