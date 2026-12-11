# Post-hoc appendix: codeword and codon AP from the existing decoder outputs (2026-11-05 18:55 KST)

Added after the PCS result at supervision's request. Not part of the pre-registered PCS summary. No new scoring. Same decoder outputs the screens used: stagePD/codon_word_decoding.py under stageRA/postbio_score.py --mode BIOG, validation, seed 42, PYTHONHASHSEED 0 on the decoder only (each log's first line is checked below). AP depends on vocabulary tie order, and a fixed hash gives reproducibility only.

Reading limits: a codeword AP decline supports an upstream semantic weakness. It is not an upper bound on every possible codon decoder or mapping, it does not name a unique cause, and it does not prove a mapping repair could not pass. Axes: primary / slot 2 / action / scene.

| dataset | arm | codeword AP | codon AP | codon − codeword | mean codeword | mean codon | decoder JSON sha256 | hash line |
|---|---|---|---|---|---|---|---|---|
| COCO | CURRENT | 0.563 / 0.682 / 0.594 / 0.611 | 0.556 / 0.658 / 0.580 / 0.584 | -0.007 / -0.024 / -0.014 / -0.027 | 0.612 | 0.594 | 1f5e32fac3d1950d | [hash] PYTHONHASHSEED=0 |
| COCO | V1 | 0.587 / 0.672 / 0.593 / 0.627 | 0.578 / 0.651 / 0.582 / 0.613 | -0.009 / -0.021 / -0.011 / -0.014 | 0.620 | 0.606 | 84badaa497ee5768 | [hash] PYTHONHASHSEED=0 |
| COCO | PCM0 | 0.506 / 0.597 / 0.451 / 0.582 | 0.500 / 0.589 / 0.433 / 0.563 | -0.006 / -0.007 / -0.018 / -0.019 | 0.534 | 0.521 | 044c250097afbd99 | [hash] PYTHONHASHSEED=0 |
| COCO | PCM1 | 0.499 / 0.581 / 0.468 / 0.571 | 0.495 / 0.575 / 0.435 / 0.555 | -0.004 / -0.006 / -0.033 / -0.016 | 0.530 | 0.515 | dd2dd08ab6e1c1a4 | [hash] PYTHONHASHSEED=0 |
| COCO | PCS1 | 0.483 / 0.628 / 0.510 / 0.581 | 0.478 / 0.600 / 0.499 / 0.549 | -0.005 / -0.028 / -0.011 / -0.032 | 0.550 | 0.531 | 64ae6c5385ed32de | [hash] PYTHONHASHSEED=0 |
| NUS | CURRENT | 0.444 / 0.758 / 0.661 / 0.561 | 0.425 / 0.748 / 0.643 / 0.513 | -0.019 / -0.010 / -0.018 / -0.047 | 0.606 | 0.582 | 33864d12e3daf6d4 | [hash] PYTHONHASHSEED=0 |
| NUS | V1 | 0.459 / 0.762 / 0.646 / 0.565 | 0.445 / 0.754 / 0.626 / 0.537 | -0.015 / -0.008 / -0.020 / -0.028 | 0.608 | 0.590 | 5c5478e94221c982 | [hash] PYTHONHASHSEED=0 |
| NUS | PCM0 | 0.384 / 0.738 / 0.574 / 0.515 | 0.376 / 0.730 / 0.559 / 0.497 | -0.008 / -0.008 / -0.015 / -0.018 | 0.553 | 0.541 | 1b02112468e21565 | [hash] PYTHONHASHSEED=0 |
| NUS | PCM1 | 0.357 / 0.743 / 0.592 / 0.511 | 0.340 / 0.735 / 0.577 / 0.492 | -0.017 / -0.008 / -0.015 / -0.019 | 0.551 | 0.536 | cb09b98bef60f2af | [hash] PYTHONHASHSEED=0 |
| NUS | PCS1 | 0.386 / 0.707 / 0.587 / 0.498 | 0.380 / 0.703 / 0.579 / 0.481 | -0.006 / -0.004 / -0.007 / -0.017 | 0.545 | 0.536 | 5b9a8e3a56c5ce26 | [hash] PYTHONHASHSEED=0 |
| Flickr | CURRENT | 0.417 / 0.705 / 0.549 / 0.559 | 0.408 / 0.680 / 0.535 / 0.543 | -0.008 / -0.025 / -0.014 / -0.017 | 0.557 | 0.541 | 3cf4041e2cc13238 | [hash] PYTHONHASHSEED=0 |
| Flickr | V1 | 0.430 / 0.722 / 0.551 / 0.545 | 0.415 / 0.710 / 0.546 / 0.519 | -0.015 / -0.011 / -0.005 / -0.025 | 0.562 | 0.548 | e7da59696fae9646 | [hash] PYTHONHASHSEED=0 |
| Flickr | PCM0 | 0.331 / 0.679 / 0.477 / 0.480 | 0.330 / 0.656 / 0.471 / 0.470 | -0.001 / -0.024 / -0.006 / -0.010 | 0.492 | 0.482 | 7b52914e223751f9 | [hash] PYTHONHASHSEED=0 |
| Flickr | PCM1 | 0.353 / 0.699 / 0.478 / 0.469 | 0.352 / 0.701 / 0.472 / 0.460 | -0.001 / +0.002 / -0.005 / -0.009 | 0.499 | 0.496 | baa19663441821ad | [hash] PYTHONHASHSEED=0 |
| Flickr | PCS1 | 0.347 / 0.681 / 0.472 / 0.474 | 0.316 / 0.676 / 0.467 / 0.467 | -0.031 / -0.005 / -0.006 / -0.007 | 0.493 | 0.481 | 1ce46f1dd74226b2 | [hash] PYTHONHASHSEED=0 |

Output paths: CURRENT stageV1/out/hs0/CURRENT/decoding (COCO, NUS) and stageV6/fixed_sgp_lr05/out/hs0/B0/decoding (Flickr); V1 stageV1/out/V1C/decoding; PCM0, PCM1 stagePCM/out/<arm>/decoding; PCS1 stagePCS/out/PCS1/decoding.
