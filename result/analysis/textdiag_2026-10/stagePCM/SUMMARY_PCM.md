# PCM — pairwise relation losses on the clean first forward, deterministic (PCM0) and with uncertainty (PCM1), vs CURRENT (seed 42 screen)

Our application hypothesis, not a reproduction of PCME++. Input = V1 (clean, aug1). Local slots: cross-image pair BCE on first-forward tokens with a caption relation and an unknown mask; no second-view local term. Text-DNA: pair BCE with the same relation, own caption positive.
Slot 0 NT-Xent, aug1 EMA writes and every other term unchanged. The relation is a noisy pseudo-label from training captions and uses the same caption vocabulary as the semantic endpoints, so a gain there is caption-defined, not independent visual truth. Not a reproduction of PCME++. Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0.

## coco_T10W15

| reading | CURRENT | V1 | PCM0 | PCM1 |
|---|---|---|---|---|
| mAP@R | 0.6260 | 0.6100 | 0.5706 | 0.5667 |
| U/N BIOG | 0.4637 | 0.4646 | 0.5549 | 0.5679 |
| U/N tuple | 0.5104 | 0.5067 | 0.8006 | 0.7947 |
| pair | 1.466e-03 | 1.614e-03 | 1.792e-03 | 1.081e-03 |
| S4 | 0.5936 | 0.5568 | 0.5121 | 0.4060 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 6.253 / 3.345 / 4.435 / 5.719 | 4.898 / 3.398 / 2.470 / 5.785 | 4.448 / 3.973 / 1.978 / 5.526 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.578 / 0.651 / 0.582 / 0.613 | 0.500 / 0.589 / 0.433 / 0.563 | 0.495 / 0.575 / 0.435 / 0.555 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.066 / 0.024 / 0.026 / 0.140 | 0.070 / 0.041 / 0.015 / 0.206 | 0.080 / 0.028 / 0.017 / 0.187 |

**PCM0 vs CURRENT.** mAP -0.0554; U/N +0.0912; pair +22.2%; P(collision given no shared label) 9.936e-05 -> 4.654e-04 (+368.4%); largest bucket 105 -> 241; S4 -0.0815; own rel -20.4% / -32.5% / -33.4% / +11.5%; AP -0.0556 / -0.0687 / -0.1469 / -0.0204; near rel -8.8% / +15.7% / -53.2% / +54.2%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✗ -> not advance-eligible.

**PCM1 vs CURRENT.** mAP -0.0593; U/N +0.1042; pair -26.3%; P(collision given no shared label) 9.936e-05 -> 1.503e-04 (+51.3%); largest bucket 105 -> 104; S4 -0.1876; own rel -27.7% / -21.1% / -46.7% / +6.5%; AP -0.0610 / -0.0831 / -0.1445 / -0.0293; near rel +4.6% / -22.3% / -48.4% / +39.8%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

PCM0 last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): local primary 0.67, 0.42; local slot 2 0.71, 0.63; local action 0.29, 0.63; local scene 0.74, 0.19; text primary 0.69, 0.00; text slot 2 0.72, 0.00; text action 0.30, 0.00; text scene 0.76, 0.00. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.0507279634475708, 'old': 0.01533125527203083, 'ratio': 3.308793783187866}, 'local': {'new': 0.02433064766228199, 'old': 0.004393845330923796, 'ratio': 5.53743839263916}}.

PCM1 last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): local primary 0.67, 0.42; s std 0.5680, clamp 0.0000; local slot 2 0.71, 0.63; s std 0.8188, clamp 0.0000; local action 0.29, 0.63; s std 0.5413, clamp 0.0000; local scene 0.74, 0.19; s std 0.3581, clamp 0.0000; text primary 0.69, 0.00; s std 0.1007, clamp 0.0000; text slot 2 0.72, 0.00; s std 0.0976, clamp 0.0000; text action 0.30, 0.00; s std 0.0889, clamp 0.0000; text scene 0.76, 0.00; s std 0.0967, clamp 0.0000. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.0507279634475708, 'old': 0.01533125527203083, 'ratio': 3.308793783187866}, 'local': {'new': 0.02433064766228199, 'old': 0.004393845330923796, 'ratio': 5.53743839263916}}.

**PCM1 − PCM0 (head and VIB together; the shift b absorbs any common variance, so this tests per-sample CSD offsets, not calibrated absolute uncertainty).** mAP -0.0039; U/N +0.0130; pair -39.7%; S4 -0.1061; AP -0.0054 / -0.0143 / +0.0024 / -0.0089.

## nus_base

| reading | CURRENT | V1 | PCM0 | PCM1 |
|---|---|---|---|---|
| mAP@R | 0.6929 | 0.6723 | 0.6956 | 0.6943 |
| U/N BIOG | 0.5484 | 0.5497 | 0.7232 | 0.7314 |
| U/N tuple | 0.6213 | 0.6127 | 0.9400 | 0.9520 |
| pair | 1.335e-03 | 1.083e-03 | 1.044e-03 | 5.078e-04 |
| S4 | 0.7002 | 0.6427 | 0.7569 | 0.6557 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 7.533 / 3.132 / 6.026 / 5.225 | 6.169 / 2.466 / 5.035 / 4.223 | 3.851 / 2.817 / 4.892 / 4.020 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.445 / 0.754 / 0.626 / 0.537 | 0.376 / 0.730 / 0.559 / 0.497 | 0.340 / 0.735 / 0.577 / 0.492 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.060 / 0.242 / 0.052 / 0.130 | 0.041 / 0.296 / 0.032 / 0.093 | 0.039 / 0.244 / 0.025 / 0.118 |

**PCM0 vs CURRENT.** mAP +0.0028; U/N +0.1748; pair -21.8%; P(collision given no shared label) 1.993e-04 -> 1.469e-04 (-26.3%); largest bucket 212 -> 245; S4 +0.0567; own rel -4.3% / -25.5% / -36.9% / -16.8%; AP -0.0494 / -0.0173 / -0.0836 / -0.0165; near rel -19.8% / +17.9% / +19.4% / -35.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PCM1 vs CURRENT.** mAP +0.0015; U/N +0.1831; pair -62.0%; P(collision given no shared label) 1.993e-04 -> 6.492e-05 (-67.4%); largest bucket 212 -> 138; S4 -0.0445; own rel -40.2% / -14.8% / -38.7% / -20.8%; AP -0.0850 / -0.0129 / -0.0660 / -0.0214; near rel -23.5% / -2.7% / -3.8% / -19.0%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

PCM0 last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): local primary 0.71, 0.55; local slot 2 0.79, 0.13; local action 0.37, 0.59; local scene 0.75, 0.14; text primary 0.72, 0.00; text slot 2 0.81, 0.00; text action 0.39, 0.00; text scene 0.77, 0.00. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.060271769762039185, 'old': 0.014831720851361752, 'ratio': 4.06370735168457}, 'local': {'new': 0.03238280490040779, 'old': 0.004524481017142534, 'ratio': 7.1572418212890625}}.

PCM1 last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): local primary 0.71, 0.55; s std 0.4721, clamp 0.0000; local slot 2 0.79, 0.13; s std 0.3141, clamp 0.0000; local action 0.37, 0.59; s std 0.4823, clamp 0.0000; local scene 0.75, 0.14; s std 0.2801, clamp 0.0000; text primary 0.72, 0.00; s std 0.0714, clamp 0.0000; text slot 2 0.81, 0.00; s std 0.0479, clamp 0.0000; text action 0.39, 0.00; s std 0.0998, clamp 0.0000; text scene 0.77, 0.00; s std 0.0926, clamp 0.0000. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.060271769762039185, 'old': 0.014831720851361752, 'ratio': 4.06370735168457}, 'local': {'new': 0.03238280117511749, 'old': 0.004524481017142534, 'ratio': 7.157240867614746}}.

**PCM1 − PCM0 (head and VIB together; the shift b absorbs any common variance, so this tests per-sample CSD offsets, not calibrated absolute uncertainty).** mAP -0.0013; U/N +0.0083; pair -51.4%; S4 -0.1012; AP -0.0356 / +0.0044 / +0.0176 / -0.0049.

## flickr25k_base

| reading | CURRENT | V1 | PCM0 | PCM1 |
|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7444 | 0.7777 | 0.7657 |
| U/N BIOG | 0.5364 | 0.5451 | 0.5002 | 0.6384 |
| U/N tuple | 0.6333 | 0.6396 | 0.8940 | 0.9247 |
| pair | 1.959e-03 | 1.728e-03 | 3.056e-03 | 1.015e-03 |
| S4 | 0.4470 | 0.4834 | 0.2789 | 0.3793 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 5.953 / 2.893 / 5.062 / 3.186 | 4.020 / 2.137 / 2.460 / 1.976 | 4.937 / 2.267 / 2.715 / 1.974 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.415 / 0.710 / 0.546 / 0.519 | 0.330 / 0.656 / 0.471 / 0.470 | 0.352 / 0.701 / 0.472 / 0.460 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.070 / 0.162 / 0.029 / 0.073 | 0.053 / 0.152 / 0.019 / 0.068 | 0.050 / 0.151 / 0.025 / 0.054 |

**PCM0 vs CURRENT.** mAP +0.0352; U/N -0.0362; pair +56.0%; P(collision given no shared label) 1.503e-04 -> 6.869e-05 (-54.3%); largest bucket 72 -> 155; S4 -0.1681; own rel -32.4% / -5.3% / -45.8% / -43.8%; AP -0.0786 / -0.0243 / -0.0632 / -0.0726; near rel +1.2% / +18.9% / -38.7% / +11.0%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✗; pair down ✗ -> not advance-eligible.

**PCM1 vs CURRENT.** mAP +0.0232; U/N +0.1020; pair -48.2%; P(collision given no shared label) 1.503e-04 -> 5.405e-05 (-64.0%); largest bucket 72 -> 57; S4 -0.0677; own rel -16.9% / +0.4% / -40.2% / -43.8%; AP -0.0567 / +0.0204 / -0.0622 / -0.0829; near rel -4.9% / +17.8% / -19.3% / -11.8%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

PCM0 last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): local primary 0.71, 0.54; local slot 2 0.63, 0.29; local action 0.38, 0.60; local scene 0.34, 0.46; text primary 0.72, 0.00; text slot 2 0.65, 0.00; text action 0.39, 0.00; text scene 0.35, 0.00. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06905615329742432, 'old': 0.01497555896639824, 'ratio': 4.611257076263428}, 'local': {'new': 0.032884445041418076, 'old': 0.004715407732874155, 'ratio': 6.973828315734863}}.

PCM1 last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): local primary 0.71, 0.54; s std 0.6399, clamp 0.0000; local slot 2 0.63, 0.29; s std 0.2959, clamp 0.0000; local action 0.38, 0.60; s std 0.2467, clamp 0.0000; local scene 0.34, 0.46; s std 0.2096, clamp 0.0000; text primary 0.72, 0.00; s std 0.0581, clamp 0.0000; text slot 2 0.65, 0.00; s std 0.0133, clamp 0.0000; text action 0.39, 0.00; s std 0.0217, clamp 0.0000; text scene 0.35, 0.00; s std 0.0129, clamp 0.0000. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06905615329742432, 'old': 0.01497555896639824, 'ratio': 4.611257076263428}, 'local': {'new': 0.032884445041418076, 'old': 0.004715407732874155, 'ratio': 6.973828315734863}}.

**PCM1 − PCM0 (head and VIB together; the shift b absorbs any common variance, so this tests per-sample CSD offsets, not calibrated absolute uncertainty).** mAP -0.0120; U/N +0.1382; pair -66.8%; S4 +0.1004; AP +0.0219 / +0.0448 / +0.0010 / -0.0103.

Seed-42 screen: PCM0 0 / 3 pass, advance-eligible 0 / 3; PCM1 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses, and it says nothing about other relation designs. A pass does not isolate a cause: input, relation, removal of the local second-view term and the loss form all changed together between CURRENT and PCM0. PCM1 − PCM0 is the head and VIB together. Better soft matching alone is not success: final deterministic BIOG must improve. The whole augmentation problem is not solved by this design: global clean <-> aug1 and aug1 EMA writes remain. Nothing starts automatically from this result.
