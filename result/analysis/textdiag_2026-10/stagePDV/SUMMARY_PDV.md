# PDV — Dense Slot Values added to CURRENT (CDV) and to Pair BCE + Uncertainty (PDV), vs CURRENT (seed 42 screen)

CDV = CURRENT + --routing_key_source packed_dense --patch_value_source dense. PDV = PCM1 + the same flags. Keys = values = visual_adapter(dense half). Caption routing stays whitening -> text adapter -> router; epsilons and routing space as CURRENT, so the teacher plan stays trainable.
Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0. PCM1 and PFK are their stored summaries.

## coco_T10W15

| reading | CURRENT | PCM1 | PFK | CDV | PDV |
|---|---|---|---|---|---|
| mAP@R | 0.6260 | 0.5667 | 0.5770 | 0.6166 | 0.5444 |
| U/N BIOG | 0.4637 | 0.5679 | 0.6584 | 0.4780 | 0.5047 |
| U/N tuple | 0.5104 | 0.7947 | 0.9060 | 0.5412 | 0.7449 |
| pair | 1.466e-03 | 1.081e-03 | 4.576e-04 | 1.649e-03 | 1.591e-03 |
| S4 | 0.5936 | 0.4060 | 0.8801 | 0.4378 | 0.3826 |
| own lift (primary / slot 2 / action / scene) | 6.156 / 5.035 / 3.708 / 5.187 | 4.448 / 3.973 / 1.978 / 5.526 | 6.634 / 4.048 / 6.545 / 6.413 | 4.563 / 4.198 / 3.524 / 6.040 | 3.845 / 3.421 / 5.211 / 5.277 |
| codon AP (primary / slot 2 / action / scene) | 0.556 / 0.658 / 0.580 / 0.584 | 0.495 / 0.575 / 0.435 / 0.555 | 0.541 / 0.634 / 0.491 / 0.598 | 0.530 / 0.646 / 0.546 / 0.612 | 0.456 / 0.569 / 0.447 / 0.553 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.077 / 0.036 / 0.032 / 0.134 | 0.080 / 0.028 / 0.017 / 0.187 | 0.095 / 0.036 / 0.018 / 0.194 | 0.078 / 0.044 / 0.027 / 0.147 | 0.101 / 0.022 / 0.015 / 0.185 |

**CDV vs CURRENT.** mAP -0.0094; U/N +0.0143; pair +12.5%; P(collision given no shared label) 9.936e-05 -> 1.151e-04 (+15.9%); largest bucket 105 -> 116; S4 -0.1558; own rel -25.9% / -16.6% / -5.0% / +16.4%; AP -0.0258 / -0.0121 / -0.0341 / +0.0277; near rel +2.4% / +23.2% / -16.3% / +9.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✗ -> not advance-eligible.

**PDV vs CURRENT.** mAP -0.0816; U/N +0.0410; pair +8.5%; P(collision given no shared label) 9.936e-05 -> 3.170e-04 (+219.0%); largest bucket 105 -> 122; S4 -0.2110; own rel -37.5% / -32.1% / +40.5% / +1.7%; AP -0.1000 / -0.0891 / -0.1330 / -0.0311; near rel +31.8% / -37.1% / -53.3% / +38.5%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✗ -> not advance-eligible.

**PDV − PCM1 (adding Dense Slot Values to Pair BCE + Uncertainty).** mAP -0.0223; U/N -0.0632; pair +47.2%; S4 -0.0234; own rel -13.6% / -13.9% / +163.4% / -4.5%; AP -0.0390 / -0.0061 / +0.0115 / -0.0017.

**PDV − PFK (dense keys and values through the adapter, trainable teacher, instead of the frozen routing setting).** mAP -0.0326; U/N -0.1538; pair +247.7%; S4 -0.4975; own rel -42.0% / -15.5% / -20.4% / -17.7%; AP -0.0855 / -0.0656 / -0.0445 / -0.0456.

PDV last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.67, 0.42, 0.4925; local slot 2 0.71, 0.63, 0.6735; local action 0.29, 0.63, 0.4685; local scene 0.74, 0.19, 0.3431; text primary 0.69, 0.00, 0.1178; text slot 2 0.72, 0.00, 0.1178; text action 0.30, 0.00, 0.0594; text scene 0.76, 0.00, 0.0778. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.05158006772398949, 'old': 0.015097394585609436, 'ratio': 3.4164879322052}, 'local': {'new': 0.03523688390851021, 'old': 0.006097849458456039, 'ratio': 5.778575420379639}}.

## nus_base

| reading | CURRENT | PCM1 | PFK | CDV | PDV |
|---|---|---|---|---|---|
| mAP@R | 0.6929 | 0.6943 | 0.6943 | 0.6825 | 0.6822 |
| U/N BIOG | 0.5484 | 0.7314 | 0.7244 | 0.6251 | 0.7048 |
| U/N tuple | 0.6213 | 0.9520 | 0.9562 | 0.6987 | 0.9460 |
| pair | 1.335e-03 | 5.078e-04 | 4.256e-04 | 7.723e-04 | 6.182e-04 |
| S4 | 0.7002 | 0.6557 | 1.1067 | 0.7153 | 0.6772 |
| own lift (primary / slot 2 / action / scene) | 6.444 / 3.308 / 7.979 / 5.073 | 3.851 / 2.817 / 4.892 / 4.020 | 8.876 / 4.197 / 6.695 / 5.685 | 5.300 / 2.991 / 8.304 / 5.302 | 6.449 / 2.660 / 4.340 / 4.880 |
| codon AP (primary / slot 2 / action / scene) | 0.425 / 0.748 / 0.643 / 0.513 | 0.340 / 0.735 / 0.577 / 0.492 | 0.428 / 0.798 / 0.605 / 0.527 | 0.431 / 0.739 / 0.625 / 0.524 | 0.372 / 0.726 / 0.559 / 0.500 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.051 / 0.251 / 0.026 / 0.145 | 0.039 / 0.244 / 0.025 / 0.118 | 0.033 / 0.317 / 0.046 / 0.108 | 0.047 / 0.230 / 0.033 / 0.121 | 0.036 / 0.258 / 0.032 / 0.113 |

**CDV vs CURRENT.** mAP -0.0103; U/N +0.0767; pair -42.1%; P(collision given no shared label) 1.993e-04 -> 1.528e-04 (-23.3%); largest bucket 212 -> 113; S4 +0.0151; own rel -17.8% / -9.6% / +4.1% / +4.5%; AP +0.0057 / -0.0084 / -0.0177 / +0.0105; near rel -6.4% / -8.2% / +25.9% / -16.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PDV vs CURRENT.** mAP -0.0107; U/N +0.1564; pair -53.7%; P(collision given no shared label) 1.993e-04 -> 5.443e-05 (-72.7%); largest bucket 212 -> 141; S4 -0.0230; own rel +0.1% / -19.6% / -45.6% / -3.8%; AP -0.0529 / -0.0216 / -0.0841 / -0.0137; near rel -29.6% / +3.0% / +21.8% / -22.5%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✗; U/N delta >= -.05 ✓; S4 delta >= 0 ✗; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PDV − PCM1 (adding Dense Slot Values to Pair BCE + Uncertainty).** mAP -0.0122; U/N -0.0267; pair +21.7%; S4 +0.0215; own rel +67.5% / -5.6% / -11.3% / +21.4%; AP +0.0322 / -0.0087 / -0.0181 / +0.0077.

**PDV − PFK (dense keys and values through the adapter, trainable teacher, instead of the frozen routing setting).** mAP -0.0121; U/N -0.0197; pair +45.2%; S4 -0.4295; own rel -27.3% / -36.6% / -35.2% / -14.2%; AP -0.0560 / -0.0717 / -0.0458 / -0.0277.

PDV last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.71, 0.55, 0.2785; local slot 2 0.79, 0.13, 0.3135; local action 0.37, 0.59, 0.3777; local scene 0.75, 0.14, 0.2600; text primary 0.72, 0.00, 0.1362; text slot 2 0.81, 0.00, 0.0292; text action 0.39, 0.00, 0.1095; text scene 0.77, 0.00, 0.1176. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06161901354789734, 'old': 0.014735378324985504, 'ratio': 4.181705474853516}, 'local': {'new': 0.043176911771297455, 'old': 0.005985720083117485, 'ratio': 7.213319778442383}}.

## flickr25k_base

| reading | CURRENT | PCM1 | PFK | CDV | PDV |
|---|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7657 | 0.7608 | 0.7392 | 0.7580 |
| U/N BIOG | 0.5364 | 0.6384 | 0.7227 | 0.6264 | 0.5773 |
| U/N tuple | 0.6333 | 0.9247 | 0.9509 | 0.7202 | 0.9156 |
| pair | 1.959e-03 | 1.015e-03 | 5.409e-04 | 1.185e-03 | 1.034e-03 |
| S4 | 0.4470 | 0.3793 | 0.8073 | 0.5221 | 0.4702 |
| own lift (primary / slot 2 / action / scene) | 5.944 / 2.257 / 4.537 / 3.514 | 4.937 / 2.267 / 2.715 / 1.974 | 5.887 / 3.120 / 3.314 / 4.124 | 5.150 / 2.838 / 4.399 / 4.032 | 4.425 / 2.295 / 3.898 / 2.413 |
| codon AP (primary / slot 2 / action / scene) | 0.408 / 0.680 / 0.535 / 0.543 | 0.352 / 0.701 / 0.472 / 0.460 | 0.424 / 0.741 / 0.479 / 0.520 | 0.415 / 0.695 / 0.528 / 0.513 | 0.344 / 0.690 / 0.474 / 0.474 |
| near P(share given d = 1) (primary / slot 2 / action / scene) | 0.053 / 0.128 / 0.031 / 0.061 | 0.050 / 0.151 / 0.025 / 0.054 | 0.061 / 0.159 / 0.025 / 0.052 | 0.048 / 0.148 / 0.025 / 0.074 | 0.036 / 0.133 / 0.023 / 0.060 |

**CDV vs CURRENT.** mAP -0.0033; U/N +0.0900; pair -39.5%; P(collision given no shared label) 1.503e-04 -> 1.262e-04 (-16.0%); largest bucket 72 -> 80; S4 +0.0751; own rel -13.4% / +25.7% / -3.0% / +14.7%; AP +0.0063 / +0.0151 / -0.0068 / -0.0301; near rel -9.2% / +15.7% / -18.4% / +21.2%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PDV vs CURRENT.** mAP +0.0155; U/N +0.0409; pair -47.2%; P(collision given no shared label) 1.503e-04 -> 6.438e-05 (-57.2%); largest bucket 72 -> 65; S4 +0.0232; own rel -25.6% / +1.7% / -14.1% / -31.3%; AP -0.0647 / +0.0101 / -0.0605 / -0.0691; near rel -31.1% / +4.2% / -24.4% / -1.9%; validity 1.0 / 15.
screen: mAP delta >= -.008 ✓; U/N delta >= -.05 ✓; S4 delta >= 0 ✓; own-lift rel >= -.05 every axis ✗; decoding AP delta >= -.005 every axis ✗; near rel >= -.05 every axis ✗; validity 1.0 / 15 ✓ -> FAIL. advance: U/N delta >= +.010 ✓; pair down ✓ -> not advance-eligible.

**PDV − PCM1 (adding Dense Slot Values to Pair BCE + Uncertainty).** mAP -0.0077; U/N -0.0611; pair +1.8%; S4 +0.0909; own rel -10.4% / +1.2% / +43.6% / +22.2%; AP -0.0080 / -0.0104 / +0.0016 / +0.0138.

**PDV − PFK (dense keys and values through the adapter, trainable teacher, instead of the frozen routing setting).** mAP -0.0029; U/N -0.1453; pair +91.2%; S4 -0.3371; own rel -24.8% / -26.4% / +17.6% / -41.5%; AP -0.0800 / -0.0510 / -0.0051 / -0.0459.

PDV last-epoch support (path axis: known share, rows without a positive, variance std): local primary 0.71, 0.54, 0.5125; local slot 2 0.63, 0.29, 0.2052; local action 0.38, 0.60, 0.1117; local scene 0.34, 0.46, 0.2034; text primary 0.72, 0.00, 0.0218; text slot 2 0.65, 0.00, 0.0055; text action 0.39, 0.00, 0.0201; text scene 0.35, 0.00, 0.0050. Skipped terms over the run: 0. Gradient ratio new / old on the first batch: {'text': {'new': 0.06122300773859024, 'old': 0.01471009198576212, 'ratio': 4.161972999572754}, 'local': {'new': 0.04377727583050728, 'old': 0.006050281226634979, 'ratio': 7.23557710647583}}.

Seed-42 screen: CDV 0 / 3 pass, advance-eligible 0 / 3; PDV 0 / 3 pass, advance-eligible 0 / 3. One seed, no significance claim; any pass stays provisional.

Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other dense or relation designs. A pass does not isolate a cause: PDV changes input, relation, local second-view term, loss form, key source and value source together. PDV − PCM1, PDV − PFK and CDV − CURRENT are one seed, not an interaction test. Nothing starts automatically from this result.
