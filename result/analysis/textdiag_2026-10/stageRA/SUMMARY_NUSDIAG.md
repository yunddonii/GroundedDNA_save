# NUS-WIDE retrieval diagnosis (2026-11-01) — anchor recipe B0 vs v6 base, validation only, descriptive

Same comparison conditions for every row: the same 1,050 validation query images (val_split_ratio .1, seed 42; the two caches differ in size but the
validation rows hold the same images) against the same opt_train database (N = 9,450), label-sharing relevance, mAP@R cut-off 5,000, 30 bits (15 nt),
the current offline_mideval code (reproduces every trainer-logged RAW value exactly), seeds 42-44. BIOG = adopted global-first projection.

| checkpoint | recipe / epoch | RAW val mAP@R (per seed) | BIOG val mAP@R (per seed) | RAW -> BIOG | BIOG unique | codewords per codon (local slots) |
|---|---|---|---|---|---|---|
| B0 N4 | anchor recipe, K128, ε horizon 5, stop at epoch 4 | .7255 (.7225 / .7292 / .7247) | .7183 (.7127 / .7220 / .7202) | −.0072 | .513 | 2.01 / 2.11 / 2.03 / 2.03 |
| v6 e004 | v6 base, K64, ε horizon 10, 5-epoch checkpoint of the N9 run (mid-anneal) | .7161 (.7113 / .7214 / .7157) | .7061 (.7017 / .7121 / .7045) | −.0100 | .493 | 1.57 / 1.94 / 1.69 / 1.63 |
| v6 e009 | v6 base final (N9) | .7022 (.7010 / .7056 / .7000) | .6930 (.6929 / .6937 / .6924) | −.0092 | .546 | 1.42 / 1.82 / 1.58 / 1.50 |

Steps (BIOG): B0 N4 -> v6 e004 −.0122; v6 e004 -> v6 e009 −.0131 (recorded S4 over the same epochs .634 -> .723).
Recipe differences B0 -> v6 (54 arguments): K 128 -> 64, v6 axis captions and caches, caption-free student router (plan + anchor distillation), global
gate off, per-slot whitening, MLP adapters, ε horizon 5 -> 10, several loss terms switched (anchor / recon / codon_text_anchor / cibhash_kl off;
plan / anchor distill on), stop epoch 4 -> 9.

Reading (descriptive, no test). (1) Evaluation code, split, relevance and DB are the same; the projection costs a similar amount at every checkpoint
(−.007 … −.010), so it is not where NUS loses retrieval. (2) About half of the B0 -> v6 final gap appears inside the v6 run between its epoch-4
checkpoint and its final epoch, while slot specificity rises — the training-time retrieval / specificity trade already recorded. (3) The other half
(B0 N4 vs v6 at the same epoch count) cannot be assigned to one change from records: 54 arguments differ and the v6 epoch-4 checkpoint is mid-anneal
(ε horizon 10), so it is not a 4-epoch v6 run. Bottleneck that can be named: the late-training phase of the v6 run (e004 -> e009); the cross-recipe part
is not distinguishable. Nothing was started from this (no N4 stop, no gate restore, no old arm).
