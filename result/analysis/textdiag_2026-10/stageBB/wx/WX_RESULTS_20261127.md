# WX results — whitening diagnostic of the existing VTB2 checkpoints (2026-11-27; one run cleared by audit b7320b4a §2)

Run: tmux `wx_whiten_20261127`, 18:11:00–18:18:57 KST (478 s), rc 0. PINS_WX 9935897b verified before (runner) and after (runner + owner). Preflight: static 6/6 + config 6/6. CTRL gate 42/42 PASS (`out/ctrl_gate.log`). Outputs (`out/`, 108 KB):

- `WX_CTRL_coco.json` 29d54e39
- `WX_CTRL_flickr.json` d4f8330f
- `WX_CTRL_nus.json` 815b9651
- `WX_VTB2_coco.json` a1216bd1
- `WX_VTB2_flickr.json` e98ff57a
- `WX_VTB2_nus.json` 733080b6

**Reading limits (fixed before the run).** Descriptive evidence of distribution shift, conditioning and directional gain only. NOT a basis for removing or refitting the whitening, NOT a causal text-unfreeze effect, NOT a retrieval or relation claim; dL/dx and dL/dy are measured at the whitening input / output, not suffix parameter gradients. E-T2's NUS failure stands. Single checkpoint per dataset (seed 42, fixed endpoint).

## Integrity (every entry)

| entry | rows | config sha | negative restored | train list | selected rows (dataset / cache) | Part A = Part B population | master unchanged | copy buffers changed | live calls / batch |
|---|---|---|---|---|---|---|---|---|---|
| CTRL_coco | 9000 | d307a151 | {'codebook_freeze_after_epoch': -1} | 23654f54 | d7913037 / d7913037 | True | True | text_prototype_ema | [1, 1, 1, 1, 1, 1, 1, 1] |
| VTB2_coco | 9000 | 5b1423bd | {'codebook_freeze_after_epoch': -1} | 23654f54 | d7913037 / d7913037 | True | True | text_prototype_ema | [1, 1, 1, 1, 1, 1, 1, 1] |
| CTRL_nus | 9450 | 783d4a33 | {'codebook_freeze_after_epoch': -1} | 91bbb6c8 | cb1cbed3 / cb1cbed3 | True | True | text_prototype_ema | [1, 1, 1, 1, 1, 1, 1, 1] |
| VTB2_nus | 9450 | caf0d7b4 | {'codebook_freeze_after_epoch': -1} | 91bbb6c8 | cb1cbed3 / cb1cbed3 | True | True | text_prototype_ema | [1, 1, 1, 1, 1, 1, 1, 1] |
| CTRL_flickr | 4500 | 10f5c243 | {'codebook_freeze_after_epoch': -1} | 16320e1b | 9fa626b7 / 9fa626b7 | True | True | text_prototype_ema | [1, 1, 1, 1, 1, 1, 1, 1] |
| VTB2_flickr | 4500 | 3a411521 | {'codebook_freeze_after_epoch': -1} | 16320e1b | 9fa626b7 / 9fa626b7 | True | True | text_prototype_ema | [1, 1, 1, 1, 1, 1, 1, 1] |

The dataset-row and cache-row digests are equal in all three datasets: in these train caches the dataset index equals the cache row. `text_prototype_ema` is the per-batch MODEL COPY's buffer (updated by the train-mode forward); the copy is discarded; the criterion is not covered by this list.

## A — mean shift and per-row agreement (all opt_train rows; local slots 1–4)

Units: |mean difference| / spread of the cache features (raw), and the same in the whitened space with its own spread. The cache mean sits on mu in every entry (fit check ≤ 1.5e-5), so live − mu ≈ live − cache.

| entry | slot | raw live − cache | whitened live − cache | low-variance share of the shift (raw) | cos(live, cache) median / p01 | norm ratio median |
|---|---|---|---|---|---|---|
| CTRL_coco | 1 | 0.000 | 0.000 | 0.100 | 1.0000 / 1.0000 | 1.000 |
| CTRL_coco | 2 | 0.000 | 0.000 | 0.322 | 1.0000 / 1.0000 | 1.000 |
| CTRL_coco | 3 | 0.000 | 0.001 | 0.366 | 1.0000 / 1.0000 | 1.000 |
| CTRL_coco | 4 | 0.000 | 0.000 | 0.073 | 1.0000 / 1.0000 | 1.000 |
| VTB2_coco | 1 | 0.723 | 0.969 | 0.085 | 0.8529 / 0.7151 | 1.178 |
| VTB2_coco | 2 | 0.714 | 1.167 | 0.139 | 0.9050 / 0.7954 | 1.116 |
| VTB2_coco | 3 | 0.791 | 2.527 | 0.154 | 0.9162 / 0.8581 | 1.087 |
| VTB2_coco | 4 | 0.764 | 1.216 | 0.099 | 0.8584 / 0.7305 | 1.153 |
| CTRL_nus | 1 | 0.000 | 0.000 | 0.089 | 1.0000 / 1.0000 | 1.000 |
| CTRL_nus | 2 | 0.000 | 0.001 | 0.128 | 1.0000 / 1.0000 | 1.000 |
| CTRL_nus | 3 | 0.000 | 0.001 | 0.243 | 1.0000 / 1.0000 | 1.000 |
| CTRL_nus | 4 | 0.000 | 0.000 | 0.068 | 1.0000 / 1.0000 | 1.000 |
| VTB2_nus | 1 | 0.376 | 0.409 | 0.084 | 0.9533 / 0.8454 | 1.117 |
| VTB2_nus | 2 | 0.480 | 2.263 | 0.135 | 0.9665 / 0.9337 | 1.101 |
| VTB2_nus | 3 | 0.424 | 1.199 | 0.172 | 0.9737 / 0.9474 | 1.074 |
| VTB2_nus | 4 | 0.384 | 0.577 | 0.111 | 0.9603 / 0.9033 | 1.102 |
| CTRL_flickr | 1 | 0.000 | 0.000 | 0.107 | 1.0000 / 1.0000 | 1.000 |
| CTRL_flickr | 2 | 0.000 | 0.001 | 0.104 | 1.0000 / 1.0000 | 1.000 |
| CTRL_flickr | 3 | 0.000 | 0.000 | 0.344 | 1.0000 / 1.0000 | 1.000 |
| CTRL_flickr | 4 | 0.000 | 0.000 | 0.101 | 1.0000 / 1.0000 | 1.000 |
| VTB2_flickr | 1 | 0.214 | 0.279 | 0.195 | 0.9812 / 0.9338 | 1.053 |
| VTB2_flickr | 2 | 0.246 | 1.903 | 0.286 | 0.9890 / 0.9770 | 1.031 |
| VTB2_flickr | 3 | 0.246 | 0.728 | 0.294 | 0.9910 / 0.9804 | 1.037 |
| VTB2_flickr | 4 | 0.268 | 0.511 | 0.214 | 0.9807 / 0.9638 | 1.054 |

Zero-norm live / cache vectors: 0 in every entry and slot.

## A4 — slot anchors (same checkpoint; live vs cache input)

Per-slot median cos(anchor_live, anchor_cache) in the adapter output space; and the mean pairwise cosine between the 4 slot vectors, each space labelled (never compared across spaces).

| entry | anchor cos live vs cache, slots 1–4 | pairwise: adapter live / cache | whitened live / cache | raw live / cache |
|---|---|---|---|---|
| CTRL_coco | 1.000, 1.000, 1.000, 1.000 | 0.164 / 0.164 | 0.053 / 0.053 | 0.703 / 0.703 |
| VTB2_coco | 0.557, 0.547, 0.343, 0.528 | 0.162 / 0.158 | 0.396 / 0.053 | 0.856 / 0.703 |
| CTRL_nus | 1.000, 1.000, 1.000, 1.000 | 0.091 / 0.091 | 0.039 / 0.039 | 0.700 / 0.700 |
| VTB2_nus | 0.859, 0.324, 0.503, 0.825 | 0.096 / 0.097 | 0.214 / 0.039 | 0.805 / 0.700 |
| CTRL_flickr | 1.000, 1.000, 1.000, 1.000 | 0.132 / 0.132 | 0.035 / 0.035 | 0.695 / 0.695 |
| VTB2_flickr | 0.907, 0.685, 0.770, 0.842 | 0.156 / 0.208 | 0.206 / 0.035 | 0.751 / 0.695 |

## B — gradient through the fixed whitening (8 × 64 opt_train rows, one training step's forward + criterion, no update)

gain = |g_x| / |g_y| (Frobenius over the 512 rows), g_x = g_y Wᵀ checked per slot (max relative error ≤ 5.3e-7, tolerance 1e-4). Low-variance share = share of |g|² in the half of the fit's eigenbasis with S below its median. W bounds = (S+eps)^−γ, γ .25, eps 1e-5: context only.

| entry | slot | gain | low-variance share g_y → g_x | W eigen gain min..max (ratio) |
|---|---|---|---|---|
| CTRL_coco | 1 | 3.34 | 0.270 → 0.710 | 0.78..17.78 (22.9×) |
| CTRL_coco | 2 | 3.97 | 0.300 → 0.749 | 0.76..17.78 (23.3×) |
| CTRL_coco | 3 | 5.20 | 0.186 → 0.750 | 0.77..17.79 (23.1×) |
| CTRL_coco | 4 | 3.90 | 0.316 → 0.710 | 0.75..17.78 (23.7×) |
| VTB2_coco | 1 | 3.74 | 0.395 → 0.782 | 0.78..17.78 (22.9×) |
| VTB2_coco | 2 | 4.29 | 0.401 → 0.816 | 0.76..17.78 (23.3×) |
| VTB2_coco | 3 | 8.59 | 0.487 → 0.925 | 0.77..17.79 (23.1×) |
| VTB2_coco | 4 | 4.12 | 0.385 → 0.765 | 0.75..17.78 (23.7×) |
| CTRL_nus | 1 | 3.03 | 0.293 → 0.687 | 0.82..17.78 (21.8×) |
| CTRL_nus | 2 | 6.55 | 0.163 → 0.682 | 0.65..17.87 (27.4×) |
| CTRL_nus | 3 | 4.75 | 0.211 → 0.676 | 0.72..17.79 (24.7×) |
| CTRL_nus | 4 | 3.90 | 0.339 → 0.727 | 0.74..17.79 (24.0×) |
| VTB2_nus | 1 | 3.11 | 0.311 → 0.716 | 0.82..17.78 (21.8×) |
| VTB2_nus | 2 | 9.70 | 0.416 → 0.892 | 0.65..17.87 (27.4×) |
| VTB2_nus | 3 | 5.88 | 0.314 → 0.833 | 0.72..17.79 (24.7×) |
| VTB2_nus | 4 | 3.57 | 0.264 → 0.702 | 0.74..17.79 (24.0×) |
| CTRL_flickr | 1 | 2.91 | 0.296 → 0.680 | 0.82..17.78 (21.6×) |
| CTRL_flickr | 2 | 6.07 | 0.102 → 0.654 | 0.66..17.93 (27.1×) |
| CTRL_flickr | 3 | 4.09 | 0.180 → 0.655 | 0.78..17.80 (22.9×) |
| CTRL_flickr | 4 | 3.76 | 0.314 → 0.704 | 0.62..17.81 (28.6×) |
| VTB2_flickr | 1 | 2.78 | 0.269 → 0.675 | 0.82..17.78 (21.6×) |
| VTB2_flickr | 2 | 9.52 | 0.295 → 0.896 | 0.66..17.93 (27.1×) |
| VTB2_flickr | 3 | 4.90 | 0.245 → 0.816 | 0.78..17.80 (22.9×) |
| VTB2_flickr | 4 | 3.65 | 0.279 → 0.694 | 0.62..17.81 (28.6×) |

## Descriptive summary (no causal claim)

- **CTRL** (frozen text suffix): live = cache to fp16 level in every slot (cos 1.0000, shift 0.000; anchors cos 1.0). The measurement path is the intended one.
- **Mean shift (VTB2).** The trained text blocks move the slot caption features away from the fixed mu: raw 0.71–0.79 spreads (COCO), 0.38–0.48 (NUS), 0.21–0.27 (Flickr). In the whitened space the shift is larger for every VTB2 slot (COCO 0.97–2.53, NUS 0.41–2.26, Flickr 0.28–1.90), largest for slot 3 in COCO and slot 2 in NUS / Flickr. In raw terms only 8–29 % of the shift lies in the low-variance half; whitening still enlarges it (W scales low-variance directions up).
- **Per row.** cos(live, cache) median: COCO .85–.92, NUS .95–.97, Flickr .98–.99.
- **Anchors.** With the same checkpoint, the anchors the model builds from its live features differ from those built from the cached features (median cos COCO .34–.56, NUS .32–.86, Flickr .69–.91). In the whitened space the 4 live slot vectors are more alike than the cache ones (pairwise cos COCO .396 vs .053, NUS .214 vs .039, Flickr .206 vs .035); in the adapter output space the pairwise cosine is about the same (COCO .162 vs .158, NUS .096 vs .097) or lower for live (Flickr .156 vs .208).
- **Gradient.** The fixed W multiplies the upstream gradient's norm by 2.8–9.7 and moves it into low-variance directions (share 10–49 % in g_y → 65–93 % in g_x). This holds for the frozen CTRL as well (gain 2.9–6.5; share → 65–75 %); in VTB2 the gain and the low-variance share are higher in every dataset for slots 2 and 3 (e.g. COCO slot 3 8.59 vs 5.20; NUS slot 2 9.70 vs 6.55; Flickr slot 2 9.52 vs 6.07). The W bounds are 0.62..17.93 (21.6–28.6×).
- These are descriptive measurements of one checkpoint per dataset. They are consistent with a mismatch between the frozen-feature whitening and the trained text features, but they do not show that the whitening caused the VTB2 / E-T2 outcomes; any change (refit, γ, text-block lr) would be a separate proposal.
