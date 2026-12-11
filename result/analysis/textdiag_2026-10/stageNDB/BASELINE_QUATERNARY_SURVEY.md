# Baselines trained as 15-nt quaternary codes: read-only code survey

Written 2026-12-02 21:46 KST. Read-only: no code was edited and nothing was trained or extracted.
Code root: `/home/yschoi/GroundedDNA/baseline/` (written `B/` below). Line numbers refer to that tree as of today.

## 0. What the current E* codes are (provenance)

- **Which code is used.** The SR tables use the **stage-1 (`P0s1`) checkpoint at E\***, not the refit.
  - COCO: `stageSR/baseline/out_s42/extract14/*_estar.json`.
  - NUS / Flickr: `stageSR/baseline/dna_nf/manifest/NF_MANIFEST_s42.json`.
  - Checkpoints: `/home/yschoi/GroundedDNA/params_baseline_d6/u0_<m>_<ds>_30b_seed42/attempt_001/260916/<m>_<ds>_30b_P0s1_seed42_p<id>/epoch_<E*>.pth`.
- **How it is run.**
  - Matrix runner: `scripts/run_baseline_p0_matrix.py`.
  - It calls `scripts/run_modern_baseline_p0.py --variant <v> --dataset <D> --bit 30 --seed 42 --protocol-mode validation_sensitivity`.
  - That calls `python -m baseline.base_model ...`, built at `run_modern_baseline_p0.py:740-807`.
  - The checkpoint config holds: `val_split_ratio .1`, `val_split_seed 42`, `eval_period 5`, `dataset_root /home/yschoi/GroundedDNA/dataset`, one RTX A6000 per cell.
- **How E\* is chosen.** Every 5 epochs the run scores the 10 % carved validation queries against the optimization-train gallery.
  - Score: raw 15-base mAP@R, computed after `sign`, pair packing (`00,01,10,11 -> 0..3`) and base Hamming (`base_model.py:659-678, 691-702, 778-793`).
  - The selector takes the arg-max (`scripts/baseline_val_select_p0.py:430-472`).
  - Projection (global-first) is applied only afterwards, at SR scoring (`stageFGR/real/make_baseline_codes.py:15`).
- **Features.** Frozen CLIP ViT-B/16 `visual_global` (512-d). For the six two-view methods, also the cached views `visual_global_aug{0,1}`. No pixels are used and nothing is fine-tuned (`base_model.py:344-404`).
  - Training cache: `/data/yschoi/groundeddna_cache_v6prov/<ds>_clip_tokens`. **It now reads EIO.**
  - SR extraction used substitute features in `/home/yschoi/gdna_cache_dense/{mscoco_clip_tokens_s1_v6c1f, nuswide_clip_tokens_s1_v6f, flickr25k_clip_tokens_s1_v6f}`. These hold `visual_global_aug0/aug1` too.
- **Wall time.** Per-cell logs and the campaign log (`/data/yschoi/gdna_p3exec_authority/runs/d6_campaign_20260916.log`) are on /data (EIO).
  - Times below come from checkpoint mtimes: from the P0s1 directory's creation to its last epoch file. They include the 5-epoch validation passes and leave out process start-up and cache hashing.
  - The whole D6 campaign (36 cells incl. CIFAR, stage 1 + selector + refit, multi-GPU) took 6,573 s according to `docs/PHASE1_PHASE2_REAUDIT_2026-08-14.md` §601.
  - **GPU memory is not recorded** in any readable artefact. Checkpoints only record total device memory (48 GB).

| method (`--variant`) | horizon | E\* C / N / F | P0s1 wall, min C / N / F | params | batch, optimizer |
|---|---|---|---|---|---|
| bihalf | C150 N100 F100 | 119 / 99 / 99 | 6.2 / 4.1 / 2.0 | 15 k | 32, SGD (COCO lr 1e-3) |
| cibhash | 60 | 4 / 4 / 4 | 3.0 / 3.3 / 1.7 | 0.56 M | 64, Adam 1e-3 |
| cimon | 150 | 139 / 144 / 69 | 17.9 / 17.7 / 7.8 | 15 k | 24, SGD 1e-3 |
| crovca | 5 | 4 / 4 / 4 | 0.1 / 0.2 / 0.1 | 0.28 M | 256, AdamW 1e-3 |
| greedyhash | 60 | 59 / 59 / 59 | 2.8 / 2.8 / 1.5 | 15 k | 32, SGD 1e-4 |
| hhch | 80 | 64 / 74 / 54 | 10.9 / 10.0 / 5.1 | 0.28 M | 64, Adam 1e-3 |
| mls3rduh | 150 | 149 / 144 / 149 | 4.2 / 4.9 / 2.0 | 15 k | 128, SGD 0.04 |
| oh | 200 | 169 / 139 / 189 | 12.2 / 13.3 / 6.1 | 14.9 M | 50, Adam 1e-5 |
| sdc-paper | 100 | 94 / 54 / 59 | 4.3 / 4.7 / 2.2 | 2.2 M | 64, Adam 1e-4 |

**Total for the 27 stage-1 runs: about 151 GPU-min serial** (C 62, N 61, F 29). Each cell is small: all runs share one cached feature matrix, and a single GPU is mostly idle during a run.

## 1. Shared quaternary mapping (used in every method row)

Notation:
- ℓ = logits, shape [B,15,4].
- p = per-position softmax of ℓ.
- e = one-hot(argmax ℓ).
- ê = e − 1/4: the centred one-hot, i.e. a regular-tetrahedron (simplex) embedding of each base.
- d = nucleotide Hamming distance.

Identities:
- ⟨e_a, e_b⟩ = 15 − d.
- cos(e_a, e_b) = 1 − d/15, range [0,1], random-pair mean 0.25.
- cos(ê_a, ê_b) = 1 − 4d/45, range [−1/3, 1], random-pair mean 0. Compare binary ±1 codes: 1 − 2d_bit/30, range [−1,1], mean 0.
- So ê is the closest analogue of a ±1 code: zero mean, equal norm, and cosine decreases strictly as nucleotide Hamming grows. Only the lower end of the range changes, from −1 to −1/3.

Straight-through (STE) code options:
- (a) `p + (e − p).detach()`: gradient flows through the softmax. Analogue of a sigmoid-STE.
- (b) `e + (ℓ − ℓ.detach())`: identity gradient to the logits. Analogue of a sign-STE.

Inference is argmax(ℓ), giving 15 bases. These go straight to `gf_batch_project_to_valid`, with no pair-packing step.

## 2. Per method

### BiHalf (`B/BiHalf.py`, AAAI 2021)
| item | content |
|---|---|
| code | `BiHalfFeatureHash` L128-154: `Linear(512,30)` (L136). Training code = `_BiHalfFunction` L53-95. For each bit, the batch is sorted and the top ⌊N/2⌋ rows get +1, the rest −1 (L72-84). Backward pass = grad + γ(U−B)/(N·K), γ=6 (L90-95). Inference = sign(U). |
| losses | `bihalf_similarity_loss` L105-125: MSE(cos(B[:h],B[h:]), cos(x[:h],x[h:]).detach()). The proxy term is injected only through backward (L306-309). **Binary-specific:** the half/half rank split, the proxy gradient against ±1, and the ±1 cosine. |
| contribution | Maximize bit entropy: optimal transport of each bit's batch distribution onto a balanced half/half binary target. |
| quaternary | Per position, assign batch rows to 4 bases with quotas ⌊N/4⌋, maximizing Σ⟨U,B⟩. This is the same optimal-transport step, now onto a balanced quarter split. Exact solver: Hungarian on N×N per position (N=32, 15 positions). Approximate: Sinkhorn. Proxy grad: γ(U−e)/(N·15·4), with U = softmax or centred logits. Loss: cos(ê_a,ê_b). Inference: argmax. |
| flags | **The sort trick has no 4-way analogue**, so the quantizer is new code. The scale of U (logits vs probabilities) against a one-hot is a choice. Note: the current pair-packing path balances each *bit* but not the joint *base* distribution. ~40 lines. |

### CIBHash (`B/CIBHash.py`)
| item | content |
|---|---|
| code | `CIBHashCachedEncoder` L18-44: `Linear(512,1024)-ReLU-Linear(1024,30)`. Training: z = signSTE(σ(c) − 0.5) (L47-57, L204-208), i.e. deterministic thresholding with identity backward. |
| losses | NT-Xent L61-102: cosine of z_i, z_j /0.3 (L89), reduction='sum'/N. `compute_kl` L104-110: symmetric **Bernoulli KL** between the two views' σ(c) (L210). Total L213: contra + 0.001·KL. **Binary-specific:** sign-STE, Bernoulli KL, ±1 cosine. |
| contribution | Contrastive information bottleneck: view-invariant codes (NT-Xent) plus a KL compression term on the code distribution. |
| quaternary | z = ê from STE (a) on p. NT-Xent unchanged (it is a cosine on the flattened 60-d vector). KL → per-position categorical KL Σ_k p log(p/q), symmetrized. |
| flags | Low risk. The cosine range shrinks from [−1,1] to [−1/3,1] at τ=0.3. E\*=4 on every dataset: the selection grid of every 5 epochs is coarse for this method. ~12 lines. |

### CIMON (`B/CIMON.py`)
| item | content |
|---|---|
| code | Shared `BackboneWithEncoder`, `encoder_layers="layer=1"`, i.e. `Linear(512,30)` (`base_model.py:359-404, 1062-1085`). Relaxation v = tanh(c) (`CimonModel` L212-220). |
| losses | Pseudo-similarity, computed once from frozen features (L286-290, `generate_similarity_weight_matrix` L118-178): S = ±1 from a cosine-distance threshold of 0.1; W = Gaussian-fit confidence × spectral-cluster agreement. SEM-CON L182-188: Σ W·\|S\|·(H−S)²/B², with H = v vᵀ/bit (L323-325). Four SEM-CON terms: within view and cross view. NCE L307-321 on normalize(v), τ 0.5, weight η 0.3 (L332-333). **Binary-specific:** tanh, and the ±1 inner product /bit matched to S ∈ {±1}. |
| contribution | Confidence-weighted pseudo-similarity (Gaussian confidence + clustering consistency) combined with contrastive consistency across views. |
| quaternary | v = p. H = ⟨p̂_a, p̂_b⟩/(15·3/4), using the centred embedding, range [−1/3,1]. Remap the target S=−1 to −1/3, **or** use one-hot space with S01 = (S+1)/2. NCE unchanged. |
| flags | The target remap is a design choice: S=−1 cannot be reached by quaternary codes. Low-medium risk. ~10 lines. |

### GreedyHash (`B/GreedyHash.py`, unsupervised)
| item | content |
|---|---|
| code | `GreedyHashFeatureHash` L88-117: `Linear(512,30)`. b = `torch.sign` forward with identity backward (L61-85). `continuous_code` = b. |
| losses | L120-183: MSE(cos(b_a,b_b), cos(x_a,x_b)) on first-half/second-half pairs (L163-174), plus 0.1·mean\|(\|h\|−1)³\| (L178). **Binary-specific:** the sign STE and the cubic term. |
| contribution | Greedy discrete optimization: hard codes in the forward pass, gradient passed straight to the logits, plus a cubic penalty that keeps h close to its code. |
| quaternary | e with STE (b): identity backward to ℓ. Similarity: cos(ê_a,ê_b). Cubic: \|(\|h\|−1)\|³ ≡ \|h − sign h\|³, so the analogue is mean\|ℓ − e\|³. |
| flags | Exact algebraic analogue, low risk. The target feature cosine (CLIP, mostly > 0) now meets code cosines in [−1/3,1]. ~10 lines. |

### HHCH (`B/HHCH.py` + `B/modern_unsupervised.py`, TIP 2024)
| item | content |
|---|---|
| code | `HHCHFeatureHash` mu.py L633-673: `Linear(512,512)-ReLU-Linear(512,30)-Tanh`. Training-only head: `Linear(30,128)` → `poincare_expmap0` (L661-664). |
| losses | `hhch_loss` L768-788. HIC L676-721: hierarchical instance contrast on Poincaré distances, with negatives masked by ancestor at each k-means level. HPC L724-750: cross-entropy against hyperbolic prototypes; hierarchical k-means is rebuilt every epoch (HHCH.py L256-274). Quantization L753-765: ½Σ logcosh(\|h\|−1), weight 0.01. **Binary-specific:** tanh and the quantization term only. |
| contribution | Hyperbolic, hierarchical contrastive learning: instance and prototype contrast in a Poincaré ball over a multi-level cluster tree. |
| quaternary | h = p (60-d). Projection head becomes `Linear(60,128)` (width only). Quantization: Σ logcosh(p − e). HIC/HPC unchanged. |
| flags | Lowest risk: the contribution lives after the projection head. ~6 lines. |

### MLS3RDUH (`B/MLS3RDUH.py`, IJCAI 2020)
| item | content |
|---|---|
| code | Shared `Linear(512,30)` with Xavier init (L58-86, L324-334). Relaxation y = tanh (`HashNet` L244-256). |
| losses | `generate_similarity_matrix` L105-242: mutual kNN + random-walk manifold similarity; final S = 2·final_sim − 1 ∈ [−1,1] (L238). `LogCoshLoss` L259-270: Σ log cosh(y yᵀ/bit − S)/B². **Binary-specific:** tanh, and the ±1 inner product /bit against targets in [−1,1]. |
| contribution | Manifold-based (random-walk) refinement of the pseudo-similarity, fitted with a log-cosh loss. |
| quaternary | y = p. Inner product ⟨p_a,p_b⟩/15 ∈ [0,1] against final_sim ∈ [0,1], i.e. drop the 2x−1. Or use the centred embedding with S mapped to [−1/3,1]. |
| flags | Low risk; the remap is natural. ~6 lines. |

### OH = Overview Hashing (`B/OH.py`, registered as `oh` at `base_model.py:1530`)
**Note:** "oh" is *Hashing One With All* (Yu, Shen, Zhang, ACM MM 2023), not OrthoHash. `OrthoHash.py` is the supervised `orthohash` method and is not among the nine. `OHnet.py` is an older implementation that is not registered.

| item | content |
|---|---|
| code | `OHEncoder` L70-105: trunk `Linear(512,2048)-ReLU`; `binary_head Linear(2048,30)` → `hard_binary_ste` L57-67 (σ>0.5 → {0,1}, backward through σ); continuous head 1024-d, L2-normalized. EMA key encoder and three FIFO queues P/B/C of length 4096 (L111-152). Extraction exposes 2b−1 (L170). |
| losses | overview L177-212: sim = b Bᵀ + (1−b)(1−B)ᵀ, the **match count**; attention = softmax(sim/(bit·τ)) over queue C; result normalize(agg + 0.5c). `oh_loss` L332-339: CE over queue logits + CE over in-batch logits, both on overview vectors (L293-317). **Binary-specific:** the {0,1} sigmoid-STE and the match-count form. |
| contribution | "One with all": each code attends over a large dictionary of codes by Hamming-match attention and aggregates continuous features (the overview), trained with MoCo-style contrast. |
| quaternary | Binary head → 60 logits; STE (a). sim = ⟨e, E⟩ = 15 − d, an **exact analogue**. Normalizer bit → 15. B queue becomes [4096,60] (randn initialisation kept). Extraction: logits/argmax. |
| flags | No orthogonal-target term exists, so the "orthogonal targets" question does not apply. Low risk. ~8 lines. |

### SDC paper_cache2v (`B/SDC.py` + `B/modern_unsupervised.py`, BMVC 2023)
| item | content |
|---|---|
| code | `SDCFeatureHash` mu.py L20-43: `Linear(512,4096)-GELU-Linear(4096,30)-BatchNorm1d(30)`. Continuous code; inference = sign. |
| losses | `sdc_loss` L64-130. Calibration: L1(code cosines sorted by feature cosine, 2·Beta⁻¹(q;5,5) − 1 targets on [−1,1]) (L57-58, L102-112). Quantization: mean(1 − cos(c, sign c)) (L120-122). NT-Xent on continuous codes, τ 0.3 (L133-150, SDC.py L163-171). **Binary-specific:** the [−1,1] Beta target, quantization to sign, and the implicit bit balance from BN followed by sign. |
| contribution | Calibrate the *distribution* of code similarities to a fixed wide Beta shape, to prevent similarity collapse. |
| quaternary | Code similarity: cos(p̂_a, p̂_b) ∈ [−1/3,1]. Quantization: 1 − cos(p̂, ê). NT-Xent on flattened p̂. Target: map the Beta quantiles onto [−1/3,1]. |
| flags | **No unique analogue for the target distribution.** Random 15-mers give cosine mean 0 but an asymmetric support. Also, BN on 4 logits does not make base usage uniform. Medium-high risk to the contribution. ~12 lines. |

### CroVCA (`B/CroVCA.py`, CVPRW 2026)
| item | content |
|---|---|
| code | `CroVCAHashCoder` L62-91: `Linear(512,512)-ReLU-Linear(512,30)-BN(30)`, trunc-normal init. Inference = sign of the logits. |
| losses | Alignment L113-132: symmetric BCE(logits_1, 1[logits_2>0]) with a hard, stop-gradient teacher. Coding rate L135-165: −½ logdet(I + b/(Bε)VᵀV)·(b+B)/(bB), V = row-normalized logits, weight 0.1. **Binary-specific:** BCE against hard bits. |
| contribution | Cross-view code alignment, using one view's hard code as the other's target, plus coding-rate diversity. |
| quaternary | Per-position CE(ℓ_1, argmax ℓ_2), symmetric. Coding rate on per-position-centred logits (45 effective dimensions; b=60 in the formula). |
| flags | Low risk. Also loses the BN-based balance (the coding-rate term partly covers it). E\*=4 = the only checkpoint. ~8 lines. |

## 3. Can one central switch do this?

**Partly.** There is no shared hash head: 7 of 9 methods override `_build_model_from_config`. Only CIMON and MLS3RDUH use `BackboneWithEncoder`. But every head
1. takes its output width from `config['bit']`, and
2. returns `continuous_code`, which the shared extractor signs.

That gives three central edits:
- **(a) Head width.** Add `--code_alphabet {binary,quaternary}` and keep `--bit 30` as the *budget*. Width = `bit` for binary and `2·bit` (= 15×4) for quaternary. This needs a 1-line change in each of the 8 builders and in `build_model_from_checkpoint_payload` (`base_model.py:1421`).
  - Do **not** redefine `bit=60`. `bit` also appears as a loss normaliser (CIMON L323, MLS3RDUH L390, OH L209). The driver also allows only `SUPPORTED_BITS` and computes `_base_length = bit//2` (`run_modern_baseline_p0.py:106,196-204`).
- **(b) Extraction and evaluation.** Branch `_extract_codes` (L659-678), `evaluate_base_retrieval_model` (L778-793) and `start_eval_process` (L1324-1375) to use argmax → bases. The selector reuses these (`baseline_val_select_p0.py:430-442`).
  - Downstream SR consumers also assume [N,30] pre-sign values and must be branched: `srb_extract.py:75-87`, `nf_score.py:164`, `stageFGR/real/make_baseline_codes.py:15`.
- **(c) Shared primitives.** A new `baseline/quaternary.py` (~70 lines): reshape, both STEs, ê, match count, categorical KL, balanced assignment, distance to one-hot.

The relaxations and losses sit inside each method's `_train_model` and loss functions, so per-method `if quaternary` branches remain unavoidable.

**Estimate:** central work ≈ 120-150 lines plus tests. Per-method work ≈ 110 lines in total.

## 4. Summary

| method | head change | binary-specific terms changed | lines | risk to contribution |
|---|---|---|---|---|
| BiHalf | Linear→60 | rank half-split → balanced 4-way transport; proxy grad; ±1 cosine → ê cosine | ~40 | medium (new quantizer) |
| CIBHash | Linear(1024→60) | signSTE(σ−.5) → one-hot STE; Bernoulli KL → categorical KL | ~12 | low |
| CIMON | Linear→60 | tanh → softmax; vvᵀ/bit vs S=±1 → ê inner product; S remapped | ~10 | low-medium (target remap) |
| GreedyHash | Linear→60 | sign STE → argmax STE; cubic → \|ℓ−e\|³ | ~10 | low |
| HHCH | Linear→60, proj 60→128 | tanh → softmax; logcosh(\|h\|−1) → logcosh(p−e) | ~6 | low |
| MLS3RDUH | Linear→60 | tanh → softmax; target 2s−1 → s | ~6 | low |
| OH | binary head →60 | sigmoid STE → softmax one-hot STE; match count → ⟨e,E⟩ (exact) | ~8 | low |
| SDC | Linear→60 (+BN 60) | [−1,1] Beta target → re-derived target; quantization to one-hot | ~12 | **medium-high** |
| CroVCA | Linear→60 (+BN 60) | BCE vs hard bit → CE vs hard base; coding-rate dimension | ~8 | low |

## 5. native_dna.py / NATIVE_DNA_BASELINES.md

These are four *DNA-native predecessor* methods, a separate panel:
- `bee2018` (DNA24) and `bee2021` (PRIMO): U0-FD, i.e. unsupervised pairs from feature distances. PRIMO also needs a frozen yield predictor.
- `koike2024` and `koike2026`: supervised (triplet).

All four already output L×4 softmax and are trained as DNA from the start. Two of them (DNA24, PRIMO) therefore already serve as "unsupervised, trained-as-DNA" comparators.
- The 15-base 48-cell campaign finished on 2026-09-11, with 36 cells main-eligible and PRIMO strict rows still null (`docs/TODO_reexperiments.md` #4). This supersedes the "computed, but ineligible" section of the .md.
- Those artefacts are on /data (EIO). Their projection was the common DP (`native_dna.py:664`), not global-first.

**Reusable for this task:**
- `entropy_regularizer` L47-50
- `masked_softmax_code` L73-83
- `pairwise_normalized_dna_distance` L86-101
- `bee2018_cosine_distance` L198-203
- `DenseDNAEncoder` L216-236, as a 15×4 head pattern
- `extract_native_codes` L493-529: argmax → canonical ACGT indices plus probabilities
- the alphabet maps L40-42, L409-440

**Not reusable:** `project_codes_memoized` (DP, not global-first).

## 6. Open questions

1. **Feature cache.** The original training cache is unreadable, so quaternary runs must use the `/home/yschoi/gdna_cache_dense` substitutes. For a matched control, the **binary arm should be retrained on the same substitute cache**; otherwise the cache change is confounded with the code format. Cost: about 2.5 GPU-h per arm, serial.
2. **Embedding for cosine terms.** Centred ê (zero mean, like ±1) or plain one-hot (range [0,1])? One convention for all methods, or decided per method?
3. **Hyperparameters.** Keep every binary value unchanged (τ, weights, lr, epochs), which is the minimal-change reading? Or allow a declared small re-tune? This matters for the fairness claim.
4. **SDC target and BiHalf solver.** Both need a decision. SDC: how to map the Beta target onto [−1/3,1]. BiHalf: exact Hungarian or Sinkhorn.
5. **Base labelling.** Which logit index counts as C or G is arbitrary for the losses, but not for the GC window in global-first projection. The same is true of pair packing, where GC = b0 XOR b1. Fix the canonical ACGT order and report the projection edit rate for both arms.
6. **Protocol scope.** Stage-1 E\* only, which is what the SR tables use? Or also refit / the author-fixed horizon, and seeds 43-44?
7. **Coarse selection.** CIBHash and CroVCA reach E\* at the first checkpoint (epoch 4). Keep the every-5-epochs grid, or add an earlier evaluation point for these two?
