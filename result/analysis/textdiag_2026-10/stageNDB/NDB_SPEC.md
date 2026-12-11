# NDB spec: per-method maths for training the nine baselines as 15-base codes

Written 2026-12-02 22:05 KST. Specification only. No code was changed and nothing was run.
Path shorthands used below:
- `B/` = `/home/yschoi/GroundedDNA/baseline/`
- `mu` = `B/modern_unsupervised.py`
- `bm` = `B/base_model.py`

Line numbers refer to those files as of today. The companion survey is `BASELINE_QUATERNARY_SURVEY.md`.

---

## 0. What this study measures, and what it does not

**Pair packing loses no codes.** Today's binary codes are turned into DNA by packing bit pairs into bases (`bm:691-702`). This map is a one-to-one correspondence between {±1}^30 and {0..3}^15, so a binary model can already express every 15-base sequence.

**Equal size of the code space is only nominal.** 2^30 = 4^15 = 64^5 counts the possible codes. It says nothing about how a method uses them.

**What does differ is what each loss sees.**
- Under packing, a binary loss sees bit Hamming distance `d_bit`. The evaluation uses nucleotide Hamming distance `d_nt`.
- The two are linked by `d_nt ≤ d_bit ≤ 2·d_nt`.

**The question.** For each baseline, how much do three things move retrieval, compared with a binary rerun of the same baseline under the same protocol?
- the alphabet,
- the parameterisation (30 sign logits vs 15 four-way softmaxes),
- the adaptation of its loss terms.

**Out of scope.** This study does not measure the disadvantage of CURRENT's VQ→codon path.

## 1. Protocol shared by both new arms

The two new arms are:
- **B2**: binary rerun. Today's code path, unchanged.
- **Q**: quaternary (15 bases).

Both arms share everything below.

**Same cache.** The original training cache `/data/yschoi/groundeddna_cache_v6prov/<ds>_clip_tokens` cannot be read (EIO). Both arms use the substitute caches:
- `/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f`
- `/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f`
- `/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f`

Each holds `visual_global` and `visual_global_aug{0,1}`. The opt_train sizes are 9000, 9450 and 4500.

**Same views.**
- BiHalf, GreedyHash and MLS3RDUH use the canonical view.
- CIBHash, CIMON, SDC-paper, HHCH (plus the canonical view for clustering), CroVCA and OH use aug0/aug1.

**Same settings.**
- Split: `dataset_root=/home/yschoi/GroundedDNA/dataset`, `setting1`, `val_split_ratio .1`, `val_split_seed 42`.
- Seed: 42.
- Training: each method's horizon, batch size, optimizer and learning-rate schedule exactly as today (survey §0).
- `eval_period 5`. No hyperparameter sweep.

**Same E\* rule.**
- E\* is the arg-max of **raw** 15-base mAP@R, with cutoff 5000 for COCO, NUS and Flickr (`scripts/run_modern_baseline_p0.py:821`).
- It is measured on the carved validation queries against the opt_train gallery (`bm:1324-1375`, `scripts/baseline_val_select_p0.py:430-472`).
- B2 gets its bases from sign and packing. Q gets them from argmax. **Neither applies a projection.**

**Endpoint.** The downstream endpoint is GF mAP: both arms are passed through the identical `gf_batch_project_to_valid` (stageRA/slot_aware_projection.py:96).

**Role of the existing D6 E\* codes.** They were trained on a different cache. They are a reference only, not part of the matched contrast.

## 2. Shared representation (Q arm)

**Constants.**

| name | value |
|---|---|
| bit_budget K | 30 |
| length L | 15 |
| logit_width | 60 |
| intrinsic_dim D | 45 |

**Tensors.** Each method's last layer outputs `ℓ` of shape [B,60], reshaped row-major to `[B,15,4]`.
- `p = softmax(ℓ, −1)`
- `e = one_hot(argmax ℓ)`, with ties going to the lowest index (`torch.argmax`)

**Fixed orthonormal centred-simplex basis H [4,3].**
- Columns: (1,−1,0,0)/√2, (1,1,−2,0)/√6, (1,1,1,−3)/√12.
- Hᵀ H = I₃, and H Hᵀ = I₄ − 11ᵀ/4.

**Derived tensors.**
- Continuous: `z = flatten(ℓH)` [B,45]. These are centred logits; the offset direction is removed.
- Soft: `s = flatten(pH)`.
- Hard target: `t = flatten(eH)`, always detached.

**Facts used below.**
- Hard codes: ‖t_j‖² = 3/4, and ⟨t_j,t'_j⟩ = −1/4 when the bases differ.
  - So ⟨t_a,t_b⟩ = 45/4 − d_nt and **cos(t_a,t_b) = 1 − 4·d_nt/45 ∈ [−1/3, 1]**. The random-pair mean is 0.
  - For comparison, binary ±1 codes give 1 − 2·d_bit/30 ∈ [−1,1].
- Soft inner product: ⟨p_j−¼, q_j−¼⟩ = ⟨p_j,q_j⟩ − ¼ ∈ [−¼, ¾]. So ⟨s_a,s_b⟩/(45/4) ∈ [−1/3, 1] holds **for soft p too**.
  - This equals 1 − 4·E[d_nt]/45 under independent categorical draws. It is the analogue of tanh's v·v/30 = 1 − 2·E[d_bit]/30.
- **Cosines of soft or continuous codes are not bounded by −1/3.**
  - Counterexample: p=[.4,.2,.2,.2], q=[.1,.3,.3,.3]. Then p−¼ = −(q−¼), so cos = −1.
  - cos(z_a,z_b) can also reach −1.
- **Choice of basis does not matter.** Every term below depends only on:
  - per-position inner products or Euclidean norms, or
  - rotation-invariant matrix functions (row norm, logdet).

  So any other orthonormal basis of 1^⊥ gives identical losses. The one exception is the random initial weights of a layer that reads s, i.e. HHCH's projection head.

**Gradient surrogates.** There is **no universal STE**. Each method keeps its own relaxation and backward pass (§3).

**Canonical index → base map (identical to today's packing).**
- Binary bit = 1[z ≥ 0]: sign with ties to +1 (`bm:675-677`), then `bits_pm > 0` (`bm:698`).
- base_j = 2·bit_{2j} + bit_{2j+1}, so 00→0, 01→1, 10→2, 11→3 (`bm:691-702`).
- The SR packers use the same rule:
  - `stageSR/baseline/dna_nf/nf_common.py:116-122`
  - `stageSR/baseline/dna/srb_dna_rescore.py:61-65`
  - `stageLDC/ldc.py:32-34`
- Letters: 0=A, 1=C, 2=G, 3=T; `_IS_GC=[0,1,1,0]` (`dna_utils/bio_constraints.py:31-37`).
  - The GF projection asserts the same table (`stageRA/slot_aware_projection.py:20-21`).
- **Q arm:** base_j = argmax_k ℓ_{j,k}.
  - k uses the same table: 0=A("00"), 1=C("01"), 2=G("10"), 3=T("11").
  - Position j stands where bits (2j, 2j+1) stood.
  - Both arms hand `int8 [N,15] ∈ {0..3}` to GF.

**Output interface.**
- **B2 is untouched:** `continuous_code` [B,30] → sign → pack.
- **Q:** every model also returns `base_logits` [B,15,4]. The extractor and the selector use the argmax, then base Hamming (`bm:705-722`).
- The config key `code_alphabet` is absent for binary. This keeps binary configs and protocol digests byte-identical.
- `--bit 30` stays as the budget. Do not set bit=60, because `bit` also normalises losses (CIMON L323, MLS3RDUH L390, OH L209) and drives `_base_length=bit//2` (`run_modern_baseline_p0.py:106,196-204`).

**Reduction rule: one base position carries the weight of the two stored bits it replaces.**
- **NLL and KL terms.** A base already carries two bits' worth: ln 4 = 2·ln 2 at uniform. So:
  - a sum over bits becomes a sum over positions (and bases);
  - a mean over B·30 bits becomes the sum over B·15 positions divided by B·30.
- **Geometric per-symbol terms.**
  - A sum over bits becomes 2 × the sum over positions.
  - A mean over B·30 becomes a mean over B·15 positions, which equals 2Σ/(B·30).
- **Row-level terms** (cosines, normalised inner products, contrastive CE over rows) keep their reductions.

All numeric hyperparameters stay unchanged. Each table below records the scale ratios that change anyway.

---

## 3. Per method

All nine methods stay in. Each is labelled as a structural analogue or an adaptation; none is called "clean".

### 3.1 BiHalf (`B/BiHalf.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | U = Linear(512,30)x (L136,140) | ℓ = Linear(512,60)x → [N,15,4]; z = flatten(ℓH); logits unconstrained |
| hard (train) | per bit: descending sort, top ⌊N/2⌋ → +1, rest −1 (L72-84) | per position j: **balanced assignment**, max Σ_i ℓ_{i,j,k(i)} s.t. #{i: k(i)=k} = n_{jk} |
| quotas | ⌊N/2⌋ for +1, ⌈N/2⌉ for −1 | r = N mod 4; n_{jk} = ⌊N/4⌋ + 1[(k−j) mod 4 < r]. Sums to N, \|n_{jk}−n_{jl}\| ≤ 1; the rotation by j stops any base being favoured overall |
| solver | sort | exact Hungarian: `scipy.optimize.linear_sum_assignment`. Cost C_j[i,s] = −ℓ_{i,j,k(s)}; the slots are k=0..3, each repeated n_{jk} times; detached, float64, CPU, 15 calls per step. Invariant to a per-row logit offset; with 2 classes it reduces to the sort split |
| rows | an odd N is trimmed by one row because the pair loss needs even N (L288-296, `trim_last`) | same trim, identical in both arms. **No row is dropped for divisibility by 4.** Final partial P0s1 batches: COCO 8, NUS 10 (quotas 3,3,2,2, rotated), Flickr 20 |
| gradient surrogate | custom backward: dL/dU = dL/dB + γ(U−B)/(N·30), γ=6 (L90-95) | custom backward: dL/dℓ = [dL/dt + γ(z−t)/(N·15)]·Hᵀ per position. This is the straight-through dL/dt plus the gradient of ½γ Σ_{ij}‖z_ij−t_ij‖²/(N·15) |
| reconstruction loss | MSE over h=N/2 pairs of cos(B_a,B_b) vs cos(x_a,x_b).detach() (L105-125) | same principle, with t: hard cosine = 1 − 4d_nt/45 |
| targets changed | — | none. The feature cosine is unchanged; only the attainable code-cosine range shrinks from [−1,1] to [−1/3,1] |
| reductions | MSE mean over pairs; proxy over N·30 | MSE unchanged; proxy over N·15 (rule: =2Σ/(N·30)). Vertex norm changes from 1 per bit to √(3/4) per position |
| inference | sign(U) (`bm:675`) | argmax ℓ, not the batch assignment, mirroring the release |
| label | — | **adaptation**: the 4-way balanced assignment (an optimal-transport step) replaces the half split; the proxy scale is a choice |

### 3.2 CIBHash (`B/CIBHash.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | c = MLP(x), MLP = Linear(512,1024)-ReLU-Linear(1024,30) (L30-34); prob = σ(c) (L204,207) | ℓ = same MLP with last layer to 60 → [B,15,4]; p; s = flatten(pH) |
| hard (train) | z = sign(prob − .5): **deterministic threshold, no sampling** (L47-50, L205, L208) | forward t: deterministic argmax. No sampling and no RNG use |
| gradient surrogate | identity from z to (prob − .5), then through σ (L53-54) | z = s + (t − s).detach(): identity to the centred probabilities, then through softmax. With 2 classes, s = √2·(prob − .5) |
| NT-Xent | cos(z_a,z_b)/0.3 over 2B rows; CE `sum`/2B (L61-102) | unchanged formula on z. Hard cosine = 1 − 4d_nt/45 |
| KL | mean over batch of Σ over bits of Bernoulli KL(p₁ ‖ **p₂.detach()**), ε=1e-8 (L104-110); symmetrised /2 (L210); weight 0.001 (L213) | mean over batch of Σ_{j,k} p₁(log(p₁+ε) − log(sg(p₂)+ε)); **opposite view detached**; symmetrised /2; weight 0.001 |
| reductions | KL summed over 30 bits × 2 outcomes | summed over 15 positions × 4 bases: the KL of the factorised code distributions, in nats (rule, intrinsic) |
| targets changed | — | none; the cosine range at fixed τ=0.3 changes from [−1,1] to [−1/3,1] |
| inference | sign(c) | argmax ℓ |
| label | — | **structural analogue**; adaptation: the cosine range at fixed τ |

### 3.3 CIMON (`B/CIMON.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | c = Linear(512,30) (shared head `bm:359-404,1062-1085`, no BN); v = tanh(c) (L219) | ℓ = Linear(512,60); p; s = flatten(pH). Expectation analogue: tanh = E[±1 code], s = E[t] |
| gradient surrogate | plain autograd | plain autograd. Stays continuous, no STE |
| S, W | computed once from frozen features (L286-290). S = ±1 by cosine distance ≤ 0.1 (L134). weight_1 = Gaussian-fit confidence (L141-167). weight_2 = cluster agreement (L81-83, L170-176). W = weight_1·weight_2 (L177) | **identical arrays from the same code** (they do not depend on the code) |
| similarity | H = v vᵀ/30 (L323-325) | H_s = ⟨s_a,s_b⟩/(45/4) ∈ [−1/3,1] for soft p |
| SEM-CON | Σ W·\|S\|·(H−S)²/B² (L186-188); four terms (L332-333) | Σ **W·\|S\|**·(κ·(H_s − T(S)))²/B², with T(S) = (2S+1)/3 (T(1)=1, T(−1)=−1/3) and κ = 3/2. **The weights W·\|S\| come from the original S**; only the residual target is remapped |
| NCE | normalize(v), τ 0.5, mean over 2B, η = 0.3 (L307-321, L332) | normalize(s). Note cos(s) spans [−1,1] |
| reductions / scale | /B²; residual range [0,2] | /B² unchanged. κ restores the residual range to [0,2]. Without κ, SEM-CON would be scaled by 4/9 relative to η·NCE. Random-pair mean of H_s = 0, as for binary H. Numerically this equals Σ W\|S\|(H′−S)² with H′ = (2/15)Σ_j⟨p_aj,p_bj⟩ − 1 |
| inference | sign(c) | argmax ℓ |
| label | — | **adaptation**: target remap T plus residual scale κ; tanh → softmax. The binary relaxation sits at logit scale 2 (tanh c = 2σ(2c)−1); Q uses scale 1, which the linear head absorbs |

### 3.4 GreedyHash (`B/GreedyHash.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | h = Linear(512,30)x (L101,106) | ℓ = Linear(512,60)x; z = flatten(ℓH) |
| hard (train) | b = torch.sign(h), also returned as `continuous_code` (L71-74, L107-113) | forward t |
| gradient surrogate | **identity backward**: dL/dh = dL/db (L76-79) | b = z + (t − z).detach(), so dL/dℓ = (dL/db)·Hᵀ. Identity in centred-logit coordinates; the offset direction gets zero gradient |
| similarity loss | MSE over N/2 pairs of cos(b_a,b_b) vs cos(x_a,x_b).detach() (L163-174) | same; hard cosine = 1 − 4d_nt/45 |
| cubic term | 0.1·mean over N×30 of \|(\|h\|−1)³\| = mean \|h − sign h\|³ (L178; weight L202) | 0.1·mean over N×15 of ‖z_ij − t_ij‖₂³ |
| reductions | mean over N·30 | mean over N·15, which equals 2Σ/(N·30) (rule) |
| rows | an odd N is trimmed (L339-340) | same |
| inference | sign(h), ties → +1 | argmax ℓ, ties → lowest index |
| label | — | **analogue, not exact**: one cube of a Euclidean norm per position replaces one cube per bit. Categorical logits have a common-offset freedom, which H removes. The term is basis-invariant |

### 3.5 HHCH (`B/HHCH.py` + `mu`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | h = tanh(Linear(512,30)(ReLU(Linear(512,512)x))) (mu:648-653, 658-659) | ℓ from the same trunk with last layer to 60; s = flatten(pH) [B,45] (expectation analogue of tanh) |
| projection | Linear(30,128) → expmap0, c=0.01, clip 2.3 (mu:654, 661-664) | Linear(45,128) → same |
| gradient surrogate | plain autograd | plain autograd. Stays continuous |
| HIC / HPC / hierarchical k-means | mu:676-721, mu:724-750; k-means each epoch on canonical embeddings (HHCH.py:217-237, 256-274) | **unchanged**; they read the hyperbolic y |
| quantisation | ½ Σ over i, bits, views of logcosh(\|h\|−1), a sum over both views (mu:753-765); weight 0.01 (HHCH.py:74, mu:785) | ½·**2**·Σ over i, positions j, views of logcosh(‖s_ij − t_ij‖₂) |
| reductions | sum over 30 bits | 2 × sum over 15 positions (rule). Per-unit distance range: [0,1) for binary, [0, √3/2] for Q |
| inference | sign(h) | argmax ℓ |
| label | — | **analogue** for the quantiser; the hyperbolic contribution is untouched |

### 3.6 MLS3RDUH (`B/MLS3RDUH.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | c = Linear(512,30), Xavier init (L58-86, L324-334); y = tanh(c) (L254) | ℓ = Linear(512,60), Xavier; p; s |
| gradient surrogate | plain autograd | plain autograd |
| S | 2·final_sim − 1 ∈ [−1,1] from mutual kNN plus random-walk manifold (L105-242, L238) | **identical array** |
| loss | Σ over B×B of logcosh(y yᵀ/30 − S)/B² (L259-270, L390) | Σ logcosh(κ·(H_s − T(S)))/B², with T(S) = (2S+1)/3 (affine over the continuous S) and κ = 3/2. Equals logcosh(H′ − S) |
| reductions | /B² | unchanged. Because log-cosh is not quadratic, κ matters beyond a constant factor; κ keeps the residual range at [0,2] |
| inference | sign(c) | argmax ℓ |
| label | — | **adaptation**: T plus κ |

### 3.7 OH = Overview Hashing (`B/OH.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | trunk ReLU(Linear(512,2048)); a = Linear(2048,30) (L84-88, 102-103); c = normalize(Linear(2048,1024)) (L89-90, 104) | a = Linear(2048,60) → ℓ; p; s; c unchanged |
| hard (train) | 1[σ(a) > .5] ∈ {0,1} (L65-67) | forward t |
| gradient surrogate | b = σ + (hard − σ).detach(): **probability-backward** (L65-67) | b = s + (t − s).detach(): through softmax |
| overview similarity | b Bᵀ + (1−b)(1−B)ᵀ, a match count (L204-207); softmax(sim/(30·τ)), τ = .2 (L208-209) | ⟨b, B⟩ over 45 dimensions. For hard codes this is 45/4 − d_nt, i.e. the match count − 15/4; softmax ignores the constant. Divide by L·τ with L = 15 |
| capacity scaling | each bit mismatch lowers the attention logit by 1/(30τ) | each base mismatch lowers it by 1/(15τ) (one base = two bits). Queue length 4096 unchanged (equal nominal capacity) |
| B queue | randn(4096,30) init, not binary (L149-150); FIFO (L224-249) | [4096,45] **initialised with valid hard codes t** from i.i.d. uniform bases, seeded. FIFO unchanged; the queue is fully replaced after ⌈4096/50⌉ = 82 steps (< 1 epoch: COCO 180, NUS 189, Flickr 90 steps) |
| unchanged parts | P/C queues, EMA 0.999, key shuffle, q2 order, CE(queue) + CE(in-batch), both means (L277-338) | unchanged |
| extraction | `continuous_code` = 2b − 1 → sign (L170) | `base_logits` = ℓ → argmax |
| label | — | **structural analogue**; adaptation: queue initialisation in the chosen representation |

### 3.8 SDC paper_cache2v (`B/SDC.py` + `mu`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | c = BN₃₀(Linear(4096,30)(GELU(Linear(512,4096)x))) (mu:32-37; SDC.py:87-90) | ℓ = BN₆₀(Linear(4096,60)(…)) → [B,15,4]; z = flatten(ℓH) ∈ R⁴⁵ |
| gradient surrogate | continuous; sign is a constant target | continuous; t is a constant target |
| calibration | first view only (SDC.py:144-148); first- vs second-half pairs (mu:98-100); sort by feature cosine (mu:102-106); targets 2·BetaPPF((2i−1)/(2n); 5,5) − 1 (mu:47-61); L1 mean (mu:111-112) | **identical**, applied to cos(z_a,z_b) ∈ [−1,1]. Targets, ordering, L1 and pairing are byte-identical |
| NT-Xent | on c[:n], c[n:], τ .3, weight 1 (SDC.py:163-170; mu:133-150) | identical, on z |
| quantisation (the only change) | mean over rows of (1 − cos(c, sign c)) (mu:120-122), weight 1 | mean over rows of (1 − cos(z, t)). The argmax gives the hard code with maximal cos(z,·), because ⟨z_j, e_kH⟩ = ℓ_jk − mean_k ℓ_j |
| tension | hard codes reach [−1,1] | hard cosine ≥ −1/3. The Beta(5,5) mass below −1/3 is **0.1448**, so about 14.5 % of the ordered targets cannot be reached by hard codes while the quantisation term pulls z toward hard vertices. **No remap.** BN₆₀ no longer implies balanced base use (binary BN + sign does give roughly balanced bits) |
| inference | sign(c) | argmax ℓ |
| label | — | **adaptation** (calibration–quantisation tension) |

### 3.9 CroVCA (`B/CroVCA.py`)

| item | binary today | Q |
|---|---|---|
| continuous tensor | c = BN₃₀(Linear(512,30)(ReLU(Linear(512,512)x))), trunc-normal init (L75-88) | ℓ = BN₆₀(Linear(512,60)(…)); z = flatten(ℓH) [B,45] |
| gradient surrogate | continuous; hard teacher detached | same |
| alignment | ½[BCE(c₁, 1[c₂>0]) + BCE(c₂, 1[c₁>0])], mean over B·30, teacher detached (L127-132) | ½[CE(ℓ₁, argmax sg(ℓ₂)) + CE(ℓ₂, argmax sg(ℓ₁))]. CE is **summed over B·15 positions, divided by B·30**, so a uniform prediction gives ln 2, as binary BCE does at 0 |
| coding rate (MCR) | R = −½ logdet(I_b + b/(Bε)·VᵀV)·(b+B)/(bB), V = row-normalised c, b = 30, ε .05, weight .1, averaged over two views (L135-179) | V = row-normalised z [B,45], **b = 45**; same ε, weight and averaging |
| geometry | hard codes are hypercube vertices | hard codes lie on a product of 15 regular tetrahedra (vertex cosine −1/3 within a position); the continuous dimension is 45 > 30. Uniform independent bases give an isotropic covariance (¼·I₄₅ before row-normalisation), so MCR's isotropic maximiser remains attainable |
| inference | sign(c) | argmax ℓ |
| label | — | **adaptation** (representation dimension 45, changed geometry) |

---

## 4. Checks to implement before any training run

All checks are CPU unit tests. Each check comes with one deliberate mutant that must make it fail.

1. **Binary default path is unchanged.**
   - With `code_alphabet` absent, every method's forward pass, loss, gradients, extracted codes and config bytes must be identical to a pristine copy, on a fixed seed and batch.
2. **Canonical map and packing are equivalent.**
   - For each k, the bit pair (k>>1, k&1) packs to k, using the same functions in `bm` and in the three SR packers.
   - argmax(one_hot(k)) = k.
   - Letter "ACGT"[k] and GC membership agree with `_IS_GC`.
   - The 60 → [15,4] reshape puts position j where bits (2j, 2j+1) were.
   - Both arms hand `int8 [N,15] ∈ 0..3` to GF.
3. **Basis H.**
   - HᵀH = I₃ and HHᵀ = I − 11ᵀ/4.
   - Exhaustive check of hard cosine = 1 − 4d/45 at L = 2 and at L = 15 (sampled).
   - Every loss is unchanged under a random 3×3 rotation of H (HHCH's head excluded).
4. **Every changed term: shape, finiteness, gradient.**
   - Shapes are [B,15,4], [B,45] and so on; the loss is finite.
   - The gradient on the head is not zero.
   - Wherever H is used, the gradient along the offset direction is zero (Σ_k ∂L/∂ℓ_jk = 0).
   - The STE gradients match the specified formulas (CIBHash and OH through softmax; GreedyHash identity in z; BiHalf custom backward).
   - The continuous terms match finite differences.
5. **SDC soft-range counterexample.**
   - cos(centred p, centred q) = −1 for p=[.4,.2,.2,.2], q=[.1,.3,.3,.3].
   - cos(z) reaches −1, while the hard minimum is −1/3.
   - The Beta targets are byte-equal to `_sdc_beta_quantiles`.
   - The mass below −1/3 is 0.1448.
   - Only the quantisation term differs from the binary arm.
6. **CIMON confidence weights unchanged.**
   - S₁, S₂, W₁, W₂ are byte-equal between arms.
   - The residual uses T(S) and κ; the weights use the original \|S\|.
   - The κ form equals the H′ form.
7. **CIBHash target detach.**
   - The KL gradient to the opposite view's logits is 0.
   - KL ≥ 0, and KL = 0 when p₁ = p₂.
   - The forward pass is deterministic (two calls agree) and the torch RNG state is unchanged.
8. **BiHalf quotas.**
   - For N = 1..33 and every j: column counts = n_{jk}, Σ = N, spread ≤ 1, rotated by j.
   - Hungarian matches brute force for N ≤ 8.
   - The result is unchanged by a per-row offset.
   - With 2 classes it equals the sort split.
   - The backward pass equals the specified proxy formula.
9. **Coding rate at its actual dimension.**
   - MCR receives [B,45] with b = 45 in both factors.
   - It equals a direct float64 logdet.
   - The matrix is positive definite.
   - It stays finite for uniform random hard codes.
10. **OH queue.**
    - At initialisation every row of the B queue is a valid hard t: each position is one of the four vertices.
    - The attention is identical whether computed from e (match count) or t (constant shift).
11. **Split identity.** The carved validation and opt_train membership on the substitute cache equals the SR population: COCO 1000 / 9000, plus NUS and Flickr from the NF manifest.

## 5. Decisions taken here (for owner sign-off)

| decision | value |
|---|---|
| BiHalf quota remainder | rotated by position, not fixed to low indices |
| BiHalf proxy denominator | N·15 |
| CIMON / MLS3RDUH residual scale | κ = 3/2 (restores the binary residual range; alternative κ = 1) |
| GreedyHash / HHCH quantisers | per-position Euclidean norm, basis-free |
| HHCH reduction | ×2 |
| OH queue initialisation | uniform random valid hard codes |
| SDC / CroVCA head | BN₆₀ on logits before H |
| `code_alphabet` key | omitted for binary |

## 6. Owner sign-off (text-path agent, 2026-12-02 night; before any implementation)
All eight §5 decisions accepted as written: BiHalf quota remainder rotated by position, proxy denominator N*15; CIMON / MLS3RDUH kappa = 3/2
(keeps the binary residual range; recorded as an adaptation); GreedyHash / HHCH per-position Euclidean quantisers (basis-free; analogue);
HHCH x2 reduction (the shared "one base = two bits" rule); OH queue initialised with uniform random VALID hard codes; SDC / CroVCA BN on the 60
logits before H (minimal head change); `code_alphabet` omitted from binary configs (binary path and configs unchanged). No hyperparameter
changes. Implementation only in an isolated copy; the main tree and its uncommitted baseline files are not edited.
