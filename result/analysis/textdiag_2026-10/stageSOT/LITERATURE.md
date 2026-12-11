# Sparse OT for the patch → slot router — literature check (2026-10-28)

Surveyed by a delegated agent; every claim checked against the paper's full text or proceedings page (PDFs and text conversions were
saved in the session scratchpad `papers/`). **DERIVED** = algebra built on a cited formula, not stated by a paper. **UNVERIFIED** = not
confirmed. POT API names read from POT 0.9.6.post1 installed in the `dna_hashing` env.

**Mapping.** Blondel / Liu write T ∈ R^{m×n} with semi-dual variables α ∈ R^m on the rows and sparsity on the columns t_j. Their rows =
our 4 slots, their columns = our 196 patches (our P = their Tᵀ): the semi-dual has 4 variables per image, and "per column" = per patch.

## 1. Comparison

| Method | Regulariser | Sparsity axis | Marginals | Solver | Differentiation | GPU batching | Code |
|---|---|---|---|---|---|---|---|
| Current: entropic UOT (Chizat et al. 2018) | entropy / KL | none (strictly positive plan) | KL both sides; exponent λ/(λ+ε) | scaling | unrolled / implicit | trivial | POT `ot.unbalanced.sinkhorn_unbalanced`; ott-jax |
| Blondel et al. 2018, quadratic dual / semi-dual | (γ/2)‖T‖² | exact zeros, adaptive count per column, no cap | balanced | L-BFGS | α* = ∇_a OT_Ω; plan = simplex projection, differentiable a.e. | semi-dual: 4 variables per image | POT `ot.smooth.smooth_ot_semi_dual(..., reg_type='l2')`, `smooth_ot_dual`; mblondel/smooth-ot |
| Blondel 2018, relaxed primal | none on T | exact zeros (≥ 96 % zeros for non-entropic variants, Fig. 2) | squared-L2 penalty one / both sides (KL tested: "differentiable but not smooth") | L-BFGS-B / FISTA | not discussed | 784 primal variables | POT `ot.unbalanced.lbfgsb_unbalanced` (scipy, NumPy) |
| Liu, Puigcerver & Blondel 2023 | (γ/2)‖T‖² + ‖t_j‖₀ ≤ k | hard cap k per column ("transpose" for rows) | balanced only | LBFGS / ADAM on the semi-dual | Danskin: ∇_C S = T* | O(mn log k) per step | POT `reg_type='sparsity_constrained', max_nz=k` |
| Chapel et al. 2021 | none on T (weighted ℓ1 view) | exact zeros | KL or L2 both sides | majorisation–minimisation; L2 regularisation path | not discussed | MM "can be instantiated on GPU" | POT `ot.unbalanced.mm_unbalanced(div='kl'\|'l2')` |
| Tsallis / deformed-q (Muzellec 2017; Bao & Sakaue 2022) | Tsallis q-entropy | sparser toward quadratic | balanced | so-trot / mirror descent; BFGS | not discussed | — | UNVERIFIED |
| Lorenz et al. 2021; Essid & Solomon 2018 | quadratic (continuous; graph flows) | small support for small γ | balanced | Gauss–Seidel, semismooth Newton | — | — | — |

## 2. Quadratic semi-dual: plan formula
**Verified (Blondel 2018, Prop. 2, Table 1).** OT_Ω = max_α αᵀa − Σ_j b_j maxΩj(α − c_j), Ωj(y) = Ω(b_j y)/b_j. For Ω = (γ/2)‖·‖²:
maxΩj(x) = xᵀy* − (γ b_j/2)‖y*‖², y* = P_Δ(x/(γ b_j)); plan columns **t*_j = b_j · P_Δ((α* − c_j)/(γ b_j))** (P_Δ = simplex projection =
sparsemax). Under entropy the same formula gives t_j = b_j · softmax((α − c_j)/γ).

**Our notation (DERIVED).** With b_n = 1/N: P[n,:] = (1/N) · sparsemax(N(α − C[n,:])/γ) — a sparsemax over the 4 slots with 4 per-slot
offsets chosen by the OT problem.

**KL-relaxed slot marginal (DERIVED; no paper found).** Replace αᵀa by the conjugate of λKL(·|a): S(α) = −λ Σ_m a_m(e^{−α_m/λ} − 1) −
Σ_n b_n maxΩn(α − C[n,:]). Concave; gradient a ⊙ e^{−α/λ} − Pᵀ1 (slot mass = a_m e^{−α_m/λ} at the optimum); Lipschitz only on bounded
sets; strictly concave → unique α* (the balanced semi-dual is shift-invariant). Hessian −diag(a e^{−α/λ})/λ − (1/γ) Σ_n J_n with the
sparsemax Jacobian J_n = Diag(s_n) − s_n s_nᵀ/|S_n| (Martins & Astudillo 2016, Eq. 12): a batched 4 × 4 Newton system. Relaxing the patch
side too needs the full dual (β ∈ R^196), plan t_ij = [α_i + β_j − c_ij]₊/γ (Blondel Prop. 1); no paper does this with KL penalties.

## 3. Findings
- **Blondel 2018.** Entropy "keeps the transportation plan strictly positive and therefore completely dense"; the quadratic plan is
  "numerically stable without any particular implementation trick"; entropic regularisation "required 100 times smaller γ" to match the
  quadratic approximation error.
- **Liu 2023, constrained axis.** Formal definition caps columns; the V-MoE experiment (App. A.5) caps tokens per expert (k = 16, 32
  experts), ADAM lr 1e-2, 50 steps, backpropagates "not through the OT algorithm"; k = 1 → unregularised OT, large k → quadratic OT; costs
  passed through softmax (one sign).
- **Chapel 2021.** The L2 MM update prunes T_ij when a_i + b_j − C_ij/λ < 0 (absolute cost threshold); the KL MM update gives exact zeros
  only in the limit (reading of Eq. 6).
- **Theory.** Lorenz et al.: plan "usually very sparse" for small γ. Nutz (arXiv 2404.06847): potentials "not necessarily unique, a
  phenomenon directly related to sparsity". González-Sanz & Nutz: support → Monge graph at rate ε^{1/3} (scalar case). None gives a
  per-row slot count for a discrete 196 × 4 problem.
- **Dense ↔ sparse.** α-entmax (Peters et al. 2019) runs softmax (α = 1) → sparsemax (α = 2), sparse for α > 1. Tsallis OT: q → 1 Sinkhorn,
  q = 2 equals quadratic OT on the polytope (DERIVED). Bao & Sakaue 2022: deformed q-entropy, sparser as q → 0, faster for larger q.
- **Differentiation.** Implicit differentiation (Blondel et al. 2022) needs a differentiable optimality map; projection maps are
  differentiable a.e.; unrolling gave "a much worse" Jacobian error in their ridge test. Sparsemax Jacobian is zero off the support →
  a slot that is exactly zero for a patch gets **no gradient** from that patch.
- **MoE precedents.** BASE (ICML 2021): auction-algorithm assignment, equal tokens per expert, greedy best expert at test. S-BASE (ICML
  2022): balanced entropic Sinkhorn on router logits, then per-token argmax; backward not through Sinkhorn (Liu App. A.5). Top-p (ACL 2024):
  smallest set of experts reaching a fixed cumulative probability p + a "dynamic loss"; no OT. None backpropagates through a sparse plan.
- **Distillation with sparse targets.** No work found using a sparse OT plan as a KL target. Fenchel–Young losses (JMLR 2020) accept any
  simplex target; with a softmax student = KL(y‖softmax θ); the sparsemax loss suits sparse targets; loss 0 iff prediction = y, gradient ŷ − y.

## 4. Fit to requirements (a)–(f), ranked
1. **Quadratic semi-dual with a KL-relaxed slot marginal** (Blondel 2018 + DERIVED KL term): (a) 1–4 slots per patch adaptively (a
   principled version of the confidence-adaptive top-p mask, no cap); (b) KL on slots, patch mass fixed at 1/N; (c) 4 variables per image,
   ~10 batched 4 × 4 Newton steps; (d) implicit differentiation or unrolling; (e) exact zeros. Risks: KL version unpublished (check vs POT
   as λ → ∞); off-support slots get no gradient; kinks at support changes.
2. **Same with Liu's top-k Ω, k = 2** (hard cap ≤ 2 slots per patch): nonconvex, ties can break the cap, less smooth for small k, Liu's MoE
   run did not backpropagate through it, balanced only.
3. **Fully unbalanced exact UOT** (Chapel MM, Blondel relaxed primal, POT lbfgsb): absolute cost threshold can empty a whole patch row; 784
   variables per image, POT does not batch; KL-penalty MM has no exact zeros in finite iterations.
If sparsemax gradients are too coarse, α-entmax (1 < α < 2) is the published middle ground.

(e) Teacher zeros are fine in KL(teacher‖student); a softmax student keeps pushing teacher-zero logits down; a sparse student under KL is
infinite when it drops a teacher slot → use the matching Fenchel–Young loss; renormalise teacher rows, mask all-zero rows.
(f) (DERIVED from Martins' support rule) a second slot survives only if its gap to the best slot is < γ/N → γ = N·τ; the entropic ε is not
scaled by N, so matching ε = .1 gives γ ≈ 196 × .1 ≈ 20.

**Code status.** `ot.smooth`: NumPy + scipy L-BFGS, one problem at a time, no autograd. `mm_unbalanced`: torch tensors, one 2-D problem.
ott-jax: entropic / unbalanced / implicit diff, no quadratic-plan solver found. PyTorch `entmax`: batched `sparsemax`, `entmax15`,
`entmax_bisect` + losses. No maintained PyTorch quadratic-OT solver → a custom batched semi-dual (our `qot.py`, which uses the full dual
with both marginals relaxed, rows eliminated per patch, Newton in the 4 slot potentials).

## References
Blondel, Seguy, Rolet, AISTATS 2018, https://proceedings.mlr.press/v84/blondel18a.html · Liu, Puigcerver, Blondel, ICLR 2023,
https://arxiv.org/abs/2209.15466 · Chapel et al., NeurIPS 2021, https://proceedings.neurips.cc/paper/2021/hash/c3c617a9b80b3ae1ebd868b0017cc349-Abstract.html ·
Chizat et al., Math. Comp. 87 (2018), https://doi.org/10.1090/mcom/3303 · Lorenz, Manns, Meyer, Appl. Math. Optim. 83 (2021),
https://doi.org/10.1007/s00245-019-09614-w · Essid, Solomon, SIAM J. Sci. Comput. 40 (2018), https://doi.org/10.1137/17M1132665 · Nutz,
https://arxiv.org/abs/2404.06847 · González-Sanz, Nutz, https://arxiv.org/abs/2410.03353 · Martins, Astudillo, ICML 2016,
https://proceedings.mlr.press/v48/martins16.html · Peters, Niculae, Martins, ACL 2019, https://arxiv.org/abs/1905.05702 · Muzellec et al.,
AAAI 2017, https://doi.org/10.1609/aaai.v31i1.10854 · Bao, Sakaue, Entropy 24 (2022), https://doi.org/10.3390/e24111634 · Blondel et al.,
NeurIPS 2022, https://arxiv.org/abs/2105.15183 · Blondel, Martins, Niculae, JMLR 21 (2020), https://arxiv.org/abs/1901.02324 · Lewis et al.,
ICML 2021, https://proceedings.mlr.press/v139/lewis21a.html · Clark et al., ICML 2022, https://proceedings.mlr.press/v162/clark22a.html ·
Huang et al., ACL 2024, https://aclanthology.org/2024.acl-long.696 · POT https://pythonot.github.io · https://github.com/mblondel/smooth-ot ·
https://github.com/ott-jax/ott · https://github.com/deep-spin/entmax
