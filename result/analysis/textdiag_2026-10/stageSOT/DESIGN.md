# Stage SOT — sparse OT for the patch → slot router: design notes (2026-10-28)

Plan v3 §00.6 (user decision 2026-10-28: survey sparse OT and fit it to this model after the 1-3 follow-up and B1). Literature: `LITERATURE.md`
(source-verified survey; claims not stated by a paper are marked DERIVED / UNVERIFIED there).

## What replaces what
Current router: entropic unbalanced OT (log-Sinkhorn, 20 iterations, ε 1 → .1, KL marginals λ_a = λ_b = 1) → confidence-adaptive top-p mask
(.6–.95) → row renormalisation. Candidate: quadratically regularised unbalanced OT, which yields exact zeros inside the optimisation
(Blondel, Seguy & Rolet, AISTATS 2018) and needs no mask.

## Formulation used (qot.py)
Primal per image: min_P≥0 <P,C> + (γ/2)‖P‖² + λ_a KL(P1‖a) + λ_b KL(Pᵀ1‖b), C = 1 − cos(key, anchor), a = 1/N, b = 1/M.
Dual: max_{f,g} −λ_a Σ a(e^{−f/λ_a} − 1) − λ_b Σ b(e^{−g/λ_b} − 1) − (1/2γ) Σ [f_n + g_m − C_nm]₊²; plan P = [f_n + g_m − C_nm]₊ / γ.
Both-sided KL with a quadratic plan regulariser is not in a paper (LITERATURE.md §2: DERIVED); it is checked numerically below.
Solver: semi-dual in the M = 4 column potentials g (rows eliminated exactly by a bracketed 1-D root per patch), damped Newton with a 4×4
Hessian and Armijo backtracking, all without gradient; then one Newton step in g and the row solve WITH gradient from the optimum,
which gives the implicit-function derivative w.r.t. C. Batched in PyTorch (B × 196 × 4). Supported: relaxed or hard rows with relaxed
columns (hard columns: semi-dual flat along an empty column — not used by the router).

## Verification (`check_qot.py`, all pass)
- 6 small problems (6 × 4): plan equals a direct primal solve (scipy L-BFGS-B) to ≤ 3e-8, objective equal to ≤ 3e-15.
- 64 × 196 × 4 random costs, γ .02 / .1 / .5: duality gap ≤ 4e-16; row and column optimality conditions ≤ 1e-13.
- Hard rows + relaxed columns: row sums exact (2e-15).
- Gradient of a plan functional w.r.t. C vs central finite differences: max error 1.6e-9 (scale .35).
- Against POT 0.9.6 `ot.smooth.smooth_ot_dual(reg_type='l2')` (balanced): with λ_a = λ_b = 1e4 the plans agree to ≤ 1.4e-5 on 3 problems (6 / 12 / 30 × 4), zero patterns 13/13, 31/32, 80/80 (the balanced limit check suggested by the survey).
- Failure history (kept as evidence the checks can fail): block-coordinate ascent did not converge on realistic sizes (row condition .03,
  gap 2–5); 1-D Newton without bracketing oscillated; hard column marginals stall (documented as unsupported).

## Regularisation scale (requirement f)
A second slot survives in a patch row only if its cost gap to the best slot is below ≈ γ/N (LITERATURE.md §4, DERIVED from the sparsemax
support rule); so γ = N·τ for a tolerated gap τ. Measured on the COCO base s42 (300 held-out rows, caption anchors): top-2 cost gap
p10 / p50 / p90 = .007 / .050 / .231; teacher slots per patch 1.04 / 1.11 / 1.30 / 1.76 / 2.74 at γ 1 / 3 / 10 / 30 / 100 (current
entropic + top-p teacher: 1.98) → γ ≈ 40 matches the current teacher's sparsity.

## Open design points (before a training arm)
1. Plan distillation target with exact zeros: forward KL(teacher‖student) is defined with teacher zeros; a sparse student needs a
   Fenchel–Young (sparsemax) loss instead of KL (LITERATURE.md §4 e).
2. Off-support slots get no gradient from a patch (sparsemax Jacobian); watch for starving slots (empty-slot rate, dead codewords).
3. γ schedule: the ε anneal (1 → .1 over the horizon) has a γ analogue; first arm: fixed γ chosen by the what-if, or γ annealed with the
   same shape (pre-register one).
4. Cost: ~10–30 Newton iterations of 4×4 solves + bracketing per step; measure step time against the 20-iteration Sinkhorn in a smoke.
