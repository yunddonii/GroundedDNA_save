# Literature notes: fixing the confidence-adaptive top-p mask on the UOT routing plan

Written 2026-12-06 (KST, from `date`). Literature only: nothing in the repository was run or edited
except this file. One synthetic numeric check (random Dirichlet rows, not model rows) was run in
the session scratchpad to test the derived statements in section 0.

How each source was checked: the arXiv PDF was downloaded from `arxiv.org/pdf/<id>` and converted
to text with `pdftotext`. Rules, equations and quotes below are copied from that text, with the
section and equation numbers as printed. Venues come from the arXiv metadata (comment or
journal_ref field), the PDF header, or the official proceedings page (named per source).
**Derived** marks a statement I worked out myself. No paper makes it.
**UNVERIFIED** marks anything I could not open at the primary source (collected in section I).

---

## 0. The rule under review, and facts derived from it (not literature)

Rule as given. Normalize a patch row of the UOT plan to q over M = 4 slots. Set
s = 1 - q_max and tau = tau_min + s (tau_max - tau_min). Sort q in descending order and let S_j be
the sum of the top j entries. Slot j+1 is kept iff S_j < tau, so the top slot is always kept and the
slot that crosses tau is kept. The kept count is therefore k(q, tau) = min{k : S_k >= tau}. The
masked row is then rescaled to the original row mass.

**D0.1 Range (derived).** Because q_max >= 1/M, s lies in [0, 1 - 1/M] = [0, .75], so the
effective tau_max is tau_min + .75 (tau_max - tau_min):
- (.6, .95) gives .8625.
- (.4, .8) gives .70.

Keeping all 4 slots needs S_3 < tau. Since S_3 >= 3/4 always, all 4 can never be kept when the
effective tau_max is at most .75. This is the case for (.4, .8).

**D0.2 Kept count is monotone only under majorization (derived).** Say q majorizes q' when
S_k(q) >= S_k(q') for every k.
- For any fixed tau, k(q, tau) <= k(q', tau).
- Majorization also gives q_max(q) >= q_max(q'), hence tau(q) <= tau(q'), and so
  k(q, tau(q)) <= k(q, tau(q')) <= k(q', tau(q')).

So "more concentrated, in the majorization sense, implies no more kept slots" holds for the current
rule. It also holds for any tau that does not increase with a Schur-convex concentration measure
(q_max, sum q^2, or -H). When two rows cannot be compared by majorization, no rule in sections A-C
guarantees a monotone count, because the count depends on the whole tail and not on one scalar.

**D0.3 Synthetic illustration (derived; Dirichlet(0.7) rows, M = 4, N = 50,000 rows; NOT model rows).**

Kept-count histogram for counts 1/2/3/4:

| Setting | Current rule | With normalized signal s~ (G1) |
|---|---|---|
| (.6, .95) | 9885 / 25106 / 14196 / 813 | 8216 / 20784 / 17529 / 3471 |
| (.4, .8) | 21968 / 25719 / 2313 / 0 | 18035 / 25317 / 6589 / 59 |

- A uniform row under (.4, .8) keeps 3 slots with the current rule and 4 with the normalized signal.
- Among 30,470 random pairs comparable by majorization, D0.2 was violated 0 times (both rules,
  both settings).
- Among 20,000 random pairs not checked for majorization, 202 had the higher q_max but MORE kept
  slots (current rule, (.6, .95)).

**D0.4 What the masked plan is (derived from the UOT definition in D1/D2).**
- The masked, row-rescaled plan P_m keeps the row sums of P*, but its column sums change.
- P_m does not minimize the UOT objective, and sum(P_m * C) is neither the UOT value nor a
  Wasserstein distance.
- In KL-penalized entropic UOT the only hard constraint is P >= 0 (Chizat et al. Eq. 4.1;
  Schmitzer Def. 6-7), so P_m is feasible. Therefore F(P_m) >= F(P*), where
  F(P) = <P,C> + eps KL(P|K) + lambda KL(P 1 | a) + lambda KL(P^T 1 | b), and F(P_m) is a valid
  upper bound on the UOT optimum.
- The bound is exact only if P* is the exact optimizer. With a finite number of Sinkhorn
  iterations, P* is approximate.

---

## A. Truncation thresholds in LM decoding

### A1. Holtzman, Buys, Du, Forbes, Choi, "The Curious Case of Neural Text Degeneration"
ICLR 2020 (arXiv comment "Published in ICLR 2020"), arXiv:1904.09751.
- **Rule (§3.1, Eq. 2-3).** V^(p) is the smallest set with sum_{x in V^(p)} P(x | x_{1:i-1}) >= p.
  Then P'(x) = P(x)/p' on V^(p) and 0 elsewhere, where p' is the mass of V^(p).
- **Claims.** "The size of the sampling set will adjust dynamically based on the shape of the
  probability distribution at each time step." And "the number of candidates considered rises and
  falls dynamically, corresponding to the changes in the model's confidence region".
- **Signal.** Only the distribution shape; p is fixed. No normalized confidence. The paper does not
  claim a monotone count (see D0.2, derived).
- **Setting.** Open-ended text generation with GPT-2.
- **Failure modes (reported by Hewitt et al., A2).** Top-p "breaks the absolute probability
  principle": words with up to (1 - p) probability can be cut. Their Fig. 3 caption: "Top-p
  sampling aggressively truncates low-entropy distributions".
- **Relevance.** Our rule is top-p with p made a function of q_max. Top-p with a fixed p already
  keeps more slots for flatter rows.

### A2. Hewitt, Manning, Liang, "Truncation Sampling as Language Model Desmoothing"
Findings of EMNLP 2022 (arXiv comment), arXiv:2210.15191.
- **epsilon-sampling (§4.3, Eq. 7).** A = {x : P(x) > eps}.
- **eta-sampling (§4.4).** A = {x : P(x) > eta}, with eta = min(eps, alpha exp(-h)) and h the
  entropy of P. Experiments set alpha = sqrt(eps) ("think of eps ~ 0.0009").
  - exp(-h) is "the probability of a word in the uniform distribution of entropy h". It is a
    uniform-equivalent probability on the probability scale, not rescaled to [0, 1].
- **Principles (§3.4).**
  - Absolute (Eq. 5): out-of-support words have probability <= (1 + delta)(1 - lambda_bar)/|V|.
  - Relative (Eq. 6): max out-of-support probability <= alpha exp(-h). In their words, "only
    truncate words whose probabilities are also low relative to the rest of the distribution".
- **Guarantee, only under their smoothing model.** It requires the TRUE entropy and true
  hyperparameters (Eq. 8): A is contained in the true support, and "truncating more would break this
  guarantee". With the LM's own entropy, eta-sampling only "approximates" this.
- **Failure modes / limits (§8).** Sequence-level effects of truncation are hard to characterize,
  and only English LMs were tested.
- **Count.** The threshold falls as entropy rises. No monotone count is claimed.

### A3. Meister, Pimentel, Wiher, Cotterell, "Locally Typical Sampling"
TACL (arXiv comment "TACL 2022"), arXiv:2202.00666.
- **Rule (Eq. 12).** Choose C to minimize sum_{y in C} |H(Y_t | y_<t) + log p(y | y_<t)| subject
  to sum_{y in C} p(y | y_<t) >= tau.
- **Claim.** With low conditional entropy, nucleus and typical sampling give the same truncation set.
- **Failure mode (stated by Hewitt et al. §4.2).** It "can truncate the most probable words" and
  breaks the absolute principle as top-p does.
- **Count.** Not driven by a normalized confidence; no monotone count.

### A4. Nguyen (Minh Nhat), Baker, Neo, Roush, Kirsch, Shwartz-Ziv, "Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs"
ICLR 2025, oral (arXiv journal_ref), arXiv:2407.01082 (v8).
- **Rule (§3.1, Eq. 1-3).** p_max = max_v P(v); p_scaled = p_base x p_max with p_base in (0, 1];
  V_min = {v : P(v) >= p_scaled}; renormalize on V_min. The rule is applied after temperature
  scaling.
- **Claim (§3.2).** Thresholds are "relative and depend on how certain the distribution is".
  When p_max is high, min-p "restricts the pool to high-probability candidates".
- **App. A.4.** Min-p can truncate more than p_base of the mass. Example: for probabilities
  80/7/3/2/1%, p_base = .1 keeps only the top token and cuts 20%. Also: "pbase is more sensitive than
  top-p's p".
- **Limitations (App. D.2).** p_base "is a critical hyperparameter".
- **Derived properties (not stated in the paper).**
  - The top token is always kept.
  - A uniform row keeps everything for any p_base <= 1.
  - Kept count <= 1/(p_base p_max).
  - For a fixed distribution, the kept sets are nested in p_base.
  - p_max is used raw (range [1/M, 1]), not normalized.
- **Critique.** Schaeffer, Kazdan, Denisov-Blanch, "Min-p, Max Exaggeration: A Critical Analysis
  of Min-p Sampling in Language Models", arXiv:2506.13681 (the arXiv record lists no venue).
  Their reanalysis finds that min-p does not improve quality, diversity, or their trade-off over
  common samplers once the number of hyperparameters is controlled. This disputes the empirical
  claims, not the definitional properties above.

### A5. Tang, Liu, Xu, Huang, "Top-n sigma: Not All Logits Are You Need"
arXiv:2411.07641 (the arXiv record lists no venue).
- **Rule (Alg. 1).** l' = l/T; M = max l' and sigma = std(l'); keep i iff l'_i >= M - n sigma.
- **Guarantee (Thm. 4).** The kept set does not change with temperature T > 0.
- **Setting.** LLM reasoning with vocabulary-size logits. The paper's motivation (a Gaussian noise
  region in the logits) does not carry over to the standard deviation of 4 slot scores.
- **Count.** Not driven by a normalized confidence; no count monotonicity.

### A6. Basu et al., "Mirostat: A Neural Text Decoding Algorithm that Directly Controls Perplexity"
ICLR 2021 (PDF header), arXiv:2007.14966.
- **Rule.** Adaptive top-k: k is set from an estimated Zipf exponent and a target surprise tau, with
  a feedback update of mu (§3, Eq. 2).
- **Relevance.** It relies on Zipfian statistics over a large vocabulary, so it does not apply to
  4 slots. Only skimmed; listed for completeness.

### A7. Tan, Wu, Howard, "p-less Sampling: A Robust Hyperparameter-Free Approach for LLM Decoding"
ICLR 2026 (PDF header "Published as a conference paper at ICLR 2026"), arXiv:2509.23234.
- **Rule (§3.1, Eq. 2-4).** L[P] = sum_v P(v)^2; keep v iff P(v) >= L[P]; renormalize.
- **Variant p-less_norm (§3.2, Eq. 5-6).** L_bar = |V|/(|V| - 1) L - 1/(|V| - 1).
- **Claims (§3.5).** The threshold "dynamically adapts to the entire token probability
  distribution". It is "a bounded and valid truncation threshold which guarantees a non-empty
  candidate set". The threshold equals the exponential of the negative order-2 Renyi (collision)
  entropy.
- **Derived for M = 4.**
  - A uniform row gives L = 1/4, which equals every q_k, so all 4 slots are kept.
  - A one-hot row keeps only the top slot.
  - (M sum q^2 - 1)/(M - 1) lies in [0, 1]: 1 at one-hot, 0 at uniform. This is a range-normalized
    concentration measure built with the same constant as p-less_norm.

### A8. Halder, Dabre, "Top-b: Entropic Regulation of Relative Probability Bands in Autoregressive Language Processes"
arXiv:2603.14567 (preprint; no venue).
- **Rule (Def. 1, Eq. 4-5).** S = {y : p(y) >= (1 - b_t) p_max}, with
  b_t = b_base (1 + H(p)/H_max) and H_max = log|V|.
- **Why it matters.** This is the only source found that sets a truncation threshold from an
  explicitly range-normalized confidence (H/log|V|, in [0, 1]).
- **Guarantee.** Prop. 1 gives only limit behavior: H -> 0 gives a threshold of about
  p_max (1 - b_base); H -> H_max gives about p_max (1 - 2 b_base).
- **Evidence.** A preprint tested on a single model (gemma-3-4b-it). Treat as weak evidence.

### Summary A: confidence signal and monotonicity

| Source | Confidence signal | Normalized to [0,1]? | What is guaranteed |
|---|---|---|---|
| top-p (A1) | none (distribution shape, fixed p) | n/a | count adapts to shape; monotone under majorization (derived) |
| eta (A2) | entropy h via exp(-h) | no (uniform-equivalent probability) | contained in the true support, only under their model with true h |
| typical (A3) | entropy vs. surprisal | no | none on count; can drop the top token |
| min-p (A4) | p_max | no (raw p_max) | top always kept; count <= 1/(p_base p_max) (derived) |
| top-n sigma (A5) | logit max and std | no | temperature-invariant kept set (Thm. 4) |
| p-less (A7) | sum p^2 = exp(-H_2) | p-less_norm uses the |V|/(|V|-1) normalization | non-empty set (paper); uniform keeps all (derived) |
| Top-b (A8) | H/log|V| | **yes** | only limit behavior (Prop. 1) |

No source proves a monotone relation between a scalar confidence and the kept-set size across all
distributions. The only general statement found is the derived majorization result D0.2.

---

## B. Dynamic / threshold routing in mixture-of-experts

### B1. Huang et al., "Harder Tasks Need More Experts: Dynamic Routing in MoE Models"
ACL 2024 (Long), pp. 12883-12895, DOI 10.18653/v1/2024.acl-long.696; the ACL Anthology title reads
"Harder Task Needs More Experts". arXiv:2403.07652.
- **Rule (§2.2, Eq. 4-6).** Sort P in descending order;
  t = argmin_k sum_{j<=k} P_{I_j} >= p. The gate is g_i = P_i for selected experts and 0 otherwise,
  with **no renormalization**.
- **Threshold.** p is a fixed hyperparameter (0.4 in the main runs; inference sweep 0.1-0.7), not
  normalized or adaptive. In their words, "The higher the p is, the more experts will be
  activated."
- **Failure mode (§2.3).** The router "could assign low confidence to all experts, thereby
  activating a larger number of experts". With a uniform P and p = .5, half the experts activate.
- **Fixes.**
  - "Dynamic loss" Loss_d = -sum_i P_i log P_i (Eq. 7): entropy minimization on the FULL router
    distribution, weight beta = 1e-4.
  - Load balance Loss_b = N sum_i f_i Q_i (Eq. 8-10), alpha = 1e-2. Here Q_i is the fraction of
    router probability (dense, before selection) and f_i is the fraction of tokens selecting e_i.
- **Setting.** 16 experts per MoE layer, LLaMA-style model, 100B tokens. Reported 1.76-1.82
  activated experts on average.

### B2. Yang, Qi, Gu, Wang, Gao, Xu, "XMoE: Sparse Models with Fine-grained and Adaptive Expert Selection"
Findings of ACL 2024 (arXiv comment), arXiv:2403.18926.
- **Rule (§3.2, Eq. 5).** Take the smallest m with sum_{j<=m} p_{i_j} >= t, with t = 0.90 fixed.
  Output y = sum_{i in E} p_i E_i(h) (Eq. 2), with no renormalization.
- **Failure mode.** The threshold router allows "potentially overwhelming certain experts and
  leading to dropped tokens due to limited expert capacities".
- **Fixes.**
  - A priority heuristic r = p - i, so experts process high-priority tokens first.
  - An auxiliary load-balance loss imposed on the top-1 assignment only (§3.3).
- **Training dynamics.** The number of experts needed to reach the threshold falls during training
  (§5.3). They also note that unconstrained learnable routers send "most tokens ... to a small
  number of experts".

### B3. Guo, Cheng, Tang, Tu, Lin, "Dynamic Mixture of Experts: An Auto-Tuning Approach for Efficient Transformer Models" (DynMoE)
ICLR 2025 (PDF header), arXiv:2405.14297.
- **Rule (§3, Eq. 3-6).** s(x) = cos(x, W_g); g(x) = sign(sigma(s(x)) - sigma(G)), where G in R^K
  holds trainable per-expert thresholds.
  - Straight-through: "directly copying the gradient of g(x) to sigma(s(x)) - sigma(G)".
  - Output y = (1/k) sum_{g_e > 0} E_e(x). Score magnitudes are deliberately ignored (Remark 3.1).
- **Threshold.** Learned per-expert constants, not a normalized confidence.
- **Failure modes and fixes.**
  - With no minimum k, "some tokens may not activate any experts". At evaluation they fall back to
    top-1 (Eq. 7). During training, they add experts when such tokens exist.
  - "Tokens might activate all experts". Fix: a "diverse and simple" gating loss (Eq. 8).
- **Observation.** One expert per layer typically learns a much lower threshold (shared-expert-like).

### B4. Wang, Zhu, Chen, "ReMoE: Fully Differentiable Mixture-of-Experts with ReLU Routing"
ICLR 2025 (PDF header), arXiv:2412.14711.
- **Diagnosis (§3.1, Eq. 3).** TopK(x, k)_e = x_e 1{x_e >= x_[k]} "introduces a jump
  discontinuity". Example: a small update from (0.51, 0.49) to (0.49, 0.51) flips the output from
  (0.51, 0) to (0, 0.51).
- **Rule (Eq. 4-5).** R(x) = ReLU(xW). It is continuous where experts switch between active and
  inactive, and it allows a variable number of experts per token.
- **Sparsity control (Eq. 6-9).**
  - L = L_lm + lambda_i L_reg, with L_reg the L1 norm of router outputs.
  - lambda_{i+1} = lambda_i alpha^{sign((1 - k/E) - S_i)}, with alpha = 1.2 and lambda_0 = 1e-8.
  - A load-balancing-refined L1 term (Eq. 10-11).
- **Failure modes.**
  - A fixed lambda "would lead to routing collapse toward 0".
  - Vanilla TopK without load balancing collapses to assigning the same expert to all inputs (§5.2).
- **Relevance.** The clearest literature statement that hard set membership (TopK) is
  discontinuous and that a continuous gate removes the jump.

### B5. Zeng, Miao, Gao, Zhang, Deng, "AdaMoE: Token-Adaptive Routing with Null Experts for Mixture-of-Experts Language Models"
Findings of EMNLP 2024 (arXiv comment), arXiv:2406.13233.
- **Rule.** Add null experts (zero mappings) to the expert set and run standard top-k over true plus
  null experts.
- **Count control.** A load-balancing loss controls average null usage. Its weight is annealed:
  large first ("strict"), then smaller.
- **Gate normalization (§3.4).** Gates are normalized over the true experts only.
- **Relevance.** A dustbin-like slot gives a variable count without any threshold.

### B6. Zhou et al., "Mixture-of-Experts with Expert Choice Routing"
NeurIPS 2022 (PDF footer "36th Conference on Neural Information Processing Systems"), arXiv:2202.09368.
- **Rule (Eq. 1-2).** Each expert picks its top-k tokens, k = n c / e:
  G, I = TopK(S^T, k) with S = softmax(X W_g).
- **Guarantee.** "Perfect load balancing by design." Tokens receive a variable number of experts.
- **Capped variant (§3.3).** max <S^T, A> + lambda H(A) subject to row sums = k, column sums <= b,
  and 0 <= A <= 1. Solved with Dykstra (lambda = 0.001, 100 iterations). Then "the routing indices I
  is selected using TopK(A, k)": the entropic plan is used only to choose membership.
- **Limitations (§6).** Uses past and future tokens, so it does not directly apply to
  autoregressive generation; small-batch inference is also an issue.

### B7. Lewis, Bhosale, Dettmers, Goyal, Zettlemoyer, "BASE Layers: Simplifying Training of Large, Sparse Models"
ICML 2021, PMLR 139:6265-6274 (proceedings page), arXiv:2103.16716.
- **Rule (Eq. 1-2).** A balanced linear assignment maximizing sum_t h_t . w_{a_t}, with each expert
  receiving T/E tokens (auction algorithm). Output: sigma(h_t . w_{a_t}) f_{a_t}(h_t) + h_t.
- **Gradients.** Membership gets no gradient; gradient flows through the sigma gate.
- **Test time.** Greedy top-1, because a balanced assignment "leaks information about tokens in the
  future context".

### B8. Clark et al., "Unified Scaling Laws for Routed Language Models" (S-BASE)
ICML 2022, PMLR 162:4057-4086 (proceedings page via search), arXiv:2202.01169.
- **Rule (App. B.2.1, Eq. 17-22).** Softmax is written as argmax_Pi <Pi, L> - H(Pi) under row
  constraints. Adding column constraints gives a balanced entropic OT (Eq. 19), solved by Sinkhorn
  (Eq. 20). Iterations stop early on L1 marginal violation (e_tol = 1e-2), then each token takes the
  argmax of the plan.
- **App. B.1.** "the balancing loss is applied to the original gating decisions made by the policy.
  We found that the auxiliary loss is less effective if post-balancing experts were considered."
- **App. C.2.** "because we use the approximate Sinkhorn algorithm, not a hard matching algorithm,
  over-subscription still happens (though at a much reduced rate)".
- **Gradients.** Per Liu et al. App. A.5, citing personal communication with these authors: S-BASE
  combines expert outputs with softmax(Pi), so the backward pass does not go through Sinkhorn.

### B9. Fedus, Zoph, Shazeer, "Switch Transformers"
JMLR 23 (2022) (PDF header), arXiv:2101.03961.
- **Auxiliary loss (Eq. 4-6).** alpha N sum_i f_i P_i, with alpha = 1e-2.
  - f_i is the fraction of tokens dispatched by argmax (not differentiable).
  - P_i is the mean router probability (dense, differentiable).

### Summary B

| Router | Threshold | Normalized? | Gate renormalized? | Reported imbalance / starvation and fix |
|---|---|---|---|---|
| top-p routing (B1) | cumulative mass >= p, p fixed | no | no (g = P_i) | flat P activates many experts; fix: entropy loss on full P |
| XMoE (B2) | cumulative >= t = .9 | no | no | expert overflow, dropped tokens; fix: priority heuristic + top-1 aux loss |
| DynMoE (B3) | sigma(cos) > sigma(G_e), learned | no | not used (mean of experts) | tokens with zero experts (top-1 fallback, add experts); all experts active (gating loss) |
| ReMoE (B4) | ReLU > 0 | n/a | no softmax | fixed lambda collapses toward 0; fix: adaptive lambda + LB-refined L1 |
| AdaMoE (B5) | none (null experts in top-k) | n/a | over true experts | null usage via annealed LB loss |
| Expert choice (B6) | per-expert top-k tokens | n/a | n/a | balanced by design; not autoregressive |
| BASE / S-BASE (B7, B8) | balanced assignment / Sinkhorn then argmax | n/a | sigmoid gate / softmax weights | S-BASE: over-subscription remains; balancing loss on pre-redistribution decisions |

---

## C. Sparse normalizers with an automatic threshold

### C1. Martins, Astudillo, "From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification"
ICML 2016, PMLR 48:1614-1623 (proceedings page), arXiv:1602.02068.
- **Definition (Eq. 2).** sparsemax(z) = argmin_{p in Delta} ||p - z||^2, the Euclidean projection
  onto the simplex.
- **Prop. 1 / Eq. 4.**
  - sparsemax_i(z) = [z_i - tau(z)]_+, where tau satisfies sum_j [z_j - tau(z)]_+ = 1.
  - tau(z) = (sum_{j <= k(z)} z_(j) - 1)/k(z), with
    k(z) = max{k : 1 + k z_(k) > sum_{j <= k} z_(j)}.
  - In short, the threshold is computed from the row itself and gives exact zeros.
- **Derivatives.**
  - Differentiable "everywhere except at splitting points z where the support set S(z) changes",
    where Clarke Jacobians are used.
  - Jacobian: Diag(s) - s s^T / |S(z)| (Eq. 12).
  - d tau / d z_j = 1/|S(z)| for j in S(z) (Eq. 10).
- **Other properties.** Piecewise linear. Prop. 2: invariant to adding a constant to all scores,
  and the temperature-to-zero limit is the argmax.
- **Derived.**
  - As a projection onto a convex set, sparsemax is 1-Lipschitz, so its output is continuous when a
    slot enters or leaves the support. Hard top-p plus rescaling jumps instead.
  - Applied to a probability row q, sparsemax returns q unchanged because q is already in the
    simplex (checked numerically on 2,000 random rows). It must be applied to scaled scores such as
    log q / T or q / T, which brings back a scale hyperparameter.

### C2. Peters, Niculae, Martins, "Sparse Sequence-to-Sequence Models"
ACL 2019 (arXiv comment), arXiv:1905.05702.
- **Definition (Eq. 9-10).** alpha-entmax(z) = argmax_{p in Delta} p^T z + H^T_alpha(p), with
  H^T_alpha the Tsallis entropy.
- **Solution (Eq. 13).** [(alpha - 1) z - tau 1]_+^{1/(alpha - 1)} with a unique tau.
  alpha = 1 gives softmax and alpha = 2 gives sparsemax.
- **Computation.** Bisection (Alg. 1), and an exact sort-based algorithm for alpha = 1.5.
- **Claims.** For 1 < alpha < 2 the maps are sparse with "smooth corners". The sparsemax Jacobian
  depends only on the support; other alpha give more informative gradients.

### C3. Correia, Niculae, Martins, "Adaptively Sparse Transformers"
EMNLP-IJCNLP 2019 (arXiv comment), arXiv:1909.00015.
- **Learned alpha.** One alpha per attention head: alpha = 1 + sigmoid(a) in (1, 2) (Eq. 10).
- **Jacobians.**
  - w.r.t. alpha: closed form (Prop. 1, Eq. 9).
  - w.r.t. z (Eq. 7): diag(s) - s s^T / sum_j s_j, with s_i = p_i^{2 - alpha} on the support.
- **Claim (§2).** "as alpha increases, the mapping continuously gets sparser".
- **Observation.** A bimodal distribution of learned alpha in encoder self-attention (Fig. 3).
- **Relevance.** One learnable sparsity parameter could replace the dataset-specific
  (tau_min, tau_max), with the threshold tau computed per row.

---

## D. Sparse OT / UOT that is still a transport solution

### D1. Chizat, Peyre, Schmitzer, Vialard, "Scaling Algorithms for Unbalanced Optimal Transport Problems"
Mathematics of Computation 87 (2018) 2563-2609 (AMS listing via search), arXiv:1607.05816.
- **Discrete problem (Eq. 4.1).** min_R F1(R dy) + F2(R^T dx) + eps sum KL(R_ij | K_ij), with
  K = exp(-C/eps).
- **Alg. 1.** a <- proxdiv_F1(K b, eps); b <- proxdiv_F2(K^T a, eps). It returns (a_i K_ij b_j),
  "the primal optimizer". Thm. 4.1: with a consistent stopping criterion it returns an approximate
  minimizer.
- **Table 1.** For F = lambda KL(. | p): proxdiv = (p/s)^{lambda/(lambda + eps)}, with a stabilized
  form using exp(-u/(lambda + eps)).
- **Relevance.** This defines the objective F whose value, or upper bound (D0.4), should be reported.

### D2. Schmitzer, "Stabilized Sparse Scaling Algorithms for Entropy Regularized Transport Problems"
SIAM J. Sci. Comput. (2019), DOI 10.1137/16M1106018 (from search; arXiv comment "to appear in
SISC"), arXiv:1610.06519.
- **Scope.** The framework covers UOT with KL fidelity (Def. 6) and the regularized generic
  problem E(pi) = F_X(P_X pi) + F_Y(P_Y pi) + eps KL(pi | K) (Def. 7).
- **Def. 9 (sparse sub-problems).** c_hat = c on N and +inf elsewhere; K_hat = K on N and 0
  elsewhere. "This corresponds to adding the constraint spt pi subset N to the primal problem." The
  entropic restricted problem is obtained by replacing K with K_hat.
  - **So running the scaling iterations with a zeroed-out kernel solves exactly a well-defined
    restricted problem.**
- **Prop. 10.** E(pi) - J(alpha, beta) = E_hat(pi) - J_hat(alpha, beta)
  + eps sum_{(x,y) not in N} u(x) K(x,y) v(y). The full-problem duality gap equals the restricted
  gap plus the "mass that we have chopped off".
- **Truncation (Eq. 3.8-3.9, Prop. 11).** N = {(x, y) : exp(-[c - alpha - beta]/eps) >= theta}.
  The extra gap is at most ||u~||_inf ||v~||_inf theta rho(X x Y). Experiments use theta = 1e-20.
- **Caveats.** "In general the stabilized iteration scheme with truncation might not converge";
  regular absorption iterations make the oscillations negligible. Also: "For the regularized
  problems the optimal coupling will usually be dense ... due to the diverging derivative of the KL
  divergence at zero."
- **Setting.** Large-grid OT, UOT and barycenter numerics with a tiny theta, so the truncation error
  is negligible. It is NOT aggressive pruning like a top-p mask.
  - Prop. 10 holds for any N. Under a top-p mask the chopped-off term will not be small: it then
    measures how far the mask moves the solution from the full problem.

### D3. Blondel, Seguy, Rolet, "Smooth and Sparse Optimal Transport"
AISTATS 2018 (arXiv comment), arXiv:1710.06276.
- **Squared 2-norm regularization, Omega = (gamma/2) ||.||^2.** It "can output exactly sparse
  transportation plans", via the primal-dual relation t*_ij = (1/gamma) [alpha_i + beta_j - c_ij]_+,
  and is "numerically stable without any particular implementation trick".
- **Relaxed primal (Def. 2, Eq. 13).**
  ROT_Phi(a, b) = min_{T >= 0} <T, C> + 1/2 Phi(T 1, a) + 1/2 Phi(T^T 1, b), where Phi is a smooth
  divergence; they propose Phi = (1/(2 gamma)) ||x - y||^2. Semi-relaxed version: Eq. 14.
  - "the transportation plans will be typically sparse". This is typical behavior, not a guarantee.
  - Unlike Frogner et al. and Chizat et al., "we do not regularize T with an entropic term".
  - Fig. 2: a semi-relaxed primal with KL is also sparse (96% zeros on color transfer).
- **Thm. 1.** gamma L <= OT_Omega - OT <= gamma U (approximation-error bounds). The squared 2-norm
  error is often smaller than the entropic one for the same gamma.
- **Relevance.** A UOT-type (soft-marginal) problem whose optimal plan is sparse by itself, so no
  post-hoc mask is needed and the loss is the ROT objective.

### D4. Chapel, Flamary, Wu, Fevotte, Gasso, "Unbalanced Optimal Transport through Non-negative Penalized Linear Regression"
NeurIPS 2021 (proceedings.neurips.cc page via search), arXiv:2106.04145.
- **Formulation.** UOT (Eq. 2) without an entropic term is a non-negative penalized regression
  (Eq. 3). The cost term acts as a weighted l1 penalty "promoting sparsity". By contrast, entropic
  regularization is "promoting a dense transport plan unlike exact UOT".
- **KL-penalized MM update (Eq. 6).**
  T <- diag((a / T1)^{1/2}) (T * exp(-C/(2 lambda))) diag((b / T^T 1)^{1/2}). It is "remarkably
  similar to the well-known Sinkhorn-Knopp algorithm".
- **l2-penalized MM update (Eq. 7).** It "prunes any coefficient T_ij such that
  a_i + b_j - (1/lambda) C_ij < 0 from the very first iteration, providing a useful certificate on
  the support".
- **Other.** A regularization-path algorithm for l2-penalized UOT (§3.2).
- **Derived caveat.** A KL multiplicative update started from positive entries never reaches an
  exact zero in finitely many steps. The l2 update does give exact zeros.

### D5. Nguyen, Nguyen, Zhou, Nguyen, "On Unbalanced Optimal Transport: Gradient Methods, Sparsity and Approximation Error"
JMLR 24 (2023) (PDF header), arXiv:2202.03618.
- **Abstract only.** It studies KL-relaxed UOT; notes that Sinkhorn UOT outputs are "positively
  dense"; proposes GEM-UOT (gradient extrapolation); and says its squared-l2 UOT dual "fills the
  lack of sparse UOT literature".
- The body was not read: **UNVERIFIED** beyond the abstract.

### D6. Liu, Puigcerver, Blondel, "Sparsity-Constrained Optimal Transport"
ICLR 2023 (arXiv comment), arXiv:2209.15466.
- **Problem (§5, Eq. 8-9).** min_{T in U(a,b), ||t_j||_0 <= k for every column} <T, C>
  + (gamma/2) ||T||^2. It is nonconvex and solved through the dual or semi-dual.
  - The k-sparse projections are exact: proj_{b Delta cap B_k}(s) = [topk(s) - tau 1]_+ (Eq. 12,
    "top-k sparsemax").
- **Guarantees.**
  - The dual and semi-dual coincide (Prop. 3) and lower-bound the nonconvex primal.
  - The recovered plan solves a convex relaxation (biconjugate, Prop. 2), "formally equivalent to
    using squared k-support norm regularization in the primal" (§7).
  - Limit cases: k at least the column support of quadratic OT recovers quadratic OT; k = 1 reduces
    to unregularized OT.
  - "When m < n, it is infeasible to satisfy both the marginal and the 1-sparsity constraints."
- **MoE use (§6.2, App. A.5).** V-MoE token-to-expert matching with per-expert capacity k (Eq. 18,
  cost -softmax(XW)).
  - "we backprop the gradient only through the combining weights Gate_r(x), but not through the OT
    algorithm", following Clark et al. Outputs are combined with softmax(Pi).
  - Table 2, JFT prec@1, TopK / S-BASE / sparsity-constrained: B/32 43.47 / 44.26 / 44.30;
    B/16 48.86 / 49.80 / 50.29.
- **Failure mode (App. A.5).** With mixed-sign costs, the obtained plan "may contain zero at all
  entries corresponding to positive values in the cost matrix", so columns hold "much fewer
  nonzeros than k". They apply softmax to make the costs one-signed.
- **Scope.** Balanced OT only; this paper has no UOT version.

### D7. Xie, Dai, Chen, Dai, Zhao, Zha, Wei, Pfister, "Differentiable Top-k with Optimal Transport" (SOFT top-k)
NeurIPS 2020 (papers.nips.cc page via search; the arXiv title says "Operator"), arXiv:2002.06504.
- **Construction.** Top-k is written as OT of n scores onto {0, 1}, with
  nu = [(n - k)/n, k/n]. The entropic version is Eq. 5.
- **Thm. 1.** Differentiable for eps > 0, with a nonzero Jacobian.
- **Thm. 2.** ||Gamma^eps - Gamma*||_F <= eps (ln n + ln 2) / (n (x_sigma(k+1) - x_sigma(k))). The
  bias is small when the gap between the k-th and (k+1)-th scores is large.
- **Relevance.** A differentiable stand-in for membership, but k is fixed and the plan is dense.

### Which of these keep a sparse plan AND report a proper transport objective?

- **Yes.**
  - D3, quadratic regularization (exact zeros via [.]_+) and the relaxed primal (soft-marginal,
    "typically sparse").
  - D4, exact UOT with l2 or KL penalties (l2 gives exact zeros plus a support certificate).
  - D6, sparsity-constrained OT (exact column cardinality). The objective is a convex-relaxation
    value and a lower bound for the nonconvex primal. Balanced OT only.
  - D2, the restricted-support entropic UOT: the exact optimum of the restricted problem, with
    Prop. 10 giving the gap to the full problem.
- **No.**
  - Plain entropic Sinkhorn or UOT: dense, as D2 and D5 both state.
  - SOFT top-k: dense.
  - S-BASE: a dense plan followed by argmax.
  - MESH (E2): a near-sparse plan that is an exact solution only for the modified cost C'.

---

## E. Slot models with a variable number of slots

### E1. Fan, Bai, Xiao, He, Horn, Fu, Locatello, Zhang, "Adaptive Slot Attention: Object Discovery with Dynamic Slot Number" (AdaSlot)
CVPR 2024 (arXiv comment), arXiv:2406.09196.
- **Objective (Eq. 3-4).** min E_Z L_recon + lambda L_reg, with L_reg = sum_i E[Z_i], the expected
  number of kept slots.
- **Selection.** Mean-field factorization (Eq. 5) with Gumbel-Softmax keep/drop per slot.
- **Decoder.** The masked slot decoder zeroes the dropped alpha masks and renormalizes over the kept
  ones (Eq. 11).
- **Failure mode named.** "without any regularization, the model tends to greedily keep all the
  slots".
- **Relevance.** Membership is made differentiable (Gumbel) and the count is controlled by a penalty
  rather than a threshold. The setting differs (object discovery with reconstruction).

### E2. Zhang, Zhang, Lacoste-Julien, Burghouts, Snoek, "Unlocking Slot Attention by Changing Optimal Transport Costs" (MESH)
ICML 2023 (arXiv comment), arXiv:2301.13197.
- **Method.** Slot-attention cross-attention is replaced by Sinkhorn (SA-SH, Eq. 7). MESH then
  minimizes the entropy of sinkhorn(C') by gradient steps on C' (Eq. 11-12), starting from C plus
  small noise. This gives near-sparse, tie-broken plans that are exact entropic-OT plans for C'
  (not for C).
- **Caveat stated.** If the noise is too high, "the solution can again lose correspondence with the
  actual cost matrix".
- **Relevance.** An alternative to masking: sharpen the plan by changing costs while the output
  stays a transport plan.

---

## F. Precedents for "selection drives the forward pass, the loss uses the pre-selection quantity"

- **Clark et al. 2022, App. B.1 (S-BASE).** The balancing loss is applied to the original policy
  decisions, and "the auxiliary loss is less effective if post-balancing experts were considered".
  This is the closest direct evidence, but it concerns a load-balancing loss, not a transport loss.
- **Liu et al. 2023, App. A.5, and Clark et al.** The OT plan (Sinkhorn or sparsity-constrained)
  only decides dispatch. Combining weights come from softmax(Pi), and there is no backprop through
  OT.
- **Huang et al. 2024.** The entropy loss and the load-balance Q_i are computed on the full P;
  dispatch uses the top-p subset with gate = P_i, not renormalized.
- **Switch (Fedus et al.).** P_i in the auxiliary loss is dense; dispatch is argmax.
- **Zhou et al. 2022, capped expert choice.** The entropic LP plan is used only through TopK
  membership.
- **SwAV: Caron, Misra, Mairal, Goyal, Bojanowski, Joulin, "Unsupervised Learning of Visual Features
  by Contrasting Cluster Assignments", NeurIPS 2020 (arXiv comment), arXiv:2006.09882.** Soft
  Sinkhorn codes Q* are used as targets. "using the discrete codes performs worse than using the
  continuous codes. An explanation is that the rounding needed to obtain discrete codes is a more
  aggressive optimization step than gradient updates" (§3.1; App. C.3, hard vs. soft assignments).
  The setting is online minibatch clustering.
- **Not found.** No source computes a transport ("Wasserstein") loss on a pre-mask OT plan while
  pooling with the masked plan in a slot or patch-pooling model. That separation is supported only
  by the analogies above.

---

## G. Ranked fixes, Problem 1 (signal range; non-monotone kept count)

Each fix is judged on three criteria: (i) literature support in a comparable setting,
(ii) implementation size, (iii) what it does and does not guarantee.

**G1. Normalize the signal (rank 1; smallest change; keeps the "confidence-adaptive" design).**
- **Change.** Use s~ = (1 - q_max)/(1 - 1/M) in [0, 1]. Alternatives with the same endpoints
  (0 at one-hot, 1 at uniform): H(q)/log M, or 1 - (M sum q^2 - 1)/(M - 1).
- **(i) Literature.** Top-b (A8, preprint) uses H/log|V| inside a truncation threshold; p-less_norm
  (A7, ICLR 2026) uses the |V|/(|V| - 1) normalization. Both are LM decoding (|V| ~ 1e5). No MoE or
  slot paper found uses a normalized confidence.
- **(ii) Size.** One line.
- **(iii) Guarantees.**
  - tau spans exactly [tau_min, tau_max], and tau = tau_max iff q is uniform.
  - Under (.4, .8) a uniform row keeps all 4 slots (S_3 = .75 < .8).
  - The count stays monotone under majorization (D0.2).
- **(iii) Not guaranteed.**
  - A monotone count across rows that majorization cannot compare (no rule here guarantees this).
  - Nothing about Problem 2.
  - Every row's tau shifts, so the per-dataset (tau_min, tau_max) need re-tuning: the current
    values were tuned under the compressed range.
- **Note.** The q_max version and the entropy version agree at the endpoints but assign different
  tau to rows that cannot be compared.

**G2. Fixed-tau top-p, with the adaptive term dropped (rank 2; most direct comparable-setting
support).**
- **(i) Literature.** Holtzman (A1). Huang top-p routing, p = .4 (B1), and XMoE, t = .9 (B2), are
  per-token distributions over experts, the closest setting to per-patch distributions over slots.
- **(ii) Size.** One line.
- **(iii) Guarantees.** Top-p already keeps more slots for flatter rows; the count is monotone under
  majorization; the range problem disappears because nothing scales tau.
- **(iii) Not guaranteed / reported failures.**
  - Flat router distributions activate many experts (Huang; fixed there with an entropy loss on P).
  - Capacity overflow and dropped tokens (XMoE).
  - The design loses its confidence-adaptive element, which is the method's named feature.

**G3. Mode-anchored ratio threshold instead of cumulative mass (rank 3).**
- **Change.** Keep k iff q_k >= beta q_max (min-p, A4). Optionally adapt beta with normalized
  entropy (Top-b, A8).
- **(i) Literature.** LM decoding only. The empirical advantage of min-p over top-p is disputed
  (Schaeffer et al.).
- **(ii) Size.** A few lines; replaces the sort and cumulative sum.
- **(iii) Guarantees (derived).**
  - The top slot is always kept.
  - A uniform row keeps all slots for any beta <= 1, so the range problem cannot arise.
  - Count <= 1/(beta q_max), and kept sets are nested in beta for a fixed row.
  - Each slot's decision depends only on q_k/q_max, not on the shape of the rest of the tail.
- **(iii) Not guaranteed.** A monotone count across rows that cannot be compared. Min-p's own
  App. A.4 reports that beta is "more sensitive" than top-p's p.

**G4. Hyperparameter-free threshold: keep k iff q_k >= sum_j q_j^2 (p-less, A7; rank 4).**
- **(i) Literature.** LLM decoding only (ICLR 2026).
- **(ii) Size.** Two lines.
- **(iii) Guarantees.** A non-empty set (stated in the paper). Uniform keeps all and one-hot keeps
  only the top (derived). No range parameter at all.
- **(iii) Not guaranteed.** It drops the per-dataset strength knobs, so no dataset-specific
  sparsity is possible.

(Related: a sparsemax or entmax row map with learned alpha (C1-C3) also computes the threshold
automatically. It is listed under H4, because for Problem 1 alone it needs a temperature:
sparsemax(q) = q.)

---

## H. Ranked fixes, Problem 2 (the masked plan is not a transport solution)

**H1. Compute the loss on the pre-mask UOT plan P*; use the mask only for pooling (rank 1;
smallest change).**
- **Change.** Report or optimize the full objective
  F(P*) = <P*, C> + eps KL(P* | K) + lambda KL(P* 1 | a) + lambda KL(P*^T 1 | b) from D1. At
  minimum, keep <P*, C> but name it "transport cost of the entropic UOT plan", not "Wasserstein".
- **(i) Literature (analogy only, from comparable MoE routing).**
  - Clark et al. App. B.1: the loss is on the pre-redistribution decisions, and post-balancing was
    less effective.
  - Huang et al.: losses are computed on the full P.
  - Switch: dense P_i.
  - Liu et al. / Clark et al., App. A.5: the OT plan is used only for dispatch.
  - SwAV: the soft plan beats the rounded plan.
- **(ii) Size.** Change which tensor enters the loss (a few lines).
- **(iii) Guarantees.** The loss is a property of the actual UOT optimizer, up to Sinkhorn
  convergence. Calling F a "UOT objective" is correct.
- **(iii) Not guaranteed.**
  - Pooled tokens use P_m while the loss uses P*, so the two disagree.
  - The mask's change to the column marginals goes unpenalized.
  - Membership still has no gradient.
  - <P*, C> alone (and F) is still not a Wasserstein distance, because of the entropic term and the
    KL-relaxed marginals.
- **Cheaper variant (reporting only).** Evaluate F(P_m). It is a valid upper bound on the UOT
  optimum (D0.4), but it is not the optimum and not a distance.

**H2. Re-solve the UOT on the kept support (two-pass restricted UOT; rank 2).**
- **Steps.**
  1. Pass 1: compute P* as now.
  2. Choose N with the top-p rule (after G1 or G2), under stop-gradient.
  3. Pass 2: run the same scaling iterations (Chizat Alg. 1) with K_hat = K * 1_N, i.e. cost +inf
     off N.
- **Result.** P_N is exactly zero off N and strictly positive on N. It is the optimizer (up to
  convergence) of the UOT problem with the added constraint spt pi subset N (Schmitzer Def. 9). No
  row renormalization is needed: marginal deviations are paid through the KL terms.
- **Loss and diagnostic.** The loss is the restricted objective E_hat(P_N). The chopped-off mass
  eps sum_{not in N} u K v from Prop. 10 measures how far the mask moves the solution from the full
  problem.
- **(i) Literature.** Exact identity in Schmitzer 2019, built on Chizat 2018. There it is a
  numerical sparsification with a tiny theta, not a learning-time mask, so there is no
  comparable-setting use.
- **(ii) Size.** A second Sinkhorn pass with a masked kernel, about 10-20 lines.
- **(iii) Guarantees.**
  - Pooling and loss use the same plan, and that plan solves a stated optimization problem.
  - The KL-penalized restricted problem is always feasible (every pi >= 0 is feasible).
- **(iii) Not guaranteed.**
  - No gradient to the choice of N.
  - The restricted optimum is >= the unrestricted optimum (a different, constrained problem).
  - It costs an extra Sinkhorn run.
  - Schmitzer's stabilized scheme with truncation "might not converge" without absorption steps,
    in his setting.

**H3. Use a UOT/OT formulation whose optimizer is sparse by itself, with no mask (rank 3;
largest change).**
- **Options.**
  - (a) l2- or KL-penalized UOT without entropy, solved by MM multiplicative updates (Chapel 2021,
    Eq. 6/7). The l2 update gives exact zeros and a support certificate.
  - (b) Blondel 2018's relaxed primal with a squared-2-norm Phi (Def. 2), "typically sparse".
  - (c) Quadratic regularization (Blondel 2018): exact zeros via [alpha + beta - c]_+.
  - (d) A cardinality cap per patch row (Liu 2023, transposed). Balanced OT only, with fixed k.
- **(i) Literature.** (d) is the only option used in a comparable setting (OT routing in V-MoE
  with sparse plans), and it is balanced OT. (a)-(c) are OT/UOT method papers (color transfer,
  domain adaptation).
- **(ii) Size.** Largest: a new solver (MM, L-BFGS, ADAM or FISTA), a new step count, and
  gamma or lambda to tune.
- **(iii) Guarantees.** The plan is the (approximate) optimizer of its own objective and is sparse;
  the loss is that objective. Per-row support adapts automatically ((a)-(c)), with no tau.
- **(iii) Not guaranteed.**
  - Direct control of the per-row count (except (d)).
  - Protection against over-pruning: Liu App. A.5 shows zeros wherever the cost is positive under
    mixed-sign costs, a slot-starvation risk.
  - A UOT version for (d) (none in the source).

**H4. Make selection continuous or differentiable (rank 4; complements H1-H3; does not by itself
restore a transport plan).**
- **Change.** Replace the hard top-p mask plus rescale with one of:
  - a continuous sparse row map: sparsemax or alpha-entmax of log q / T (C1-C3), with alpha
    learnable (C3);
  - ReLU-style gates (ReMoE, B4);
  - straight-through membership (DynMoE sign, B3; AdaSlot Gumbel, E1).
- **(i) Literature.** Attention and MoE (C1-C3, B4) and slots (E1).
- **(ii) Size.** Moderate; needs a temperature.
- **(iii) Guarantees.** Sparsemax and entmax outputs are continuous in the input, so there is no
  jump when a slot leaves (the ReMoE argument against TopK). The gradient reaches the threshold
  (d tau / d z_j = 1/|S|).
- **(iii) Not guaranteed.**
  - The column marginals still change, so the result is not a transport plan.
  - Straight-through gradients are biased (general knowledge; not verified in the sources read
    here).

**My suggested order (judgment, not literature):** G1 + H1 as the minimal fix. Add H2 if pooling
and loss must use the same plan. Consider H3 or H4 only if a redesign is acceptable. Re-tune
(tau_min, tau_max) after G1.

---

## I. UNVERIFIED or not fully read

- Nguyen et al. JMLR 2023 (D5): abstract only; method details UNVERIFIED.
- Schmitzer (D2): SISC volume, issue and pages not verified. The DOI 10.1137/16M1106018 comes from a
  search result; the SIAM page is paywalled.
- Chizat et al. (D1): DOI not opened. 10.1090/mcom/3303 is a search-assistant inference from the AMS
  identifier S0025-5718-2018-03303-8 and is UNVERIFIED. Volume and pages (87, 2563-2609) come from
  the AMS listing as summarized by search.
- Clark et al. PMLR pages, Chapel et al. NeurIPS proceedings, Xie et al. NeurIPS page: confirmed
  only through search-result summaries of the proceedings pages, not by opening them.
- Top-n sigma (A5): no venue on arXiv; venue UNVERIFIED.
- Schaeffer et al. critique (A4): the arXiv record lists no venue. A search snippet points to a
  NeurIPS 2026 poster page, not opened: UNVERIFIED.
- Locally Typical Sampling (A3): TACL volume and year not checked (the arXiv comment says
  "TACL 2022").
- Mirostat (A6): only skimmed.
- arXiv:2512.00789 (entropy-equilibrium sampling): found by search, not read.
- Gradient of the entropic UOT objective w.r.t. C equal to P* (envelope argument) and
  "straight-through is biased": standard results, not checked at a source in this session.
- Sinkhorn-Knopp (1967) support conditions for balanced scaling: not opened and not used in any
  claim above.

## J. Provenance

- PDFs and extracted text: `<session scratchpad>/topp_lit/{pdfs,txt}/` (session-scoped, not kept).
- Synthetic check script: `<session scratchpad>/topp_lit_scripts/check.py`, run with the
  dna_hashing env python. Output is quoted in D0.3 and C1.

---
## Corrections (2026-12-06, after supervision f7 review; the text above is kept as written)
1. **Objective formula (D0.4, H1).** "F(P) = <P,C> + eps KL(P|K) + marginal KL" with K = exp(-C/eps) double-counts the transport cost.
   Source-compatible convention (Pham et al. ICML 2020, Eq. 1-3; direct expansion of KL):
   E(P) = <P,C> + eps * sum_ij P_ij (log P_ij - 1) + lambda_a KL(P1 || a) + lambda_b KL(P^T 1 || b), with generalized
   KL(x||y) = sum [x log(x/y) - x + y]. Equivalently E(P) = eps KL(P||K) + marginal penalties - eps * sum K; the last term is constant in P
   for a fixed C but depends on a learned C, so dropping it changes training gradients. Any implementation must use the actual kernel
   cost and the actual marginal / free-column conventions of the solver.
2. **Bound wording.** For any feasible (nonnegative) masked plan, E(P_mask) >= inf E. It need not be >= E(P_20) of the finite-iteration
   dense plan, it is not a certified gap and not an exact optimum. The current scalar sum(P_mask * C) is a "masked routing alignment
   cost": neither the full E nor a Wasserstein metric; it can still be a valid heuristic learning loss.
3. **H1 is two different interventions.** Moving only <P,C> to the pre-mask plan, and replacing the scalar by the full E, must be chosen
   explicitly. The raw plan should be saved immediately after the solver (per supervision, the existing "premask" variable can be after
   earlier optional masks; to be verified at source before any implementation). With finite iterations keep the declared
   differentiation path; exact-solution envelope gradients do not apply to an unconverged plan.
4. **H2 hazards.** A column with no selected edge gives log K = -inf -> log v = +inf -> NaN in the current solver; inactive support needs
   explicit handling with its zero-column marginal penalty. Restricted and unrestricted Gibbs-KL formulas have different support
   constants; compare in the common explicit E. Schmitzer Def. 9 / Prop. 10 gives a primal-dual gap identity including a
   discarded-kernel term, not the exact optimum difference; finite-iteration residuals still matter.
5. **"Need re-tuning" (G1) withdrawn as unconditional.** s_norm = s / .75 with tau_max_eff = tau_min + .75 (tau_max - tau_min) reproduces
   the old tau in exact arithmetic (a behavior-preserving reparameterization; floating-point order can differ at a membership boundary,
   so no bitwise claim without a check). s_norm with the old numeric .95 / .8 endpoints raises tau (same or more kept slots per fixed row):
   a real model change (a full-range hypothesis that may freeze the old endpoints prospectively), not a rescaling fix. No re-tuning is
   logically mandatory.
6. **Scope of the literature.** Holtzman et al. (fixed retained-mass threshold) and Huang et al. ACL 2024 (fixed threshold, distribution-
   dependent expert count; gates not renormalized like our row-mass restoration) support the mechanism / analogy, not the normalized-
   q_max rule or a semantic calibration. Call s "routing concentration". Sparse-objective formulations (e.g. Blondel et al.) are another
   formulation, not a reason to reopen the rejected SOT branch.
