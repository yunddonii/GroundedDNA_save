# Top-p fix design (2026-12-07; for supervision review before any source change or run)

User order 2026-12-07 item 4: "top-p는 정확히 '의도대로 동작하도록' 고치는 것이 맞아." Technical description of the current mask:
MODI 2026-12-07 entry (#1 range, #2 ordering, #3 masked plan). Nothing below is implemented or run.

## 1. The intent, written as checkable properties
Sources: code comment models/semantic_router.py 474-477 ("Confident / low-entropy patches get a lower threshold (sparser routing);
ambiguous / high-entropy patches keep more parts"); PROJECT_LOG 05-26 v81a ("soft sparsity curriculum"); user 12-06 ("확신할수록 더 적은
slot에 patch가 할당되는 것").
- **S1 range.** A fully concentrated (one-hot) row gets tau_min and keeps 1 slot; a uniform row gets tau_max; every tau in the declared
  window is reachable.
- **S2 order.** If patch a is at least as concentrated as patch b, then k_a <= k_b.
  - S2-partial: "at least as concentrated" = a majorizes b (S^a_k >= S^b_k for every k).
  - S2-total: "at least as concentrated" = c(a) >= c(b) for one declared scalar c (entropy or q_max), for every pair.
- **S3 mass.** The kept set is always the k largest slots of the row (true today).
- (#3, plan/loss consistency, is a separate property; see section 5.)

## 2. Current rule vs the properties
| property | current (signal 1 - q_max) |
|---|---|
| S1 | fails: tau <= tau_min + .75 (tau_max - tau_min); NUS can never keep 4 slots |
| S2-partial | holds (proved) |
| S2-total | fails for some incomparable pairs (example in MODI); frequency on real patches unknown |
| S3 | holds |

## 3. Candidates
| id | rule | S1 | S2-partial | S2-total | source change | history |
|---|---|---|---|---|---|---|
| T1-H | same top-p, signal = H(q) / log M (existing flag `--routing_adaptive_topp_entropy`) | yes | yes (entropy is Schur-concave) | no (incomparable pairs) | none | v83a (05-26, old Flickr recipe, window .5/.9): mAP -.026, unique -.06 vs v81a, discarded; one run, old recipe |
| T1-q | same top-p, signal = (1 - q_max) / (1 - 1/M) | yes | yes (q_max Schur-convex) | no | 1 default-off flag | none |
| T2 | kept count set by concentration: k = clamp(round(exp(H)), 1, M) (effective number of slots), keep the top-k | yes in k (1 at one-hot, M at uniform) | yes | **yes for c = entropy, by construction** | 1 default-off option | the existing `--routing_perplexity_topk` (v84a) uses ceil(M^{H/log M}) = ceil(exp(H)), so k = 1 only at an exact one-hot; no recorded v84a result found (PROJECT_LOG, REPORT_2026-05-26, result/) |
- T1 keeps the per-dataset window (tau_min, tau_max) as declared; the window then becomes fully used (more slots for ambiguous patches;
  NUS can keep 4). T2 has no window: the per-dataset sparsity knobs disappear (a different sparsity level, not a re-parameterization).
- Behaviour-preserving re-parameterization (normalized signal with tau_max_eff) is NOT a fix: it keeps the truncated behaviour.
- Exactness: only T2 satisfies S2-total. T1-H / T1-q satisfy S1 + S2-partial; their S2-total violations must be measured (TP0).

## 4. Proposed sequence (one change at a time; each step reported before the next)
1. **TP0 (training-free, CPU).** On CURRENT-BU0 checkpoints (s42-44, P and L, 3 datasets), opt-train batches (stageWD, 8 x 64), the
   caption-routed and the deployment (student) pre-mask plans: per patch, the kept count under current / T1-H / T1-q / T2; report
   k histograms, reachable-tau coverage, mean k, and the order-violation rate over all patch pairs of a batch (pairs with c_a > c_b and
   k_a > k_b, for c = entropy and c = q_max), as k / N pairs. Static rule check on fixed plans (training would change the plans).
2. **Choice** of the rule by the user (TP0 + the S1/S2 table). My recommendation before TP0: T1-H if its S2-total violation rate is
   negligible (pre-fixed mark, e.g. <= .001 of comparable-by-c pairs), else T2.
3. **Implementation** (only for T1-q / T2): default-off flag, G1 bit-identity of BU0 with the flag off, focused tests (S1 endpoints,
   S2 on random rows, S3), mutants, a one-cell smoke.
4. **Training arm** on BU0 (+ the fix only): 3 datasets x s42-44, stop 59, P and L read, D1-D4 vs BU0 (LRM/QR rule), reported with mean
   kept slots, per-slot patch share, plan_distill target change (the student learns the masked plan: plan_distill_target postmask) and
   deployment kept counts. The window rule for T1 is fixed now: keep the declared (tau_min, tau_max); no re-tuning.

## 5. #3 (masked plan vs UOT objective)
Documented (MODI 2026-12-07); paper wording "masked routing alignment cost". A fix arm (loss on the pre-mask plan, or the full UOT
objective E) is a separate decision after the top-p fix, not combined with it.

## 6. Questions for supervision
(i) Is the S1-S3 formalization the right reading of "exactly as intended", and should "exact" mean S2-total (only T2) or S2-partial?
(ii) Is TP0 (rules on fixed BU0 plans, pairwise violation counts) the right pre-check, and the .001 mark acceptable as a triage mark?
(iii) T1 window rule (keep declared endpoints) vs another pre-specified rule.

---
## Contract draft v1 (2026-12-07, after supervision 78; supersedes the recommendation in section 4 step 2; nothing implemented)
Naming: option A is an **adaptive top-k** (count set by concentration), not top-p. Neither signal is a calibrated semantic confidence.
Default mode (current rule) stays bit-identical when the new option is off. Mask changes and pre-mask / full-UOT loss changes (#3) are
never combined under one delta.

**Common row handling (both options), per patch row P_n over M = 4 local slots.**
- Non-finite entry in P_n → raise (no silent repair). Row mass r_n = sum P_n; if r_n <= 1e-12 (zero mass / clamp active) the row is left
  unchanged and counted as "zero-mass" in diagnostics. Otherwise q_n = P_n / r_n.
- Concentration scalar: s_n = H(q_n) / log M in [0, 1] (0 log 0 = 0; the existing clamp 1e-12 kept). Entropy is the recommended scalar
  (whole distribution, Schur-concave, existing flag); q_max is the alternative and is the user's choice. The two can order rows
  oppositely, e.g. (.45, .45, .05, .05) vs (.5, 1/6, 1/6, 1/6).
- Selection: the k largest q_nm; ties broken by the lower slot index (stable sort), deterministic.
- Row mass preserved: P_n ← (P_n ⊙ keep_n) · r_n / sum_kept P_n, with the undetached r_n (as now; dropped entries keep their gradient
  path through r_n, only the Boolean keep has none).

**Option A — exact order (adaptive top-k).** k_n = g(s_n) = clamp(floor(exp(s_n log M) + .5), 1, M) = round-half-up of the
perplexity exp(H). Argument: g is non-decreasing in s, so for EVERY pair, H(a) <= H(b) ⇒ k_a <= k_b; majorization ⇒ H(a) <= H(b)
(Schur-concavity) ⇒ the partial-order property too. Boundaries: one-hot → k = 1; uniform → k = 4; k = 1 exactly when H < ln 1.5 =
.405 nats (a non-empty interval, e.g. (.9, .05, .05, 0) H .394 → 1); k = 4 when H >= ln 3.5 = 1.253. No per-dataset window: the
sparsity level changes (Dirichlet test rows: mean k 2.14 vs the current COCO rule 1.63 at alpha .3; 3.02 vs 2.37 at alpha 1).
**Option B — keep top-p coverage, full range.** k_n = min{k : S_k(q_n) >= tau_n}, tau_n = tau_min + s_n (tau_max − tau_min), declared
windows unchanged (COCO / Flickr .6 / .95, NUS .4 / .8). Uniform → tau_max > .75 = S_3 → k = 4 in all three datasets; one-hot → 1;
rows with q_max >= tau(s) keep 1 (non-empty). Ordering holds for majorization-comparable rows only: on synthetic Dirichlet rows
(not real plans; 200,000 random pairs each) .5–1.6 % of entropy-ordered pairs are reversed (current rule 1.0–2.8 %; normalizing 1 − q_max
alone, as supervision noted, does not remove the counterexample: (.45,.45,.05,.05) → 2 vs (.5,1/6,1/6,1/6) → 3 slots under COCO B-q).

**Boundary table (kept slots; COCO window / NUS window).**
| row | H | exp(H) | A | current q (COCO / NUS) | B with entropy (COCO / NUS) |
|---|---|---|---|---|---|
| one-hot | 0 | 1.00 | 1 | 1 / 1 | 1 / 1 |
| (.9, .05, .05, 0) | .394 | 1.48 | 1 | 1 / 1 | 1 / 1 |
| (.8, .2, 0, 0) | .500 | 1.65 | 2 | 1 / 1 | 1 / 1 |
| (.7, .1, .1, .1) | .940 | 2.56 | 3 | 2 / 1 | 3 / 1 |
| (.45, .45, .05, .05) | 1.018 | 2.77 | 3 | 2 / 2 | 2 / 2 |
| (.5, 1/6, 1/6, 1/6) | 1.242 | 3.46 | 3 | 3 / 2 | 4 / 3 |
| (.4, .3, .2, .1) | 1.280 | 3.60 | 4 | 3 / 2 | 4 / 3 |
| uniform | 1.386 | 4.00 | 4 | 4 / 3 | 4 / 4 |

**User clarification needed (the meaning of "exactly as intended"):** A = "a more concentrated patch never keeps more slots than a less
concentrated one, for every pair" (exact; becomes adaptive top-k; sparsity level changes) vs B = "keep the mass-coverage top-p and only
fix the range" (top-p kept; no all-pair guarantee). And the scalar: entropy (recommended) or q_max. Next after the choice: TP0 on real
BU0 plans (k histogram, mean k, zero-mass rows, pairwise reversals as k / N) → default-off implementation + G1 + focused tests (the
boundary rows above, random-row monotonicity, row-mass preservation) + one smoke → one BU0 + fix arm (3 datasets x 3 seeds, P / L).

---
## Corrections after supervision ca (2026-12-07 15:4x KST; GroundedDNA/result/research_supervision_20261113/ED0_runner_topp_design_review_20261207.json)
1. Name option A **entropy-adaptive top-k**; declared concentration scalar c = 1 − H/log M (larger c = more concentrated). It is the
   sufficient candidate among the three listed (T1-H, T1-q, T2), not the only possible rule. It changes the routing model and the
   sparsity budget; it is not a re-parameterization and not a shown improvement. Its endpoints are stated as counts (one-hot → 1,
   uniform → M); the table's "S1 yes in k" means exactly that, not that T2 traverses a tau window.
2. Rounding frozen as in contract v1: k = clamp(floor(exp(H) + .5), 1, M); ties of equal slot masses → lower slot index. Monotone in
   c because exp, floor and clamp are non-decreasing; it is not simultaneously monotone in q_max (entropy and q_max can disagree).
3. Withdrawn: section 4 step 2's "<= .001 observed violations → T1-H". No finite sample or tolerance proves an all-pair property; the
   rule would substitute an approximate behaviour for the requested exact one. T1-H / T1-q stay available only under the different,
   explicitly stated contract (mass coverage, majorization ordering only). Keeping T1's declared endpoints is a clear prospective rule,
   but it widens the reachable thresholds and is a real model intervention.
4. TP0 is optional (sparsity and teacher-vs-deployment description), not a prerequisite for T2 and not an authorized 18-state forward
   campaign. Direction fix for section 4 step 1: with raw entropy, a violation is H_a < H_b and k_a > k_b (equivalently c_a > c_b and
   k_a > k_b); strict / tied / excluded pairs and denominators must be defined; counts by sorting and cumulative counts over k = 1..4,
   not an all-pairs matrix; identical captured plans for every rule; caption-routed and caption-free deployment paths reported
   separately (deployment replaces the anchors but calls the same router with the adaptive-mask kwargs; that is not the student
   pre-mask distillation call).
5. Next, only if the user accepts the exact scalar-order reading: an isolated, default-off T2 implementation with the analytical argument
   and focused boundary / tie / default-off checks. No TP0, broad mutant campaign, loss-objective change, nine-run arm or paper table is
   started automatically; the training / apply scope is not fixed yet.
6. Recheck of the synthetic numbers (topp_sim.py, Dirichlet rows, 200,000 random pairs with distinct H, new seed): A mean k 2.13 / 3.01
   (alpha .3 / 1), 0 reversals; current COCO 1.62 / 2.36 with 1.65 % / 1.11 % reversed, NUS 1.30 / 1.77 with 2.78 % / 2.34 %; B-H COCO
   .53 % / 1.25 %, NUS 1.52 % / 1.02 %. Consistent with contract v1 (sampling noise only). Synthetic rows, not real plans.

**Wording corrections (supervision 8e, 2026-12-07 16:0x KST; no rerun).** (i) Correction item 2 above, exact direction: k = clamp(floor(exp(H)
+ .5), 1, M) is non-decreasing in the entropy H, hence non-increasing in c = 1 − H/log M. The proof covers finite, non-negative rows whose
mass is above the declared cutoff (1e-12); zero / tiny-mass rows are left unchanged and are outside the ordering claim. (ii) topp_sim.py
keeps slots while S < tau − 1e-12, so its numbers are illustrative and do not claim exact boundary parity with the production mask.
(iii) Section 4 (old sequence, TP0 definitions and the .001 rule) is superseded by contract v1 and the corrections above.
