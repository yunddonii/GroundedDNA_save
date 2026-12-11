# Amendment 1 to PROPOSAL_TOPP_WINDOW_20261211.md (supervision verification, 2026-12-11 00:40 KST)

The proposal file stays byte-identical (sha 2282f042). This amendment records the supervision's verification and replaces the
wording listed below. No number, rule output or recommended window changes.

## Verification received

- `result/research_supervision_20261113/TW_window_proposal_numeric_review_20261211.json`: **PASS**. All four source hashes and both
  producer hashes match; 2,750 independent scalar checks, 0 mismatches; all five rule booleans for the six dataset × endpoint cells,
  the recommendation, the proposed windows and the four sensitivity variants recomputed and equal. Two minor qualifiers (Q1, Q2 below).
- `.../TW_window_proposal_scope_interpretation_review_20261211.json`: "support conservative incumbent window recommendation with
  material scope wording corrections and v2.2 coverage limits". No new execution authorised; CURRENT-BU0 unchanged; no optimum.

## Replacements (the original sentences are withdrawn)

1. **Sparsity (TW-PROP-SPARSITY-RELATIVE, §1 and §5).** Withdrawn: "the mask's stated purpose (fewer slots per patch) is met only by the
   TW window". Replacement: both windows implement confidence-adaptive sparsification (rho(q1, k) < 0 in 18/18 cells per arm and route;
   mean slots per patch < 4 everywhere; under the current NUS window no patch keeps all four slots). The TW window adds further
   sparsity relative to the current window in every observed cell; in these runs that stronger sparsity traded off against per-axis
   semantic reading.
2. **Asymmetric rule (TW-PROP-ASYMMETRIC-RULE, §0, §2, §4).** R1–R5 is an exploratory, post hoc, asymmetric replacement policy: TW must
   pass every condition at both endpoints, the current window is kept by default. Axis-agnostic implementation is consistency, not an
   outcome-blind choice. Correct reading of §4: among the two tested settings, the current window is retained under this conservative
   replacement policy. It is not proof that the current window fits the whole contribution better, not an optimum, not an adoption.
3. **What each condition does and does not show (TW-PROP-RULE-NAMES, §2).** R1 checks TW's own − other > 0 (own-slot AP minus the
   MEAN of the other three local slots); it does not test preservation relative to the current window or superiority over every other
   slot. R2 passing (fewer than 2 downward intervals) is not a non-inferiority or no-harm proof. R3 detects only the conjunction
   "precision falls AND U1 rises"; passing it does not rule out harm in one component. E1, whole-DNA (A-layer) AP and graded retrieval
   are reported but are not gates, although E1 is central to the sharing claim; their trade-offs are in `out/TOPP_WINDOW_EVIDENCE_20261211.md`
   and stay next to the recommendation.
4. **Strength labels (TW-PROP-STRENGTH-CONDITIONAL, §4).** "clear / weak" are rule-conditional descriptions, not confidence levels
   (pair metrics have no intervals, AP intervals are uncorrected, n = 3 seeds, P and L are correlated endpoints of the same runs; the
   sensitivity variants are not exhaustive). Replacement labels: COCO — repeated object-axis own-AP decrease under TW at both endpoints;
   Flickr — consistent scene precision-down / U1-up point estimates under TW at both endpoints, on a partial label coverage; NUS —
   rule-sensitive (flips to TW if R3 and R5 are both dropped).
5. **Q1 (numeric review, §4 NUS).** "at P there is no gain (R5)" → "at P no gain meets R5". Gains below the threshold exist: NUS P scene
   has one positive interval (s43), and each NUS axis has one seed with precision up and U1 down.
6. **Q2 (numeric review, §3).** "The TW gain sits on one axis per dataset and the loss on another" → the trade-offs are mixed across axes
   and metrics. Besides the AP gains already named, COCO action at P has precision up and U1 down in 3/3 seeds, and NUS object at L in
   2/3 seeds.
7. **Flickr construct and coverage (SR22-ADMIN-CONSTRUCT-SEPARATION, §0 and §5).** Lifting the provisional label (user decision) does not
   validate the semantic groups or widen annotation coverage; the 12-01 check confirmed column names and order only. Flickr evidence is
   conditional on the measured label subsets (condition 4 labels, scene 5 labels). Withdrawn: "Flickr numbers are therefore less
   precise than COCO's" — high chance AP and large judged-exclusion alone do not establish that; query count, chance AP and
   judged-exclusion stay as mandatory context.
