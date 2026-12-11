# Stage TW — Addendum 1 to the report wording (2026-12-10)

Source of the corrections: supervision review `TW_final_SR_supervision_20261210.json` (sha256 6e67ee71…, 22:26 KST), report-only findings.
Nothing was re-run or regenerated. Frozen sources, PINS_TW (ec239b79), result tables and their numbers are unchanged. The corrected text is the
MODI entry "2026-12-10 … stage TW arm BU0TW" and the Korean user report sent after the chain ended; the original MODI wording stays in place with a
correction paragraph appended.

Order kept: intent → expected direction met → dataset / endpoint / seed → guards. Conclusion: **the allocation-sparsity intent was met;
retrieval and semantic-interpretability effects are condition-dependent trade-offs.**

1. **TW-MODI-RANK-ASSOCIATION.** Replace "Confidence ordering (higher q1 → fewer slots) holds in both arms" (and "confidence-based
   allocation is preserved" in the Reading paragraph) with: *a negative rank association between q1 and the retained slot count was
   observed in both arms (ρ(q1, k) < 0, 3/3 seeds, every dataset × endpoint × route).* It does not establish a strict ordering across all
   rows, and it is not evidence of semantic correctness or calibration.

2. **TW-MODI-BIN-COMPARISON.** Replace "At equal q1, BU0TW keeps fewer slots" with: *within the same pre-fixed q1 bins, the average
   retained count is lower for BU0TW in the cited examples* (COCO D, bin [.60, .70): 2.00 → 1.00; bin [0, .30): 3.97 → 3.00). These are
   different trained models and different bin populations; not exact-q1 matched rows and not a same-plan causal comparison.

3. **TW-MODI-OBJECT-E1-ENDPOINT.** Replace "object precision −.038 (P) / −.044 (L) with E1 ≈ flat" with endpoint-specific values for the
   COCO object slot (slot1 / O, exact own-slot codon share, point values from integer counts):
   - P (e044): E1 Δ +.0012 (seed signs − + +); exact precision Δ −.0380 (+ − −).
   - L (e059): E1 Δ −.0084, **negative in 3/3 seeds**; exact precision Δ −.0443 (− − +).

Related readings stated with their limits (no new computation): NUS scene at L has own-slot AP up in 3/3 seeds (▲▲▲) while its exact-share
precision falls (.8476 → .8247), so it is not a uniform gain in meaning sharing. The 42/42 above-chance and 39/42 own − other > 0 counts are
the same absolute properties in both arms, not an improvement rate of TW. BIOG uniqueness rises in 6/6 dataset × endpoint means, but COCO L
label-disjoint collision rises (1.117 → 1.327 ×1e-4); uniqueness is not used as interpretability evidence. Flickr stays provisional.
