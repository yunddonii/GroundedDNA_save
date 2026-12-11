# NUS diagnostic — reporting addendum (supervision groundeddna-82 and -fe, 2026-12-03). The frozen JSON (0312d326), Markdown report, input manifest
# (7df1430e) and decision rules are unchanged; no rerun.

1. H6 stays MIXED (frozen rule). Separately labelled description: s42 is not the lowest CURRENT seed; the 3-seed mean differs from s42 by
   +0.0000944; ranks across seeds are B2 4/4/5, Q4 7/7/7, U0-FD 3/2/3 (not "unchanged"). The observed CURRENT seed spread does not explain the gap to
   OH-B2 / CroVCA-Q4; baseline seed variation is unmeasured; seed effects are not excluded altogether.
2. H2 supports an endpoint ASSOCIATION among the three inspected endpoints (e004 best in all three seeds), not a global peak or a loss-conflict
   mechanism. Means: e004 .537891, e009 .523075, e059 .499655. The earlier ".547" was seed 43 at e004 (not s42, not the mean). Exact-tie incidence
   also generally falls toward e059, so fewer collisions alone is not an adequate improvement criterion. No endpoint is adopted.
3. H1 rejects only the stable-sort vs tie-expectation explanation on this population: CURRENT .5230 (matched-denominator tie AP) vs .5231 (matched
   stable AP), but .6929 under the legacy hits-in-top-R normalisation, which also changes the Q4 / native panel ranks. The columns stay separate;
   the larger legacy difference is not attributed to tie handling, and validation values are not mixed with historical official-test results.
4. H3: "against" applies only to the predeclared slot-3-removal hypothesis (omitting slot 3 from the distance hurts all three seeds). All five masks
   hurting CURRENT does not show that the axes are optimal, that each slot holds its intended semantics, or that reallocating the fixed 15-nt
   capacity would fail. "Not a tie or single-slot artifact" is withdrawn. No axis / prompt change follows.
5. D3 names: the script hard-codes the 21 names (alphabetical NUS-21 order) and checks only that sky is the most prevalent column. Existing
   record: MODI 2026-10-13 dataset analysis and its memory note state "NUS-WIDE: 21 columns, alphabetical, confirmed", but the verification
   scripts lived in session scratch and are not retained, and no concept-list file exists under dataset/NUSWIDE/. So the strata are reported by
   column index and the NAMES ARE PROVISIONAL. Strata overlap (multilabel): a lower AP in a "beach"-query stratum is not an isolated beach-decoding
   failure; the top-3 comparison is a descriptive selection within the same validation panel.
6. H4 stays MIXED. Label-disjoint d = 0 pairs per query: CURRENT 1.03 vs CIMON-B2 .36 and OH-B2 .44 (the named comparison), but MLS3RDUH-B2 6.68,
   CroVCA-Q4 1.49, OH-Q4 2.83 among leading rows. Purity is a label-overlap proxy, not semantic equivalence. The d = 0 oracle opportunity (.000489 for
   CURRENT) bounds only within-fixed-tie label-oracle reranking, not the effect of learning a new code, and does not show exact collisions harmless.
7. H5: an observed projection cost, not the sole reason: CURRENT -.010159 AP (1.016 points) vs the 20-row baseline median -.005918 (0.592 points),
   about 1.72x (not "twice"); CURRENT RAW .5331 already trails OH-B2 RAW .5719 and CroVCA-Q4 RAW .5936; paired checkpoint / row identity; RAW
   missing for s43 / s44 and CUR-B.
8. Controls: gating 101/101; reported orientation controls 34/35 (Q4 GreedyHash RAW legacy differs from its selection scalar by -4.98915e-5,
   cause unresolved; does not affect the stored-code GF comparisons). Frozen manifest with startup checks; current declared source / document hashes
   match — not continuous immutability evidence.
9. D3 and D6 are different measurements: D3's named strata use FINAL GF codes; D6's RAW comparison is an overall mean. Correct statement: "CURRENT is
   lower in many GF query-label strata; an overall retrieval gap also remains before projection (s42 RAW)." No RAW per-concept deficit is claimed.
