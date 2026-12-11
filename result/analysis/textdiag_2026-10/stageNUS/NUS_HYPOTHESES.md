# Why CURRENT is not 1st-2nd on NUS-WIDE among binary / DNA baselines — hypotheses and diagnostics (v1, 2026-12-03; for review; nothing run)

Origin: user order 2026-12-03 ~03:2x KST, verbatim: "1. supervised model은 제외. 2. NUS에서 CURRENT 모델이 binary/DNA baseline들에서 1-2등을
차지하지 못하는 이유를 분석해보자. 이는 감사 에이전트와 가설을 세우고 진단을 해서, 해결할 수 있는 방법을 제시해줘."
Supervised Koike rows are excluded from now on.

## 0. Observation (validation, seed 42, final GF code, tie-aware AP@R, R 5000; stageNDB / native results)
CURRENT .523 (CPD .528). Binary reruns: OH .560, CIMON .556, MLS3RDUH .551, BiHalf .522, CroVCA .512, GreedyHash .503, CIBHash .488, SDC .453,
HHCH .365. Trained as 15 x 4: CroVCA .584, CIMON .568, BiHalf .556, OH .556, CIBHash .532, MLS3RDUH .530. Native DNA (U0-FD): PRIMO-15 .542,
DNA24-15 .525. So CURRENT is about 7th-10th of the unsupervised set on this measure. On the OFFICIAL test with the legacy mAP@5000 and
binary-packed baselines it was 1st (.8065 vs OH .8049): metric and population differ, so both views are kept.

## 1. Hypotheses and the diagnostic for each (CPU, stored codes; no training)
| id | hypothesis | diagnostic | stored inputs |
|---|---|---|---|
| H1 | metric: CURRENT has more exact ties (P(d10 = 0) .23 vs CIMON .11, OH .16, CroVCA-B2 .09); tie-aware AP penalises ties that the legacy / stable-sort mAP does not, so the rank depends on tie handling | D1: legacy (stable-sort, selection-style) AND tie-aware mAP@R for CURRENT, CPD and every NUS baseline on the same validation population; rank under each | stageSR codes, NDB / native GF codes |
| H2 | training length: NUS stops at e009; an earlier record showed NUS retrieval falling from e004 to e009 while slot specificity rose | D2: CUR-B NUS e004 / e009 / e059, seeds 42-44: both mAP variants | stageT2CT/score/out/codes/nus/{e004,e009,e059}/CURB_nus_s4*.npz |
| H3 | axis mismatch: NUS labels are mostly scene / stuff (sky, clouds, water, lake, grass, ocean ...), while one NUS slot is "action" (no verb in .22, "standing" .21 of captions): a slot spent on little retrieval-relevant content | D3: per-concept AP (21 NUS concepts) CURRENT vs the top unsupervised baselines; D4: codon-drop ablation (remove one slot's 3 nt, retrieve on 12 nt) for CURRENT, each slot | CURRENT codes (slot structure), labels |
| H4 | code coarseness from slot co-variation (distinct codes .55; whole-tuple duplicates) | D5: tie purity and label-disjoint ties (paired-label-valid) per method; the share of AP lost inside tie groups (tie-aware minus best-case order) | same codes |
| H5 | bio projection: RAW -> GF costs more for CURRENT than for baselines on NUS | D6: RAW vs GF mAP for CURRENT (stored RAW if present) and for NDB arms (RAW stored) | stageSR / NDB raw files |
| H6 | seed: s42 may be a low CURRENT seed on NUS | D7: CURRENT s43 / s44 (and CPD s43 / s44) under the same metric | stageSR attempt-2 / TCX codes |

## 2. Possible remedies (only after the diagnostics; none is run here)
- H1 -> report both metrics and reduce harmful ties (CGR design; RO / TSOT arms are already running and will be scored on NUS too).
- H2 -> a pre-registered NUS endpoint / horizon choice on validation only (no test-based choice).
- H3 -> a NUS axis set with more scene / stuff content (e.g. the NUS-A alternative: sky / ground-water-vegetation / place) — this conflicts with
  the user's decision to keep the v6 prompts, so it would only be proposed with strong diagnostic support and a new user decision.
- H4 -> slot-coupling arms (RO running; CGR design).
- H5 -> projection-aware training (not designed yet).
- H6 -> report seed spread; no claim from one seed.

## Amendment 1 (supervision groundeddna-68, 2026-12-03; written before any diagnostic metric is computed)
- Roster (frozen before computing; supervised Koike excluded prospectively, historical files untouched): CURRENT s42 / s43 / s44 (stageSR attempt-2
  final codes), CPD s42 / s43 / s44 (CPD s42 attempt-2; TCX BASE e009 s43 / s44), CUR-B e004 / e009 / e059 s42-44 (T2CT scoring codes), and three
  SEPARATE comparator panels on NUS: B2 = NDB binary rerun (9 methods), Q4 = NDB 15 x 4 (9 methods), native U0-FD = DNA24-15, PRIMO-15 (predictor
  length-transfer, main-ineligible). Each row states method / variant, seed (42), endpoint / selection rule, cache / protocol and projection. Ranks
  are reported per panel (no pooled rank, no retrospective best-variant pick); section 0's "about 7th-10th" is withdrawn (eleven comparator rows sit
  above CURRENT when the panels are pooled).
- Population and evaluator: identical query / gallery IDs and row order (1050 / 9450), relevance = any shared label, AP-valid queries, R 5000, the
  implementation's exact AP denominator and truncation, wherever a difference is attributed to one factor. No official-test file is reopened.
- D1: tie-aware AP (expectation over tie orders) vs stable-sort AP on the same stored GF codes and population = "tie-handling sensitivity"
  (stable sorting can be optimistic or pessimistic by gallery order); excess ties alone are not inferred to cause the gap.
- D2 / D7: identities checked from metadata before use (CUR-B e009 vs CURRENT, CPD vs TCX BASE); every available endpoint and seed reported, P
  (e009) and e059 distinguished; missing codes recorded, never re-extracted; no endpoint adoption; CURRENT seed spread vs baseline seed 42 does not
  control baseline seed variability; query bootstrap is not training-seed uncertainty.
- D3: per-concept attribution = AP with the original any-shared-label relevance, stratified by queries containing each concept; for all 21
  concepts report query / gallery support and prevalence, AP-valid query count and multilabel overlap (groups are not independent). A
  single-concept relevance task, if computed, is labelled separately.
- D4: distance mask on the existing final GF 15-nt code: omit one fixed 3-nt slot from the Hamming distance, all five omissions, unchanged
  relevance / tie rules, no reprojection to a 12-nt constrained code; a gain = an adverse contribution under this intervention only.
- D5: label-oracle opportunity gap = best-case-within-ties AP minus tie-expected AP (fixed distance groups, reorder only inside them), exact d = 0
  groups reported separately from other distance ties; purity / label-disjointness with eligibility and coverage denominators; not attainable
  deployment gain; labels never used for deployed reranking; whole-tuple duplicates do not by themselves establish slot co-variation as the cause.
- D6: RAW vs GF paired delta from the same checkpoint, rows, nucleotide Hamming and tie-aware evaluator; CURRENT RAW is unavailable unless stored
  (no substitute); codeword / raw-codon / final-DNA kept distinct.
- Reporting: findings as support for / against each hypothesis; remedies conditional. CURRENT's natural-language interpretability is the primary
  objective and NUS label retrieval a utility check: a label-informed axis redesign is not justified by rank alone; the v6 prompt decision stands;
  no training arm, prompt revision, endpoint adoption or CGR run is authorised by this pass.
