# Tier A design, revision 2 (2026-11-13) — unordered object pairs

Revises TIERA_DESIGN_20261113.md (31d56556, kept unchanged) after the supervision audit `audit_rigid_u2_tiera_20261113.txt` (b95be1f6).
Design plus a synthetic scorer; no data access, no model forward, no head fitting is authorised by this file.

## 1. Scope
- Unordered object PAIRS only: "a photo with an {A} and a {B}". Triples are out: a score that puts the best two of three objects in the
  two object slots is best-2-of-3, not AND (6 ordered placements, and the third object is never required). The scorer refuses triples
  and keeps the counterexample as a test.
- What it measures: unordered object-set retrieval from the final DNA. It does not test primary / other role binding, action or scene,
  same element → same codon, or unseen-combination generalisation in general (retrieval alone cannot establish compositionality; ARO,
  ICLR 2023). The per-axis final-codon readings of the model designs stay separate.

## 2. Ground truth and DB
- COCO setting1 human category labels; relevance = both labels present (binary AND, primary). Graded relevance (number of query labels
  present) only for an auxiliary nDCG, since it rewards partial matches.
- Primary DB: the 1,000 held-out training rows; secondary: the 9,000 opt_train rows, reported separately as in-sample. No official split.

## 3. Queries (fixed before any score, from opt_train labels only)
- Strata by opt_train co-occurrence of the pair: frequent (≥ 30), rare (1–4), train-count 0. Each stratum reported separately.
- For each pair, R = number of held-out DB images with both labels. Queries with R = 0 are "unavailable": excluded from every mean,
  counted per stratum, never treated as retrieval failures. The R distribution and the oracle ceiling min(R, 50) / 50 for P@50 are
  reported next to the scores.
- Text: q_m(A) = the single-object template "a photo of a {A}" encoded through slot m's text path. A template is primary; one paraphrase
  set written once by an LLM from label names only (fixed prompt, file sha recorded) is a robustness row. Templates, paraphrases and any
  head setting are fixed on opt_train and never chosen by held-out scores.

## 4. Score (final DNA only on the DB side)
- D(A, B; x) = min{ d(q1(A), c1(x)) + d(q2(B), c2(x)), d(q1(B), c1(x)) + d(q2(A), c2(x)) }, lower is closer; d = base Hamming over 3 nt.
  Both object slots are used; one slot cannot satisfy both objects.
- q_m: the RAW semantic query codon (text path → codebook → codon head, no projection). c_m(x): the image's FINAL BIOG codon at slot m.
  The query is not claimed to be a biologically valid DNA; partial BIOG of a query is undefined and not used. Auxiliary row: raw query vs
  raw DB codons, to show the projection's cost.
- Ties: D takes values 0–6, so ties are the norm. Every metric is tie-aware (expected value over all orders inside a tie group; He et al.
  CVPR 2018; McSherry & Najork ECIR 2008). DB-order tie-breaks are not used for any reported number.

## 5. Readings
Binary AND AP and P@10 / P@50 (primary, tie-aware); nDCG@50 graded (auxiliary); composition of the top 50 (both / one / none present);
per stratum and with / without "person". Uncertainty: bootstrap over queries and over DB images; training seeds reported separately.
References: label base rate (chance) and CLIP raw text–image cosine (a continuous reference, not an upper bound).

## 6. Methods and the comparison boundary
- Stage 1 (first run, when approved): native text-path evaluation of our models only (CURRENT 3 seeds; U2 arms if they exist).
- Stage 2 (separate design): methods without semantic slots (text-OFF, the nine 30-bit baselines) cannot be given per-slot queries. A common
  readout probe on the whole final code is a different evaluation; its training target (human labels or captions), capacity and
  information budget must be stated, and a supervised probe's score is not the unsupervised method's own performance.

## 7. Scorer and synthetic checks (done 2026-11-13, no data)
`synth/tiera_scorer.py` (pair score, tie-aware AP / P@k / nDCG@k, None for R = 0, oracle P@k, triple refusal) and
`synth/tiera_synth_tests.py` → `synth/tiera_synth_tests.out`: 13 / 13 pass — tie-aware AP, P@k and nDCG@k equal exhaustive enumeration
of within-tie orders on 200 random cases (k may cut a tie group); explicit tie-cut case; invariance to DB order (and the DB-order AP
changes); both-present < one-only < none, in either slot order; D(A, B) = D(B, A); zero-positive query → None; oracle ceiling; the
best-2-of-3 counterexample (an image missing one object scores 0); triple refusal. Mutants (scratch copies): DB-order ties in P@k / nDCG
→ 3 checks fail; one slot order only → 3 fail; DB-order AP → 2 fail.

## 8. Approvals still needed
Encoding query templates through each model's text path; final DB codes for the 1,000 + 9,000 COCO rows; the paraphrase generation;
stage 2 probes. Each with its own pre-registration.
