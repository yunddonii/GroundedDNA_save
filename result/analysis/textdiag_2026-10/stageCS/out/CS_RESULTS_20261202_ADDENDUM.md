# Stage CS — interpretation addendum (2026-12-02 late; supervision groundeddna-97). The original CS_RESULTS_20261202.md / .json (483e1631) are unchanged.

- Postflight: CS_POSTFLIGHT_20261202.json (all_pass true): stored G6 true; embeddings finite, caption norm dev 1.2e-7; baseline query-side and
  gallery-side global-first projection n_failed 0 / compliance 1.0 (9/9); code shapes / alphabets valid; run source = cs_score.py 9c0776df.
  cs_score_v2.py d4cec20f (guard fixes) was not run.
- 3-seed means of s@10: CURRENT .392833, stored text-OFF control .358294, difference +.034539; seed-matched query-bootstrap intervals > 0 in
  3/3 seeds. This is a text-ON system vs the stored text-OFF control: the OFF args also differ in axis_center (anchors vs none) and the
  caption cache / whitening paths (postflight e_off_provenance), so it is not a pure text-only causal effect. CPD - OFF is a system-control
  comparison. CURRENT - CPD is mixed.
- Seed 42: CURRENT is below SDC-paper, CroVCA and CIBHash and above the other six baselines; baselines are seed 42 E* only; intervals are
  conditional on the fixed checkpoints. No claim of better detail retrieval than all baselines.
- The metric is a human-caption embedding proxy (all-mpnet-base-v2, not trained in our pipeline); it is distinct from SR, decoding AP and
  any accuracy against verified relations, and it is not human-verified relation understanding.
