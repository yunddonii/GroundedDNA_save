# Correction to the U2 cause diagnostic outputs (2026-11-14 16:14 KST; supervision audit of 2026-11-14; JSON files kept as written)
- `winners.spearman_count_vs_cos_codeword_tokenmean` in every `out_v2/cause/*.json` and `first_pass/*.json` is INVALID and unused: the
  efd43595 script ranked by double argsort, which gives tied counts distinct ranks (counts [0,0,0,1] vs scores [1,2,3,4] gave 1.0, the
  average-rank value is .7746, and a joint permutation changed the result). The field entered no table and no conclusion.
- The script now uses average ranks and writes `spearman_avgrank_count_vs_cos_codeword_tokenmean` (u2_cause_diag.py 25f8f22d; the version
  that produced these files is kept as `u2_cause_diag.py.efd43595`). Fixture `synth/u2_cause_spearman_fixture.py` (001502ca): fixed source
  6 / 6 pass, pre-fix copy fails 5 of 6. No model forward was repeated; the scores are not stored, so the old field is not recomputed.
- `rigid.token_energy_in_span_Q` measures energy inside the 512-dimensional span of Q, not inside the at most 64-dimensional span of the
  codewords, and says nothing about semantic alignment.
