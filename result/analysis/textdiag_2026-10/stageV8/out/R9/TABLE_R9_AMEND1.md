# TABLE_R9 — Amendment 1 (2026-11-24 18:33 KST; label and reading notes only; no value changed; TABLE_R9.md a478413a and TABLE_R9.json are kept as written)

Source: supervision completed-result audit of R9 (2026-11-24).

1. **Row label.** "P(collision, no shared label), ratio" should read **"P(collision | no shared label), ratio"**: the ratio of the conditional probability of a full-code collision among pairs that share no dataset label (final global-first DNA, opt_train DB), CPD / CURRENT seed 42. It is not a joint probability. Values unchanged: ×1.37 / ×1.29 / ×1.11. `table_r9.py`'s label is corrected for any later use; the table itself is written once and is not regenerated.
2. **The same ratio by stage** (read from the stored compare.json, no new scoring): K ×1.260 / ×1.512 / ×1.222, RAW ×1.188 / ×1.201 / ×1.091, final ×1.374 / ×1.292 / ×1.112 (COCO / NUS / Flickr). The rise is already present at the codeword-tuple stage, so it is not a product of the projection alone. It does not identify a training mechanism. The no-shared-label proxy rests on dataset labels and does not settle true semantic unrelatedness.
3. **Reading notes.**
   - An unchanged mean decoding AP is not "no semantic loss": COCO slot 2 E1 −.102, COCO action decoding −.036, Flickr primary / slot 2 / action E1 −.050 / −.050 / −.043.
   - COCO primary E1 +.023 comes with precision −.005 and U1 ×1.14; NUS action E1 +.026 comes with precision −.016 and U1 ×1.18. Neither is shown to be selective sharing.
   - Flickr: total pair collision slightly down (×.98) and unique codes up, while the no-shared-label collision is up (×1.11). Whole-code uniqueness, same-element sharing and collisions between unrelated pairs are different properties.
   - Slot AMI is an observed dependence between codeword assignments, not a share of duplicated information. The pre-mask teacher / student agreement is a training-pass, final-epoch value; it is not agreement of the final DNA and not an axis-meaning reading.
   - The screen FAIL includes COCO decoding (c), Flickr N1 (b) and the harm item (d) on all three datasets, not only item (a).
4. **Status wording.** R9 = "the user-designated base recipe measured; no improvement of interpretability shown". CPD is not recorded as a best model or as a default with confirmed interpretability gains.
