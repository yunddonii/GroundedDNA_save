# ED0 amendment 2 (2026-12-07 15:4x KST): reporting corrections after supervision ca's terminal and source review
Written after the run and after AMENDMENT1 (c9c76fd9). No output, script or threshold is edited; no rerun. Reviews:
GroundedDNA/result/research_supervision_20261113/ED0_implementation_terminal_review_20261207.json and ED0_runner_topp_design_review_20261207.json.

1. **float64 recomputation.** ed0.py `readings()` (lines 83-87) casts tokens and bank to float64 before the cosine / Euclidean modes,
   the confidence and the .2 threshold. All ED0 mismatch counts and W values are float64 recomputations of the loss formula. G2 checks
   the float32 criterion recomputation on route A only; it does not show that the float64 acceptance masks equal the training run's
   float32 decisions, nor anything for route B. They are not bit-exact training decisions.
2. **Buffer check scope.** route B's changed-buffer check (ed0.py line 137) excludes `_revive_step`. "Every quantizer buffer checked
   bit-identical" is corrected to "every quantizer buffer except `_revive_step` unchanged after the forward". The freeze path suppresses
   EMA writes and revival; the fixed bank itself is not in question.
3. **Same-bank identity was a reported count, not a fail-closed gate.** In the executed source the Euclidean recompute is a reported
   count (`k_euc_recompute_*`), with no exit code. AMENDMENT1 item 2 labelled it "required gate" after the run; that label is withdrawn
   as a description of the executed run. Observed: 0 differences in 18 states x 4 slots x 2 modalities (support 64, 512/512 captioned),
   so here "cosine mode != stored index" agrees with "cosine mode != Euclidean mode on the same bank". If ED tooling is reused, this
   identity must become a real failure gate.
4. **Primary and provenance.** Fixed-bank route B is primary; route A (live EMA, different bank timing) is supplementary. The exact
   checkpoint paths are recorded in the outputs after the runner's uniqueness checks; no explicit checkpoint manifest was reviewed
   before the run, so provenance closure is not claimed beyond that.
5. **Future-tool guard.** table_ed0.py can call max() on an empty list when every relevant value is NA. All current values are finite,
   so the current table is unaffected; a future reuse needs the guard.

Summary statistics (supervision's figures, recomputed from out/TABLE_ED0.json: equal to 2 decimals; macro mean of W over the 12 slot x seed values, text / image): COCO P 9.53 % / 6.51 %,
L 9.09 % / 6.03 %; NUS P 16.94 % / 10.72 %, L 15.22 % / 8.76 %; Flickr P 17.08 % / 10.02 %, L 14.01 % / 6.54 % (36,864 image-slot-state
observations, 36,830 confidence-passing). Each dataset has some P slot / seed with W_txt >= .20, not every slot or seed. The .20 mark is
exploratory triage, not a launch or adoption rule; P and L reuse the same seeds and batches (not independent replications). This shows
a non-negligible geometry disagreement in the sampled fixed-bank states, not retrieval harm, poorer codon reading, or that a
Euclidean-trained model would be better.
