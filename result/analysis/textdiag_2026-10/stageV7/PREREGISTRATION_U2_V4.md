# Stage V7 U2 v4 — U2ST cells without the usage entry gate (pre-registration)

Written 2026-11-16 22:27 KST, before any U2 cell exists (no U2 cell has ever run; v1 / v2 / v3 stopped at the usage gate). Authority: the user's
message of 2026-11-16: "1. 'caption cluster target'은 임의적인 설계야. 내 의도와는 맞지 않는 것 같으니 잠시 보류하자. 2. gate를 두지 말고, 바로
본 실험으로 수정 효과를 정확히 파악하자." PREREGISTRATION_U2.md, _V2.md and _V3.md are unchanged; the v1 / v2 / v3 gate FAILs stay as recorded.

## 1. What changes, and its status
- The usage entry gate (>= 32 of 64 codewords on every local slot at the end of the Flickr smoke) is REMOVED for this run by the user's
  decision. This is a post-hoc change of the entry rule: the v3 result of that gate is known (U2ST 7 / 12 / 6 / 14, U2STP 41 / 32 / 31 / 48).
  Every v4 output carries this label. The v3 statement "this intervention did not restore the smoke usage criterion" stays true.
- Arm run: U2ST only (internal name U2T; flags --u2_local_codebook_npz + --u2_sphere_local; text_code_kl target own_text).
- U2STP (U2TP, --text_code_kl_target caption_centroid) is NOT RUN: the caption-cluster target is on hold by the same user decision. It gets
  no cell and no reading; it is never PASS, never a candidate and never a zero gain. The candidate "centring on the sphere from the start"
  (U2_NEXT_20261114.md) was specified for U2STP and is not implemented and not part of this run.
- Nothing else changes: source (model 7a4cde74, loss 42133b63, train 85c5244d, config 79140732), the cell commands (pinned cmds_v3 files, tags
  ...U2Tv3..., route /data/yschoi/gdna_fixedh_route/u2v3), the centroid files, the scorers, the comparator, the readings and the decision rules.
  G1 (default-off identity) was run on this exact source in v3 and passed (21 train columns x epochs 0-1); it is not re-run.

## 2. Cells
Three cells, seed 42: COCO T10W15 N44 (e044), NUS base N9 (e009), Flickr base N9 (e009). One pass, no retry, no extra seed, no tuning.

## 3. Readings and verdict (unchanged)
Exactly PREREGISTRATION_U2.md sections 3-4 for U2T against CURRENT seed 42, Delta_gain from CURRENT seeds 42-44 re-scored in this run, with the
same positive controls on the re-scored CURRENT before any U2 reading is interpreted: (a) E1, (b) N1, (c) decoding AP and coverage, (d) U1
and no-label harm with the three-state rule (FAIL / NOT ESTABLISHED when untestable / PASS), (e) floors: mAP@R >= CURRENT - .02 and >= 32 of
64 codewords used on every local slot of the FINAL checkpoint. Item (e) is part of the pre-registered verdict and is not removed here: the
user's decision removes the entry gate (whether the cells may run), not a verdict item. Because the smoke usage was far below 32, the
summary additionally REPORTS (fixed now, before any cell reading): floor (e) split into its mAP part and its final-usage part per dataset,
and the same three-state rule evaluated without the final-usage part. That line is labelled "reported; not the pre-registered verdict" and
never makes a candidate. Whether the final-usage floor should remain a verdict item is the user's decision after seeing both.
The added-target effect (U2STP minus U2ST) is NOT ESTABLISHED (U2STP was not run).
The semantic supplement (S1-S3, PREREGISTRATION_U2_SUPP.md and its v3 adaptation) keeps its definitions and declared deviations; it is not
launched by this chain. It will be adapted to the v4 namespace in new files with fixture tests before it is run, after the main summary.

## 4. What a result will and will not mean
- One seed, a screen, validation rows only; not an adoption run and not an official / sealed / test reading.
- A PASS would be a seed-42 screen PASS of U2ST obtained after a post-hoc removal of the entry gate; seeds 43 / 44 need a new user decision.
- A FAIL on (a)-(d) or the mAP floor is a FAIL of this fixed recipe at these lengths, not of text-anchored codebooks in general.
- If only the final-usage floor fails, both lines are reported and no candidate exists unless the user changes the rule explicitly.
- Contribution evidence stays: held-out same-element final-codon sharing with its non-sharing control, DNA-only decoding, unrelated full-DNA
  collisions and the retrieval floor. Training-row usage or caption-cluster agreement is never reported as a contribution.

## 5. Execution
- `run_u2v4.sh smoke` (CPU): the real scorers on the stored CURRENT Flickr s42 e009 checkpoint and on the v3 U2ST Flickr smoke run (epoch 2),
  into out_v4_smoke/. Required before the cells because the scoring half of the chain has never run in v1-v3 and no scorer has loaded a
  rigid / spherical model except u2_usage.py. `summarize_u2v4.py --check-smoke` writes smoke_ok.json only if all nine jobs end with rc 0,
  every reading parses, CURRENT reproduces its recorded values (mAP .7425, U/N .536, pair 1.96e-3, no-label 1.50e-4, decoding = stored
  hash-0 file) and the U2ST usage equals the v3 gate value 7 / 12 / 6 / 14. The U2ST epoch-2 values are a parse check, not a reading.
- `run_u2v4.sh cells "<3 gpus>"` in one tmux session: refuses without smoke_ok.json or if out_v4 exists; 3 cells; CURRENT seeds 42-44
  re-scored on CPU meanwhile; --check-cells; U2ST scorers + final usage; summarize_u2v4.py. Outputs in stageV7/out_v4/.
- Cell guards, from the measured v3 U2ST smoke (985 s wall for 3 Flickr epochs, t_F = 328.3 s) and the formula fixed on 2026-11-14
  (T = epochs x t_F x opt_train rows / 4500; guard = max(1 h, 3 T) rounded up): Flickr T 3,283 s -> 10,800 s; NUS T 6,895 s -> 21,600 s;
  COCO T 29,550 s (about 8.2 h) -> 90,000 s. The rigid-bank speed defect (about 3.9 s / step) is not fixed here (no source change).
- Disk: /data >= 20,000 MiB. /home floor 3,500 MiB instead of 4,100: /home had 4,045 MiB free at 2026-11-16 22:27 KST with nothing of this line running
  (it was about 4.6 GB on 2026-11-14); run directories, checkpoints and tmux logs go to /data, and this chain writes only scorer JSON / logs
  (out_v3 and out together are about 1.3 MB) to /home. Nothing is deleted or moved.
- Pins PINS_U2_v4.txt (the 30 v3 entries + the v4 files + the scorers) checked before the smoke and before the cells. No source edit while
  the chain runs. No official, sealed or test split is read.

## 6. Checks done before this file (synthetic / read-only; no model run on data)
- PINS_U2_v3.txt verified intact (30 entries) at the start.
- summarize_u2v4.py whole-path regression synth/u2v4_regression.py: summary cases VA-VF, VH and smoke-check cases KA-KD all pass; mutated
  copies: 9 of 10 detected. The undetected one removes a redundant wording guard ("no v3 admission wording is left") that no fixture can
  reach because the relabel table is complete; the fixtures assert the wording directly (VA, VD).
- Read-only replay of the --check-cells comparison on real artifacts (synth/u2v4_replay_check_cells_on_real_artifacts.txt): the v3 U2ST Flickr
  smoke run against CURRENT + parser additions + arm flags differs only in stop_after_epoch; provenance and sphere metadata ok; the three
  CURRENT runs and the three command files are found; no U2ST cell run directory exists.
