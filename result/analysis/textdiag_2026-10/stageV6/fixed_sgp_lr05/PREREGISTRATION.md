# FIXED-SGP x proj_lr .0005 (Flickr25K seed 42 pilot) — pre-registration (written 2026-11-05 10:36:09 KST, before any command of this pilot)

Authority: decision_fixed_fne_th025_completed_sgp_next_20261104 sections 3-5 (priority 3 of the user-ordered audit list; conditional on preflight).
User question: keep the improvement fixed (SGP), vary ONE different existing hyperparameter. The final proposed fixed-method tuning screen.

Held fixed:
- SGP defining flags, exactly: routing_space clip_dense; sinkhorn_epsilon_init .15; sinkhorn_epsilon_final .015; sinkhorn_lambda_a .02; text_code_kl_path notext.
- Every other parent setting: N9 / e009, LR horizon 60, Sinkhorn horizon 10, adaptive top-p .6-.95, Wasserstein .15, text losses .05, cibhash 1,
  plan / anchor distillation 1, EMA / codebook, cache / augmentation / sampler, seed 42.
Varied: --proj_lr 1e-3 (parent default, omitted from the parent commands; args.txt of B0 and A0 records .001) -> 0.0005.
proj_lr is the LR of the single optimizer group of all trainable non-backbone tensors, including the text adapter (text_adapter_lr None;
train_siglip2.py:1608-1639). It is not the EMA codebook rate. weight_decay is inactive in this recipe.
Hypothesis (unproven): smaller updates may better preserve the semantic space with dense-key routing plus deployment KL. Smaller LR at N9 can instead
undertrain; epochs and schedule are not compensated.

Cells (2 new):
- B1 = BASE at .0005: cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd + --proj_lr 0.0005, tag td1_flickr_V6fK64apG0PSLR05_N9_s42.
- A1 = SGP at .0005: cmds_cb2/td1_flickr_V6fK64apG0PSAe15LA02KN_N9_s42.cmd + --proj_lr 0.0005, tag td1_flickr_V6fK64apG0PSAe15LA02KNLR05_N9_s42.
Reused: B0 = CURRENT Flickr s42 readouts. A0 = the existing SGP s42 parent (261031+…Ae15LA02KN_N9_s42…/epoch_ckpt/e009), scored fresh on the 4 endpoints
(no stored A0 mideval / near / collision exists).
Command checks (make_cmds_lr05.py, asserted): A1 vs A0 and B1 vs B0 = {storage entry prefix, tag, + --proj_lr 0.0005}; A1 vs B1 = exactly the 5 SGP flags + tag.
args.txt after training must show proj_lr 0.0005, text_adapter_lr None, seed 42, stop_after_epoch 9, lr_schedule_horizon 60, sinkhorn_schedule_horizon 10,
siglip_cos, Gumbel off, 5 slots and the 5 SGP values on A1 only.

Compatibility (decision section 4):
- amend19 (the SGP parent's pin; MODI CB2) == commit 84a7acc8 for config / model_siglip2 / train_siglip2. The current tree differs only by the DW change
  (ad949e66); loss_siglip2, dataloaders, semantic_router and adapters are unchanged.
- Narrow source review of that diff on BOTH active paths:
  - config: adds --ema_writer, default caption.
  - trainer: _dw_writer is inactive at the default and only re-indents the two forwards; _validate_ema_writer_args returns at the default.
  - quantizer: _ema_local_input is None at the default, so _ema_z = semantic_visual_tokens.detach() and _ema_idx are unchanged, and revival reads the same tensor.
  - No hunk touches routing_space, the Sinkhorn values or text_code_kl_path.
- Finding recorded: the DW hunk displaced @torch.no_grad() from _ema_update to the new helper (model_siglip2.py ~879-904; doubled there). Under EMA mode its
  inputs are detached tokens, integer indices and buffers (codebooks is a buffer, line 541), so no graph is built and the values do not change. Not edited (pinned).
- Evidence for BASE: G1F (amend19) and the dw_off smoke (amend21) reproduce the Flickr base on the 21 train columns. No equivalent training run exists for SGP on
  amend21 and none is run (no extra old-h cells); SGP rests on the code review above plus the scoring parity below. This limit is reported with the interaction.
- Scoring parity for A0 (before any training): fresh decoding own_slot vs stored postbio/decoding_BIOG, fresh gstrat lexical S4 / own lift vs stored postbio/BIOG/cb2,
  within 1e-6. A larger difference -> STOP and report.

Scoring: 12 calls at most = A0 4 + B1 4 + A1 4 (mideval BIOG, decoding BIOG, near, collision; default path; e009).
Before the summary: both cells rc 0, e009 checkpoints, args checks, finite outputs, matching row / caption identity, result_dir identity, positive own / near denominators.

Readings (single seed, selection-informed, no significance claim; final global-first BIOG only). Decision section 5:
- Guards, each for A1 - B1 AND for A1 - B0 (original CURRENT): mAP >= -.008; U/N >= -.05; S4 >= 0; own rel >= -5 % EACH axis; codon AP >= -.005 EACH axis;
  near P(share | d = 1) rel >= -5 % EACH axis; A1 validity 1.0, length 15. No compensation across axes, no RAW / BIOG substitution.
- Advance eligibility: both guard sets pass AND A1 - B0 U/N >= +.010 AND pair(A1) < pair(B0) AND U/N(A1) > U/N(B1) AND pair(A1) < pair(B1).
- Reported: B0, A0, B1, A1; A1 - B1, B1 - B0, A1 - B0, A0 - B0, (A1 - B1) - (A0 - B0), raw differences apart from relative changes; tuple / RAW / BIOG U/N and
  colliding-pair counts; validity and length.
A pass = a single-seed signal for another bounded decision, not adoption. A fail retires .0005; no LR grid, extra seed or dataset, THH fallback or mixed arms.

Resources and storage route (REQUIRES SUPERVISION REVIEW BEFORE LAUNCH; decision section 4):
- /home free measured at preflight 4,444 MiB (11-05, this preflight). The TH025 pilot used 444 MiB (222 MiB per Flickr run). Writing to /home would end near 3,990 MiB, below the
  4,100 MiB pause line, so the estimate plus reserve does not fit.
- Route: storage_entry.py = stageFNE/pinned_entry.py (compact_save + pinned trainer as __main__) with one difference: the trainer's __file__ names
  /data/yschoi/gdna_fixedh_route/train_siglip2.py, so result_root (train_siglip2.py:269-271, the only active __file__ use; the 2539-2563 uses are behind
  post_eval_compositional, off here) becomes /data/yschoi/gdna_fixedh_route/result. Source, seed, split, caches: unchanged. No old file moved or deleted, no guard lowered.
  The two run dirs stay on /data (a user-approved exception to the main result/ layout, 11-05).
- /data free 1,003,785 MiB. /home writes: this directory only (logs / JSON; TH025 used 456 KiB here) and the trainer's transient empty legacy dirs.
- A real two-epoch path smoke of the new entry (BASE, GPU, /data only; stop_after_epoch 1 is inclusive: epochs 0 and 1, 2 log rows) runs before the cells (accepted: decision_sgp_storage_and_terminal_r2_20261105). The smoke run dir is retained and counted in the footprint.
- Monitor (monitor_lr05.sh, status lr05_cells only): alert free <= 4,500 MiB (already true at launch, recorded) or new footprint >= 1,800 MiB; reversible SIGSTOP of this
  pilot's own processes (command line containing LR05_N9_s42 or the A0 parent tag) at free <= 4,100 MiB or footprint >= 2,000 MiB.
- At the end the runner appends a status-only line to experiment_reply.txt (no scientific claim). Nothing terminal overlaps.

## Amendment r2 (written 2026-11-05 11:43:09 KST, after the A0 parity stop and before any further call; decision_sgp_decoder_order_20261105)
State at this point: route smoke PASS; A0 x 4 scored (no hash set); parity failed on decoding AP only (primary -.00135, scene -1.9e-6; gstrat exact); stopped before training. 0 / 2 cells, 4 scorer calls. The failed status, logs and outputs are kept.
Hypothesis under test (strong, not yet confirmed): vocabulary tie order in stagePD/codon_word_decoding.py (string set -> Counter -> stable sort by count) follows PYTHONHASHSEED, and heldout_codon_decoding.label_ranking_ap (stable argsort) breaks score ties by it.
Diagnostic gate (at most 3 extra A0 decoder calls, in the order PYTHONHASHSEED = 0, 1, 6, stopping at the first pass): one call must reproduce the stored A0 output: codon own_slot on all four axes within 1e-6 AND codeword own_slot on all four axes within 1e-6
(a codeword difference without explanation = STOP). Also identical: caption file and sha, n_train, n_heldout, axes, vocab sizes and head, alpha, min_support, the A0 e009 checkpoint, the BIOG path having fired in that call's log. A label-only probe (no model) records each hash's vocabulary order and membership digests; membership must be equal. The gstrat parity (S4, own lift) stays required.
If none reproduces: "not resolved by this check"; STOP. That does not show the hash dependency is absent. No further hash, cell or tolerance.
Final comparison: PYTHONHASHSEED = 0 on the decoder of all four arms, fixed now regardless of which hash reproduces the stored value. A0 reuses the hash-0 diagnostic call; B0 gets one hash-0 decoder call; B1 / A1 decoder calls use hash 0. All four-axis AP and interaction readings use these outputs. The stored B0 decoder and the unhashed A0 decoder are kept and shown beside them. Every other endpoint keeps its source: B0 stored, A0 fresh unhashed, B1 / A1 fresh.
PYTHONHASHSEED is set only on the decoder command (and the label-only probe), never on training or any other scorer and never exported to the shell. The pinned scorer is not edited. Hash-0 and diagnostic outputs have their own paths; a decoder output whose log does not start with its hash line is refused, not reused.
Budget: 16 scorer calls in total including the 4 used (12 + at most 3 A0 diagnostic + 1 B0 decoder). Cells: only the 2 already authorized. The smoke is not repeated (same source; its completion is checked). Recipe, all guards, gain conditions, dataset, seed and the failure rule are unchanged. No official-test access.
Execution: new status / session / monitor names (lr05r2_cells, lr05r2_monitor; old status kept). The monitor starts before the diagnostic, counts the retained smoke and all /data output, keeps the same alert (4,500 / 1,800 MiB) and pause (4,100 / 2,000 MiB) limits, and pauses only python processes carrying this run's environment marker LR05R2_RUN=1, not anything matched by tag.
Limits of the reading: .00135 is one observed difference in one condition; it is neither an error bound for other datasets or axes nor a guard tolerance. A fixed hash makes the comparison reproducible, but AP stays tie-order dependent; a tie-aware AP would be a separate metric version. Past verdicts are not asserted unchanged without re-evaluation.

## Amendment r3 (written 2026-11-05 12:08:31 KST, after the r2 gate failure and before any further probe or call; decision_sgp_missing_order_20261105; owner's option A only)
State: r2 gate FAILED (hash 0, 1, 6: no single call reproduced all four axes). Cells 0 / 2, scorer calls 7 / 16. SGP LR05's effect is unevaluated.
Prediction under test: the order pair missing from hash 0, 1, 6 reproduces the stored A0 decoder output. Restoration target (out/diag/restore_target.json), an ESTIMATE from axis-wise observations, not proof of the historical full order:
```
C_primary_object order ef6b1b5de7514731e91f21ed7b00b1624b0747489f6b4c45eed4902706bdc311 membership 418a61f553156214d4a4b0539578a87862853aa7611d775c8747418e2fc1a105 from hash 6
C_condition order a93589eb78741c59c6a0a42129278d12f681e3f0ffe24a00221714c63bebf0f9 membership df0d6b36d8a97c4c5ea1f60c4d5ed9460da58654d0c43932903ea50ac00ff58e from hash 0
C_action order dfeff3e0b77ef7906e00bd54caacb00f583bfae5059521a1701ae5d0e0231cbc membership 4172641436b7ad6f5f43d1ad6f2851057cb205e31fa15220e00740644ea999a2 from hash 0
C_scene_type order 9118b6e53ff6b8a3471613ed3f1a82b5ad9f74964b3fddfc4e4c2289cae951a9 membership c638fb3dca98e7a7648b4753e73b50c31386340e058cbeb643f4e94602ee2f8e from hash 0
```
Search: label-only probe for PYTHONHASHSEED 7, 8, ... 64 ascending; no model, no AP. The FIRST seed whose four-axis order AND membership digests all equal the target is selected. No match by 64 -> stop.
Test: exactly ONE A0 decoder call with that seed. Same gate: codon and codeword own_slot on all four axes within 1e-6, every identity field, gstrat parity. No retry with another seed, no axis-wise assembly, no tolerance change.
Gate repairs (not a tolerance change): every compared AP and gstrat value must be finite before the max (a trailing NaN could slip past max); the selected seed's probe is included in the membership check and its full order must match the target.
On a pass: B0 decoder hash 0 -> B1 / A1 cells -> checks -> 8 scorer calls -> summary, as already authorized. The comparison hash stays 0; the restoration seed is never used for comparison.
On any failure (gate fail, no seed, unresolved cause): the SGP pilot ends as "unfinished for an evaluation-reproducibility reason; model effect not evaluated", and the work moves to the CURRENT selection freeze. No further hash search or gate change. Option B (axis-wise pass after the fact) was not adopted.
Budget: 17 scorer calls in total (7 used + 1 + B0 1 + 8). Cells 2. Smoke not repeated; existing hash 0, 1, 6 decoder and probe outputs reused. Recipe, guards and gain unchanged. Training, core and scorer sources unedited. New names lr05r3_cells / lr05r3_monitor; marker LR05R3_RUN=1 (ownership only). PYTHONHASHSEED only on the decoder and probe commands.
This is finite debugging of a pre-fixed evaluator's order dependence, not a search over model settings; it proves no model contribution, no invariance of past verdicts, and no global .00135 error bound. No terminal or official access.
