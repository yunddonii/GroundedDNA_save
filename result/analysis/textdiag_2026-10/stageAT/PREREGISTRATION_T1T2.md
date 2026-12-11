# T1 / T2 student-attention diagnostics — pre-registration (2026-12-02, written before any T1/T2 number exists)

Origin: user order 2026-12-02 (verbatim): "T1/T2 진단을 해보자." It follows the proposal in
`/home/yschoi/GroundedDNA/reports/student attention 선명화와 대체 방법 검토.md` §5 and the 12-01 student analysis (stageAN).
Training-free: fixed checkpoints, no source edit, no training, no official / sealed split. Validation rows only.

## Question
The student anchors a_m = q_m + sum_n softmax_n(<q_m, W_k LN(k_n)>/sqrt(D)) W_v LN(k_n) are much more alike within an image than the
teacher (caption) anchors (COCO pairwise cos .78-.82 vs .16-.17; NUS .52-.55 vs .08-.09). Two parts of H1:
- H1-a: the attention is too broad / too overlapping ("where the slots look").
- H1-b: what is read is too alike even when the slots look at different patches (the shared value map W_v, or the patch values).

## Checkpoints (both bases, results never pooled)
- CURRENT = CUR-B runs (`*CURB_N59_s{42,43,44}`), COCO e044, NUS e009, Flickr e009.
- CPD = TCX base runs (`*CPDXB_N59_s{42,43,44}`), COCO e044, NUS e009, Flickr e009.
- COCO and NUS are judged; Flickr is reported only.

## Variants (same batch, same keys, training-mode deep copy as stageAN/an_dump.py; only the student read is changed)
- A0: logits x 0 (uniform attention over valid patches; sanity row).
- A1: logits x 1 (control = the checkpoint's own student).
- A2, A4, A8: logits x 2 / 4 / 8 (T1 what-if).
- T2post: attention replaced by the teacher's post-mask plan column of slot m, normalised over patches (the weights the
  caption-routed slot m pools with). Same queries, same W_v, same keys.
- T2pre: the same with the teacher's pre-mask plan (the denser transport plan). Secondary.
- T2stu: the T2 pooling path fed the student's own attention (arithmetic control; must equal A1).

## Measures (validation rows; mean over rows)
- pc: mean pairwise cos of the 4 anchors within an image (6 pairs). Teacher reference pc_T (caption anchors).
- ct: cos(anchor_m, teacher anchor_m), mean over the 4 slots.
- agree: the model's own plan agreement (`free_plan_agree`: share of patches whose top slot under the student-anchor plan equals
  the top slot under the caption plan).
- Descriptive: effective patches per slot (exp entropy of the read weights), slot overlap of the read weights (mean over slot pairs of
  sum_n min(w_m, w_k)), the same two for the teacher post-mask columns, effective slots per patch of the student-anchor plan, and pc
  of the pooled LN keys WITHOUT W_v (sum_n w_mn LN(k_n)) for A1 and T2post.

## Gates (an entry with a failed gate gives no reading)
- G1 model state digest unchanged before / after.
- G2 A1 anchors equal the unpatched student output (max abs diff < 1e-3).
- G3 the teacher outputs (caption anchors, caption pre-mask plan) are bit-identical across all variants of a batch.
- G4 A0: the pooled part is identical across the 4 slots (max abs diff < 1e-3) — proves the patch takes effect.
- G5 T2stu equals A1 (max abs diff < 1e-3); T2 weights sum to 1 per slot (|sum - 1| < 1e-4).
- Replay (after the run, CURRENT COCO/NUS only): A1 anchors equal the stored stageAN anchors of the same checkpoint (fp16 tolerance
  1e-2) and do NOT equal those of another seed (the replay can fail).

## Readings fixed before the run (per base x dataset; COCO and NUS; 3 seeds paired)
- Gap g = pc(A1) - pc_T. Closure f = (pc(A1) - pc(T2post)) / g.
- T2: "where" (H1-a) explains most of the gap if f >= .50 in 3/3 seeds; "what is read" (H1-b side) if f <= .20 in 3/3 seeds;
  otherwise mixed. T2pre and the no-W_v pc are descriptive and do not change this reading.
- T1: "sharpening alone moves the student toward the teacher" if, at some alpha in {2, 4, 8}, all three hold in 3/3 seeds:
  pc drops by >= .10 vs A1, ct rises (> 0) vs A1, agree changes by >= -.01. All alphas are reported; no alpha is selected as a setting.
- Neither reading is a causal proof or a training result: W_v was trained under the student's own broad attention, so T2 also shifts
  the input distribution of W_v, and T2 uses caption information the deployed student does not have. A training candidate
  (attention-map distillation if H1-a; per-slot W_v if H1-b) still needs its own pre-registration and run.

## Execution
One smoke entry (CURRENT COCO s42) first; gates checked; then the remaining 17 entries in tmux with a per-entry timeout. No retry after
a failure (the cause is reported). Outputs in `stageAT/out/`.

## Amendment 1 (2026-12-02 18:34 KST, written before the v2 smoke; after a smoke whose result numbers were NOT read; supervision note relayed by groundeddna-5d)
- Smoke v1 (cur_coco_s42, 18:33:26-18:33:50, rc 0, all gates passed) is kept in out/smoke_v1/ and not used for any reading.
- Tool v2: G2 compares A1 with the ORIGINAL FreeAnchorRouter.forward on the same keys and the mask the model actually passes;
  the number of calls with mask None is recorded. For every variant three pairwise cosines are recorded: u = sum_n w_mn LN(k_n),
  W_v u, and the anchor q + W_v u. Teacher column masses (post / pre) are recorded. Teacher-only rows: anchor scheduled sampling is
  off (anchor_ss_p_start = p_end = 0, source image), axis_center none, no global-text routing, no null / dustbin: asserted.
- Rows: validation only (COCO 1000, NUS and Flickr as carved by the run's val split); opt_train is not used. Rows without a caption and
  rows with any zero-mass teacher slot are excluded from every aggregate; their counts are reported.
- Bases: CURRENT and CPD (user decision 2026-11-29: both are bases for new arms and diagnostics); never pooled.
- Reading limits (added): T1 multiplies the logits by a positive number, which keeps each slot's patch ranking, so a T1 failure does
  not exclude wrong patch choice or role problems. T2 classifications are descriptive: "where" / "what is read" / mixed; T2 cannot
  show that a per-slot W_v would help, and a large T2 drop does not say which attention-training method would work. Whether the fixed
  W_v amplifies similarity is read descriptively from pc(u) vs pc(W_v u). Plan agreement measures reproduction of the privileged
  caption teacher, not semantic correctness. A lower anchor cosine is not called an interpretability gain. Final DNA SR / retrieval
  are not computed (unmeasured).
