# SI pre-registration: is 20 Sinkhorn iterations enough? (2026-12-06; written after the one-batch smoke, before the full run)

## 0. Order and scope
- User order (2026-12-06): "Sinkhorn iteration 수를 수정해서 차이를 확인하는 과정을 바로 착수."
- Fact found first: `num_iters = 20` is the router's constructor default since the initial import (2026-05-14). There is no
  `--sinkhorn_iters` parser flag, so every run used 20 (teacher, student and deployment). No record of a choice or a convergence check.
- This stage needs no training and no source change. Validation / opt-train rows only. No official or sealed test.
- Model: CURRENT-BU0 (the user's final recipe). Tree: the CJ tree (`sha256sum --check stageCJ/PINS_CJ.txt` rc 0 at 01:47 KST).

## 1. What is measured (tool `stageSI/si_diag.py`)
**plan** (CPU). On the 8 fixed opt-train batches of `stageWD/batches/` (8 x 64 rows, never a validation row), with the trainer's
view-1 forward built by the 11-25 helpers of `stageWD/wdiag.py`:
- the keyword arguments of every router call are captured: training forward = teacher (caption anchors, call 1) and student
  (free-router anchors on detached keys, call 2); deployment forward (eval, no caption) = deploy (call 1);
- each captured call is re-solved with num_iters in {1, 2, 5, 10, 15, 20, 30, 50, 100, 200, 500, 1000} and compared with a
  2000-iteration reference (same kwargs, same epsilon);
- readings: relative L1 of the pre-mask and post-mask plan, share of patches whose top-p kept set changes, share of patches whose
  top-1 slot changes, 1 - cos of the pooled slot tokens, relative change of the per-image W cost, and the change from n-1 to n.
- Checkpoints: BU0 seed 42, COCO e004 / e044 / e059, NUS and Flickr e004 / e009 / e059 (9).

**codes** (GPU). The trainer's mid-eval (val query vs opt-train DB, RAW codes) with the router set to num_iters 20 (control),
10, 50 and 200 at deployment. Checkpoints: BU0 seeds 42 / 43 / 44 at P (COCO e044, NUS / Flickr e009) and L (e059) = 18.
Readings: mAP@R, unique, dead; share of images whose codeword tuple or DNA (base indices) differs from n = 20, per split.

## 2. Gates and rule (fixed before the full run)
Gates (a failure makes the stage NOT ESTABLISHED, never a pass):
- G1: at n = 20 the codes control equals the logged `eval_mAP_at_R`, `eval_unique_code_ratio`, `eval_dead_code_ratio_mean` of
  that epoch's log row (|diff| <= 1e-9), 18 / 18.
- G2: the reference is stable: n = 1000 vs 2000 relative L1 (pre-mask) <= 1e-9 for every role and checkpoint.
- G3: every reading finite; the expected router call counts (train 2, eval 1) at every batch.

Rule "20 is enough for the forward pass" (A20), all of:
- plan, every role and checkpoint, n = 20 vs reference: mask-set change share <= .001, top-1 change share <= .001,
  max 1 - cos of the pooled tokens <= 1e-6;
- codes, every checkpoint: n = 20 vs n = 200: share of images (val + DB) with any changed codeword <= .001,
  |delta mAP@R| <= .001, |delta unique| <= .002.
Reading:
- A20 holds: 20 iterations give the same deployment codes and the same training-forward routing as a converged solve at these
  checkpoints. A training arm with more iterations is not proposed on this evidence. Not measured: the gradient through the
  unrolled iterations (it differs from a converged solve) and the W value (expected to differ by ~0.1-0.2 % at epsilon .1).
- A20 fails: report where; a training arm with more iterations needs a `--sinkhorn_iters` parser entry (a source change in the
  pinned tree), so it is a separate decision of the user.
- The smoke (Flickr s42 e009, batch 0) is reported as smoke only; it is re-measured in the full run.

## 3. Execution
- `stageSI/run_si.sh`: plan (CPU, 3 streams by dataset, OMP 8, timeout 3600 s each) and codes (GPU 0-5, 3 checkpoints per GPU,
  timeout 1800 s per checkpoint), then `si_check.py` once. tmux via `stageT2CT/tmux_local_run.sh`, state in `stageSI/tmux/`.
- Outputs `stageSI/out/`. Nothing is written into a run directory. No retry.
