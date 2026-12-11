# Stage K1′ pre-registration — cross-image soft sharing of the text→code target, on two bases, with the global gate ON/OFF (2026-10-12)

Written 2026-10-12 KST before any K1′ cell (gate and smoke included). Branch `text-diag-2026-09`, worktree
`/home/yschoi/gdna_textdiag`. User decisions (2026-10-10/12): K1 target = the FULL axis phrase with soft sharing (not a head
noun); global gate 2×2; COCO categories and NUS tags for EVALUATION ONLY; bases = both S1v and S2; code may start; the S2
caption rewrite is planned separately. Records: `result/analysis/textdiag_2026-10/stageK1/` and the main-tree bundle
`/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/`. Descriptive, n = 3 seeds; no significance test.

## Why
Every text loss of the current model matches an image to ITS OWN caption only (cause R1). S1 / S1v / S2 / S2-0 changed the
inputs (routing keys, slot values, axis captions) and none made the deployed slot codes element-specific; S2 showed that
caption-routed codes become strongly axis-specific while the deployed codes do not. K1′ adds the missing cross-image pull
inside the existing `text_code_kl` term, and K1′d applies that term to the deployment-routed slot tokens directly.
Pre-checks (MODI 2026-10-10 "K1′ pre-checks"): phrase neighbours share the axis element 2–6× more often than image
neighbours; the sharing must concentrate on ~3 nearest batch-mates; the codon S of the current models is not a copy of a
shared global codeword, but training without the gate removes it, so the gate acts through training.

## Change (base + one delta per arm; code 2026-10-12, uncommitted — permission; `stageK1/SOURCE_DIGESTS.txt` pins 173 files)
- `--text_code_kl_share s` (default 0.0 = bit-identical v144 term): the text→code target of image i becomes
  (1−s)·p_t(i) + s·Σ_j w_ij p_t(j), w_i = softmax over the OTHER caption-bearing batch rows of
  cos(φ_i, φ_j)/τ₂, φ = the per-slot caption feature after the run's text transform (partial whitening), i.e. the space of
  the pre-check. A row without an eligible mate keeps its own target. **s = 0.5, τ₂ = 0.025** (the pre-check's ≈ 3 effective
  mates; label-free, set on training rows; fixed for every arm, no tuning).
- `--text_code_kl_path notext` (K1′d): the whole `text_code_kl` term acts on the slot tokens of an extra caption-free forward
  (deployment routing) of the same view, run every cached step in training and validation; that forward skips the
  quantizer's EMA write and revival once (`_ema_skip_once`) so it changes no codebook state. The caption path keeps every
  other loss; the term count is unchanged. `text` (default) = the caption path as before.
- Gate: the existing `--disable_global_gate` (Stage 4-G flag). Trained gate ≈ .99 on every base.
- Tests `tests/test_text_code_kl_share.py` 30 pass (defaults, hand-computed targets, path selection on real model outputs,
  exposed features, one-shot EMA skip, validator, call order, gate); sandboxed mutants recorded in `stageK1/mutants_k1.json`;
  full suite compared with the known pre-existing failures.

## Arms (COCO N39, seeds 42–44; both bases; 30 cells + gate + smoke)
| arm | flags appended to the base command | per base |
|---|---|---|
| G0 | `--disable_global_gate` | 3 |
| K1t | `--text_code_kl_share 0.5 --text_code_kl_share_tau 0.025` | 3 |
| K1tG0 | K1t + `--disable_global_gate` | 3 |
| K1d | K1t + `--text_code_kl_path notext` | 3 |
| K1dG0 | K1d + `--disable_global_gate` | 3 |
Bases: **S1v** (dense keys and values, old V5b captions; Stage S1v cells `td1_coco_S1v_N39_s*`) and **S2c** (S1b model, v3
captions with colour words — the pre-registered colour reading at COCO N39; Stage S2 cells `td1_coco_S2c_N39_s*`). Tags
`td1_coco_<base><arm>_N39_s<seed>`. Gate-ON base = the existing cells. Gate: the S1v Flickr seed-42 command unchanged
(`td1_flickr_K1gate_s42`) must give a `log.csv` byte-identical to `td1_flickr_S1v_N4_s42`. Smoke: S1v + K1dG0 with
`--stop_after_epoch 1` (`td1_coco_K1smoke_s42`): args.txt flags, nonzero `train_loss_text_code_kl`, the no-text forward's
routing-mode check passes. Runner `stageL/run_queue_main.sh`, 7,200 s per cell, two cells per GPU.

## Endpoints (deployed codes, validation rows; per arm against ITS base at the same gate setting unless stated)
- **P-DELTA_obj (primary):** S_obj codon (mean R over primary + secondary object axes; A3 v2 lexical rule) arm − base
  ≥ T = .18 on 3/3 seeds. Base for K1t/K1d = the gate-ON base (S1v or S2c); base for K1tG0/K1dG0 = G0. Reference captions:
  V5b for the S1v family (scored with the plain axes), v3 for the S2c family (scored with `a3_v2_s2`), as in the stages that
  produced the bases. One length (N39) in this screen; a passing configuration is then run at N44 and on NUS before any
  claim (stability rule of plan §0.5).
- **P-ROBUST (gate ON arms only):** the codon S_obj gain must keep its sign in the "global codeword differs" reading
  (`precheck/global_stratified.py`) on 3/3 seeds; otherwise the gain is reported as not robust.
- **P-RET:** mean validation mAP@R arm − base ≥ −.008 pass; −.008 to −.03 user decision; < −.03 stop.
- **P-HEALTH:** dead ≤ max(.30, base + .05) and unique ≥ base − .08 on every seed.
- **Secondary (evaluation only, labels):** COCO-category pairs (≥ 1 shared category) — per-slot codon agreement lift and
  the slot-1 vs other-slot log-ratio (`stageK1/label_codon_agreement.py`); reported, never used to select anything.
- **Mechanism (reported):** d4d6 train/deploy agreement and caption-routed vs deployed codeword S; slot structure; D7c
  slot-1 grounding; the loss column `train_loss_text_code_kl`.

## Pre-registered reading
| K1t deployed S_obj | K1d deployed S_obj | reading |
|---|---|---|
| rises (pass) | — | the cross-image pull transfers on its own; K1t suffices |
| flat | rises (pass) | the deployment path must be taught directly |
| flat | flat | R1 + transfer are not sufficient → slot content (R3) or the CLIP ceiling (R5); K1′ family closed on that base |
Gate OFF vs ON is read per arm (does the gain need the gate?); a configuration that passes only with the gate OFF makes the
gate a user decision (structural change). Base comparison S1v vs S2c is reported, not tested. Nothing here is a paper result.

## After scoring
Best-mid-eval checkpoint copies of these runs are deleted (user order 2026-10-09); final checkpoints and logs stay.
Source digests re-checked after the batch.

## Addendum 1 (2026-10-13 01:0x KST, after the N39 screen; recorded BEFORE the follow-up cells)
**Screen result** (`stageK1/SUMMARY.md`): on the S2c base, K1dG0 passes P-DELTA_obj against G0 (+.470 / +.580 / +.468; also
≥ T against the gate-ON base: +.547 / +.192 / +.382), P-RET (−.005 vs G0; −.011 vs the gate-ON base = user zone) and P-HEALTH;
the stratified reading keeps the sign. K1d (gate ON) on S2c: +.512 / +.032 / +.288 (2/3 ≥ T, robust sign 3/3). Nothing passes on
the S1v base (K1t +.02–.08). Per the pre-registered stability rule the passing configuration is now run at the second length and on
NUS before any claim; Flickr N4 is added as reported-only (cheap).
**Follow-up cells (36):** base S2c; arms G0, K1d, K1dG0 (K1t dropped: not the passing path); COCO N44, NUS N4 and N9, Flickr N4;
seeds 42–44. Same flags (share .5, τ₂ .025, notext, --disable_global_gate), same endpoints (T COCO .18, NUS .15, Flickr reported);
base for K1dG0 = G0 at the same length, for K1d = the Stage S2 S2c cells; reference captions v3 (`a3_v2_s2`); the old captions
as the secondary reading. Claim-level reading: pass at N39 AND N44 on COCO, and on NUS at both lengths, before anything is
called a result; the gate-OFF requirement is a structural change and goes to the user.

## Addendum 2 (2026-10-13 16:3x KST, after the T1/T2 result; recorded BEFORE the cells): four flag-only follow-ups of K1′d on COCO N39
User decision 2026-10-13 ("1~4를 바로 시작"). All cells seeds 42–44, COCO N39, 7,200 s, K1d flags = `--text_code_kl_share 0.5
--text_code_kl_share_tau 0.025 --text_code_kl_path notext` unless stated; gate ON (the retrieval-free setting of the follow-up).
| arm | base command | delta | question |
|---|---|---|---|
| K1d0 | S2c | `--text_code_kl_path notext` with `--text_code_kl_share 0` (no sharing) | the K1′d control never run: is the gain the deployment PATH or the cross-image SHARING? |
| K1dDV | S2c | K1d + `--routing_key_source packed_dense --patch_value_source dense` (S2 captions on dense keys and values) | the K1′ screen confounded dense values with the old captions |
| K1dT1b | S2c | K1d + `--cibhash_dynamic_tau_alpha 0.9 --cibhash_dynamic_tau_space transformed` | does the retrieval-free whitened-space temperature add to K1d? |
| S2nK1d | S2n (colour words stripped) | K1d flags | NUS S2n was the one consistent object-axis signal of Stage S2 |
Bases: S2c N39 (K1d0, K1dDV, K1dT1b) and S2n N39 (S2nK1d), the Stage S2 cells; comparison row = the K1′ screen's K1d. Endpoints as the
stage: P-DELTA_obj (3/3 ≥ .18), the declared pooled reading (mean ≥ .18 and 2/3 > 0), P-ROBUST, P-RET, P-HEALTH, labels evaluation-only.
Reading fixed now: if K1d0 ≈ K1d, the cross-image sharing adds nothing and the lever is the path alone; if K1d0 ≈ base, the sharing
is necessary. No new source code; no gate/smoke needed (every flag was exercised in a scored cell before).

## Addendum 3 (2026-10-13 18:0x KST, after addendum 2; recorded BEFORE the cells): stability protocol for K1d0
User decision 2026-10-13 ("후보 1의 안정성 확인을 진행"). K1d0 = S2c + `--text_code_kl_path notext --text_code_kl_share 0` (the
existing own-caption text_code_kl on the caption-free forward; no sharing; gate ON). Cells: COCO N44, NUS N4 and N9, Flickr N4,
seeds 42–44 (12); base = the Stage S2 S2c cells at the same length. Endpoints as addendum 1 (T COCO .18, NUS .15, Flickr reported;
3/3 primary; the declared pooled reading mean ≥ T and 2/3 > 0 as secondary; P-ROBUST; P-RET; P-HEALTH; labels evaluation-only).
Claim-level reading unchanged: pass at N39 AND N44 on COCO and at both NUS lengths before anything is called a result.
