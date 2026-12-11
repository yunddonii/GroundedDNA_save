# TW pre-registration: one window change of the confidence-adaptive top-p mask on the final CURRENT-BU0
(2026-12-10 KST; written before any BU0TW cell, probe, manifest, extraction or score exists.)

## 0. Order, scope, intent
- User order (2026-12-10, verbatim): "그렇다면, top-p mask 전략 관련 하이퍼파라미터를 튜닝하는 과정이 필요하겠네. 감사 에이전트와 논의하여
  적절한 방향으로의 튜닝을 논의하고, (늘릴지 혹은 줄일지) 각 데이터셋 마다 한 번씩만 설정 값을 바꿔보고 결과를 지켜보자. 결과는 (검색,
  해석성, 그리고 confidence를 갖고 patch가 배분되는지)를 지켜보자."
- Supervision decision: `audit_top_p_window_design_20261210.txt` (19:23:51 KST): direction and values agreed; base CURRENT-BU0; TR
  full-range flag OFF; entropy signal OFF; text_code_kl stays cosine; 9 runs; no what-if-based selection; no second value after results.
- **This is a window change of the final BU0 recipe, not the TR arm.** TR (12-09/10) changed the confidence signal's range with the
  window fixed; TW keeps the signal (s = 1 − q1) and moves only the window (a, b).
- **Intent (with direction).** Make the deployment allocation sparser: fewer local slots kept per patch, while the allocation keeps
  depending on the plan's concentration. Measure: deployment D route (= trainer validation) mean effective k **down** and one-slot share
  **up**; training T route secondary, same direction. Retrieval: a harm guard only (no expected gain). Interpretability: a hypothesis
  without a fixed direction (fewer slots per patch could make each slot's codon more specific, or could remove information a slot
  needs); it is reported, never turned into a verdict.
- Descriptive stage. No verdict on adoption, no adoption, no paper table (user decision 2026-12-07), no official / sealed test, no new
  candidate, no cleanup. A reasonable step toward fewer slots, not a proven optimum.

## 1. Arm, values, endpoints
- **BU0TW** = the BU0 command of the same dataset / seed (stageLRM, pinned) with ONLY `--tag` and the window replaced:
  | dataset | BU0 (a, b) | BU0TW (a, b) | one slot iff q1 ≥ b / (1 + b − a) | max kept slots |
  |---|---|---|---|---|
  | COCO | (.60, .95) | (.40, .80) | .704 → .571 | 4 → 3 |
  | NUS | (.40, .80) | (.30, .70) | .571 → .500 | 3 → 3 |
  | Flickr | (.60, .95) | (.40, .80) | .704 → .571 | 4 → 3 |
  (4 slots are kept iff q4 > 1 − b + (b − a) q1; at both new windows the right side is ≥ .30 > 1/4 ≥ q4, so k ≤ 3.)
- No flag added or removed (full-range flag absent = off; entropy signal off; cosine text_code_kl). Generator `gen_tw.py` refuses any
  other token difference (`--check`).
- Seeds 42 / 43 / 44; one value per dataset; nothing else is run after the results. Endpoints P = COCO e044 / NUS e009 / Flickr e009
  and L = e059 — two epochs of the same nine runs, never pooled; no best-epoch selection.
- Base for every comparison = the stored BU0 runs of the same dataset / seed (12-04/05), paired by seed.

## 2. Values chosen before any measurement of the arm; the what-if timing
- The values were proposed in the 19:16:32 discussion request. A what-if on the stored BU0 premask plans (same checkpoints, other
  windows) ran 19:21–19:23, after the proposal and before the supervision reply (19:23:51), and was sent at 19:24:11. It did not choose
  the values and is not a selection input; trained plans will move. For orientation only (D / T mean k on stored BU0 plans): COCO
  .4/.8 2.28 / 1.51, Flickr .4/.8 2.41 / 1.76, NUS .3/.7 1.69 / 1.34.
- **Retraction.** My 19:16 sentence "the mask barely varies with confidence" is withdrawn. It read the one-slot share only. The probe on
  BU0 shows a clear monotone relation in every route (Spearman(q1, k) about −.84 to −.92): more concentrated plans keep fewer slots.
  What is high at deployment is the LEVEL (COCO / Flickr keep 3–4 slots on about 77 % / 81 % of patches).

## 3. Readings (all fixed now)
### 3.1 Layer 1 — sparsity, and the retrieval harm guard (`table_tw.py`, from log.csv; no forward)
- Per dataset × endpoint × seed, BU0TW vs BU0: **met** if val mean effective k is lower AND val one-slot share
  (`val_routing_fraction_top1`) is higher; **partial** if exactly one holds; **not met** if neither; missing / non-finite → NOT
  ESTABLISHED. Primary = val (D route). Secondary = train (T route: caption-conditioned, stochastic training forward), same rule.
- Harm guard (identical to LRM / QR / EK / TK / TR; trainer RAW-code validation retrieval): D1 mean ΔmAP@R ≥ −.008; D2 not all three
  ΔmAP < 0; D3 mean Δunique ≥ −.05; D4 mean Δdead ≤ +.05; "no harm" iff D1–D4. Passing it is not a gain and not an adoption.
- Report only: free_plan_agree, base normalised entropy, duplicate rate, val codon_joint, train losses, EMA codeword usage.

### 3.2 Layer 2 — is the allocation driven by concentration? (`probe/conf_alloc.py` + `probe/probe_table.py`)
- Frozen probe (no training, no kept buffer update) on 36 checkpoints = {BU0, BU0TW} × 3 datasets × 3 seeds × {P, L}; ALL validation rows
  (train_all − opt_train); current source passed explicitly (GDNA_SNAP = the worktree; loader closure stageRA/router_probe.py +
  scripts/slot_role_probe.py, both pinned); plans read from `routing_matrix_premask` / `local_routing_matrix` (no instrumentation).
- Routes: **D** = `model.eval()`, no captions → routing_mode free_router (deployment, primary). **T** = `model.train(True)` with the
  image's own cached captions → routing_mode text, quantizer frozen_for_diag, a deterministic forward of the training-mode graph on the
  plain cached view (not a stochastic training step); any buffer updated inside the forward (text_prototype_ema) is restored and named;
  first-batch repeat must be bitwise equal and the state digest unchanged.
- Per patch: q = premask / max(premask row sum, 1e-12) = block 4e's P_prob (the production target_row_sum; exact because the fixed
  top-k / top-p masks, sparse OT and the perplexity mask are off, asserted from args.txt), q1 = max q, k = number of slots with post-mask
  mass > 0. **Eligibility (unchanged):** post-mask row mass t > 1e-12; rows at or below are counted (zero_or_tiny_rows) and excluded; t
  is used only for eligibility, never as the q denominator. Clamp / mass-preservation coverage is reported separately (report only):
  rows with premask mass ≤ 1e-12, premask-eligible rows excluded by the post-mask threshold, rows with kept premask mass ≤ 1e-12 (rescale
  clamp active), eligible rows whose post-mask mass differs from the target by > 1e-4 relative, and the largest relative deviation.
  Every premask / post-mask entry must be finite and ≥ 0, else the probe FAILS (no clamping). M = 4 local slots.
  (Corrected 12-10 before any run, supervision TW-PROBE-Q-DENOMINATOR: the first package divided by the post-mask row sum, which
  differs from the production target when a clamp is active; counterexample pre [.9, .3, .2, .1]e-12 at (.4, .8): production q1 .600,
  first version .667, same kept count, self-check passing.)
- Per route: share k = 1..4; mean k; one-slot share; normalised k-histogram entropy; k_constant; mean q1; per **fixed q1 bin**
  [0, .30, .35, .40, .45, .50, .55, .60, .70, .80, .90, 1.0] n and mean k (NA if empty); Spearman(q1, k) with average ranks for ties (NA
  if q1 or k is constant). Coverage: has_text share (T; one flag per image), inactive-slot share, zero/tiny rows.
- Entry validity (else every comparison using it is NOT ESTABLISHED): expected tag / epoch / routing modes; the arm's own window and
  full_range False; repeat and state checks true; self-check (k recomputed from q with the run's window = observed k) ≥ .999; identity
  with the trainer log: |probe D mean k − val_routing_mean_effective_k| ≤ 1e-4 and |probe D one-slot share − val_routing_fraction_top1|
  ≤ 1e-4; within a dataset all 12 entries share the same validation rows (sha256).
- Label per dataset × endpoint × route: "allocation by concentration observed in s/3" = seeds whose entry is valid, k is not constant and
  Spearman(q1, k) < 0, for BU0 and BU0TW separately; seeds with constant k are listed as saturated (NA) — not by itself a code error.
- Paired per seed (BU0TW − BU0): Δ mean k, Δ one-slot share, Δ mean q1, Δ Spearman (NA if either NA), per-bin Δ mean k.
- Limits: patches are not independent replicates — no patch-level significance test and no interval; a negative relation is not
  calibration or correct placement; no claim that a higher q1 gives fewer slots for every pair of rows.

### 3.3 Layer 3 — interpretability on validation (SR) + BIOG legacy retrieval + D-a (`sr/`)
- Derived from stageBI with the scorer kernels unchanged (`stageSR/sr_score.py`, `stageT2CT/score/t2_near.py` / `t2_table.py`,
  `stageRA/collision_decomp.py`, `stageV7/u2_usage.py`); stageBI's manifest / runner / out are not run or overwritten.
- 36 entries = {BU0, BU0TW} × 3 datasets × 3 seeds × {P, L}; codes = final BIOG DNA through `stageRA/postbio_score.py --mode BIOG --
  stageSR/sr_codes.py`, CPU. **Bridge:** each BU0 re-extraction on the current tree must equal the stageBI stored BU0 code array by
  array, bitwise, and its legacy mAP@R within 1e-9 (this also shows the TR-tree source changes, flags off, do not move extraction); a
  failed bridge stops that (dataset, endpoint) stream. Every entry: checkpoint bytes = runtime sidecar = manifest = PIN; runtime epoch =
  entry epoch; args / config unchanged; args window = the arm's window, full_range False (BU0: key absent = default False); verify
  gate: wrapper BIOG, cpu, same run / epoch dir, n_query / n_gallery, legacy = compat within 1e-9, every imported source pinned.
- Population = SR attempt-2: validation query vs opt_train gallery, COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500.
- One family **F3 = BU0TW vs BU0**, paired by seed (paired query bootstrap 1000 resamples, seed 0, uncorrected), never pooled.
- Report (`sr/tw_sr_results.py` adds what the inherited tables lack): **absolute** own-slot (B-layer) AP of BOTH arms per axis with
  chance AP and eligible n, and its change; A layer AP@R / P@10 / graded nDCG with chance; own − other; exact-share E1 / U1 / precision /
  lift with supports; near-share (Hamming ≤ 1) E1 / U1 / precision; coverage and judged exclusion; **BIOG 15-nt legacy retrieval**
  (validation mAP@R, R 5000) per arm / seed as its own block, separate from the trainer RAW mAP@R of 3.1; D-a (BIOG U/N, label-disjoint
  collision, codeword usage) per arm / seed.
- Limits kept: COCO axes O / A / L (O-p sensitivity row; A / L are caption-word proxies), NUS object / scene, **Flickr provisional**
  (reported, not read). A higher U1 is not an improvement. "3/3 with intervals above 0" is the strongest wording. No threshold becomes a
  verdict; the interpretability direction stays a hypothesis.

### 3.4 Reading rules common to all layers
- Report in the order intent → measure + expected direction → fulfilment per dataset / endpoint / seed → guards and side effects.
  Implementation (the run did what was intended), intended change (sparsity) and gain are judged separately. Post-hoc readings are
  labelled post hoc.
- Never pool datasets, seeds, P / L or routes. No best epoch. No second window value, no retry, no adoption from these results.

## 4. Execution (one chain, one attempt)
- Tree: the frozen TR tree (PINS_TR verified rc 0 on 12-10; TW changes no source). `PINS_TW.txt` (make_pins_tw.sh) = every PINS_TR path
  re-hashed + the stage TW inputs + the stageBI stored BU0 codes / sidecars used by the bridge. No source edit until the chain ends.
- Command: `GDNA_TMUX_STATE_DIR=<TD>/stageTW/tmux <TD>/stageT2CT/tmux_local_run.sh tw_chain_20261210 bash <TD>/stageTW/chain_tw.sh
  "<Gs>" "<G0 .. G5>" "<P0 P1 P2>"` (GPU indices chosen from nvidia-smi at launch; all six idle at 19:40).
  1. smoke — `run_tw.sh smoke`: BU0TW Flickr s42 stop 1 (1200 s) → `check_tw.py smoke` → SMOKE_OK.json (pass, same PIN sha).
  2. cells — `run_tw.sh cells`: 9 cells on 6 GPUs (COCO s42/43/44 7200 s each; NUS then Flickr per seed 7200 / 3600 s; kill-after 60;
     a queue stops at its first failure) → `check_tw.py cells` → size cap 2 GiB per run → PIN re-verify → CELLS_OK.json →
     `table_tw.py` (layer 1). Disk floor 27600 MiB before start.
  3. probe — `probe/run_probe_tw.sh`: 3 GPUs (one per dataset), 36 checkpoints × routes D, T, 1800 s each → 36 JSON → PIN re-verify →
     `probe_table.py` (layer 2).
  4–7. SR — `sr/tw_sr_manifest.py` → `sr/make_tw_sr_pins.py` (sources changed since PINS_BI must equal PINS_TR; manifest sha recorded in
     PINS_TWSR.json; the D-a cache files are the fixed 48 PINS_BI.json data paths, 16 per cache directory, each re-hashed and required
     to equal its PINS_BI record, no conflict, directories never listed — 12-10 correction TW-SR-FIXED-CACHE-ADMISSION before any run)
     → `sr/run_tw_sr.sh` (static identity of all 36 entries before any extraction; 6 CPU streams × 8 threads; caps SR
     2 GiB / D-a 200 MiB / 3 GiB) → `sr/tw_sr_results.py` (layer 3).
  Each step starts only on rc 0 of the previous one (chain rc 31–37 names the failing step); the outer timeouts are the intended total
  walltime budget of each step, not a bound above the sum of all inner maxima (wording corrected 12-10 before any run; values
  unchanged); nothing is retried, deleted or overwritten.
- Environment: `GDNA_NUM_SEMANTIC_PARTS=5`, `-u PYTHONPATH`, python `-I` where the tool allows; unsupervised siglip_cos, Gumbel off (args
  checked); /home ≥ 20 GB kept (41 GB free at 19:40; expected use ≈ 7.5 GB cells + < 3 GB SR + < 50 MB probe).

## 5. Checks prepared before the run (small; no broad suite or mutant repeats)
- `gen_tw.py --check`: 10 command files byte-equal to the generator; token diff vs BU0 = tag + window only.
- `check_tw.py`: static pre-verification on real artifacts — on the real TR Flickr s42 cell the args items fail exactly on window and
  full_range (negative); a scratch copy with the TW window and full_range False passes every args item (positive); the flag-off TR replay
  log passes the header item and fails the mechanism items (correct: no window change there).
- `probe/check_conf_alloc.py` 30/30 (block 4e replica, thresholds, Spearman ties / NA, guard on nan / inf / negative; after the
  q-denominator correction: the supervision counterexample (q1 .600, kept 1, clamp rows counted), normal-scale rows = production
  P_prob at three windows, a premask-floor row; a scratch mutant with the old post-mass denominator fails exactly the counterexample item);
  `probe/check_probe_table.py` 11/11 (valid; wrong window; log mismatch; validation-row mismatch; constant k; refusals; clamp coverage
  carried). A 4-image CPU run of the corrected probe on NUS s42 e009 (scratch output) ran both routes with the new args assertions:
  self-check 1.0, clamp rows 0, max relative mass deviation 1.9e-7 (4 images only; not a prevalence measurement).
- `sr/make_tw_sr_pins.py` fixed-cache correction, focused scratch check 12/12 on the real builder with a scratch output folder: real
  PINS_BI → 48 cache paths equal to the PINS_BI records and the same data map the pre-correction builder gives on today's bytes; an
  altered PINS_BI hash, a directory with 15 paths and a conflicting existing entry are refused (nothing written); the pre-correction
  builder accepts the first two (they show the check can fail). Pre-correction copies of the changed files are kept in
  `v1_preserved_039b0b1a/`; the first PIN list is kept as `PINS_TW_v1_039b0b1a.txt`.
- SR: manifest builder's BU0 half built on the real runs = stageBI records 18/18; sources changed since PINS_BI = 4, all equal to
  PINS_TR; attempt-2 data unchanged; stored BU0 codes 18/18 = their sidecar sha; `tw_sr_results.py` run on a renamed copy of the BI
  outputs reproduces the BI BU0 absolute summary (42/42, 39/42, same 3 exceptions) with 0 BU0 cross-check mismatches.
- `bash -n` on every shell script.

## 6. Recording
- MODI entry after completion (intent / measure / fulfilment / guards; layers 1–3 separately), plan row in mirror_plan_20261209.tsv +
  `mirror_main_bundles_20261209.sh stageTW`, STATE.md, reply-file entry, Korean report to the user.
