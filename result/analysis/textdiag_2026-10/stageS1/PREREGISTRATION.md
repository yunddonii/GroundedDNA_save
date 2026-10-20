# Stage S1 pre-registration — dense-grounded routing keys (plan v2.1 §0.4 S1)

Written 2026-10-09 (KST) before any S1 training cell. Branch `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`.
Approval: plan v2.1 (user, 2026-10-09: "S1 proceeds if D7 passes"); the S0 pass rule is TRUE on all four conditions
(`stageS0/SUMMARY.md`). Records: `result/analysis/textdiag_2026-10/stageS1/` (worktree) and the main-tree bundle
`/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009/`; run directories in
`/home/yschoi/GroundedDNA/result/`. Everything below is descriptive (n = 3 seeds); no significance test is claimed.

## Change (base + one delta)
- **Base B1n (`S1b`)** = the B1 (H2) command of each dataset (Flickr `stage3/cmds/td3_B1_s*.cmd`, NUS `td3_nus_H2_s*.cmd`,
  COCO `td3_coco_H2_s*.cmd`) on the S1 compact cache with `--routing_key_source packed_residual`: router keys = values =
  the residual-stream patch tokens, i.e. B1 itself, on freshly drawn augmented views.
- **Arm S1d** = B1n + `--routing_key_source packed_dense`: the Sinkhorn router's cost (and the routing plan) uses the
  ClearCLIP-style dense patch tokens, passed through the same visual adapter; slot pooling, every loss, the codebooks
  and retrieval use the residual tokens exactly as in B1n.
- **Deviation from the plan text** (plan v2.1 named `--routing_key_cache_dir <dense cache>`): (1) one packed cache
  ([residual | dense] per patch, 2 × 768) instead of a second cache, so one loader path serves training, evaluation and
  scoring and the keys always come from the same augmented image as the values; (2) the source cache's augmented views
  cannot be regenerated exactly (batch size and worker count were not recorded), so both halves of every view were
  drawn anew and the base is re-run on the same cache (B1n) instead of reusing the B1 runs. B1n − B1 is reported as a
  sanity check of the resampled views (no rule).
- **Caches** `/home/yschoi/gdna_cache_dense/{flickr25k,nuswide,mscoco}_clip_tokens_s1` (`build_s1_cache.py`): rows =
  train_all (+ the 1,500 Flickr evaluation-DB rows used by the 2,000-row A3 scoring); all positive controls pass
  (residual half and global = source cache, cos 1.0 on every row; dense half = S0 `clear768` exactly; augmented views
  differ from the plain view and re-draw exactly; text rows byte-identical; the real loader admits the cache and the
  train split maps onto it with the same image ids).
- **Code** `config.py`, `model_siglip2.py`, `train_siglip2.py` (`--routing_key_source`, default `residual` = no change;
  packed modes refuse an unpacked cache and vice versa, the live encoder path, non-Sinkhorn routers,
  `--residualize_visual_for_routing`, `--visual_adapter_after_router`, `--bidirectional_token_prune`). Tests
  `tests/test_routing_key_source.py` (23 pass); sandboxed mutant battery 15/15 killed by the expected tests, real files
  unchanged (`stageS1/mutants_s1.json`). The code is NOT committed at launch (the commit was refused by the session's
  permission check on 2026-10-09; left for the user); `stageS1/SOURCE_DIGESTS.txt` pins the sha256 of every source
  file the trainer imports at launch, re-checked after the last cell.

## Gates (before the batch)
- **G1 default-flag gate.** The B1 Flickr seed-42 command, original cache, new code (`td1_flickr_S1gate_s42`) must
  reproduce `td1_flickr_H2_s42`'s `log.csv` exactly (every column, every epoch).
- **Smoke.** Flickr seed 42, `S1b` and `S1d` at N = 4: `args.txt` shows `routing_key_source`, the S1 cache for both
  cache options, `hash_target_mode siglip_cos`, `use_gumbel_softmax False`, `num_semantic_parts 5`; `log.csv` complete;
  A3 v2 (2,000 rows) and d4d6 run on both. These two cells are the first cells of the batch, not extra cells.

## Cells (36)
Seeds 42/43/44 × arms {S1b, S1d} × lengths {N, N+5} × datasets: Flickr and NUS N = 4 and 9 (Sinkhorn horizon 5 and 10),
COCO N = 39 and 44 (horizon 40 and 45). All other flags = the dataset's B1 command (`make_cmds.py --check` proves the
only differences are tag, the two cache options, `--routing_key_source`, `--stop_after_epoch`,
`--sinkhorn_schedule_horizon`). Tags `td1_<flickr|nus|coco>_<S1b|S1d>_N<len>_s<seed>`. Launcher
`stageL/run_queue_main.sh` (per-cell timeout: Flickr/NUS 2,400 s, COCO 7,200 s), idle GPUs only (nvidia-smi first).

## Endpoints (deployed codes unless stated)
Scoring as in Stage 3: A3 v2 with the same reference captions and text caches (Flickr 2,000 rows = 500 validation +
1,500 evaluation-DB; NUS-WIDE and MS-COCO all validation rows), d4d6, and D7c on MS-COCO.
- **Primary (claim scope fixed by the user and by S0/D9):** S_obj = mean deployed **codon** R over the kept object axes —
  MS-COCO {primary object, secondary object}; NUS-WIDE {primary object} (secondary object fails the probe rule, .024).
  Flickr25K is reported only.
- **P-DELTA_obj:** S_obj(S1d) − S_obj(S1b) ≥ T (MS-COCO .18, NUS-WIDE .15) on 3/3 paired seeds, **at N and at N+5**.
  Note: on MS-COCO the S0 probe headroom over B1 averages exactly .18 over the two object axes (+.110 and +.249), so a
  pass requires the deployed codon R to reach the frozen-CLIP probe level on both axes; the probe is not a hard bound
  (Flickr B1 exceeds it), but the bar is high and fixed now.
- **Secondary:** deployed codeword-level R on the same axes; four-axis S (codon and codeword); axis-exclusive S; R on
  every axis; d4d6 train/deploy codeword agreement; caption-routed S.
- **P-RET:** mean validation mAP@R over seeds of S1d ≥ S1b − .008 (pass); −.008 to −.03 = user decision; < −.03 =
  the arm stops. Applied per dataset and length.
- **P-HEALTH:** dead codewords ≤ max(.30, S1b + .05) and unique codes ≥ S1b − .08 on every seed.
- **Mechanism (MS-COCO, D7c on the 306 D7b images):** slot-1 mass ratio on the named object and slot 1 − mean(slots
  2–4), deployed and caption-routed, S1d vs S1b, with image bootstrap CIs (`stageS0/d7c_router_mass.py`, which now maps
  compact-cache rows back to source rows; on the original caches it reproduces the S0 output exactly). Expected
  direction S1d > S1b.

## Verdicts (plan v2.1 §0.6)
- **Pass:** MS-COCO P-DELTA_obj at both lengths + P-RET + P-HEALTH. NUS-WIDE is the replication (pass/fail stated
  separately); the adoption decision goes to the user either way.
- **F-B:** the trained router's grounding rises (S1d deployed slot-1 ratio above S1b's on 3/3 seeds) but P-DELTA_obj
  fails → R1 (no cross-image term in the objective) is the binding cause; the K1 decision goes to the user.
- **F-A′:** the trained router's grounding does not rise either → dense keys do not survive the adapter; S1 closed.
- Retrieval or health failures end the arm as in §4; no rescue tuning.
