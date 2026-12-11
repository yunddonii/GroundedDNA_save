# Native-DNA predecessor baselines at 15 bases, validation only: survey and run plan

Written 2026-12-03 00:12 KST. Revised 2026-12-03 ~01:00 KST after supervision review 36fbb4c4. Changes: separate
smoke-only selection check; PRIMO predictor fetched and converted (sha matches the pin); G2 described as
score-reproduction only; provenance / cos-1.0 / cost wording. Implementation: `/home/yschoi/gdna_native_dev`; commands
in `stageNDB/NATIVE_RUN_PACKAGE.md`. Survey only: no training, no GPU, no source file edited. The only things run were CPU reads,
a split/order check, the provenance check function and short `/data` probes. Nothing in this file has been executed as a plan yet.

Methods: `bee2018` (DNA24), `bee2021` (PRIMO), `koike2024` (DATE/DAC), `koike2026` (TCBB). Seed 42 × {MSCOCO, NUSWIDE, Flickr25k}
= 12 cells. Population: validation queries vs the opt_train gallery (COCO 1000/9000, NUS 1050/9450, Flickr 500/4500), in the order of
`stageSR/out/codes_attempt2_20261125/CURRENT_<ds>_s42.npz`. Endpoint: one global-first (GF) projection on the final codes.

## 0. Which copy was read

- Code read from `/home/yschoi/gdna_textdiag`. `scripts/run_native_dna_p0.py` (6030a5a5), `scripts/train_native_dna_baseline.py`
  (ebd4dd98), `baseline/native_dna.py` (3a0c49c4) and `scripts/convert_primo_predictor.py` (fd5d299f) are byte-identical in
  `/home/yschoi/GroundedDNA`. Line numbers below are valid in both trees.
- `baseline/NATIVE_DNA_BASELINES.md` differs only in three link paths (lines 184-185, 208-209, 255-256).
- **The trees differ in the trainer's dependencies.** The 8 implementation files pinned by the 2026-09-11 campaign
  (`run_native_dna_p0.py:244`) match the executed SHAs in **GroundedDNA for all 8**. In gdna_textdiag, 3 differ:
  `baseline/base_model.py` (b468fd92 vs exec 67ca331c), `dna_utils/bio_constraints.py` (d523a9a2 vs f7863bd3) and
  `dataloaders.py` (bcea1dd5 vs fa754590). So run from a frozen copy of GroundedDNA (§2.3), not from textdiag and not from
  `/home/yschoi/gdna_ndb_dev`, whose `base_model.py` and `bio_constraints.py` were changed for the quaternary arm.

## 1. Can stored 15-base codes or checkpoints be read? No. A re-run is required.

The campaign the user means is `/data/yschoi/gdna_native48_v1`: 48 cells, outer rc 0, 21005 s, end 2026-09-11 01:08:12
(`GroundedDNA/docs/TODO_reexperiments.md:289-305`, launcher `GroundedDNA/scripts/launch_native48.sh`). It ran on the strict cache
`/data/yschoi/groundeddna_cache_v6prov/<ds>_clip_tokens`, with the old minimum-Hamming DP projection.
The older `/data/yschoi/groundeddna_native_p0_15base_attempt_20260813T181511` (legacy cache) is the root that
`NATIVE_DNA_BASELINES.md:294-325` describes.

| probe at 2026-12-03 00:05 KST (`timeout 8`, one attempt each) | result |
|---|---|
| `ls /data/yschoi/gdna_native48_v1` | EIO |
| `head /data/yschoi/gdna_native48_v1/aggregate/native_p0_aggregate.json` | EIO |
| `ls /data/yschoi/groundeddna_native_p0/artifacts`; `head .../primo_yield_predictor.npz` | EIO |
| `ls .../groundeddna_native_p0_15base_attempt_20260813T181511/runs` | names listed (cached metadata) |
| `ls` of one cell in it; `head .../stage1/selection.json` | EIO |

- **Local copies.** `GroundedDNA/result/final_result_for_paper__previous_20260915T204135/03_main_baselines_native_dna_15base/`
  holds the following for all 48 cells: `native_p0_run_manifest.json`, `native_p0_protocol_identity.json` and the
  official-test `evaluation_native_dna.json`. Its `run_dir` entries are symlinks into `/data`.
  It holds **no codes, no checkpoints and no stage-1 eval JSONs**.
- **Even readable, the stored extractions would not serve.** They come from the full-train refit model on the official
  query and database, not from the stage-1 E\* model on our validation population.
- **What is usable locally:** per-cell stage-1 E\* and best validation raw mAP@R. They serve as a reproduction anchor (§5).

| seed 42, 09-11 stage 1 | COCO E\* / val raw | NUS E\* / val raw | Flickr E\* / val raw | candidates |
|---|---|---|---|---|
| bee2018 | 4 / .534687 | 9 / .689319 | 9 / .699446 | 13 |
| bee2021 † | 99 / .517996 | 99 / .689531 | 94 / .707215 | 20 |
| koike2024 (S) | 149 / .549016 | 149 / .691639 | 149 / .767833 | 30 |
| koike2026 (S) | 864 / .557997 | 849 / .788491 | 749 / .845503 | 200 |

In every cell, `train.txt` hashes equal the 09-11 split artifacts. The 09-11 runtime was python 3.10.20, numpy 2.2.6 and
torch 2.6.0+cu124, the same as `dna_hashing` today.

## 2. Re-run plan

### 2.1 Features, and whether the substitute caches satisfy the driver

- **Features: the CLIP cache only. No VGG.** The driver audits and binds `meta.json`, `image_ids.json` and
  `visual_global.f16.npy` (`run_native_dna_p0.py:379-428`).
  - The trainer reads `visual_global[rows]` (`train_native_dna_baseline.py:132-133`; `base_model.py:453-461`).
  - Original protocol vs this adaptation: VGG16-FC2 is replaced by cached CLIP features (`native_dna.py:16-20`). The dense
    hidden width is D/2 = 256, where PRIMO and Koike used 2048 (`train_native_dna_baseline.py:480-484`; `native_dna.py:219-221`).
  - DNA24 fits PCA-10 on opt_train (`:145-165`).
  - DNA24 and PRIMO take their pair threshold as the 0.1 quantile of opt_train feature distances (`:641-646`, flag `:543`).
- **The substitute caches** are COCO 10000×512, NUS 10500×512 and Flickr 6500×512, all f16, CLIP ViT-B/16.
  - Their `meta.json` names `source_cache` = the same v6prov caches the 09-11 run used, and records a positive control
    PC-B "global vs source global, cos 1.0". That is a **metadata claim** written by the cache builder; the source is
    unreadable (EIO), so it was not re-checked element-wise here.
- **Checked on CPU today:** the trainer's own split reproduces CURRENT exactly for all three datasets. "Own split" means
  `CachedFeatureDataset(train)`, then `carve_val_indices(labels, .1, 42)`, then `restrict_to`
  (`train_native_dna_baseline.py:589-608`), with `--dataset_root /home/yschoi/GroundedDNA/dataset`.
  - It equals CURRENT's `q_rows`/`g_rows`, its **absolute** `q_paths`/`g_paths` strings, its labels and its order.
  - No train row is missing from the caches.
- **The caches pass the driver's strict-provenance FUNCTION.** `_strict_cache_provenance_reasons(meta)`
  (`run_native_dna_p0.py:353`) returns `[]` for all three caches. This checks metadata fields and one weight-file hash; it
  does **not** verify the caches' image or transform lineage. What it checks:
  - `canonical_transform` is present;
  - the HF revision is a 40-hex string;
  - the weight file is present and its SHA matches.
  - So `legacy_cache_missing_strict_provenance` is **not** raised.

### 2.2 Gates that refuse, and how the runs are labelled

- **Driver refusals.**
  - Any blocker stops the driver unless `--allow-main-ineligible-diagnostic` is passed (`run_native_dna_p0.py:1419-1429`).
  - `bee2021` always adds `primo_frozen_predictor_length_transfer` (`:264`, `:1422`). PRIMO therefore needs the flag even for
    `--dry-run`.
  - An existing cell root is refused (`:1451`).
  - The trainer refuses a non-empty `--out` (`train_native_dna_baseline.py:576-582`).
- **Do not run the driver for real.** After stage 1 it always launches the refit and the official test extraction
  (`run_native_dna_p0.py:1500-1539`). That is forbidden here.
  - It would also fail: the substitute caches hold train rows only, so the refit's test/database construction raises
    `cache miss` (`base_model.py:583`).
  - Use the driver **only as `--dry-run`**. It prints the exact stage-1 argv and writes nothing except the `/tmp` hash memo
    (`cache_provenance.py:87-104`).
- **The trainer has no eligibility flag.** The sealed aggregator and method lock cannot admit stage-1-only cells.
- **Labelling.** Every cell record therefore carries:
  - `main_protocol_eligible: false`;
  - `blockers: [validation_only_stage1_no_refit_no_official_test, substitute_train_only_cache]`;
  - plus `primo_frozen_predictor_length_transfer` for bee2021.
  - These are exploratory, seed-42, validation-only diagnostics.

### 2.3 Frozen code copy (new, must not exist)

`/home/yschoi/gdna_native_dev/` is built like `gdna_ndb_dev/COPY_MANIFEST.json`: named code files only, copied (not linked)
from `/home/yschoi/GroundedDNA`. It contains:
- `baseline/*.py`;
- `dna_utils/*.py` (the package `__init__` imports the whole set);
- `scripts/{train_native_dna_baseline,run_native_dna_p0,convert_primo_predictor}.py`;
- `val_split.py` and `dataloaders.py`.

Gates before any cell runs:
- the 8 pinned files hash to the 09-11 exec SHAs (67ca331c, 3e137fa7, 3a0c49c4, fa754590, f7863bd3, 6030a5a5, ebd4dd98, 95e415c6);
- the loaded-module set is recorded at the smoke.

### 2.4 Exact stage-1 command per cell (= the driver's stage-1 argv, `run_native_dna_p0.py:527-604`, `:1458-1476`)

```bash
cd /home/yschoi/gdna_native_dev
GDNA_NATIVE_DNA_BASES=15 CUDA_VISIBLE_DEVICES=$GPU /home/yschoi/.conda/envs/dna_hashing/bin/python \
  scripts/train_native_dna_baseline.py --method $M --dataset $DS --setting setting1 \
  --dataset_root /home/yschoi/GroundedDNA/dataset --cache_dir $CACHE --out $LANE/${M}_${DS}_15nt_s42/stage1 \
  --length 15 --epochs $H --eval_period 5 --val_split_ratio 0.1 --val_split_seed 42 --selection_metric neural_raw \
  --gc_min 0.4 --gc_max 0.6 --max_run 3 --device cuda:0 --seed 42 --num_workers 4 --extract_batch_size 512 \
  --query_chunk 64 --grad_clip 0.0 [--primo_predictor_npz $PRED   # bee2021 only]
```

- **Horizons** `H` (`run_native_dna_p0.py:136-177`): bee2018 65, bee2021 100, koike2024 150, koike2026 1000.
- **Caches** `CACHE` (one per dataset):
  - `/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f`
  - `/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f`
  - `/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f`
- **Before launch**, diff each argv against
  `run_native_dna_p0.py --dry-run --cache-dir $CACHE --dataset-root /home/yschoi/GroundedDNA/dataset [--allow-main-ineligible-diagnostic --primo-predictor-npz $PRED]`.
  Only `--out` may differ.
- **E\* rule (the methods' own raw rule).**
  - Candidates are evaluated every 5 epochs on val vs opt_train.
  - The metric is **neural_raw** base-Hamming mAP@R with R = 5000 (stable-sort AP; `train_native_dna_baseline.py:238-262`, `:686-698`).
  - The earliest maximum wins (`score > best`, `:697`). No projection enters the selection.
  - For koike2026 the selection uses the argmax before the author's homopolymer (HP) heuristic, as in the sealed P0
    (`run_native_dna_p0.py:780`).
- **After stage 1**, call `run_native_dna_p0._verify_selection(stage1_dir, ..., protocol=15)` (`:739-856`) and save its return
  as `selection_audit.json`. It re-derives E\* from every `eval_val_epoch_*.json`, checks the config and split, and hashes every
  candidate checkpoint. This file plays the role of NDB's `p0_selection_only.json`.
  - Revision (supervision 2026-12-03): `_verify_selection` checks the full source horizon and its exact grid, so it serves
    the 12 real cells only. Smokes (10 / 5 epochs) use a separate smoke-only check with the stated short grid
    (`native_select_audit.smoke_verify`). A smoke record carries `is_estar: false` and is never registered or scored as an E\*.

### 2.5 E\* code extraction for exactly our population, then GF once

**`native_extract_estar.py`** (new, ~120 lines) is adapted from `/home/yschoi/gdna_ndb_dev/ndb/ndb_extract_estar.py`. That
extractor cannot be used as is: it builds `base_model` hashing models from `config['bit']` (`:50-78`).

- **Population.** The same as `ndb_extract_estar.py:57-64`, which equals CURRENT (§2.1).
- **Model.** Rebuilt with the trainer's `_build_model(..., loading=True)` and a strict `load_state_dict`
  (`train_native_dna_baseline.py:145-197`).
- **Codes.** `native_dna.extract_native_codes` (`:493-528`) returns canonical A,C,G,T indices, the same 0..3 map as CURRENT and GF.
  - For koike2026, save both the author-HP deployment codes (max_run 4) and the neural_raw codes.
- **Output keys** follow `apply_gf.py`: `q_bases g_bases q_paths g_paths q_labels g_labels`. The sidecar JSON carries
  `npz_sha256`, the checkpoint SHA, the epoch file and the code rule.
- **Refusal gates.**
  - (G1) The checkpoint SHA equals `selection_audit.selected_stage1_checkpoint.sha256`.
  - (G2) The neural_raw mAP@R recomputed with `native_dna.evaluate_base_retrieval` (R 5000, same device type as stage 1)
    equals `eval_val_epoch_{E*}.json["neural_raw"]["mAP_at_R"]` within 1e-12. For koike2026, `paper_hp_postprocessed` too.
  - (G3) Paths and labels equal `CURRENT_<ds>_s42.npz` in order (as `ndb_score.py:180-191`).
  - (G4) Codes are int, shape [N,15], values 0..3.
- **GF.** Run `/home/yschoi/gdna_ndb_dev/ndb/apply_gf.py` unchanged, as its own process, once per raw file. It calls
  `stageRA/slot_aware_projection.gf_batch_project_to_valid` (`:96`) and asserts 100 % compliance (`apply_gf.py:35-37`).
- **koike2026 projection (pre-specified now).**
  - Primary: GF on the author-HP output, following the sealed precedent "common projection consumes the HP output"
    (`NATIVE_DNA_BASELINES.md:351-353`).
  - Sensitivity row: GF on neural_raw.

### 2.6 Scoring, figure, interpretability (CPU only, from stored arrays)

- **`native_score.py`** (new) imports `stageNDB/ndb_score.py` (sha 7d3f38bf, pinned in `SCORING_MANIFEST.json`) for `Ctx`,
  `score_codes`, `a_layer_flat` and `boot` (`:160-219`, `:332`).
  - It copies NDB's positive-control block (`:371-400`): the CURRENT/CPD values must equal SRB_DNA, NF_DNA, COL_TIES and
    CS_RESULTS records exactly.
- **Columns per cell.**
  - RAW E\* value (the selection value, labelled as such).
  - **GF mAP@R**: tie-aware AP@R, R 5000 (`stageSR/sr_metrics.py:55`), relevance = at least 1 shared label.
  - Tie statistics and mean GF edits.
  - **COCO only:** caption-similarity s@10 (`stageCS/cs_score.s_at_k`, embeddings 4a0f1353) and the whole-code SR A-layer AP
    for O / O-p / A / L. Whole-code means the full 15 nt; baselines have no slots.
- **Comparisons with CURRENT s42** (and CPD s42) use a paired query bootstrap, B 2000, as in NDB. They are **descriptive only**.
  - The U0-FD panel (DNA24, PRIMO) and the S panel (Koike) are reported in separate tables.
- **`fig3n.py`** is modelled on `stageVIZ/fig3b.py`.
  - It replays the `make_figs.py` RNG (SEED 20261130, `:25`), so the 4 queries and the gallery tie permutation are identical.
  - Datasets: COCO and NUS only. Flickr has no fig3 template.
  - Gates (as fig3b): the replayed queries and picks equal `out_20261201_gf/figs_record.json`, and CURRENT's top-10 equals the
    stored fig3 lists.
  - Rows are fixed now, not chosen by result: CURRENT, DNA24, PRIMO-15 †, Koike 2024 (S), Koike 2026 (S).
  - Native GF codes are used directly; fig3b's `gf(pack(bits))` step is dropped.
  - Also reported: mean P@10 over all eligible queries, under the same tie rule.

## 3. PRIMO, and Koike's supervision

- **PRIMO needs the converted predictor.** The trainer refuses without it (`train_native_dna_baseline.py:490-497`); so does the
  driver (`run_native_dna_p0.py:1412-1415`).
  - The pinned converted file `/data/yschoi/groundeddna_native_p0/artifacts/primo_yield_predictor.npz` (a17d51f2…) is **EIO**.
  - No `yield-model*` or `primo*` predictor file exists under `/home/yschoi` (find, 2026-12-03).
- **Step 0: done 2026-12-03 00:29–00:33 KST.** The `.h5` was fetched over HTTPS from GitHub's media host at the pinned commit
  into its own directory, `/home/yschoi/gdna_native_dev/artifacts/primo_src/`. Its LFS pointer has oid fb81610f… and size 53,600.
  - The file is 53,600 bytes with sha256 fb81610f…c580.
  - The frozen converter wrote `/home/yschoi/gdna_native_dev/artifacts/primo_yield_predictor.npz` with sha256
    **a17d51f2…133f, the pinned value**. Both files are read-only.
  - The original step, for reference:
  - Fetch `yield-model.h5` from `uwmisl/primo-similarity-search`, tag `pub`, commit 5cf3656b (Git LFS), or from Zenodo
    10.5281/zenodo.5090717.
  - Gate: 53,600 bytes and SHA-256 `fb81610f…c580` (`NATIVE_DNA_BASELINES.md:118-125`).
  - Convert with `scripts/convert_primo_predictor.py`; h5py 3.14.0 is in the env.
  - numpy 2.2.6 `savez` was checked byte-deterministic today, and numpy is the same version as on 09-11. So the output should
    hash to `a17d51f2…`. If it does not, stop and report; do not proceed silently.
- **What `primo_frozen_predictor_length_transfer` means at 15 bases.**
  - The official predictor was fitted to NUPACK yields of 80-nt pairs at 21 °C and 1 nM (`native_dna.py:308-315`;
    `NATIVE_DNA_BASELINES.md:143-146`). Here it is frozen and applied unchanged to 15-nt soft codes.
  - PRIMO's per-epoch NUPACK relabelling and predictor refit are not performed (`run_native_dna_p0.py:202-215`).
  - The stack runs at L ≥ 11 (`native_dna.py:327`). At L = 15 it sees 13 three-mer windows, pooled to 4, then 2 conv
    positions; at 80 nt the conv sees 24 positions.
  - So the encoder is trained against a yield proxy that is not calibrated for 15-mers. PRIMO-15 is diagnostic-only;
    the 09-11 campaign likewise kept all 12 PRIMO cells out of main (`TODO_reexperiments.md:307-309`).
- **Koike is supervised (`S`).** koike2024 and koike2026 use ground-truth train labels.
  - Positives are pairs sharing any label (`native_dna.py:104-111`), mined as semi-hard triplets.
  - `NATIVE_DNA_BASELINES.md:18-21, 54-58` sets the rule: never rank Koike as a U0 or label-free baseline, and never pool it
    with CURRENT or the U0-FD panel.
- **DNA24 and PRIMO are `U0-FD`:** pseudo-pairs from opt_train CLIP feature distances; no labels in the objective.

## 4. Cost

- **Source.** Only the 09-11 campaign wall clock exists. It used the same code and features on 4 GPUs, and each cell ran
  stage 1 + refit + a full official-DB extraction + DP.
  - Start ≈ 2026-09-10 19:18 KST (end minus 21005 s). The strict36 parent finished 22:51:05 KST
    (`PHASE1_PHASE2_REAUDIT_2026-08-14.md:33332`); diagnostic12 ended 01:08:12.
  - Averages per cell (4 slots): strict36 ≈ 24 min; PRIMO ≈ 46 min.
- **Budget estimates for a stage-1-only cell. These are not bounds:**

  | method | estimate | basis |
  |---|---|---|
  | bee2018, koike2024 | ≤ ~24 min | strict36 average |
  | bee2021 | ≤ ~46 min, stage 1 ≈ half | refit was E\*+1 ≈ 100 epochs |
  | koike2026 | ≤ ~71 min | if it filled the strict36 wall |

  - 12 cells: a budget estimate of about 6 GPU-h, about 1.5–2 h wall on 4–6 GPUs. It is not a bound.
  - These are estimates from wall clock, not measurements. Concrete timeouts are fixed from the smoke timings: about
    ≥ 3× the measured epoch and evaluation time, scaled to each horizon.
- **GPU memory.** The models are tiny: dense 512→256→60 ≈ 147k parameters; DNA24 ≈ 100k plus PCA. Estimate < 1 GB per
  process including the CUDA context; measure at the smoke.
  - The runs are CPU-bound: numpy pair sampling, 4 DataLoader workers re-spawned every epoch, and a Python DP plus the HP
    heuristic at every evaluation. The machine has 128 cores and 6 × A6000.
- **Disk.** One checkpoint is 1.16–1.18 MB (09-11 manifests).
  - Candidates per cell: 13 / 20 / 30 / 200. That gives about 15 / 24 / 35 / 236 MB per cell, about 0.31 GB per dataset,
    and about 1 GB in total with codes.
  - Free on `/` now: 46 GB (95 % used).

## 5. Smoke, then lanes

- **S1: bee2018 NUSWIDE, `--epochs 10`.** This is the anchor: same code SHAs, split, versions and features.
  - The epoch-9 val raw must equal 0.6893193203167809 (the 09-11 E\*).
  - Optionally, bee2018 MSCOCO epoch 4 must equal .534687.
  - A mismatch means stop and report the drift.
- **S2: koike2026 Flickr25k, `--epochs 10`.** Exercises the HP path and gives timing.
- **S3: bee2021 Flickr25k, `--epochs 5`.** Exercises the predictor at L = 15.
- **Then** run the extractor, GF and the input-link checks on the smoke outputs. Refusal tests already pass on CPU fixtures
  (`gdna_native_dev/native/tests`):
  - G1: checkpoint bytes changed after the audit;
  - G2: a different model, re-audited; or the E\* eval JSON changed after the audit;
  - G3: roster order, roster labels, split.
  - G2 is a **score-reproduction** check only. It is not claimed to catch an edited code, because ranks and relevance can
    stay the same. An edited output is caught by the sha256 links: raw npz → sidecar; GF → raw; sidecar → audit;
    sidecar → E\* checkpoint (`test_scorer_links.py`).
- **Full run.** Use 6 lanes on idle GPUs (check `nvidia-smi` and leases with `lslocks` first), each a named tmux session with
  an outer timeout. The lane runner is adapted from `gdna_ndb_dev/ndb/run_ndb_lane.sh`: exclusive lane root, noclobber,
  `lane.status`.

  | lane | cells |
  |---|---|
  | L0 | koike2026 + bee2018, COCO |
  | L1 | koike2026 + bee2018, NUS |
  | L2 | koike2026 + bee2018, Flickr |
  | L3 | bee2021 COCO, NUS |
  | L4 | bee2021 Flickr, koike2024 Flickr |
  | L5 | koike2024 COCO, NUS |

  - All checkpoints are kept until scoring.
  - A failed cell is reported, not retried.
- **Reproduction anchor for all 12 cells:** new E\* and val raw vs the table in §1. This is descriptive; report every
  difference.

## 6. Risks, and what cannot be claimed

- **Not the sealed P0 protocol.** There is no refit and no official test. Results are seed 42 only, validation only and
  exploratory: no ranking claim, and no replacement of the paper's native table.
  - Never mix these values with the 09-11 official-test post-DP numbers. Those differ in population, model (refit) and
    projection (DP, not GF).
- **Koike is supervised.** Any CURRENT-vs-Koike statement must say "unsupervised vs supervised direct prior".
- **PRIMO-15 is a frozen 80-nt predictor transfer.** It is not a PRIMO reproduction.
- **DNA24 is a paper-based reimplementation.** The paper published no code; here it runs on CLIP features, not VGG, and at
  15 nt, not 30.
- **The selection statistic is not the endpoint statistic.** Selection uses stable-sort AP@R on raw codes; the endpoint is
  tie-aware AP@R on GF codes.
  - The trainer scores label-less queries as AP 0, while the GF scorer drops them. Flickr has 81 zero-label train rows.
- **koike2026's GF code follows the author HP heuristic.** That is a method-owned post-hoc step before our single GF; the
  raw→GF sensitivity row covers it.
- **E\* sat at the horizon end on 09-11** for bee2021 (2/3) and koike2024 (3/3), so the source horizon limits them.
  Extending the horizon would change the baseline protocol; that is an open user decision, not part of this plan.
- **Koike codes collide heavily.** The 09-11 official database had 0.2–6 % unique codes.
  - Top-10 lists inside tie groups are set by the fixed permutation, so the fig3 rows for Koike show little.
  - Report P(d10 = 0) next to them.
- **Interpretability readings are whole-code only.** No slot-level claim is possible for baselines. A-layer and s@10 are
  COCO only.
  - CURRENT trained with captions and the baselines did not. A caption-similarity (s@10) gap therefore partly reflects what
    information each method could see.
- **The substitute caches are not the 09-11 cache files.** Their global features equal the source (cos 1.0); the anchor in §5
  tests whether that is enough.
- **GPU nondeterminism** may still move E\*, even with the same library versions. The anchor will show it.
