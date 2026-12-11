# Native-DNA run package: 3 smokes, then 12 cells (2026-12-03)

Written 2026-12-03 ~01:00 KST for the coordinator to launch. **Nothing has been run on a GPU.** No training has run.
Plan: `stageNDB/NATIVE_DNA_PLAN.md` (revised after supervision review 36fbb4c4).
Code: `/home/yschoi/gdna_native_dev` (a frozen copy plus `native/`).

## 0. What is fixed (sha256)

**Frozen copy.** `/home/yschoi/gdna_native_dev/COPY_MANIFEST.json` `d0cff28c…`.
- It holds 21 named code files copied from GroundedDNA.
- The 8 files pinned by the 2026-09-11 campaign equal the executed SHAs.
- The copied files were re-verified unchanged at 00:56 KST.

**New code in `native/`.**

| file | sha256 prefix | note |
|---|---|---|
| `native_select_audit.py` | `2a44174a` | |
| `native_extract_estar.py` | `9870aef0` | |
| `run_native_lane.sh` | `f5dcded5` | |
| `run_traced.py` | `f0b8ed20` | |
| `check_imports.py` | `0d52c8d9` | |
| `apply_gf.py` | `6f14559b` | byte-identical to `gdna_ndb_dev/ndb/apply_gf.py` |
| `verify_exec_manifest.py` | `803916a9` | byte-identical to the NDB file |
| `build_exec_manifest.py` | `e6362654` | |
| `plan_launch.py` | `fc943152` | |

**Executed-code manifest.** `native/EXEC_MANIFEST.json` = **`ebe7e12ada3b1e09d678a6a766aba566cd2407e2df605408cd5543d7867cb8a5`**, 36 files.
- Contents: the trainer, the driver (its `_verify_selection`), the audit, the extractor, `apply_gf`, `run_traced`, `check_imports`, the verifier, the lane script, the tmux wrapper, the frozen imports, and the textdiag GF imports.
- The lane checks this manifest at start and at end: the manifest's own sha, then every listed file.
- After each cell, the lane checks every module file that cell actually loaded (`run_traced` records → `check_imports`). An unlisted, changed or foreign file gives `rc=11`.

**PRIMO predictor.**
- Source: `artifacts/primo_src/yield-model.h5`, 53,600 bytes, `fb81610f…c580`. It was fetched over HTTPS from GitHub's media host at commit 5cf3656b; the LFS pointer oid is identical.
- Converted with the frozen converter to **`artifacts/primo_yield_predictor.npz` = `a17d51f2…133f`, the pinned value.**
- Both files are read-only.

**Scoring and figure.** Both were fixed before any native result existed.
- `stageNDB/native_score.py` `a63eabe9`; `stageNDB/fig3n.py` `d055bf66`.
- `stageNDB/NATIVE_SCORING_MANIFEST.json` = **`dbd0cb7f9f7cdbf41b837aa71cb16f0de0633771dbbb51919cf32ccfd46477c4`**, 22 files.
- Unchanged and only imported read-only: `ndb_score.py` `7d3f38bf` and the NDB `SCORING_MANIFEST.json` `3b3210ea`.

## 1. What a lane does

For each cell, on one GPU, `run_native_lane.sh` does the following:

1. **Stage 1.** Runs the frozen trainer with the sealed driver's stage-1 argv.
   - Full horizons: 65 / 100 / 150 / 1000.
   - Evaluates every 5 epochs on validation vs opt_train.
   - Uses the original objectives and seed 42.
   - There is no refit and no official test.
2. **Selection check.**
   - Real cells: the driver's unmodified `_verify_selection` derives E\* = the earliest maximum of the raw mAP@R.
   - Smokes: a separate check over the stated short grid. Its record carries `is_estar: false`, and a smoke result is never an E\*.
3. **Extraction** with gates G1–G4:
   - G1: checkpoint bytes;
   - G2: the stage-1 score is reproduced;
   - G3: split and the CURRENT roster order of paths and labels;
   - G4: code arrays.
4. **One global-first projection** (`apply_gf.py`). koike2026 is projected twice, fixed in advance:
   - primary: the author's HP output → GF;
   - sensitivity: neural_raw → GF.
5. **Import check** of everything the steps loaded.

The trainer's internal DP projection is a diagnostic only. It never feeds GF.

**Labels on every record.** `main_protocol_eligible: false`, with blockers:
- validation-only stage 1;
- substitute train-only cache;
- for PRIMO, also the frozen-predictor length transfer.

## 2. CPU evidence so far (no GPU, no training)

**Gate tests** (`native/tests`) run on fixtures: the real trainer `main()` with the training step replaced by a random parameter perturbation, in the pytest temp dir.
- Full suite: **33 passed, 1 skipped** in 928 s.
- The skipped test is the lane's "no predictor → rc=10" test. It passed in the first run (22 passed, 00:33 KST), before the predictor was converted; after conversion it would launch a real trainer, so it is skipped by design.
- After the lane's timeout change, the lane / tracing subset ran again: 6 passed, 1 skipped.
- Gates shown to fire, with their observed markers:

  | check | input that triggers it |
  |---|---|
  | smoke check "not the earliest maximum" | tampered smoke selection |
  | sealed `_verify_selection` (65-epoch fixture) "selection E\* is not the earliest maximum" | tampered selection |
  | smoke horizon refused | 7 epochs, or equal to the source horizon |
  | G1 | checkpoint bytes changed after the audit |
  | G2 | another model (re-audited) |
  | G2 | eval JSON changed after the audit |
  | G2 | author-HP value |
  | G3 | gallery order |
  | G3 | query labels |
  | G3 | split |
  | G4 | dtype / shape / range |
  | lane | bad specs, existing root, manifest mismatch (nothing runs), bad `NATIVE_CELL_TIMEOUT` |
  | `run_traced` | records imports and keeps the exit code |
  | `check_imports` | unlisted / changed / foreign files |

- Traced audit, extract and GF imports are all covered by the manifest.

**Scorer input links** (`test_scorer_links.py`) on a fixture lane. Each case is refused:
- one edited base in the raw codes (sha link to the sidecar);
- raw codes re-sealed without a new GF;
- an edited audit;
- a sidecar naming another checkpoint;
- stored GF ≠ a fresh projection;
- a missing `imports=OK` line;
- an edited koike2026 sensitivity file.

G2 is a score-reproduction check only. It is not claimed to catch edited codes.

**Dry runs** on a 12-cell fixture lane: 12/12 cells passed in 184 s, and every import check was OK.
- `native_score.py --allow-smoke-cells`: all positive controls pass. CURRENT and CPD reproduce the SRB / NF / COL_TIES / CS / A-layer records. All 12 cells were accepted, and the output is labelled DRY RUN.
- `fig3n.py`: queries, codon picks and CURRENT's top-10 equal the stored record for COCO and NUS. No image was missing.
- The numbers are meaningless, because the models are random.
- The outputs are in the session scratchpad only.

## 3. Smokes (the coordinator launches; pick idle GPUs first)

**Before launch:**
- `nvidia-smi`, and leases via `lslocks` (do not probe a lease by taking it);
- `df -h /` (needs ≥ 2 GB; 46 GB was free).

```bash
W=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh
L=/home/yschoi/gdna_native_dev/native/run_native_lane.sh
M=ebe7e12ada3b1e09d678a6a766aba566cd2407e2df605408cd5543d7867cb8a5
R=/home/yschoi/gdna_native_runs
mkdir -p $R/tmux_smoke $R/smoke
GDNA_TMUX_STATE_DIR=$R/tmux_smoke $W native_smoke_s1 env NATIVE_CELL_TIMEOUT=60m timeout 90m bash $L <GA> $R/smoke/s1 10 $M bee2018:NUSWIDE
GDNA_TMUX_STATE_DIR=$R/tmux_smoke $W native_smoke_s2 env NATIVE_CELL_TIMEOUT=60m timeout 90m bash $L <GB> $R/smoke/s2 10 $M koike2026:Flickr25k
GDNA_TMUX_STATE_DIR=$R/tmux_smoke $W native_smoke_s3 env NATIVE_CELL_TIMEOUT=60m timeout 90m bash $L <GC> $R/smoke/s3 5 $M bee2021:Flickr25k
# optional GPU-memory record while they run:
timeout 100m bash -c 'while sleep 5; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; done' > $R/smoke/gpu_mem.log &
```

**Status files:**
- `$R/smoke/sN/logs/lane.status` and `lane_selection.jsonl`;
- per cell: `logs/<tag>.log` and `logs/<tag>.imports.{train,audit,extract,gf[,gf_nraw]}.json`;
- tmux records: `$R/tmux_smoke/native_smoke_sN.{cmd,log,status}`. Their `.status` uses lowercase `rc=`.

**Pass criteria, checked after each smoke:**

1. **Lane status.** `lane.status` must contain, in this order:
   - `exec_manifest_start=OK`
   - `<cell> imports=OK …`
   - `<cell> rc=0`
   - `exec_manifest_end=OK`
   - `lane done rc=0`
2. **S1 anchor.** Same code SHAs, split, features and library versions as 09-11, so the epoch-9 value must reproduce the 09-11 E\* value:

   ```bash
   /home/yschoi/.conda/envs/dna_hashing/bin/python -I -c "import json; v=json.load(open('$R/smoke/s1/cells/bee2018_nuswide_15nt_s42/stage1/eval_val_epoch_009.json'))['neural_raw']['mAP_at_R']; print(v, v-0.6893193203167809)"
   ```

   - Expected difference: 0.
   - Any other value is reported as drift, and the 12-cell launch waits for a decision.
3. **Smoke audits** carry `is_estar: false`. In the extractor sidecars, `recomputed_raw_mAP_at_R == stage1_val_raw_mAP_at_R`; for koike2026 the author-HP values must also match.
4. **Input links**, as a dry run:

   ```bash
   cd /tmp && /home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNDB/native_score.py --lane-roots $R/smoke/s1 $R/smoke/s2 $R/smoke/s3 --allow-smoke-cells --out-prefix $R/smoke/NATIVE_SMOKE_DRYRUN --expect-scoring-manifest-sha256 dbd0cb7f9f7cdbf41b837aa71cb16f0de0633771dbbb51919cf32ccfd46477c4
   ```

   - The 3 smoke cells must be accepted with exit 0. The other 9 are listed as missing.
   - The output is labelled DRY RUN and is not a result.

## 4. The 12 cells: concrete timeouts from the smoke timings

`plan_launch.py` reads the three smoke lanes. It measures, per smoke:
- training seconds per epoch, from `log.csv`;
- seconds per evaluation;
- fixed cost, from `lane.status` timestamps.

It scales these to each full cell:
- koike epochs scale with n_opt;
- evaluations scale with n_query × n_gallery.

It sets each cell's timeout = max(30 min, 3 × estimate), rounded up to 10 min. Per lane:
- `NATIVE_CELL_TIMEOUT` = the largest cell timeout in the lane;
- the outer `timeout` = the sum of the lane's cell timeouts + 30 min.

It prints the mkdir line and one tmux command per lane. It launches nothing. On fixture lanes it parsed the smokes and printed all six commands.

```bash
/home/yschoi/.conda/envs/dna_hashing/bin/python -I /home/yschoi/gdna_native_dev/native/plan_launch.py \
  --s1 $R/smoke/s1 --s2 $R/smoke/s2 --s3 $R/smoke/s3 --gpus <G0> <G1> <G2> <G3> <G4> <G5> --manifest-sha $M \
  | tee $R/LAUNCH_COMMANDS_$(date +%Y%m%d_%H%M).sh
```

**Lane layout with 6 GPUs.** It is fixed; only the timeouts come from the smokes.

| lane | cells |
|---|---|
| L0 | koike2026 MSCOCO |
| L1 | koike2026 NUSWIDE |
| L2 | koike2026 Flickr25k, koike2024 Flickr25k |
| L3 | bee2021 MSCOCO, bee2021 NUSWIDE |
| L4 | bee2021 Flickr25k, koike2024 MSCOCO |
| L5 | bee2018 ×3, koike2024 NUSWIDE |

**With 4 GPUs** (`--gpus` with 4 indices):

| lane | cells |
|---|---|
| L0 | koike2026 COCO, bee2018 COCO |
| L1 | koike2026 NUS, bee2018 NUS |
| L2 | koike2026 Flickr, koike2024 ×3 |
| L3 | bee2021 ×3, bee2018 Flickr |

**Status paths:**
- `$R/full/laneN/logs/lane.status` and `lane_selection.jsonl`;
- `$R/full/laneN/codes/<tag>_s42{.npz,.json,_gf.npz,_gf.json,_selection_audit.json}`, plus `_nraw*` for koike2026;
- `$R/full/laneN/cells/<tag>_15nt_s42/stage1/` (every candidate checkpoint is kept);
- tmux records: `$R/tmux_full/native_full_lN.{cmd,log,status}`.

Disk: about 1 GB in total. A failed cell is reported with its log and is not retried.

## 5. After all lanes end (scoring and figure; CPU)

```bash
cd /tmp && P=/home/yschoi/.conda/envs/dna_hashing/bin/python; ND=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNDB
$P $ND/native_score.py --lane-roots $R/full/lane0 $R/full/lane1 $R/full/lane2 $R/full/lane3 $R/full/lane4 $R/full/lane5 \
   --expect-scoring-manifest-sha256 dbd0cb7f9f7cdbf41b837aa71cb16f0de0633771dbbb51919cf32ccfd46477c4
$P $ND/fig3n.py --lane-roots $R/full/lane0 $R/full/lane1 $R/full/lane2 $R/full/lane3 $R/full/lane4 $R/full/lane5 --out $ND/out/fig3n_$(date +%Y%m%d)
```

- Both refuse smoke cells.
- `fig3n.py` refuses if any of the 8 COCO / NUS native cells is missing.
- `native_score.py` writes `stageNDB/out/NATIVE_RESULTS_<date>.{json,md}`, or `.FAILED.json` if a control fails.

## 6. Reading rules (supervision 2026-12-03)

- **Fixed panel.** The four methods are reported whatever the results.
- **Separate tables.** DNA24 / PRIMO (`U0-FD`) and Koike (`S`, train labels) never share a table.
- **CURRENT** is label-free but trained with captions; this is stated next to every comparison.
- **PRIMO-15** is a frozen 80-nt predictor length-transfer adaptation, diagnostic only. It is not a physically validated 15-mer PRIMO.
- **Metrics.**
  - The SR A-layer and caption-similarity s@10 are different metrics. They are COCO only and never averaged over datasets.
  - All retrieval is on the whole 15-nt code; there is no slot reading.
  - The single-permutation P@10 (fig3n) is reported apart from the tie-aware mAP@R and s@10, together with P(d10 = 0).
- **Scope.** Validation only, seed 42, substitute caches, `main_protocol_eligible: false`.
- **No mixing.** None of this is mixed with the 09-11 official-test numbers.
- **Comparisons with CURRENT** are descriptive only.
