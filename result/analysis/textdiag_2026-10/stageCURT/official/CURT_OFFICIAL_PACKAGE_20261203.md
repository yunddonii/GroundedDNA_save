# CURT official-stage package: CURRENT MS-COCO refit repeat s42 / s43 / s44 at e044 (2026-12-03; prepared, NOT run)

**Status (2026-12-03 16:07 KST).** Prepared and statically checked only. No official list, label, image, code or result has been
opened, read or hashed by any tool of this package, and nothing has run on the official split. The refit repeat (stageCURT, tmux
`currf_20261203`, launched 15:34:47) is still training (e029 at 16:03), so the manifest does not exist yet. No official access is
released until supervision releases this package.

**Access boundary.** Building the manifest hashes the bytes of official artefacts: the two MSCOCO setting1 lists, the stored
11-05 / 11-09 official records, and ROT / CPDT official outputs. `static`, `entry`, `plan` and every phase gate hash them again.
No value is parsed, but this IS official access. These steps belong to the released sequence (section 11):
manifest -> static -> MAN_SHA substitution -> plan -> one `all` launch.
Before the release only two things run: `curt_verify.py template`, which reads no file, and the synthetic-fixture tests.

## 1. Purpose and scope
- User order 2026-12-03: CURRENT is the final model (the CPD + RO seed expansion is cancelled). The 11-05 CURRENT COCO refit is now
  unreadable: its run dirs, checkpoints and official codes are on /data, which has read errors (EIO) since 11-30. Only its stored
  values remain: `stageT/out/test_terminal_coco_gf.json` (GF scorer, 11-09) and `stageT/out/terminal_compare_coco.json` (11-09).
- stageCURT re-trains the same recipe. `gen_currf.py` changes only the tag (RF -> RFR):
  `td1_coco_V6c1fK64apG0PSLT10W15RFR_N44_s{42,43,44}`, full training rows (val 0, selection `refit`), stop e044.
  The endpoint is `epoch_ckpt/e044`, and it equals the final weights: the builder asserts that `model_state_dict.pth` has the same
  sha as `epoch_ckpt/e044/model_state_dict.pth`, with its own sidecar at epoch 44.
- This stage produces:
  - (B) official GF 15-nt mAP@5000 of the three refit-repeat seeds, plus the value reproduction check against the 11-05 / 11-09
    record (section 3).
  - (C) interpretability of CURRENT s42 / s43 / s44 on the official COCO split. This is the first CURRENT COCO part C: the 11-05
    codes cannot be read.
- Everything is descriptive: no test, nothing selected, no adoption, no retry.

## 2. (B) frozen retrieval definition (unchanged from the CURRENT 11-09, CPDT 11-30 and ROT 12-03 scoring)
- **Codes.** Raw `base_indices` [N, 15] are mapped by the **GF 15-nt projection**:
  - `stageRA/slot_aware_projection.py` a490b42f, function `gf_batch_project_to_valid`;
  - GC .40-.60, max run 3, policy `dp_base_hamming_global_first_v1`;
  - a projection failure stops the score gate.
- **Population.** Query = all MSCOCO setting1 `test.txt` rows (5,000); gallery = all `database.txt` rows (107,218); list order kept.
  The two lists are bound by sha, and that sha must equal the one ROT's manifest bound.
- **mAP@5000.**
  - Distance: nucleotide Hamming. Ranking: numpy stable argsort, ties in database order.
  - AP over the top 5,000, with the CalcTopMap denominator (the number of relevant items in the top 5,000; AP 0 when there are none).
  - Relevance: label Jaccard > 0. Mean over all queries.
  - Code path: `scripts/apply_bio_projection.map_at_r` fe03d2b3 + `baseline/base_model._ap_at_r` b468fd92, run through
    `stageT/terminal_compare.py` a628d127.
  - Cross-checked by `stageT/score_test_codes_gf.py` 221b1eec -> `evaluation_siglip2` 72b4d24d: |diff| <= 1e-6 (mAP),
    <= 1e-9 (unique).
- Table B holds this one metric (plus U/N and pair collision). Differences are absolute: +0.01 = +1 percentage point.

## 3. Value reproduction check vs the 11-05 / 11-09 record (rule frozen 2026-12-03, before any official value of this stage exists)
This is a HISTORICAL COMPARISON only. It is not a training target, not an endpoint selector and not a retry criterion. Matching
values would not prove identical codes or weights. Whatever the outcome, every output is produced, nothing is retried and no
endpoint is changed. (`curt_verify.RULE`; the tests pin its wording and constants.)
- **Precision: exact.** Every compared leaf must be equal as parsed from JSON:
  - binary64 floats are compared with `==`, i.e. bit for bit;
  - NaN equals NaN;
  - a bool equals only a bool (True != 1);
  - ints and strings are compared with `==`;
  - no tolerance.
- **Why exact.** The scorer is deterministic. Re-scoring the same stored CURRENT NUS / Flickr codes on 10-30, 11-30 and 12-03
  reproduced all 484 non-artifact fields of each run record bit for bit (12 run records). Any tolerance would hide a changed code row.
- **Fields.**
  - GF scorer run record: every leaf of the stored 11-09 record (selected by seed AND the tag
    `_td1_coco_V6c1fK64apG0PSLT10W15RF_N44_s<seed>+bs`), except:
    - `run` (the run-dir path);
    - `full.input_artifacts.*` (code-file path, inode, mtimes, zip bytes; these differ by construction).
  - terminal_compare `ours_on` row (matched by seed): every leaf except `dir`, plus the record's `R`, `policy` and `canonical_rule`.
  - A stored field missing from the new record = not reproduced. Extra new fields are listed but not counted.
- **Outcome per seed.**
  - REPRODUCED: both records equal.
  - Otherwise NOT REPRODUCED. That seed is then labelled **"refit repeat, not the 11-05 model"** in `repro/value_reproduction.json`,
    table B and table C.
  - The phase writes its record exclusively whatever the outcome, and always returns success.
  - rc 29 means only "not computable", i.e. incomplete or inconsistent inputs: a missing or duplicate row; R != 5000 or a
    non-global-first policy; a new compare row not `ok`, without a passing crosscheck, or not 15 nt; an off arm or baselines in the
    new compare. These are integrity failures of this stage's own scoring, not reproduction outcomes.
- **Structure verified (keys only; no metric value recorded):** `verification/REPRO_STRUCTURE_CHECK_CURT_20261203.json`.
  - The stored GF record has 6 runs; the tag filter hits exactly the one CURRENT run per seed, and the S2c OFF-arm run of each seed is
    excluded.
  - 478 compared GF fields per seed. The key set and types are identical to the 12-03 ROT COCO output of the current scorer.
  - The only string fields are constants (dataset, distance mode, metric policy, projection policy).
  - The compare-row key sets are equal, and R / policy / canonical_rule are equal.
  - So a NOT REPRODUCED cannot come from a record-layout change.
- **What it can and cannot show.**
  - Equal values do not prove identical codes or weights.
  - A NOT REPRODUCED seed cannot be attributed to a cause. Possible causes are training non-determinism or environment (kernels,
    library versions), or the encode path: the 11-05 codes were encoded from the /data images, this stage reads the remote copy
    through `remote_test_codes.py`. The remote path reproduced the stored CURRENT NUS / Flickr codes row for row in CPDT 11-30 and in
    ROT 12-03 ctrl, but it has not been checked on COCO against the 11-05 codes, which are unreadable.

## 4. Preflight and manifest binding (supervision item 1)
`curt_verify.py manifest OUT` (exclusive) runs once, after `stageCURT/out/cells/cells_ok.json` exists.
- **Refit cells.** `cells_ok.json` mode `cells` lists exactly the three tags; each cell has `ok` true, `one_dir` true, and `dir` equal
  to the single run dir. That single run dir must exist under `/home/yschoi/GroundedDNA/result`, and no dir with that tag may exist in
  the worktree result root.
- **Checkpoint bound to its sidecar** (`expect()` copied unchanged from `stageCPDT/cpdt_verify.py`):
  - the `epoch_ckpt/e044` sha equals the sidecar `checkpoint_sha256`;
  - sidecar epoch = 44; horizon and epsilon equal the run's own args;
  - effective epsilon = the annealed final value (<= 1e-12).
- **Final weights.** The same check is applied to the run dir's `model_state_dict.pth` (with its own sidecar), and its sha must equal
  the e044 sha.
- **Tag / seed / epoch.**
  - `run_identity.json`: seed, dataset MSCOCO, selection `refit`, stop 44, val 0.0. Its digest is recorded as-is.
  - Sidecar `extra`: tag, random_seed, dataset.
  - The cell log head is recorded (git HEAD there is informational only: the tree is uncommitted).
- **Effective args.**
  - The args.txt sha is bound, and the endpoint args.txt must equal the run args.txt.
  - The key values are recorded.
  - Args rule vs the CPD refit (`CPDRF_N44`) args.txt of the same seed: only these may differ:
    - the IDENT keys (tag, date, save_result_path, save_log_path, save_model_state_path);
    - `routing_plan_detach_pool` (True -> False);
    - three defaults added after 11-30: `free_router_readout shared`, `free_router_readout_rank 192`,
      `routing_sparse_ot_teacher_only False`.
  - Required values (`want(seed)`): plan detach False, free_router anchors, Gumbel off, siglip_cos, 5 slots, random_seed, stop 44,
    epoch / lr horizon 60, checkpoint every 5, val 0.0, refit, evaluation False, final_epoch_eval True, Sinkhorn horizon 45 /
    epsilon 1.0 -> 0.1, dataset MSCOCO, dataset_dir /home/yschoi/GroundedDNA/dataset, codon_input_mix top1, the three new defaults.
    lambda_wasserstein, codebook_size, num_codebooks and keep_final_checkpoint are recorded (`args_key_values`) and must equal the CPD
    refit's value, because any other changed key is refused.
  - Checked now on the running cells: 3/3 seeds without violation (section 8).
- **Retained source identity.** For the core training / encode sources (config, model_siglip2, train_siglip2, loss_siglip2,
  dataloaders, extraction_siglip2, evaluation_siglip2, models/semantic_router):
  - the current sha must equal the PINS_CURT entry, which must equal the PINS_ROT entry (frozen 12:08, before the refit launch);
  - the mtime must be earlier than the launch (= the earliest RFR args.txt mtime, 15:34:47);
  - every PINS_CURT file outside the analysis tree must also predate the launch.
- **Bound files.**
  - Population: exactly the two lists (sha = ROT manifest's). Part-C files: 2 lexicons, 2 caption JSONs, instances_val2014
    (sha = ROT manifest's).
  - Stored records: 11-09 GF and compare.
  - References: CPDT compare; ROT manifest, compare, interp_ok, sr_coco, cs_coco, CS embedding + JSON (consistency with ROT's own
    records asserted); the CPDT CPD s42 e044 code npz that ROT scored as CPD_s42_P (sha = the sha recorded in ROT sr_coco).
  - PINS_CURT, PINS_ROT, and the stageCURT refit records (gen / run / check / LAUNCH_SHAS / cmds).
- **Gaps (named, not closed).**
  1. **No trainer-recorded source digest at launch.** Source identity is inferred from three facts: the pre-refit PINS_ROT shas,
     mtimes before the launch, and the PIN. An edit that was reverted with its mtime restored between 12:08 and 15:34 cannot be
     excluded.
  2. **The 11-05 run dirs, checkpoints, args and official codes are on /data: missing.** No weight-level or code-level identity with
     the 11-05 model can be established. Only values are compared (section 3).
  3. `cells_ok.json` (check_currf.py) checks existence, rc, finiteness and the args subset. Hashes, sidecars, args and source
     identity are added only by this builder. A file's existence is never called a restoration.
  4. Nothing under /data is read, probed or hashed. `no_data()` walks every path component with `islink` / `readlink` and refuses a
     /data path or a link into /data without following it. It is used by every hash.

## 5. Phases (`run_curt_official.sh all "G1 G2 G3"`, once, released sequence)
Every phase:
- opens with the entry gate: manifest sha, every bound file rehashed, and `sha256sum -c PINS_CURT.txt`;
- requires the previous phase's output;
- writes exclusive outputs (`out/official` must not exist at the start);
- is never retried; the first failure exits with its code.

| phase | content | gate / output |
|---|---|---|
| GPU check | the three indices are valid, distinct and idle (`nvidia-smi`) | rc 2 invalid / duplicate, rc 7 busy / query failed |
| static | `curt_verify.py static` | preflight re-applied on the bound files (section 4); the population (exactly the two lists, every endpoint resolving them); reference consistency; source identity unchanged since the manifest; no /data path |
| encode (G1 s42, G2 s43, G3 s44) | `remote_test_codes.py --mode encode` (byte-identical to the ROT tool), one process per seed, `out/official/codes/s<seed>` | `encode_ok.json`: N 5,000 / 107,218, [N,15] in 0..3, [N,5] codebook, unique paths, labels [N,80], report runs = [e044], limit 0, epoch / epsilon resolution = manifest `expect` (`resolved_ok`, copied), shared readout wiring (`queries/w_k/w_v/norm`, no `w_c/w_o`), every loaded file pinned, no unexpected entry |
| score (CPU) | `mv -n -T` each code dir to `codes/mscoco`; `score_test_codes_gf.py` on the three runs | `score_ok.json`: npz sha unchanged after the move, exactly 3 runs, seeds, no projection failure, global-first policy |
| compare (CPU) | `terminal_compare.py`, ours_on = the 3 code dirs, no baselines, no off arm | `compare/compare_mscoco.json` |
| repro (CPU) | value reproduction check (section 3) | `repro/value_reproduction.json`, written whatever the outcome; rc 29 only if not computable |
| interp (CPU) | SR and CS in parallel (`curt_interp.py`, identical to `rot_interp.py`); models CURRENT_s42 / s43 / s44 + CTRL_CPD_s42_P; CS on ROT's bound embedding, caption-oracle row | `interp_ok.json`: the 3 CURRENT models scored, inputs = the manifest's code dirs, population official 5,000 / 107,218, CS G3 pass, embedding sha = bound; `reference_control` recorded (it never fails the gate) |
| table | `curt_table.py` (contracts first) | `CURT_TABLE_B.{json,md}`, `CURT_TABLE_C.{json,md}` |
| post | PIN re-verified | |

rc codes:

| rc | meaning |
|---|---|
| 2 | usage, also an invalid or duplicate GPU index |
| 3 | gate / PIN / static failure, also an unfilled MAN_SHA |
| 4 | an output already exists |
| 6 | /home free < 22 GiB, at encode and interp |
| 7 | GPU busy or GPU query failed |
| 8 | output above the 1,536 MiB cap |
| 21 | encode |
| 22 | score |
| 23 | compare |
| 29 | reproduction check not computable |
| 26 | SR |
| 27 | CS |
| 28 | interp gate |
| 24 | table |

The runner exits with the failing phase's code; 0 only when everything passed.

Every python call goes through `$PY` = `python -B`, and the child env sets `PYTHONDONTWRITEBYTECODE=1`. This matters because `-I`
ignores that variable; a test pins it (section 8).

## 6. (C) frozen definitions (identical to ROT section 5 for COCO; `curt_interp.py` = `rot_interp.py` 60a328d8)
- **Population, SR, codes, graded measures, dictionaries and CS.** As written in `stageROT/official/ROT_OFFICIAL_PACKAGE_20261203.md`
  section 5:
  - SR A layer: COCO axes O, O-p (sensitivity), A, L; tie-aware AP@R, R 5,000.
  - Graded: nDCG@10 / 100 / 1000.
  - Own-slot pairs: slot1/O, slot3/A, slot4/L with precision / E1 / U1.
  - CS: s@10, s@10 - s_rand, caption-oracle ceiling.
  - Coverage, support and missingness as fixed there. The CS 1 % threshold uses the query + gallery denominator.
  - Dictionaries: stageSR lexicons d1ebb7e9 / 44d9a04c.
  - Tools: sr_score 9742a530, sr_metrics f2016dcc, sr_axes 044f330c, sr_data a85ff089, sr_text 1d4b7f72, cs_score 9c0776df,
    tcsr_table 36860ff6 (all pinned).
- **Rows.** CURRENT s42 / s43 / s44 at e044: the new codes of this stage, each labelled with its value reproduction outcome.
- **CS embedding.** ROT's bound `stageROT/official/out/official/interp/emb_coco_official.npz` is reused without re-embedding. It covers
  the same population, captions and evaluator. Its sha must equal the sha in ROT's `cs_coco.json` and in the embedding JSON, and the
  CS output must name the same sha.
- **Reference rows** (no re-encoding; only stored ROT per-model outputs): RO_P, RO_L, CPD_s42_P, CPD_s43_P, CPD_s44_P from ROT
  `sr_coco.json` / `cs_coco.json`.
  - They are shown only if this stage's **control re-score** of the CPDT CPD s42 e044 codes (CTRL_CPD_s42_P) equals the stored ROT
    CPD_s42_P row:
    - SR row exact: A, pairs, coverage and the codes record without the input path;
    - SR record exact: population, coverage rows, axis status, own-slot list, GF policy;
    - SR tools: the same bytes;
    - CS row within 1e-12 (float64 BLAS dot products); oracle within 1e-12; coverage, G3 pairs, embedding sha and `established` exact.
  - Otherwise table C withholds them and says so. The gate still passes: the control decides what the table shows, not whether the
    stage succeeds.
  - CPD + RO is one seed; its L row crosses endpoints.
- **Unavailable.** CURRENT 11-05 COCO (codes on /data, EIO); the 9 baselines (official codes unreadable).

## 7. Tool diffs (`diffs/`; originals in `orig/`; the ROT and CPDT files are untouched)
| file (sha8) | basis (sha8) | diff (sha8, lines) | change |
|---|---|---|---|
| curt_verify.py 0c06f969 | rot_verify c569b8dc; expect / resolved_ok / build / load from cpdt_verify c1d81e8c | vs rot 3fe1bc88 (909), vs cpdt 429ac55d (766) | COCO only, 3 seeds x e044; no ctrl phase; preflight of section 4 (`one_run_dir`, args rule vs CPDRF, final weights = e044, run_identity / sidecar extra, `source_identity`, `no_data`); population exactly 2 lists; references + control model; `wiring_ok` shared; value reproduction check (`flat` / `same` / `compare_record` / `reproduction` / `repro`); `interp` gate with `reference_control` |
| curt_table.py 0f2831a4 | rot_table f993066e | efbecba2 (360) | table B: reproduction table per seed, [R] / [N] markers and labels, 11-09 record, CPD, RO P / L, baselines; table C: CURRENT rows labelled, ROT reference rows only after the control passed; contracts for the new inputs; LIMITS_B / LIMITS_C |
| run_curt_official.sh be1fedc6 (MAN_SHA `__FILL__`) | run_rot_official prefill 3f2f0cc6 | fa6ca16b (188) | one dataset, one process per seed, per-seed out_dir then `mv` into codes/mscoco, repro phase (rc 29), interp without embed (ROT embedding), GPU index check (valid / duplicate), `python -B`, cap 1,536 MiB |
| curt_closure.py b3acdeb3 | rot_closure fd1243e6 | f620dc13 (47) | tool list; extra files; `-B` on the probe |
| run_curt_mutants.py e71fb327 | run_rot_mutants 346edb87 | 8a461674 (129) | 16 mutants on the value reproduction check + runner bytecode guard |
| tests/test_curt_verify.py 44de9c98 | test_rot_verify 5ab86871 | 99dcd2e1 (1084) | synthetic records, fake trees, fake nvidia-smi |
| tests/test_curt_table.py 3d5ae61d | test_rot_table 60cd4942 | f0287b57 (263) | synthetic table inputs |
| remote_test_codes.py 644cbd5d | ROT remote_test_codes 644cbd5d | e3b0c442 (0, identical); vs CPDT 15c638bc c018c969 (92) | none |
| curt_interp.py 60a328d8 | ROT rot_interp 60a328d8 | e3b0c442 (0, identical) | none (docstring names RO_P / RO_L: documentation only) |
| curt_wiring.py 32b5604e | new | | CPU load check of the shared readout, no forward |

## 8. Verification (synthetic fixtures and training records only)
| check | result | record (sha8) |
|---|---|---|
| focused tests, one file at a time (`python -B`, `-p no:cacheprovider`, basetemp in the scratchpad, deleted) | test_curt_verify.py **168 passed** (1.62 s), test_curt_table.py **14 passed** (0.32 s), 16:01:34-36 | verification/TESTS_CURT_20261203.log 10bebb58 |
| mutants (scratch copies; replacement exactly once; detected = rc 1, no ERROR, declared test among FAILED) | **16/16 detected**; positive control 182 passed (16:01:42-16:02:31). M01 tolerance, M02 missing fields ignored, M03 compare row ignored, M04 GF record ignored, M05 exclusions widened to `full`, M06 label always OK, M07 rows by position, M08 NaN equals anything, M09 bool branch, M10 all_reproduced = n >= 1, M11 R / policy / canonical_rule dropped, M12 stored tag filter removed, M13 off arm allowed, M14 check becomes a gate, M15 record not exclusive, M16 runner python without `-B`. A prior observe run in the scratchpad gave 15/15 with the same markers | verification/MUTANTS_CURT_20261203.json d784ac16, .log 913821d0 |
| value reproduction inputs: structure (keys only) | pass (section 3) | verification/REPRO_STRUCTURE_CHECK_CURT_20261203.json 3a8c4be5 |
| real args rule (running cells' args.txt vs CPDRF args.txt) | 3/3 seeds no violation. Changed keys: IDENT, `routing_plan_detach_pool` True -> False, `free_router_readout` (absent -> shared), `_rank` (absent -> 192), `routing_sparse_ot_teacher_only` (absent -> False). args mtimes 15:34:47-48 | verification/REAL_ARGS_CHECK_CURT_20261203.json 5dddfa25 |
| readout wiring (CPU load, no forward) | RFR smoke1_s42 and CPDRF s42 e044: shared, `queries/w_k/w_v/norm`; negative: the CPDRORF e044 checkpoint loaded into the shared model raises `readout mismatch` (15:41:54-15:42:04) | verification/WIRING_CHECK_CURT_20261203.json 34977f3d |
| import closure | r2 PASS, union 102 files (= ROT's source set apart from the package files); failed_inner = optional `accimage` and `slot_aware_projection` inside the remote_test_codes probe. r1 (15:49) had the same union but left a package `__pycache__` (`-I` ignores PYTHONDONTWRITEBYTECODE); the cache was deleted, `-B` added, r2 run 15:59:12-16:00:04 | verification/closure/CURT_CLOSURE_20261203_r2.json 7d8b5575 (= r1 bytes), r2.log 08bc3d21 |
| PIN | 116 files (113 .py, 3 .sh; 19 package files; runner excluded). Source identity clean: core sources = PINS_ROT, no pinned file outside TD modified after 15:34:47. `(cd / && sha256sum --check --strict --quiet)` rc 0 | PINS_CURT.txt 0d7a15df |
| runner | `bash -n` rc 0; `plan` refuses rc 3 (MAN_SHA not filled); usage rc 2; runner-copy tests with fake nvidia-smi: duplicate / unknown / non-numeric index rc 2, wrong count rc 2, busy rc 7, query failure rc 7, unfilled MAN_SHA rc 3 | |
| template | `curt_verify.py template` (reads no file) | out/official_manifest.TEMPLATE.json 9d0a541e |

Failures found while preparing (fixed):
- The fake nvidia-smi returned 1 for an empty busy list (a test fixture bug).
- A table test matched "[N]" in the row label's legend rather than in a value cell (test too broad; narrowed to the value cells).
- Closure r1 bytecode, see above.

**Gaps:**
- The runner was not run end to end (it needs official data).
- The mutants cover 16 conditions of the reproduction check and the runner, not every line.
- No full suite and no new GPU smoke were run, as instructed.

## 9. Time / GPU / disk (estimates from the ROT 12-03 run, 12:26:19-13:58:07, rc 0)
| phase | ROT observation | CURT estimate | timeout (margin) |
|---|---|---|---|
| gates / static | ~4 s per gate | 2-5 min in total (6 checkpoints of 58 MB + the bound files rehashed per gate) | 1,800 s per call (>= 6x) |
| encode | COCO 112,218 images in one process: 12:27:54-13:07:01 (39 min, ~48 img/s), running alongside NUS and Flickr (aggregate ~140 img/s, remote sshfs) | 3 x 112,218 remote reads in parallel: 40-60 min (cold cache) | 14,400 s per process (>= 4x) |
| score | COCO, 2 runs: ~2.6 min | 3 runs: 4-10 min | 10,800 s (>= 18x) |
| compare | COCO, 2 runs: ~0.5 min | 1-5 min | 10,800 s |
| repro | n/a | seconds | 1,800 s |
| interp | SR COCO, 5 models: ~17.7 min; CS COCO, 5 models + oracle: ~4.6 min (sequential after SR); embed not needed | SR, 4 models: ~14-20 min, with CS (4 models + oracle, ~5-10 min) in parallel | SR 10,800 s (>= 9x), CS 3,600 s (>= 6x) |
| table | seconds | seconds | 1,800 s |

- **Total.** ~65-100 min. The outer timeout is **21,600 s** (6 h, >= 3.6x the upper estimate); ROT used 28,800 s for its 92-min,
  3-dataset run.
- **Outer vs per-phase timeouts.** The outer timeout is the binding one. If encode ran its full 4 h, the remaining phases would keep
  2 h, about 3x their combined estimate.
- **GPUs.** Three, for encode only. The refit uses GPUs 0-2 now; GPUs 3-5 were idle at 16:03. Run `nvidia-smi` right before the
  launch; the runner checks again.
- **Disk.** Expected output ~0.5 GiB (codes ~3 x 127 MiB, JSONs, SR arrays); cap 1,536 MiB; /home floor 22 GiB at encode and
  interp. Free space: 28.9 GiB at 16:03, with ~0.7 GiB more of refit checkpoints still to come.

## 10. Interpretation limits and reporting contract (fixed now; printed in the table captions, `curt_table.LIMITS_B` / `LIMITS_C`)
- Descriptive only: 3 seeds, no statistical hypothesis test, nothing selected, adopted or retried.
- The value reproduction check is a HISTORICAL COMPARISON only (section 3). A seed that does not reproduce is labelled "refit repeat,
  not the 11-05 model" wherever it appears.
- Endpoint e044 (= final weights) for every CURRENT and CPD row. CPD + RO is one seed; its L row crosses endpoints and is not an
  isolated RO effect.
- Differences are absolute: +0.01 = +1 percentage point, not +1 %.
- The COCO official split was read before: CURRENT 11-05 / 11-09, CPD 11-30, CPD + RO 12-03. This is the fourth read: not a fresh
  held-out confirmation.
- The 11-05 record, CPD, CPD + RO and the 9 baselines are stored records of the same function on the same split; they are not
  re-scored here.
- Part C:
  - It does not show direct natural-language decoding, role binding or causal faithfulness.
  - SR relevance is label / caption-word overlap, not semantic equivalence.
  - A higher U1 is not an improvement.
  - CS uses an evaluator not trained in our pipeline (object words can dominate). It covers caption-covered rows only and does not
    establish >= 99 % query coverage.
  - Reference rows only after the control re-score.

## 11. Released sequence (after `stageCURT/out/cells/cells_ok.json`; run by the coordinator; every step from 1 on is official access)
```
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageCURT/official; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
cd /home/yschoi/gdna_textdiag
# 0. the refit passed, and the package identity holds before binding (PIN frozen 16:01, before any manifest)
[ -f $TD/stageCURT/out/cells/cells_ok.json ] && [ "$(sha256sum < $O/PINS_CURT.txt | cut -d' ' -f1)" = 0d7a15df7a0c42364ff510963bedbc37406cc521290930cf599e5e61f994b239 ] \
  && (cd / && sha256sum --check --strict --quiet $O/PINS_CURT.txt) && [ ! -e $O/out/official_manifest.json ] && [ ! -e $O/out/official ] \
  && grep -c '^MAN_SHA=__FILL__ ' $O/run_curt_official.sh && echo identity OK
# 1. manifest binding (exclusive)
timeout 3600 env -u PYTHONPATH $PY -B -I $O/curt_verify.py manifest $O/out/official_manifest.json
MS=$(sha256sum < $O/out/official_manifest.json | cut -d' ' -f1); echo "manifest $MS"
# 2. static
timeout 3600 env -u PYTHONPATH $PY -B -I $O/curt_verify.py static $O/out/official_manifest.json $MS
# 3. MAN_SHA substitution (the runner now binds the manifest)
sed -i "s/^MAN_SHA=__FILL__ /MAN_SHA=$MS /" $O/run_curt_official.sh && grep -c "^MAN_SHA=$MS " $O/run_curt_official.sh && bash -n $O/run_curt_official.sh \
  && RS=$(sha256sum < $O/run_curt_official.sh | cut -d' ' -f1) && echo "runner $RS"
# 4. plan (no child; rehashes the manifest files and re-runs static)
timeout 3600 bash $O/run_curt_official.sh plan
# 5. prelaunch record (exclusive), then the GPU check
( set -o noclobber; { echo "CURT prelaunch $(date '+%F %T %Z')"; echo "PINS_CURT $(sha256sum < $O/PINS_CURT.txt | cut -d' ' -f1)"; echo "manifest $MS"; echo "runner $RS"; \
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader; } > $O/PRELAUNCH_curt_official_$(date +%Y%m%d).txt )
# 6. one launch on three idle GPUs (the runner checks again); the waiter reads tmux/<session>.status (lowercase rc=)
GDNA_TMUX_STATE_DIR=$O/tmux bash $TD/stageT2CT/tmux_local_run.sh curt_official_$(date +%Y%m%d) timeout --kill-after=120 21600 bash $O/run_curt_official.sh all "G1 G2 G3"
```
- Any refusal stops the sequence: no retry, no edit of a bound file, no repin after the manifest.
- **Identity chain (acyclic).** PINS_CURT.txt (sources; frozen; runner excluded) <- manifest (binds the PIN sha) <- runner (binds
  MAN_SHA) <- prelaunch record (binds the final runner sha).
- The session name `curt_official_*` shares no prefix with `currf_20261203`.

## 12. What remains after the refit (not fillable now)
1. The refit finishes and `run_currf.sh cells` writes `stageCURT/out/cells/cells_ok.json` (check_currf.py; another job).
2. Step 0 of section 11. If any shared source in the PIN has changed since 16:01 (e.g. an edit to config.py or model_siglip2.py),
   the PIN check fails. The builder would also refuse the source identity. The package then needs a revision, not a waiver.
3. Manifest sha (`MS`) -> `MAN_SHA` in the runner -> runner sha (`RS`) -> prelaunch record. These are the only values left to fill.
4. Supervision release, then one `all` launch. After the run, report: CURT_TABLE_B / C, `repro/value_reproduction.json` (per-seed
   outcome and label) and `interp_ok.json` (`reference_control`).

## 13. Disclosure: what was read for this package
- **stageROT/official.** Package doc, tools (copied to `orig/`), PINS_ROT, verification records; the `[rot]` lines and `.status` of
  the run log.
  - `out/official`: ctrl_ok.json, score_ok.json, the manifest (keys and path membership), the structure (keys, model names, inputs,
    embedding / coverage / G3 records) of interp/sr_coco.json and cs_coco.json; names and sizes of the logs, codes, interp and score
    dirs.
  - `score/score_nuswide_gf.json` and `score/score_mscoco_gf.json` (the second: keys only, for the structure check).
  - `compare/compare_mscoco.json` (keys only). No ROT npz was opened.
- **stageCPDT.** cpdt_verify / remote_test_codes (copied); `out/official` ctrl_ok.json and a directory listing;
  `score/score_nuswide_gf.json` and `score/score_mscoco_gf.json` (run names, seeds and mAP printed once while establishing the
  re-score reproducibility; these are the stored CPD official values, not new data).
- **stageT.**
  - `out/test_nus_refit_v6base_gf.json`, `test_nus_refit_off_gf.json`, `test_flickr_refit_v6base_gf.json`: stored CURRENT NUS /
    Flickr records, field-by-field comparison with the CPDT / ROT re-scores (the "why exact" evidence).
  - `out/test_terminal_coco_gf.json` and `out/terminal_compare_coco.json`: keys, types, run-path tails and constant strings only, no
    value printed (structure check, 16:05).
  - Tools pinned.
- **Training records.** args.txt of the RFR cells (running), the CPDRF and CPDRORF runs, and RFR smoke1; checkpoints loaded on CPU
  for the wiring check (no forward); epoch_ckpt listings and sizes.
- **stageCURT** (read only, not modified): gen / run / check_currf headers, cells logs listing, LAUNCH_SHAS.
- **Never opened or hashed.** Any setting1 test.txt / database.txt, COCO images, stageT/out/test_coco_refit_pds_q10.json,
  stageTA/out/quarantine_unread/, anything under /data.
- **Written outside `stageCURT/official`.** Nothing. The scratchpad copies and basetemps were deleted.
- **Observed, not changed.** `stageROT/official/__pycache__/rot_verify.cpython-310.pyc` (12:26:08). It was written by ROT's release
  runner, whose `$PY -I` calls do not pass `-B`; the ROT doc says no bytecode was left. stageROT must not be modified; this is
  reported to the coordinator.

## 14. sha256 of every package file (this document excluded; generated 2026-12-03)
```
0d7a15df7a0c42364ff510963bedbc37406cc521290930cf599e5e61f994b239  PINS_CURT.txt
b3acdeb3c91211ac48a45a8f88e578bda576e012b1527c4db3ffa88ce3725493  curt_closure.py
60a328d8ba1988368515901f10e378c4192135251ee73f24197f29ac88ffd291  curt_interp.py
0f2831a4af4c32bf3ef375fa1ddaef11a2e94659d591a7a19a4b5b6889a4f893  curt_table.py
0c06f969cd9eddbf69f41cacaa32b5bc67cac78a32a3b1817a5597984a89863e  curt_verify.py
32b5604ebd83dfb8dde1125203dbca63489dd16e500325646165864be546538d  curt_wiring.py
f620dc13afff5ecb99158778c8099ada5d8d7e8ae47e64b78c4ddb04288f5995  diffs/curt_closure_vs_rot_closure.diff
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  diffs/curt_interp_vs_rot_interp.diff
efbecba2dbf5501ed3aa88186322668eed9e3580d1b4890d41071b1a6c3401b4  diffs/curt_table_vs_rot_table.diff
429ac55d63f37aa067f63e24d0268b182dff1dba2b6e9f340496a7996aeeaa1d  diffs/curt_verify_vs_cpdt_verify.diff
3fe1bc88004af5accb1d5e76eb65dd4658bb94d1194300e3005d0ed83c398bf5  diffs/curt_verify_vs_rot_verify.diff
c018c96969ca42bca6bdc8456c45695a9b0905b3e66a2d2c80d0ce89f10d9272  diffs/remote_test_codes_vs_cpdt.diff
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  diffs/remote_test_codes_vs_rot.diff
8a4616747a31380466c910276990a1cae59f3305a611d22e5d42856f93820e49  diffs/run_curt_mutants_vs_rot.diff
fa6ca16bfd22de9b0960b44d92bf25c1c07de8fc76fd1a1befb2b55144c65660  diffs/run_curt_official_vs_rot.diff
f0287b571b4d0691471824a09212de25a874159bcde766357ac22ad0ab3a4d44  diffs/test_curt_table_vs_rot.diff
99dcd2e19df63a6ed7af070407e30f39b54ed267533d8037e330d6ffbb30e07e  diffs/test_curt_verify_vs_rot.diff
c1d81e8c9294f023af3e15994dfb6bb52a60a004da3cb3ef123ca185312d997e  orig/cpdt_verify.py
15c638bc59644ed5fc250e586104240d3872e35a7e0e708905cdad8588681994  orig/remote_test_codes_cpdt.py
fd1243e648fd954d1e9aeb9db3ad458af6a53a9ef47e92d835e76510e4784b2f  orig/rot_closure.py
f993066ec6c1a8ab256f33f402dbb591a5fc6d691127fccd6938e37182a44e57  orig/rot_table.py
c569b8dc30f3cbc269d13f563049d68dc1286e9e3b4c8a78efdc906892d5692b  orig/rot_verify.py
346edb873842fb59d7693cb2a06d62da304f588b6dcbaabd6a5adcd9c02fa0f0  orig/run_rot_mutants.py
062c764e6444f12e68144f57a62f4ac9a4df8905236c307945b6a6aa77a6f0eb  orig/run_rot_official.sh
3f2f0cc6f4b606bebedf59c6ca5fde731387523ec37dd7c373b99f59060dc158  orig/run_rot_official_prefill_3f2f0cc6.sh
60cd49423930b1593b9137c247490ef8f2ed8bdbf44402e908dd30a779ddc24c  orig/test_rot_table.py
5ab86871977b892043ccefd6ee2db6dc481ac95ee2380f5028961ef2b7cb65df  orig/test_rot_verify.py
9d0a541e61119bee605f3db3a9da4f85ded8ea437c69f58d61ca4d7c30241699  out/official_manifest.TEMPLATE.json
644cbd5d8a4c8f7e628526ba85b2f5ca1f9ebfab8fd55e0a2f982a26a959affb  remote_test_codes.py
e71fb327b08be8386f2ff02634fd3533110794ee129cd24961889e1159eaa911  run_curt_mutants.py
be1fedc6e3d2b97499a8a3a03feb291227c2937f91c72b955ba18e0295cabf1d  run_curt_official.sh
3d5ae61d5ef23a55301b5bf1d94dcf8e47913c28c8f3a01ded0157fa4bc0f3e0  tests/test_curt_table.py
44de9c98648400c95a05bd66482fa15e31f5ddb9abf26d41cd0071f3befa47fb  tests/test_curt_verify.py
d784ac16af07f2c620fc91b688d239b18a227601e228495d26fbb4e9fe937e03  verification/MUTANTS_CURT_20261203.json
913821d0be2ac5abf720947c68ba987fc60d11fa40c60ee2a66f5c42f9ddfe8d  verification/MUTANTS_CURT_20261203.log
5dddfa25c8b9f441878d5b329ef2353c877c2f4c0186d5a86d1cdb76c09a977b  verification/REAL_ARGS_CHECK_CURT_20261203.json
3a8c4be54f3075a0bf65c9c83672775256a41ebd8201c105ba3676a63adb77e3  verification/REPRO_STRUCTURE_CHECK_CURT_20261203.json
10bebb58448210d7b90b18670b6c5bd74c48edf7c9f04757aabc2f4a354227c2  verification/TESTS_CURT_20261203.log
34977f3d3de069d28f5b6a6f20eeaca3e6831d98335f301dec0e02d7e53b81f4  verification/WIRING_CHECK_CURT_20261203.json
ac620e6f5e7c4b7f1f81834f3d14ef4970b09dd869f283f7341db131ee5cf580  verification/WIRING_CHECK_CURT_20261203.log
7d8b5575c8bdfc44ac0483fe96b5bf35f1b2f0895d207d40183be8a255603d82  verification/closure/CURT_CLOSURE_20261203.json
08bc3d219bfc6e4f1a91e3cffecbe657f0f5de86673691a86df1b93c7cbfe95f  verification/closure/CURT_CLOSURE_20261203.log
7d8b5575c8bdfc44ac0483fe96b5bf35f1b2f0895d207d40183be8a255603d82  verification/closure/CURT_CLOSURE_20261203_r2.json
08bc3d219bfc6e4f1a91e3cffecbe657f0f5de86673691a86df1b93c7cbfe95f  verification/closure/CURT_CLOSURE_20261203_r2.log
```
Generated 2026-12-03 16:08:53 KST. Paths relative to /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCURT/official.
