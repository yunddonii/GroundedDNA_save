# RO / TSOT validation scoring package (submitted 2026-12-03 09:10 KST as 8e1c039f; revised after supervision review, see section 9; NOT run)

**Request.** Supervision review of this package, then one scoring run (CPU, no training). Nothing below has been run on an arm
checkpoint. No arm code, arm forward pass or arm metric value exists or was read.

**Contract.** `stageRO/DESIGN_RO_TSOT.md` (v1 + Amendment 1). Implementation and flags: `stageRO/RO_TSOT_IMPL_REPORT.md`.
Reused reviewed components: the T2CT scoring package (`stageT2CT/score/`), stageSR (`sr_score.py`), Stage CS (`cs_score.py`),
stageNUS (`nus_diag.py`), stageCOL (`col_ties.py`), stageAT (`at_t1t2.py`).

## 1. What is computed
| item | count | content |
|---|---|---|
| manifest entries (`ro_manifest.json`, sha256 `e6bb82f01314513bfd4f74016a401f0453e136440078a3551c26dad895aae0a9`) | 36 | 3 datasets x 2 bases x 2 endpoints x (1 base control + RO + TSOT), seed 42 |
| base reproduction controls | 12 | CURB and CPDXB (= T2CT "CPDB" = TCX BASE) s42 at P and L, re-extracted on the current applied tree. Gate: every array bitwise equal to the T2CT stored code, and legacy mAP@R within 1e-9 of the stored T2CT compat value. A failure stops that (dataset, base) stream before any arm extraction: that base is NOT ESTABLISHED. No fallback, no retry |
| arm extractions | 24 | 12 arm runs x P, L. Same extraction, compat and verify commands, env and thread count as T2CT |
| paired SR scorings (`sr_score.py --baseline <own base>`) | 24 | arm vs own base at the same endpoint (T2CT command line) |
| near records (`t2_near.py`, unchanged copy) | 24 | descriptive |
| primary + code-based guard records (`ro_primary.py`) | 24 | primary, GF tie-aware mAP@R, label-overlap proxy P(>= 1 shared label \| d = 0), COCO s@10 interval, P(d10 = 0), distinct-code rate |
| mechanism records (`ro_mech.py`) | 36 | the 12 arm runs + 6 base runs, at P and L (descriptive) |
| tables (`ro_table.py`) | 12 | base x dataset x endpoint; both arms, each vs the same own base, never pooled |
| verdicts (`ro_verdict.py`) | 2 | one per base (CURB, CPDXB) |

- Endpoints, fixed in advance, no selection: P = COCO e044, NUS e009, Flickr e009. L = e059. P and L are reported separately.
- Population: SR attempt-2 rows (COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500). Codes are the final global-first 15-nt
  codes (BIOG wrapper).
- Run directories: `/home/yschoi/GroundedDNA/result/261203+<ds>_setting1_td1_<ds>_<recipe><BASE><ARM>_N59_s42+bs+64+e+60+proj_lr+0.001`
  (12, each matched by an exact pattern, unique); bases: `261129+…CURB_N59_s42…` and `261128+…CPDXB_N59_s42…`. Each entry binds its
  checkpoint, runtime, args.txt and config.pt by sha256 of the file bytes; the runtime sidecar must name the same checkpoint sha, epoch and run.

### Args identity (read from the real args.txt files)
- Keys present in every arm and absent in every base: `free_router_readout`, `free_router_readout_rank`, `routing_sparse_ot_teacher_only`.
- Values: RO `per_slot_lowrank / 192 / False`; TSOT `shared / 192 / True`, `routing_sparse_ot_gamma_per_eps 400.0`,
  `plan_distill_target postmask`; `routing_plan_detach_pool` True for the CPDXB family, False for the CURB family; base runs: the three keys absent.
- Full key diff of every arm vs its own base (same epoch): changed only the run-identity keys (tag, date, save_*_path), plus
  `routing_sparse_ot_gamma_per_eps` (None -> 400.0) for TSOT; nothing removed.
- **Deviation from the brief ("exactly these are the new keys"):** CPDXB arms also add `codon_input_mix = top1`. The CPDXB base ran on
  11-28, before T2CT added that key (11-29). `top1` is the default and the CURB base's value. The rule allows exactly this 4th key for
  CPDXB arms only. CURB arms add exactly the three keys.

### Primary (per query; arm - own base; met iff the paired 95 % upper bound < 0)
- COCO: number of gallery items at exact final-code Hamming d = 0 whose human-caption similarity to the query (Stage CS: all-mpnet-base-v2,
  mean of the pairwise caption cosines = m_q . m_g) is strictly below that query's median similarity over the whole 9000 gallery. All 1000 queries.
- NUS / Flickr: number of gallery items at d = 0 that are paired-label-valid and label-disjoint: query and item both carry >= 1 label
  and share none. This is the D5 label-disjoint d = 0 count of `nus_diag.py` restricted to label-valid pairs (a test checks equality
  with D5's t0 - r0 when every item is labelled). Queries with >= 1 label; the excluded count is reported.
- Statistic: `sr_metrics.paired_bootstrap(n_boot=1000, seed=0)`, the exact convention of `sr_score.py`'s paired bootstrap (checked in the
  code by a test). Counts, shares and totals are reported as well.
- Gates before any number: integer codes in 0..3 (`nus_diag.int_codes`); same rows in the same order (`sr_score.check_same_population`);
  code-file labels = train.txt labels of the same rows, binary, right column count (NUS: 'sky' is the most prevalent query concept, as
  nus_diag checks); COCO: the embedding file has its recorded sha (`4a0f1353`) and its row order equals query paths + gallery paths of both
  inputs (verified on the real stored base code in a test).

### Guards (per arm, dataset, endpoint; True = met; NA = undefined or unsupported = NOT met)
| guard | rule | source |
|---|---|---|
| own-slot SR precision, per local axis | arm >= base - .01 | sr_score pair counts, validated by `tcsr_table.pair_metrics` |
| own-slot coverage E1, per local axis | arm >= .90 x base (exact integer comparison) | same |
| SR A-layer AP@R, per axis | arm >= base - .01; support (effective queries) and missingness (axis coverage, queries without a judged item) shown | sr_score A layer |
| legacy val mAP@R | arm >= base - .008 | extraction sidecar (verify gate passed for both) |
| final-GF tie-aware mAP@R, R 5000 | arm >= base - .008 | `nus_diag.tie_only` = the `ndb_score.score_codes` loop |
| label-overlap proxy P(>= 1 shared label \| d = 0) | arm >= base - .01. Unlabelled gallery items stay in its denominator; it is not confirmed-negative precision | `col_ties.stats` |
| COCO s@10 | paired interval (cs_score: B 2000, seed 20261202) not entirely < 0 | `cs_score.s_at_k`, `boot_diff` |
- Axes: own-slot COCO slot1/O, slot3/A, slot4/L; NUS / Flickr slot1/object, slot4/scene. A layer: COCO O, A, L; NUS / Flickr object,
  scene. Reported only: COCO O-p, A1, L1; NUS / Flickr ambiguous.
- Dataset met = primary AND every applicable guard True.
- Flickr SR axes are provisional (`sr_axes.PROVISIONAL`). Every table and verdict writes two readings side by side, and neither is chosen
  in the code: R1 = Flickr SR guards evaluated as computed; R2 = Flickr SR guards not evaluable, so Flickr cannot be met. For COCO and
  NUS, R1 = R2. See open point 1.
- Descriptive only: P(d10 = 0), distinct gallery code rate, near counts, primary counts / shares / totals.

### Verdict
Per base, arm, endpoint and dataset: primary met, and each guard met / not met / NA. "Seed-expansion candidate" iff primary AND all guards
are met on >= 2 of the 3 datasets, separately for P and L and for RO and TSOT. A candidate is not adoption and not universal improvement.

### Mechanism readouts (descriptive; `ro_mech.py`, based on `at_t1t2.py`)
- Only the A1 / unpatched reading. Nothing is patched. A forward hook only records the output of the model's own
  `model_siglip2.FreeAnchorRouter.forward`, so the tool works for the shared W_v readout and for the RO per-slot W_c / W_o readout.
- Data: validation rows (carve_val_indices), CPU. Two forwards per batch:
  - deployed forward: eval mode, no captions = the extraction call;
  - teacher forward: a fresh training-mode copy with dropout off and captions.
- Reported:
  - `pc_dep`: deployed student-anchor pairwise cosine (6 local slot pairs);
  - `pc_T`: teacher-anchor pairwise cosine;
  - `ct`: student-teacher cosine per slot;
  - `agree_pre`: plan agreement with `routing_matrix_premask`;
  - `agree_post`: plan agreement with the postmask target, with valid-row coverage;
  - `kl_post`: per-image macro KL. It uses the loss's row-normalised KL formula, averaged over the valid patches within each image and
    then over images. It is not the pooled-valid-patch training-loss scalar;
  - patch share per slot.
- Tensor labels, verified at the source:
  - `routing_matrix_premask` is the pre-sparse entropic teacher plan, also for TSOT (model_siglip2.py 6339-6372, 6386-6392).
  - The postmask target is what the plan-distillation loss uses with `plan_distill_target postmask`: `routing_matrix_with_null` if present
    (dustbin; off in these runs), else `local_routing_matrix` of the caption-routed forward (loss_siglip2.py 3555-3591). That is entropic +
    top-p for base / RO, and the quadratic sparse UOT plan for TSOT.
  - The student side is `free_plan_premask`, which is never sparse.
- TSOT sparse-target agreement:
  - normalisation: each row divided by its sum over the 4 local slots (argmax unchanged);
  - valid rows = target row mass > 0 and a caption, the same rows the loss uses;
  - coverage = valid rows / patches with premask teacher mass > 0, pooled and per image.
- Gates:
  - G1: model state digest unchanged.
  - G2: the class forward is `FreeAnchorRouter.forward` with no instance override, the hook fired once, and the hooked output equals
    `free_anchor_tokens`.
  - G3: routing modes are `free_router` (deployed) and `text` (teacher).
  - G4: the readout and TSOT flag equal the manifest expectation.
  - G5: `free_plan_agree` recomputed equals the model's value on supported images.
  - G6 (added after review): before any comparison, mask, argmax or mean, every anchor tensor is finite and every plan tensor is finite
    with non-negative mass; the reported and recomputed agreements and the KL are finite on supported images. Corrupt numbers (NaN, Inf,
    negative mass) fail the record and the stream. Legitimate sparse zero rows stay NA with their counts. No coverage threshold.
- A lower anchor cosine, fewer exact ties or a higher agreement is not success by itself. None of these is an endpoint.

## 2. Tools (`stageRO/score/`)
| file | sha256 (8) | basis / diff |
|---|---|---|
| ro_manifest.py | 251598ab | copy of t2sr_manifest.py (0d247925); diff `ro_manifest_vs_t2sr_manifest.diff` 1cae14ec (315 lines): 36 entries, base_repro_gate refs from the T2CT manifest d6fd0d88 + stored code / sidecar / compat / verify, flags_expected, args diff vs own base |
| ro_check.py | a8e53d4c | copy of t2sr_check.py (97abdfa0); diff `ro_check_vs_t2sr_check.diff` 186168d5 (315 lines): schema, base_repro_gate kind (4 stored files identity + pin; verify gate), flags_expected + args-diff rule per entry, own-base order check in static |
| run_roscore.sh | 956b7f5e (MAN_SHA filled; submitted dcf7f977) | copy of run_t2score.sh (d3710799); diff `run_roscore_vs_run_t2score.diff` 7f6e9e3b (315 lines). Extraction / compat / verify / scoring / near command lines unchanged (a test compares them, whitespace-normalised); every python call and pin check has its own timeout (tested) |
| make_roscore_pins.py | e4d80343 | copy of make_t2score_pins.py (e7f1d6f8); diff 8ecf1da5 (247 lines): sources = PINS_T2SCORE sources re-hashed; changed files must be the RO application set with the approved sha AND their pre-application copies must have the PINS_T2SCORE sha |
| t2_near.py | 3b356dc6 | unchanged copy; diff `t2_near_vs_t2_near.diff` empty (e3b0c442) |
| closure/roscore_tool_closure.py | af08892e | copy of t2score_tool_closure.py (d5dfdb5d); diff daf3980b (73 lines): tool list; calls the loader function of tools that import inside a function |
| ro_primary.py | e66a9af4 | new; imports sr_score, sr_metrics, sr_data, col_ties, cs_score, nus_diag unchanged |
| ro_mech.py | 5ca58bcc (submitted 5b5cdeae) | new, based on at_t1t2.py (0e87d679); diff `ro_mech_vs_at_t1t2.diff` bb7105e8 (454 lines) |
| ro_table.py | 40c54ed4 (submitted d94ae1a8; labels only) | new; uses tcsr_table.pair_metrics (36860ff6) |
| ro_verdict.py | 9718bda3 (submitted 03afb884; R2 binding + labels) | new |
| tests/test_roscore.py | ab808e0e (submitted 0d78d819) | new, 63 tests (41 + 22 after review) |
| reused, unchanged | — | sr_score.py 9742a530, sr_metrics.py f2016dcc, cs_score.py 9c0776df, nus_diag.py 20d01e22, col_ties.py 2f24b0ad, tcx_output_cap.py 4f1cc8b6, tmux_local_run.sh ada5d874 |

PINs:
- `PINS_ROSCORE.txt`: `db3d981dc9e455d4c60a2541951453a74ef6d3a5b681b5f7583561618d160bf5`, 404 lines (submitted: 287d05f4, 383 lines).
- `PINS_ROSCORE.json`: `831b27339285d75c4180fa0dd898d2602300b51968c8392aa26d04187dd2b206` (submitted: 81f731f6).
- Contents: 73 sources, 244 data, 87 own, + the JSON. ro_manifest.json is in data and own.
- An earlier PIN (303edbd0, 09:00) was superseded at 09:06 after per-command timeouts were added to the runner. It and its
  post-PIN records are kept in `verification/superseded_pin_303edbd0/`. Every check below was re-run on the final PIN.
- Sources changed since PINS_T2SCORE: exactly config.py, model_siglip2.py, train_siglip2.py. All three equal the RO application record
  (`stageRO/pre_apply_20261203/POST_APPLY.txt`, b1a15365). Their pre-application copies equal the PINS_T2SCORE shas.

## 3. Runner and command
- Preflight, in order:
  1. MAN_SHA filled;
  2. full PIN verify (`sha256sum -c`);
  3. manifest sha;
  4. `out/` absent;
  5. `ro_check.py static` on all 36 entries. Any mismatch -> rc 5 with zero extractions.
- Six streams run in parallel, one per (dataset, base). Each stream runs in this order:
  0. (added after review) materialise its lists, each with its exit status checked, and check them exactly: 2 BASE rows (P, L),
     4 ARMS rows, endpoints P L, with the expected names and epochs. Any failure -> stream rc 2 with nothing extracted. Every loop
     reuses these checked lists (no process substitution);
  1. base controls at P and L, both before the first arm extraction;
  2. arm extractions (entry check -> extraction -> compat -> verify gate);
  3. per endpoint and arm: sr_score paired -> t2_near -> ro_primary;
  4. ro_mech on its 6 checkpoints;
  5. ro_table per endpoint.
- After the streams:
  - ro_verdict for each base whose three streams ended 0 (T2CT family rule; see open point 6);
  - post-run PIN recheck;
  - caps, checked after completion; outputs are kept on failure. SR 1 GiB, mechanism 300 MiB, overall 1.5 GiB.
- Env: `CUDA_VISIBLE_DEVICES=` (CPU), `GDNA_NUM_SEMANTIC_PARTS=5`, HF / transformers offline, `PYTHONHASHSEED=0`, `-u PYTHONPATH -u POSTBIO_DUMP`
  on model calls, 8 threads. Every model / tool call has a timeout. No GPU is used, so no GPU lease is needed.
- The runner exits with the child status (first failing of 12, 20, 17/18/19, 16). No automatic retry.
- Proposed launch (arguments separate; state dir exists; session name unused):
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/tmux bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh roscore_20261203 timeout --kill-after=120 10800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score/run_roscore.sh
```

### rc table
| rc | where | meaning |
|---|---|---|
| 0 | run | all streams ok, 2 verdicts written, pins and caps ok |
| 2 | run / stream | setup (placeholder, manifest sha, mkdir); stream: a failed or non-exact stream list (nothing extracted) |
| 3 | run | PIN verify failed before start |
| 4 | run | `out/` exists (runs once) |
| 5 | run / stream | static identity refused (zero extractions) / entry identity check failed |
| 10 | stream | extraction failed |
| 11 | stream | arm compat failed |
| 12 | stream / run | arm verify gate failed / post-run PIN recheck failed |
| 13 | stream | paired scoring failed or codes missing |
| 14 | stream | table refused |
| 16 | run | a verdict failed |
| 17 / 18 / 19 | run | SR / mechanism / overall output cap |
| 20 | run | at least one stream failed; its base has no verdict (NOT ESTABLISHED) |
| 21 | stream | near record failed |
| 22 | stream | primary record failed (gate or error) |
| 23 | stream | mechanism record failed (gate, including G6 corrupt numbers, or error) |
| 30 | stream | base reproduction control failed (compat --expect or verify gate): that base NOT ESTABLISHED |

## 4. Time and space (ESTIMATES, not measured on arm checkpoints)
- Measured inputs for the estimate:
  - T2CT (6 parallel streams, 8 threads): extraction COCO 1.8-2.2 min, NUS 1.7-2.1 min, Flickr ~1.0 min per entry;
  - T2CT paired scoring + near per pair: COCO ~2.5 min, NUS ~0.9 min, Flickr ~0.35 min;
  - this package's base smoke: NUS extraction 116 s alone;
  - mechanism NUS: 23-30 s per checkpoint;
  - ro_primary COCO: a few seconds.
- Estimated per stream: COCO ~25-30 min (6 extractions + 4 scorings + 6 mechanism); NUS ~18 min; Flickr ~10 min.
- Estimated wall time is about 30-45 min. The upper bound is the outer timeout of 10800 s. Threads 6 x 8 = 48 (128 cores); memory
  available ~240 GB.
- Space estimate:
  - codes ~130 MB (npz 4.7 / 4.3 / 1.5 MB);
  - scores ~20 MB;
  - mechanism ~5 MB (npz 0.14 MB each);
  - rest < 5 MB.
  - Total ~0.16 GB. /home has 34 GB free.

## 5. Verification (real results)
| check | result | record |
|---|---|---|
| focused tests `tests/test_roscore.py` | **41 passed** (17.0 s, final files). Earlier runs during development failed; see "failures found" below. Basetemp under the scratchpad, deleted after each run; suites never run concurrently | `verification/TESTS_ROSCORE_prepin_20261203.log` 4d7ed49e |
| ↳ primary counting | COCO and label variants equal an independent loop recount on synthetic heavy-tie codes (3 seeds each). Label variant = nus_diag D5 t0 - r0 when all items are labelled. End-to-end `ro_primary.main` on the real T2CT stored BASE codes (coco e044, nus e009, flickr e009; arm = an edited copy) equals an independent recount; the bootstrap equals an independent default_rng(0) recomputation; COCO s@10 interval equals an independent recomputation. Refusals: permuted rows, embedding in a different row order | |
| ↳ bootstrap | constants equal `sr_score.py`'s call (source string checked); met rule hi < 0 (hi = 0 -> not met; n = 0 -> not met) | |
| ↳ guards / verdict | boundaries (exactly base - .01 and exactly .90 x base pass); each guard alone fails the dataset; NA (no d = 0 pair, unsupported axis S = E = 0, A-layer n = 0) -> not met; s@10 COCO only; Flickr R1 vs R2; 2-of-3 rule (3/3, 2/3, 1/3, R1-only cases); verdict refuses another base's table or a missing table; **whole path** `ro_table.main` x 6 + `ro_verdict.main` on record files laid out as the runner writes them | |
| ↳ manifest flag rules | positive for all 4 (base, arm) combinations; negatives: wrong flag, missing key, base with a new key, base entry expecting a new key, wrong detach flag for the family, wrong gamma, extra changed key, extra added key, removed key, TSOT without gamma, manifest diff record != files; ro_manifest and ro_check rules agree; static refuses an arm whose own base is not the earlier base entry; real manifest structure (36 = 12 / 12 / 12, own-base links, unique outputs) | |
| ↳ base gate -> NOT ESTABLISHED | verify: arrays differ -> fail; legacy 2e-9 off -> fail; arrays missing -> fail. Runner's real `extract_one` with a stub python: base verify / compat failure -> 30 with "NOT ESTABLISHED"; arm -> 12 / 11. Runner's real post block with a stubbed stream (nus_CPDXB returns 30): only the CURB verdict is called, "no CPDXB verdict (NOT ESTABLISHED)", exit 20 | |
| ↳ mechanism helpers | agreement / KL / pairwise cosine vs numpy; hook equals the output of an unpatched per-slot `FreeAnchorRouter` (formula checked); no `forward =` patch in the tool source | |
| mutants (new wiring only; scratch copies; declared nodes) | run 1: **14/15**, a harness bug (below). Run 2: **15/15**, positive control ok (61.6 s). Run 3 on the superseded PIN: 15/15. Run 4 on the FINAL pinned bytes (PIN verified before 09:07:44 and after 09:09:22): **15/15**, positive control ok (81.6 s) | `verification/MUTANTS_ROSCORE_20261203_run1_parsebug.json` 56ad12c9, `_run2.json` cf1ae5c8, `_run4_pinned.json` 84e15d0e; runner `run_roscore_mutants.py` 0621fbd5 |
| real base reproduction smoke (CURB nus e009 s42) | **PASS**: re-extracted on the current tree into a scratch dir with the runner's exact command lines. All arrays equal the T2CT stored npz (the npz bytes are identical too). Legacy and compat within 1e-9 of the stored compat. Extraction **116 s**, compat 1 s (08:45:29-08:47:26) | `verification/SMOKE_BASE_REPRO_CURB_nus_e009_20261203.json` da9aac5e |
| ↳ full verify gate on the smoke (final PIN) | **pass**: all 13 gate items true. All 31 imported sources pinned with the same sha (the extraction import closure) | `SMOKE_BASE_VERIFY_GATE_postpin_20261203.json` 08454cf7 |
| real mechanism smoke (base CURB nus e009 s42, CPU) | **all 7 gates true**, 23 s. Replay vs stageAT A1 (GPU) on the same checkpoint: abs diff pc 1.9e-8, ct 1.1e-8, agree 4.9e-6, pc_T 2.6e-9 (tol 1e-3). Deployed and teacher-forward student anchors are identical (max diff 0). v1 (pre bytecode guard) gives identical per-row arrays | `SMOKE_MECH_*` 2b8924db, replay 5e65d3c6 |
| arm wiring check (load only, no forward) | **24/24 ok**: RO = per_slot_lowrank, rank 192, w_c [4,192,768] / w_o [4,768,192], no w_v, key set = base - w_v + w_c, w_o; TSOT = shared, w_v [768,768], teacher_only True, gamma 400, key set = base. No unexpected key; missing keys only backbone.*. 20 s | `WIRING_CHECK_20261203.json` 5d6aa17f |
| ↳ negative control | RO / TSOT checkpoints swapped in a manifest copy -> both refused by the model's readout-mismatch guard, PASS=False, rc 1 | `WIRING_NEGATIVE_CONTROL_20261203.log` 8e98827b |
| static identity, real manifest, final PIN | **36/36 ok, rc 0** | `STATIC_IDENTITY_20261203.log` 47265805 |
| ↳ negative control | one checkpoint PIN line altered in a scratch copy -> rc 1, only that entry refused | `STATIC_IDENTITY_NEGATIVE_20261203.log` cd4c7459 |
| dependency closure (import only, runner flags / cwd / env), final PIN | **PASS**: 9 tool processes. ro_primary.mods, t2_near._mods and ro_table.tcsr are called. Union 42 project files, all pinned with the same sha. In-function imports outside the PIN (same as T2CT): `clip_suffix_identity` (only with `--clip_vision_suffix`; off in all runs), `p0_protocol` / `seal_phase3_inputs` (training functions), `heldout_codon_decoding` (not called) | `closure/ROSCORE_TOOL_CLOSURE_20261203.json` 38f633ec |
| PIN verify (final PIN) | rc 0 after building (09:06:57), before and after mutant run 4 (09:07:44, 09:09:22) | |

**Failures found during development (kept, fixed):**
1. E1 guard at the exact boundary failed in floating point (.9 x .1 > .09). The guard now compares integer counts exactly with fractions.
2. Three test-fixture bugs:
   - unequal default TP in fake records;
   - a bash `case` pattern with spaces in the stub;
   - runner fragments compared with indentation.
3. Mutant run 1 reported 14/15 and a not-ok positive control. The battery parsed pytest node ids only up to the first space, and M11's
   node id held spaces. The test had failed (rc 1). Fixed by ids without spaces and a parser that reads to " - ". The run-1 record and a
   reconstructed run-1 script are kept.
4. Bytecode writes:
   - `-I` ignores `PYTHONDONTWRITEBYTECODE`. The first mechanism smoke therefore rewrote the bytecode cache
     `/home/yschoi/gdna_textdiag/__pycache__/train_siglip2.cpython-310.pyc` (08:51:24; a cache of the current source; no source changed).
   - The closure probe and two inline checks wrote `stageRO/score/__pycache__`, which was deleted each time (not in the PIN).
   - The five new tools now set `sys.dont_write_bytecode` before their imports.

**Test gaps (not covered):**
- No end-to-end run of the runner with the real tools. Only stubbed blocks, plus each real tool alone.
- ro_table and ro_verdict ran only on synthetic records.
- sr_score paired scoring and t2_near ran unchanged; they are tested only by T2CT.
- The mechanism tool never ran on an RO or TSOT checkpoint, and no arm was extracted (both prohibited). RO compatibility rests on the
  class-level hook test, the load-only wiring check and the run-time gates G2 / G4.
- The TSOT sparse teacher solver on CPU inside ro_mech is not exercised here. It was exercised on CPU in the implementation tests.
- The mutants cover 15 conditions, not every line.

## 6. Interpretation scope (fixed before any arm value)
- Comparisons are own-base only: CURBRO vs CURB, CURBTSOT vs CURB, CPDXBRO vs CPDXB, CPDXBTSOT vs CPDXB. RO and TSOT are never pooled.
  The two bases are never pooled. CPD (pooling detach) and TSOT (forward plan replacement) are different interventions.
- P and L are judged separately. There is no endpoint selection and no best-epoch reading.
- RO is read as one bundle: rank 192 + parameter count 0.59 M -> 1.18 M + identity -> rank-192 projection init (Amendment 1 item 1).
- TSOT has a stated train / deploy pooling mismatch.
- "Seed-expansion candidate" (>= 2 of 3 datasets) means only that seeds 43 / 44 may be proposed. It is not adoption, not a claim that
  every dataset improved, and not evidence that shared W_v or entropic OT caused CURRENT's shortcomings.
- A failed base control -> that base NOT ESTABLISHED. No fallback baseline, no retry, no new training.
- Mechanism readouts, near counts, P(d10 = 0) and the distinct-code rate are descriptive. A lower anchor cosine, fewer exact ties or a
  higher agreement is not success by itself.
- Plan agreement measures reproduction of the caption teacher, not semantic correctness.
- Flickr SR axes are provisional. The binding reading (R1 / R2) is fixed by supervision before the run (open point 1), never after.
- Seed 42 only. The query bootstrap is not training-seed uncertainty.
- Passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence.
- The label-overlap proxy P(>= 1 shared label | d = 0) keeps unlabelled gallery items in its denominator; it is not confirmed-negative
  precision. kl_post is a per-image macro KL, not the training-loss scalar.
- The pins are the declared closure (sources, data and own files listed), not an attestation of every cached array or every import branch.
  The exclusions stated above stay (visual_tokens*.f16.npy not pinned; in-function imports outside the PIN not reached).
- Validation only. No official or sealed test is read.

## 7. Open points for supervision
1. **Flickr guard handling (decide before the run).**
   - Both readings are always written. R1: the provisional Flickr SR guards are evaluated as computed, so Flickr can count toward the 2 of 3.
   - R2: they are not evaluable, so NA and Flickr is never met. A candidate then needs COCO AND NUS, and Flickr becomes report-only for
     the verdict, like T2CT.
   - Under R2 the label-based Flickr items (primary, mAP, P(shared | d = 0)) are still computed and shown.
   - Please designate the binding reading.
2. Guard axis sets:
   - COCO own-slot slot1/O, slot3/A, slot4/L and A-layer O, A, L. O-p, A1, L1 are sensitivity axes and reported only.
   - NUS / Flickr object and scene. ambiguous is reported only.
   - Should O-p (or ambiguous) be guarded too?
3. Primary population and threshold:
   - NUS / Flickr use queries with >= 1 label; COCO uses all 1000.
   - "Below the median" is strict (<). Ties at the median count as not inappropriate.
4. P(>= 1 shared label | d = 0) uses `col_ties.stats` (the NDB / nus_diag definition): labelled queries, all gallery items. An unlabelled
   gallery item at d = 0 counts as "not shared". This differs from the primary's paired-label-valid rule. NA when there is no d = 0 pair.
5. "Teacher anchor cosine" is ambiguous. Two values are reported:
   - pc_T: pairwise cosine among the teacher anchors;
   - ct: per-slot student-teacher cosine.
   Neither is an item.
6. **Scope of a failed base control.**
   - A failed control stops the whole (dataset, base) stream: both endpoints, no arm extraction there.
   - That base then gets no verdict at all (T2CT family rule; exit 20), instead of a 2-of-3 over the remaining datasets.
   - A mechanism failure (descriptive) also fails its stream and so removes that base's verdict. The alternative is to record it and continue.
   - Please confirm.
7. CPDXB arms add a 4th args key (`codon_input_mix = top1`); see section 1.
8. E1 guard with a base E1 of 0: the threshold is 0, so a defined arm value passes. This is not expected, but it is stated.
9. The two bootstrap conventions differ, as briefed:
   - the primary uses sr_score's (1000, seed 0);
   - the s@10 guard uses cs_score's (2000, seed 20261202).
10. The mechanism tool runs on CPU. stageAT used a GPU; the replay difference is <= 4.9e-6.

## 8. Disclosure: what was read
- **No arm value was read.** No arm code, arm forward pass, arm metric, arm log.csv, arm `val/` or `train/` event file, arm mideval
  output, `model_state_dict_best.pth`, criterion file, `stageRO/lanes/*.log` or `stageRO/tmux/*` training log was opened.
- Arm runs:
  - args.txt (all keys and values);
  - runtime.json sidecars (checkpoint sha / epoch / path; their keys listed);
  - config.pt and epoch checkpoints: bytes hashed;
  - checkpoint tensor names / shapes, and a load into a freshly built model, for the wiring check only (no forward);
  - directory listings.
- Base runs (CURB, CPDXB s42):
  - the same files;
  - one extraction forward (CURB nus e009) and one mechanism forward (same checkpoint, twice: v1 and final).
  - The base values seen were already known: the T2CT legacy values in sidecars and in the manifest, and the stageAT A1 values used in
    the replay. Only gate results and absolute differences were printed.
  - Tests computed base-derived primary counts on stored base codes; they were only asserted, never printed.
- T2CT:
  - package doc, tools, PINS_T2SCORE.json;
  - t2sr_manifest.json;
  - stored base s42 code / sidecar / compat / verify records (P and L);
  - stream logs (progress timestamps, for the time estimate);
  - output directory sizes.
  - T2CT score JSONs and tables were not opened.
- Other stages:
  - stageSR / stageCS / stageNUS / stageCOL / stageAT / stageNDB code;
  - PREREGISTRATION_CS.md, PREREGISTRATION_T1T2.md, NUS_HYPOTHESES.md;
  - stageCS caption embeddings and sidecar;
  - stageAT `out/cur_nus_s42.json`, for the replay;
  - `STATE.md` lines matching "CGR" / "E1". These are historical summaries of other stages; they hold no RO / TSOT value.
- Data:
  - dataset `setting1/train.txt`: first lines of the NUS file, and read by the tests through sr_data;
  - In the run, sr_score / t2_near (through `sr_axes.build_axes`) read the official test / database PATH lists only, for their existing
    disjointness assertion. Nothing in the preparation called it. No official-test label or file was used for any purpose.
- Not opened: `stageT/out/test_coco_refit_pds_q10.json`, `stageTA/out/quarantine_unread/`.
- No shared source was edited. Only bytecode cache was written: see failure 4 above.

## 9. Launch / contract note (2026-12-03 09:37:00 KST; written after supervision review, BEFORE any arm metric exists)
Review: `/home/yschoi/GroundedDNA/docs/research_supervision_20261113/audit_RO_TSOT_score_package_20261203.txt` (sha256 882917ee…).
No arm code, arm forward pass or arm metric existed or was read when this note was written. The runner has not been launched.

Decisions recorded before evaluation:
1. **R2 is BINDING for Flickr.** Flickr's provisional SR guards are not evaluable, so Flickr is never met for the semantic verdict, and a
   seed-expansion candidate (>= 2 of 3) needs both COCO and NUS. R1 is written only as descriptive sensitivity. Flickr being not evaluable
   is not evidence that an intervention worsened Flickr. The verdict code fixes this as a constant (`ro_verdict.BINDING = "R2"`, tested);
   it is not a run-time choice.
2. **Whole-base NOT ESTABLISHED rule confirmed.** A failed base reproduction control, or a failed mechanism stream, gives that base no
   verdict (run exit 20). All partial artifacts are kept. A missing verdict from a technical failure is not a primary or guard failure.
   No retry, no fallback.
3. **Accepted unchanged:**
   - the primary populations (COCO all 1000 queries; NUS / Flickr queries with >= 1 label) and the strict median inequality;
   - the guarded / sensitivity axis sets (no O-p or ambiguous guard), and every threshold;
   - the narrow CPDXB `codon_input_mix = top1` exception;
   - the E1 formula with a zero base;
   - the two bootstrap conventions (sr_score 1000 / seed 0 for the primary; cs_score 2000 / seed 20261202 for s@10);
   - the CPU mechanism tool.

Changes applied after review (only these; estimators, thresholds, manifest and endpoints unchanged):
- `run_roscore.sh`:
  - each stream materialises its BASE list, ARMS list and endpoint list, each with its exit status checked;
  - it checks them exactly (2 BASE rows P, L; 4 ARMS rows; endpoints P L; expected names and epochs) before any loop;
  - every loop reuses the checked lists. Rows are read on fd 3, and no process substitution remains;
  - both base controls pass before the first arm extraction.
- `ro_mech.py`: G6 numeric validation. Corrupt NaN / Inf / negative mass fails the stream. Legitimate sparse zero rows stay NA with their
  counts. The kl_post label now says per-image macro KL.
- Labels in this doc and in the table / verdict text:
  - kl_post is a per-image macro KL;
  - P(>= 1 shared label | d = 0) is a label-overlap proxy;
  - scope notes added: a point-tolerance pass or an s@10 interval including zero is not equivalence; the query bootstrap is not
    training-seed uncertainty; the pins are the declared closure, not an attestation of every cached array or import branch.
- Submitted bytes are preserved in `verification/submitted_8e1c039f/` (sha list `SHA256SUMS_submitted.txt` d097f78b). Diffs vs the
  submitted copies are in `verification/postreview_diffs_20261203/`:

  | file | diff lines | added / removed |
  |---|---|---|
  | run_roscore.sh | 91 | +38 / -14 |
  | ro_mech.py | 125 | +58 / -8 |
  | ro_table.py | 73 | +16 / -8 |
  | ro_verdict.py | 67 | +20 / -10 |
  | tests/test_roscore.py | 161 | +131 / -0 |

Checks after the changes:
- ro_manifest.json unchanged (e6bb82f0…).
- PIN verify rc 0 (09:35:11, 09:35:50, 09:36:24).
- Static identity 36/36, rc 0 (`verification/STATIC_IDENTITY_postreview_20261203.log` 47265805).
- Focused tests: **63 passed** (the 41 earlier + 22 new). The new ones are:
  - stream stub: normal order; zero arm calls for a failed or partial list in 9 cases; a failed P or L base control means no arm call;
  - the real manifest's six stream lists pass the exact check;
  - mechanism: one positive zero-target fixture; invalid NaN / Inf / negative-mass / all-NaN fixtures; non-finite agreement on a
    supported image;
  - R2 binding.
  - Basetemp under the scratchpad, deleted afterwards (`verification/TESTS_ROSCORE_postreview_20261203.log` 99311366).
- Not re-run, as instructed: mutation battery, broad regression, checkpoint smokes. The section 5 records are from the submitted bytes.
- The output root `stageRO/score/out` is absent.

Final hashes (sha256):
- run_roscore.sh `956b7f5e51c324287e90a7656ae37e3c232faa4c8716c3eb71543a2ed4800966`
- ro_mech.py `5ca58bcc9c263635fb122c88d6556b96eb33d939a7fb17d100ea7cfa42f0fe71`
- ro_table.py `40c54ed45008a8511492af304ec0d6fe4875b3dd535b1f29fcc1e8b22eb3a124`
- ro_verdict.py `9718bda31faf3df62d775b7e3f7b49d3bc7ca8325d176ecb0de517ac6f7721bb`
- tests/test_roscore.py `ab808e0eb836841c58cf712b8209c0bc072549f69dbf3f892cc4765f966cd1fc`
- PINS_ROSCORE.txt `db3d981dc9e455d4c60a2541951453a74ef6d3a5b681b5f7583561618d160bf5` (404 lines)
- PINS_ROSCORE.json `831b27339285d75c4180fa0dd898d2602300b51968c8392aa26d04187dd2b206`
- ro_manifest.json `e6bb82f01314513bfd4f74016a401f0453e136440078a3551c26dad895aae0a9` (unchanged)

Launch command, unchanged:
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/tmux bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh roscore_20261203 timeout --kill-after=120 10800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score/run_roscore.sh
```
