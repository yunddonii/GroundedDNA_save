# NOT official stage package (Part B), 2026-12-03

Status: PREPARED. It was statically checked on synthetic fixtures only. It has NOT run, and it must not run before both of these:
- the NOT training run (`../NOT_TRAINING_PACKAGE_20261203.md`) ends with all 18 cells at rc 0;
- a supervision release line names this exact package.

Nothing in this package has opened an official list, an official image, a stored official code set or a stored official record.

## 1. Purpose

Put DNA24-15 (`bee2018`) and PRIMO-15 (`bee2021`, a frozen-predictor length-transfer adaptation) into the official test table at
15 nt, seeds 42 / 43 / 44, on MSCOCO, NUS-WIDE and Flickr25K.
- Every row uses the same official query / database rows and the same scorer as the stored 11-09 records.
- The rows are shown next to the 11-09 rows: CURRENT text-ON, CURRENT text-OFF where the record has it (MSCOCO), and the 9 baselines.
- The table is descriptive. Nothing is selected, ranked or judged.

## 2. Steps (the released sequence, in this order)

1. **Manifest** (official access: it hashes stored codes / records):
   ```
   mkdir -p <T>/out
   python -B -I <T>/not_official_verify.py manifest --train-root /home/yschoi/gdna_native_runs/not_official_train_20261203 --out <T>/out/official_manifest.json
   ```
   It prints the manifest sha256. `<T>` = `/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNOT/official`.
2. **Fill MAN_SHA**: replace `MAN_SHA=__FILL__` in `run_not_official.sh` with that sha. Record the one-line diff and the new runner sha.
3. **Plan**: `bash <T>/run_not_official.sh plan`. This runs no child. It runs the gate and the preflight, then prints the 18 endpoints and the N of each dataset.
4. **Run**, once, in tmux, on 3 idle GPUs, with the outer timeout:
   ```
   timeout -k 300 50400 bash <T>/run_not_official.sh all "G1 G2 G3"
   ```
   The phases run in this order:
   - `static`: the gate and the preflight.
   - `pc`: the feature positive control on training rows. G1 does COCO, G2 NUS, G3 Flickr.
   - `features`: CLIP `visual_global` for the official query and database rows, from the remote image copy.
   - `encode`: each refit checkpoint, with the trainer's own extraction.
   - `gf`: `apply_gf.py`, unchanged; 6 endpoints in sequence per dataset; the 3 datasets in parallel on CPU.
   - `score`: `terminal_compare.score`, unchanged. The replay gate runs first.
   - `table`, then the post-run PIN check.

Each phase writes `<phase>_ok.json`. The next phase needs it. Nothing is retried or overwritten. The first failure stops the chain with its rc.

## 3. Gates

| where | gate | refusal |
|---|---|---|
| manifest | exactly one endpoint record per cell (`<run_tag>.json`); none missing, duplicated or unexpected; not a smoke; the checkpoint file hashes to the record's sha; epoch = refit epochs - 1; run.status `run done rc=0` + `exec_manifest_end=OK`; cells.jsonl 18 distinct rows rc 0; each replay reference is found once with status ok in its stored record; manifest / output root absent | exit 3 |
| entry (every phase) | manifest sha = MAN_SHA; every bound file rehashes (endpoint records + checkpoints, reference code sets + records, the three 11-09 records, run.status, cells.jsonl, PINS_NOT.txt); `sha256sum -c PINS_NOT.txt` | exit 3 |
| preflight | output root absent; exactly the 18 cells; each endpoint bound in `files`; each record's checkpoint sha = the manifest's | exit 3 |
| pc (`not_features.py pc`) | 256 training rows (`default_rng(20261203)` over train.txt; reads no official list); every row max abs diff <= 2e-3 and cosine >= 0.9999 against the substitute cache, all finite; a sampled row missing from the cache fails | exit 1 -> runner 20 |
| features (`official`) | a passing PC record of the same dataset made by the same tool sha (mode pc); output absent; relpath guard (`images/...`, no `..`); feature shape (n, 512) | runner 21 |
| features phase gate | PC passed, same dataset, PC record bytes unchanged; (n_query, n_db) = the reference N; ids unique, = rows, 512 dims, float16; all finite | exit 3 -> 21 |
| encode E1 | checkpoint bytes = the manifest sha; record bytes and record checkpoint sha = the manifest; checkpoint epoch / config = the record; method / dataset / seed = the endpoint; strict load | exit 2 -> 22 |
| encode E2 / E3 | feature dim = input_dim; rows = features meta; codes integer, shape (n, 15), values 0..3; deployment codes = neural_raw; loader labels = list labels | exit 2 -> 22 |
| encode / gf phase gate | each endpoint present, loaded the bound checkpoint, code files unchanged, N = reference; no extra endpoint; gf: `raw_gf.json` source sha = raw.npz and raw_gf.npz present | exit 3 -> 22 / 23 |
| score: scorer identity | file sha of terminal_compare.py (a628d127…), apply_bio_projection.py (fe03d2b3…), slot_aware_projection.py (a490b42f…); each of score / pair_stats / canon / load / get_base / map_at_r / gf_batch_project_to_valid defined in the pinned file and its source sha = the pin | exit 3 -> 24 |
| score: replay | the reference code set's bytes = the manifest; ids unique; N = the reference N; status ok; abs diff mAP <= 1e-6, U/N <= 1e-9, pair collision <= 1e-9, db_N equal | exit 4 -> 24 |
| score: rows | each row status ok (the same image set as the reference: otherwise UNESTABLISHED) and the cross-check: raw_gf.npz q_dna / g_dna = gf(raw) and apply_gf pair stats = the scorer's | exit 5 -> 24 |
| score phase gate | all_ok, replay ok, the 6 run_tags | exit 3 -> 24 |
| table | native db_N = the 11-09 record's db_N (same population); every row has seeds 42/43/44 with status ok | exit 3 -> 25 |
| runner | MAN_SHA filled (3); 3 distinct GPUs (2); output root absent (4); /home free >= 22 GiB before each GPU phase (6); GPUs idle (7); output <= 4096 MiB after each phase (8); post-run PIN (3) | |

## 4. Stored-record replay

The replay runs inside the released run, as the first step of `score` and before any native row is scored.
Reason: reading stored official arrays now would be official access before release.
- NUS-WIDE and Flickr25K: the CURRENT text-ON seed-42 e009 arrays in `stageT/codes_refit_nf/{nus,flickr}/…`. These are the 11-09 record's own arrays (`stageT/out/terminal_compare_{nus,flickr}.json`, arm ours_on).
- MSCOCO: the 11-09 COCO arrays are on /data, so they are recorded as missing (/data is not read).
  - The replay uses the CPDT 11-30 record instead (`stageCPDT/out/official/compare/compare_mscoco.json`, CPD s42 e044, same scorer, db_N 107218).
  - That COCO reference therefore proves the scorer and population against a 11-30 record, not the 11-09 one directly. The 11-09 COCO record is still checked through db_N in the table.

The reference's ids and labels are the population that every native row must match (`terminal_compare.score` refuses another image set).

## 5. Official rows

- Rows: `GroundedDNA/dataset/<DS>/setting1/test.txt` then `database.txt`, as unique relpaths in list order (a query image that is also in the database is stored once).
- The trainer's `CachedFeatureDataset` maps the list rows back. The meta records the sha256 of both lists.
- Images: `/home/yschoi/remote_data_ailab/<DS>/images/…`, the copy the ROT remote route used. /data is not read.
- The populations must equal the 11-09 ones: COCO 5000 / 107218, NUS 2100 / 193734, Flickr 2000 / 23000.
  - This is checked at three points: features (N = reference N), score (same id set as the reference) and table (db_N = 11-09).

Feature definition: exactly the substitute caches' definition.
- Backbone: `dense_clip.load_backbone` (CLIP ViT-B/16, the 57c2… revision, HF offline).
- Transform: `dense_clip.transform()`, which is Resize (224, 224) bilinear, no crop, openai_clip normalization.
- Feature: `build_s1_cache.packed_features(...)[2]` = visual_projection(post_layernorm(h_last[:, 0])), cast to float16.
- The positive control checks this against the cache on training rows before any official row is computed. A failure stops the run.

## 6. Timeouts (seconds) and their basis

ROT remote route, measured read times from its records (stageROT/official):
- COCO: db 107218 in 2163.9 s, query 171.9 s;
- NUS: db in 2323 s, query 52 s;
- Flickr: db in 663.7 s, query 56.5 s.
- The slowest rate seen was about 35 img/s.

| step | limit | basis |
|---|---|---|
| pc (3 in parallel) | 1800 | 256 images + model load (seconds to a few minutes) |
| features COCO / NUS / Flickr (parallel) | 14400 / 18000 / 7200 | measured 2336 / 2375 / 720 s, so the limits are 6.2x / 7.6x / 10x. At the worst 35 img/s: 3206 / 5595 / 714 s, so 4.5x / 3.2x / 10x |
| encode (3 in parallel) | 3600 | 6 endpoints x (query + database) through a 93k-parameter model; estimated in minutes, not measured at full size |
| apply_gf, per endpoint (6 in sequence per dataset) | 1800 | estimated a few minutes per endpoint, not measured at full size |
| score (3 in parallel) | 10800 | 7 code sets per dataset (replay + 6 rows), mAP@5000 on CPU; estimated under 1 h |
| table | 600 | reads JSON only |

Kill grace: 120 s each.
- Worst case of the inner limits, including the grace: 1920 + 18120 + 3720 + 6 x 1920 + 10920 + 720 = 46920 s.
- Outer timeout: 50400 s (14 h), a margin of 3480 s for the 7 entry gates (each rehashes every bound file) and the PIN checks.
- Expected wall time: about 1.5-2 h. Features take about 40 min (NUS is the longest). The rest is estimated.

## 7. What is read

| what | when |
|---|---|
| the NOT training root (endpoints, checkpoints, run.status, cells.jsonl) | manifest, gates, encode |
| six setting1 `test.txt` / `database.txt` | features (official mode) only |
| official images under /home/yschoi/remote_data_ailab | features (official mode) only |
| train.txt + the three substitute caches (training rows) | pc |
| the reference code sets + records (section 4), the three 11-09 records | manifest, gates, score (replay), table |
| HF snapshot of CLIP ViT-B/16 (offline) | pc, features |
| code: the PINS_NOT.txt closure | every step |

It never reads /data, `stageT/out/test_coco_refit_pds_q10.json`, or `stageTA/out/quarantine_unread/`.

## 8. Outputs (under `<T>/out/official`, cap 4 GiB, expected 1.3-2.5 GB)

- `pc/pc_<DS>.json`
- `features/<DS>/{image_ids.json, visual_global.f16.npy, meta.json}`
- `codes/<DS>/encode_report.json`
- `codes/<DS>/<run_tag>/{raw.npz, extract_query.npz, extract_db.npz, encode_report.json, raw_gf.npz, raw_gf.json}`
- `score/score_<DS>.json`
- `NOT_TABLE.json`, `NOT_TABLE.md`
- `<phase>_ok.json`, `logs/`

The manifest goes to `<T>/out/official_manifest.json`.

## 9. Limits

- The replay is an in-run gate. Before release, nothing shows that the stored arrays still re-score to their records.
- The COCO replay uses the 11-30 CPDT record (section 4). The 11-09 COCO arrays are missing (/data).
- The encode, apply_gf and score timeouts are estimates, not measured at full size.
- The feature PC compares training rows with the substitute caches. Official rows have no cached reference, so the PC is the proof that the definition matches.
- `test_not_features.py` uses a fake backbone for the gate logic. The real backbone is checked only by wiring (source assertions) and by the in-run PC.
- The scorer identity test on the real files loads the real pinned scorer (code only).
- PRIMO-15 is labelled a length-transfer adaptation in every row.

## 10. Static checks done (synthetic fixtures only)

Focused pytest, one file at a time, `-p no:cacheprovider`, basetemp in the scratchpad, deleted after:

| file | result |
|---|---|
| tests/test_not_official_verify.py | 35 passed |
| tests/test_not_score.py | 15 passed (real pinned scorer files, real apply_gf.py on synthetic codes) |
| tests/test_not_features.py | 12 passed (fake backbone) |
| tests/test_not_encode.py | 20 passed (two real off_dev refits on a synthetic fixture; encoding the flag-off refit's checkpoint gives exactly that refit's own extract_query / extract_db; see section 12 for the determinism finding) |
| tests/test_run_not_official.py | 13 passed |

Required refusals covered:
- missing / duplicate endpoint;
- unbound checkpoint sha;
- existing output;
- failed feature PC;
- scorer function mismatch (file pin, function source, function defined in another file).

Mutation batteries (`../not_mutation_battery.py <suite>`): each mutant is one weakened copy in the scratchpad, and the unmutated copy must pass first. Results are in section 12.

Import closure: `not_closure.py build PINS_NOT.txt CLOSURE_NOT_20261203.json`, then `check` (section 12).

## 11. Diffs against the copied originals

These files were adapted from the stageROT patterns. None of the originals was edited.

| original (sha256 prefix) | NOT file | change |
|---|---|---|
| stageROT/official/rot_closure.py (fd1243e6…) | not_closure.py | 89 lines -> 131 (40 removed, 82 added). Tools are the NOT tools plus their own loaders (load_trainer, load_scorer, dense_clip / build_s1_cache); foreign-tree flag; build / check modes. |
| stageROT/official/run_rot_official.sh (062c764e…) | run_not_official.sh | 98 -> 87 (90 removed, 79 added). Phases pc / features / encode / gf / score / table; the MAN_SHA fill check first; 3 distinct GPUs; disk floor, output cap, GPU idle check. |
| stageROT/official/rot_verify.py (c569b8dc…) | not_official_verify.py | 416 -> 249 (396 removed, 229 added). Endpoint collection for the 18 NOT cells; references; phase gates for this pipeline. |

Used unchanged (pinned by PINS_NOT.txt): apply_gf.py, terminal_compare.py, apply_bio_projection.py, slot_aware_projection.py, dense_clip.py, build_s1_cache.py, and the gdna_native_off_dev trainer.

## 12. Results at package close (2026-12-03)

Test files on the final tree, one at a time:
- verify: 35 passed
- score: 15 passed
- features: 12 passed
- encode: 20 passed (3 consecutive runs after the fix below)
- runner: 13 passed

Mutation batteries (`../not_mutation_battery.py`, battery sha af823e5e…; each mutant is a weakened copy in the scratchpad; the unmutated copy passes first):

| suite | record | baseline | detected |
|---|---|---|---|
| official_verify | MUTATION_OFFICIAL_VERIFY_20261203.json | 35 passed | 34/34 |
| score | MUTATION_SCORE_20261203.json | 15 passed | 21/21 |
| features | MUTATION_FEATURES_20261203.json | 12 passed | 14/14 |
| encode | MUTATION_ENCODE_20261203.json | 20 passed | 16/16 (third run, on the fixed test; history below) |
| runner | MUTATION_RUNNER_20261203.json | 13 passed | 8/8 |

Encode, in order:
1. The first run detected 15/16 (`..._v1_superseded_strict_load_undetected.json`). No test fed a checkpoint that does not strict-load.
   - Fix: `not_encode.py` now turns a strict-load failure into a GateError (E1, exit 2), like `not_bind_endpoint.py` B4.
   - Added test: a checkpoint with an extra key and one with a missing key.
2. The second run detected 16/16 (`..._v2_superseded_flaky_positive_test.json`). Then a flaky positive test was found:
   - the old positive test compared the flag-on checkpoint's codes with a SEPARATE flag-off run's extraction;
   - CPU training on the synthetic fixture is not always deterministic (3 of 23 runs; epoch-0 loss 0.26200 vs 0.26109);
   - encoding the flag-off run's own checkpoint matched its extraction exactly, including in the failing case.
   - The test now encodes the flag-off run's checkpoint. The battery was re-run on the fixed test: 16/16, baseline 20 passed (17:47-17:59 KST).

Not covered by a mutant:
- the `seen.all()` invariant inside `not_features.extract` (the DataLoader cannot be made to skip a row from a test);
- the phase-order guards of the runner (`[ -d $OFF/pc ] || exit 21` and so on), because reaching them needs real phase tools;
- the GPU-idle, disk-floor and output-cap checks of `run_not_official.sh` (same reason; the same pattern is tested in Part A's lane runner).

Import closure (`not_closure.py`, cwd /, PYTHONPATH unset, -B; -I for the verify tool):
- `PINS_NOT.txt` lists 72 files, sha256 `151149f8b660c6ae3fc129e482d4e92d79a7a3047e6d8b1c2ab22a621352af91`.
- `check` PASS (0 unpinned, 0 changed); `sha256sum -c` rc 0.
- No file from GroundedDNA, gdna_ndb_dev or /data is in the closure.
- First build superseded (`PINS_NOT_v1_c6b392be_superseded_missing_by_path_modules.txt`, 70 files):
  - it missed the off_dev trainer script and `stageT/terminal_compare.py`, because both are loaded BY PATH and are not in `sys.modules`;
  - the probe now registers them, so their files are pinned and their in-function imports are followed.
- Negative controls of `check` (copies in the scratchpad): a changed hash for terminal_compare.py gives FAIL (changed 1); a missing trainer line gives FAIL (unpinned 1).
- In-function imports that fail in the probe (not used on these paths), recorded in `CLOSURE_NOT_20261203.json`:
  - 16 `baseline.<Method>` modules and `dna_utils.cache_provenance`, which do not exist in the off_dev copy (unused by the native trainer path that the encode tests run);
  - `accimage` (an optional torchvision backend).

## 13. Left to fill before submission

- `MAN_SHA` in run_not_official.sh. It is filled only in the released sequence (step 2), after the training run has finished and the manifest has been built.
- The manifest sha itself, which does not exist until then.

## Appendix: sha256 of every package file (2026-12-03 18:00:00 KST; this document excluded)

```
0e47eb39868ce3071fcc12ae1b72ee1bd2025ced2f8a945f56f81dc887b44d6e  CLOSURE_CHECK_NOT_20261203.json
c0be381d321e9906c1b432363364d21220c0bcb4cbaf59ac49e3749259befb5c  CLOSURE_CHECK_NOT_20261203_v1_superseded.json
54e4a946202b0cd5bf3978e30dc37a058a60314ba936f3717d36134f17388986  CLOSURE_NOT_20261203.json
5b60d273b4fef2d22484c60089a2ee0eace9ef3d6ed364778ce56a66856c5c7b  CLOSURE_NOT_20261203_v1_superseded.json
13eccdbd319c97659b9bd92ac1fcd918b2d96440388582392a9750da5251cf17  MUTATION_ENCODE_20261203.json
b26d721bcd0d694bc773d6199c784f6c978a31a3897a6858cd310d7a8897ed1a  MUTATION_ENCODE_20261203_v1_superseded_strict_load_undetected.json
8c72d8d444fbdfc4233e301ba9ff1c604955e616f88a45518afe5c563dbeca64  MUTATION_ENCODE_20261203_v2_superseded_flaky_positive_test.json
2b90f12d5101b9ae5c6b811bf36042db90701e74702725bffdc088c2c7715f6f  MUTATION_FEATURES_20261203.json
e5b314ff345b17c23a104ede6d0b706c3da7f0ee2af02d7e8c64deb64e2493f6  MUTATION_OFFICIAL_VERIFY_20261203.json
7db61444fdd043351b54e4f730f28e7abbc56f10717b260dd3bee86679982d7e  MUTATION_RUNNER_20261203.json
c73886b427e77651393de53cd4bff4e9e520c59b2698ac12272f3d3ab8fcb41c  MUTATION_SCORE_20261203.json
4f3f52c9a95be06e865928be282e73f0f1cecef1f0884783cd82ae321c5704b4  not_closure.py
79afefc21586d7c5dd870a9dc0255890b3e8aba5a686b4110ffe47196bd6bb37  not_encode.py
e629df5c9712c7413a158923a2a6d5eb90eb5387315f9113cf13e1238cbf9b90  not_features.py
4bfa3c60a76bc212a3ea05497109f9e6eff984ce4d4fc2373678559dca957511  not_official_verify.py
8e1886eaeecd7a4f0d7aa3b7ea0c987eb0d46f3cba370c80b79264dd767f4dfe  not_score.py
5a984bdc40390b929267fdd749aa4b1dc1e908ddd03b17f0818d805ccbaa7b7d  not_table.py
151149f8b660c6ae3fc129e482d4e92d79a7a3047e6d8b1c2ab22a621352af91  PINS_NOT.txt
c6b392beaa2cb227618dd39b0b470900277434d697bd3233239f4489a4549487  PINS_NOT_v1_c6b392be_superseded_missing_by_path_modules.txt
0aa9d374fc3068604a63fb298d0edd3fee3509a288577f8e8d3297926c92b5fe  run_not_official.sh
1aab3232a2d73b1a02afa95dd0d94248283ab3266d0ed47ce6310f154ad33247  tests/test_not_encode.py
9422915de7f63e99cf98a50aa8440f1cd6e96178c05347b642c5a69992514ec8  tests/test_not_features.py
63c1e95722a4641306d31a9c71ffb9fc901eb391d13b05710051a644342152d9  tests/test_not_official_verify.py
19c692577027c4ae649e182486ac149b40a6ad3f9b17565f730f7d588c643b20  tests/test_not_score.py
0f512f22f4674a36bb3b2c406210398af652348b5e03e4db9628fc22fc2837b0  tests/test_run_not_official.py
```
