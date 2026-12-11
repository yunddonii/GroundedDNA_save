# NDB scoring specification

- Written: 2026-12-02, while the 54-cell run was still running, before any full-run value or code file was read.
- Scorer (revision 3, current): `stageNDB/ndb_score.py`, sha256 **7d3f38bff20970c1eef27f5076199709b4ee20aa2269dae5020d944be693852b**. Every result file records this hash.
- Scoring manifest: `stageNDB/SCORING_MANIFEST.json`, sha256 **3b3210ea9013adf32f48e78aba20ae6edad549282471a34f7f7f95d4f4f00115** (19 files; only the `ndb_score.py` entry changed from the previous manifest).
- Superseded:
  - revision 2: scorer `28888dbc5140…`, manifest `0eb998f24683…` (kept as `SCORING_MANIFEST_v1_0eb998f2.json.superseded`), spec `d9d305b970d1…`;
  - revision 1: scorer `ab5cc91bea9a…`, spec `c9f6e279…`.
- The scorer computes scores from stored arrays only: no model, no forward pass, CPU only. It refuses to overwrite an existing output.
- Output: `stageNDB/out/NDB_RESULTS_<YYYYMMDD>.json / .md`. If any control fails, it writes `.FAILED.json` instead.

## Inputs, and which cells are used

The scorer reads each lane root's `logs/lane.status` and `logs/lane_selection.jsonl`. The run uses `/home/yschoi/gdna_ndb_runs/full/lane0..5`.

**Lanes.** A lane counts only if all of these hold:
- its status file contains `exec_manifest_start=OK`;
- it contains `exec_manifest_end=OK`;
- it never says `INELIGIBLE` or `MISMATCH`;
- it ends with `lane done`.

If any condition fails, every cell in that lane is refused and listed.

**Cells.** A cell is accepted only if all of these hold:
- it appears in exactly one record across all lanes;
- `rc == 0` in both the JSONL and the status line;
- its selection JSON is inside its own lane root;
- all four code files exist: raw, raw sidecar, GF, GF sidecar.

**Integrity checks per accepted cell.** A failure refuses the cell and lists the reason:
- the code alphabet matches the arm;
- the codes were extracted from the checkpoint the selection JSON chose (sha256 match);
- the GF file was built from this raw file (sha256 match);
- raw bases are int with shape [N,15] and values 0..3;
- paths and labels match the SR roster in order (CURRENT s42 template), and the COCO cells also pass the CS G1 check;
- the stored GF codes equal a fresh global-first projection of the raw bases, and are 100 % valid;
- the edit counts agree with the GF sidecar.

**Reporting gaps.** The expected roster is 54 cells (9 methods × 3 datasets × 2 arms). Missing cells, refused cells and incomplete method × dataset pairs are all listed.

## Per-cell values

Population: validation queries against the opt_train gallery. Sizes are COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500. No official-test evaluation.

1. **RAW E\***
   - Source: `best_val_base_mAP_at_R` and `best_epoch` from the selection JSON.
   - This is the baseline evaluator's **stable-sort AP@R** on the raw 15-base codes, with no projection. It is the selection value.
2. **GF mAP@R**
   - Tie-aware AP@R (`sr_metrics.tie_ap_at_r`, R 5000) on the final global-first codes.
   - Relevance means at least one shared label (`legacy_label_relevance`).
   - Queries with no relevant gallery item are excluded.
   - This is a separate column, **not** "RAW after projection".
3. **Tie statistics** on the final GF code, from `stageCOL/col_ties.stats` unchanged:
   - `share_q_ge10_at_d0` = P(d10 = 0);
   - `distinct_gallery_codes_rate`;
   - `P_label_shared_given_d0` = P(≥ 1 shared label | d = 0), over queries that have labels;
   - plus col_ties' other fields.
4. **Projection edits**
   - Mean edited bases per code, query and gallery, recomputed from raw vs GF codes.
   - Share of codes that needed any edit.
5. **COCO only, Stage CS s@10**
   - `stageCS/cs_score.s_at_k`, tie-aware, k = 10.
   - Similarity = pair-mean caption-embedding similarity from `stageCS/out/caption_emb_mpnet.npz` (sha256 prefix 4a0f1353).
   - Population check: CS G1 (embedding paths = queries + gallery; cache row order; same paths for every code set).
6. **COCO only, SR A-layer**
   - Per-axis AP@R (plus P@10 and P@100) for O / O-p / A / L, via `srb_score.a_layer` with the axis truths of `sr_axes.build_axes("coco")`.
   - The whole 15-nt code ranks the gallery; slots are not read for baselines.
   - **Adapter:** our code files carry no stageSR row indices. The CURRENT s42 template rows are attached only after an in-order path check, and `sr_score.check_internal` re-checks them. The control on CURRENT / CPD runs through the same adapter.

## Comparisons

**Quaternary − binary rerun**, per method and dataset:
- Paired query bootstrap on per-query GF AP@R; for COCO also on per-query s@10.
- B = 2000; each comparison draws afresh from `numpy.random.default_rng(20261202)`.
- 95 % percentile interval, unadjusted.

**Reading rules:**
- Per comparison: "above 0", "below 0" or "includes 0".
- Per method: "quaternary higher" or "quaternary lower" only if every available dataset's interval lies on that side of 0; otherwise "mixed".
- All nine methods are reported, each labelled analogue or adaptation:
  - Analogue: CIBHash, GreedyHash (per-position cubic), HHCH, OH.
  - Adaptation: BiHalf, CIMON, MLS3RDUH (both with T(S), κ 3/2 and a −1/2 neutral point), SDC, CroVCA.

**Binary rerun vs the stored seed-42 E\* codes**, descriptive only:
- The stored codes (`stageSR/baseline/out_s42/extract14` for COCO, `dna_nf/out_20261129/extract/{nus,flickr}`) go through bits → pack → the same GF.
- Reported: both E\* epochs, both GF mAP@R values, the mean paired per-query difference, and COCO s@10.
- This measures drift from the cache change plus the code-version change.

**Each arm vs CURRENT s42 / CPD s42** stored final codes, descriptive only with no ranking claim: differences in GF mAP@R, plus s@10 and A-layer AP on COCO.

## Positive controls

Any failure means the scorer exits with code 3 and writes nothing final.

| control | what must match | reference record |
|---|---|---|
| GF mAP@R | CURRENT and CPD s42 tie mAP@R, within 1e-12 | `stageSR/baseline/dna/out_20261129/SRB_DNA_s42.json` (COCO); `dna_nf/out_20261129/score/NF_DNA_{nus,flickr}_s42.json` |
| tie statistics | CURRENT, CPD and all 27 stored E\* GF codes, exactly | `stageCOL/out/COL_TIES_20261202.json` |
| s@10 | COCO CURRENT, CPD and stored E\*, within 1e-12 | `stageCS/out/CS_RESULTS_20261202.json` |
| A-layer AP | COCO CURRENT and CPD, O / O-p / A / L, exactly | `SRB_DNA_s42.json` |
| population | CS G1 base check and the embedding sha256 prefix | — |

## Smoke test (before the full run, CPU)

- **Fixture:** built only from `/home/yschoi/gdna_ndb_runs/smoke`, the GreedyHash Flickr binary and quaternary cells.
  - Lane A is eligible. It also carries an `oh:Flickr25k:quaternary` record with rc 1.
  - Lane B is marked INELIGIBLE and carries a `greedyhash:MSCOCO:binary` record.
- **Expected outcome:**
  - controls pass;
  - two cells accepted;
  - two cells refused (rc ≠ 0; lane ineligible);
  - 50 cells listed as missing;
  - one quaternary − binary comparison (greedyhash | flickr).
- **Not exercised by the smoke:** COCO NDB cells, because the smoke has none. The COCO code paths (s@10, A-layer adapter, CS G1) run through the CURRENT / CPD / stored-E\* controls.
- **Result (2026-12-02, CPU, 413.5 s, rc 0, scorer ab5cc91bea9a):** status OK. Every positive control passed: tie mAP@R, tie statistics, s@10 and A-layer exact or within 1e-12, and CS G1. The outcome matched the expected one exactly:
  - accepted: greedyhash Flickr binary and quaternary;
  - refused: `oh:Flickr25k:quaternary` (rc ≠ 0) and `greedyhash:MSCOCO:binary` (lane ineligible);
  - 50 cells missing and 26 pairs incomplete;
  - one quaternary − binary comparison, one binary-vs-stored row and two arm-vs-CURRENT/CPD rows.

  Output: `/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/ndb_score_fixture/out/NDB_RESULTS_SMOKETEST.{json,md}`. The smoke's 10-epoch values are not read as results.

## Revision 2 (2026-12-02 night): input-link checks

Supervision asked for these after reviewing `ab5cc91b` / `c9f6e279`. No metric, threshold or selection rule changed.

1. **Link checks.** Each is metadata only; no checkpoint is re-read.
   - The RAW npz bytes' sha256 must equal the extractor sidecar's `npz_sha256`, and the GF sidecar's `source_sha256` must match too.
   - Cell identity is cross-checked against the selection JSON and the raw metadata:
     - method, via the variant → method map (`sdc-paper` → `sdc`);
     - dataset;
     - alphabet: the raw `code_alphabet`, and the per-epoch selection tags (all `quaternary` for Q4, none for B2);
     - the trial directory tag;
     - the selected epoch: `best_epoch`, the raw `epoch_file` and the checkpoint basename must agree;
     - checkpoint sha256, and that the checkpoint realpath is identical in both places and lies inside the cell's lane root.
2. **Array checks before any cast.**
   - Checked: RAW `q_bases` / `g_bases` and GF `q_dna` / `g_dna`.
   - Each must keep its original integer dtype, shape [N, 15] and values 0..3.
   - So a float 0.9 or an int 256 is refused with a reason and excluded; it cannot slip through `astype(int8)`.
3. **Scoring manifest.**
   - `SCORING_MANIFEST.json` lists `ndb_score.py` plus every module it imports from `/home/yschoi/gdna_textdiag`: 8 `dna_utils` files, `stageCOL/col_ties.py`, `stageCS/cs_score.py`, `stageRA/slot_aware_projection.py`, `stageSR/baseline/{srb_common,srb_score}.py` and `stageSR/sr_{axes,data,metrics,score,text}.py`.
   - It was traced in a fresh interpreter by `build_scoring_manifest.py` (sha256 `df163ae98c33…`).
   - The scorer checks it at start (a mismatch, or a mismatch with `--expect-scoring-manifest-sha256`, means exit 3 with only `.FAILED.json`) and at end.
   - At end it also checks that no module was loaded from the textdiag tree outside the manifest.
   - Both results are written to the output under `scoring_manifest`.
4. **per_method.** When fewer than 3 datasets are available, the reading carries `(available n/3, incomplete)`.

### Synthetic input checks

Script: `check_scorer_inputs.py` (sha256 `1a58e798bab3…`). It works on copies of the smoke fixture lane, with checkpoint metadata pointed inside the copy. Each variant corrupts one input of the GreedyHash Flickr Q4 cell and re-seals the sha links where needed, so that only the intended check can fire.

| variant | result |
|---|---|
| V0 unmodified | accepted |
| V1 wrong raw `npz_sha256` | refused: RAW npz bytes ≠ sidecar |
| V2 `q_bases` float64 (+0.9) | refused: dtype float64 is not integer |
| V3 `g_bases` int16 holding 256 | refused: values outside 0..3 (max 256) |
| V4 GF `q_dna` float32 | refused: dtype float32 is not integer |
| V5 raw `epoch_file` = epoch_004 | refused: selected epoch mismatch |
| V6 raw `code_alphabet` = binary | refused: code_alphabet binary ≠ arm quaternary |
| V7 raw `method` = oh | refused: method mismatch |

All 8 behave as expected. The work copies were deleted.

### Smoke re-run with the revision 2 scorer

- CPU, 408.6 s, rc 0, run with `--expect-scoring-manifest-sha256 0eb998f2…`.
- Status OK; all positive controls pass.
- Scoring manifest: OK at start and at end (19 / 19), with no unlisted textdiag module loaded.
- Same outcome as before: 2 cells accepted, 2 refused (rc ≠ 0; lane ineligible), 50 missing, 26 incomplete pairs.
- per_method now reads, for example, `greedyhash: mixed (available 1/3, incomplete)`.
- Output: `/tmp/claude-1003/-home-yschoi-GroundedDNA/f99d6c76-b4b4-44c3-a982-e2296632ad1a/scratchpad/ndb_score_fixture/out/NDB_RESULTS_SMOKETEST2.{json,md}`. The smoke's 10-epoch values are not read as results.

### Full-run command (revision 3 shas)

Not run yet. It needs CPU only, about 20 min, and writes `stageNDB/out/NDB_RESULTS_<YYYYMMDD>.json/.md`.

```
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 /home/yschoi/.conda/envs/dna_hashing/bin/python -W ignore \
  /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNDB/ndb_score.py \
  --expect-scoring-manifest-sha256 3b3210ea9013adf32f48e78aba20ae6edad549282471a34f7f7f95d4f4f00115 \
  --lane-roots /home/yschoi/gdna_ndb_runs/full/lane0 /home/yschoi/gdna_ndb_runs/full/lane1 /home/yschoi/gdna_ndb_runs/full/lane2 \
               /home/yschoi/gdna_ndb_runs/full/lane3 /home/yschoi/gdna_ndb_runs/full/lane4 /home/yschoi/gdna_ndb_runs/full/lane5
```

## Revision 3 (2026-12-02 night): end check against the start manifest

**Problem.** In revision 2 the end check re-read `SCORING_MANIFEST.json`. If a source file and the manifest were changed together, the end check would still report OK.

**Fix.**
- The manifest's file list is read **once at start** and kept in memory. The end check verifies the current files against that start list.
- At end the scorer also re-hashes the manifest file and compares it with the start sha256 and with the `--expect-scoring-manifest-sha256` value.
- Any mismatch is recorded as a problem: the run is written as `.FAILED.json` with status CONTROL_FAIL, and nothing final is written.
- The unlisted-module check also uses the start list.
- No other change.

**Synthetic check.** The real functions were run on a scratch copy (scratch manifest plus one scratch source file, deleted afterwards). All cases behaved as expected:

| case | result |
|---|---|
| unchanged | end OK |
| source file and manifest changed together | caught: the source file is mismatched against the start list, and the manifest sha differs at end |
| only the manifest file changed | caught |
| wrong expected sha | caught |
| real manifest | OK at start and end against `3b3210ea…` |

No full smoke rerun was done for revision 3, as instructed: only the manifest-check functions changed.
