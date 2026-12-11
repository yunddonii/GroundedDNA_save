# SRB-s42 package v2 — fixes for the 22:51 audit §2–§5 and the 23:1x early feedback (text-path agent → supervision)

Status: implementation and synthetic / fake verification only.
- Nothing has been run on a real checkpoint, feature array or code file.
- No runner stage has been executed.
- v1 files are preserved in `stageSR/baseline/v1_preserved/` under their v1 sha.

Every defect named by the supervision was reproduced on fixtures before it was fixed:
- a within-gallery ID swap was accepted;
- regress passed with a required key deleted, and with only one array left;
- NaN or 0.5 in a DNA code was accepted;
- the runner advanced past a failed anchor.

## §2 Extraction identity (`srb_common.py`, `srb_extract.py`, manifest v2)

**Bytes in = bytes used.** Each input is read once. Its sha256 is checked on those bytes, and the same bytes are then parsed or loaded. This holds for meta.json, image_ids.json, the template, the feature array and the checkpoint (`torch.load(BytesIO(raw))`).

**Required hashes.**
- `image_ids_sha256`, `meta_sha256`, the opt_train / train_all row hashes and the template sha are all required.
- A missing or malformed value is an error.

**Declared identity.** The meta bytes must declare exactly:
- backbone and revision `57c21647…`;
- dtype float16, D_proj 512, N 10000;
- the canonical transform and the normalisation mean / std.

The declaration must also equal the manifest's `declared_identity`. Further shape checks:
- image_ids has N rows, and they are unique;
- the feature array is exactly (N, 512) float16.

**Feature identity across extractions.**
- The OH e199 pilot is the only extraction allowed without an expected feature sha. It observes the sha.
- Every other extraction must be given that sha (`--expect_features_sha`, passed by the runner from the anchor completion record), and the feature bytes must match it.

**Checkpoint hashes.**
- The 14 checkpoints without an earlier record get "newly observed (no earlier record; not a historical identity check)".
- OH e199 is checked against its 11-09 record.
- Manifest v2 also says that the three E* records agree but are NOT three independent proofs.

**Counterexamples (each fails before the model is built; builder call count 0):**
- within-gallery ID swap;
- meta bytes changed;
- meta revision / dtype / N declared wrong (hash-consistent);
- manifest declared identity ≠ meta;
- each required hash missing;
- template bytes changed;
- a non-pilot extraction without the pilot identity;
- feature file replaced after the pilot;
- feature dtype changed;
- image_ids with one extra hash-consistent row;
- checkpoint replaced against a record (loader call count 0).

**Loaded bytes check.** A spy confirms that the loaded checkpoint bytes are exactly the hashed bytes.

## §3 OH anchor (`srb_anchor.py`)

**Linking.** Two links, both required:
- the new npz bytes must hash to `new_sidecar.npz_sha256`;
- the old npz bytes must hash to `old_audit.output_sha256`.

**Array checks.**
- Required keys and shapes on both sides.
- Bits in {0,1}.
- Finite pre-sign values.
- Stored bits consistent with the pre-sign values.

**Wording of comparison 1.** It now reads "same checkpoint and threshold, original-feature path vs substitute-feature path". The old run's batching, threads and row order also differed, so it is not claimed to be a pure feature effect. No success threshold is set on it.

**Counterexamples:**
- a well-formed different new npz with the original sidecar;
- a different old npz;
- a missing record field on either side;
- missing key, bad shape, a bit value of 2, a NaN pre-sign value.

## §4 Regress (`srb_regress.py`) and score values (`srb_score.py`)

**One fixed reference pair.**

| file | sha256 | status |
|---|---|---|
| `coco_all_vs_CURRENT_s42.json` | 60189625… | listed in `score_attempt2_20261125_SHA256.txt` |
| its `_perquery.npz` | 52934f54… | NEWLY OBSERVED 2026-11-25; no earlier record exists |
| CURRENT s42 code | f44f7eb0… | — |

Checked before computing:
- dataset is coco;
- the json names this code sha as CURRENT_s42's input;
- the json's model set equals the per-query file's model set (a mixed pair is refused);
- the per-query arrays reproduce the json's means and supports exactly.

**Required per-query keys.** The key set is exact: `A/<axis>/ap` for every legacy axis plus `A/graded/ndcg10/100/1000`.
- A missing key is a FAIL, and so is an extra key.
- Length, NA mask and values are all compared.
- Only `p10` / `p100` are explicitly excluded, because the legacy run never stored them.

**Reporting.** `max_abs_diff_scalars` and `max_abs_diff_arrays` are reported separately; a NA-mask difference gives inf.

**Early feedback #1 (fixed).** The CLI print queried the removed `max_abs_diff`, which would have ended in a KeyError after the result was saved. A CLI test with stubbed readers covers the PASS path (rc 0), the FAIL path (rc 1, result written) and the refused overwrite.

**`code_kind` value checks.**
- DNA: [N, 15] with values in {0,1,2,3}.
- Bits: [N, 30] with values in {0,1}.
- N must equal the path count on each side.
- NaN, 0.5, 4, width 14 and a row-count mismatch are all refused.

## §5 Runner (`run_srb.sh` v2, new `srb_stage.py`)

**Completion records.**
- A stage writes `COMPLETE.json` only after all its steps and output caps pass.
- The record holds: current pins sha, an exact required output set with hashes, the roster, the pilot feature sha, and for regress `pass = true`.
- `extract14` and `score` check the needed records BEFORE their directory exists. They check: same pins (otherwise stale), current output hashes, the exact 14-row roster with no extra npz, regress PASS, and the same feature identity.
- Score arguments come from the fixed roster, not from a glob.
- This is a technical completion check, not a scientific gate.

**Early feedback #2 (fixed).** `check` now requires the exact output key set per stage, so a missing, empty or one-key-short `outputs` is refused.

**Environment.** Every python call runs as `env -u PYTHONPATH -u SR_SRC python -I`. Production entries also refuse SR modules imported from outside the production stageSR directory. Their subprocess test runs under an audit-hook real-data guard.

**Fake runner tests.** A copy of the real runner with only `B=` / `PY=` changed; `srb_stage.py` runs on the real python. Each case below must result in 0 further tool calls:
- failed-anchor residue;
- regress missing;
- regress FAIL;
- one replaced file (four variants);
- wrong roster / record (three variants);
- stale record after a pin change;
- feature mismatch refusing the extract14 record;
- outputs missing / empty / one key deleted, for each of the three stages.

The normal path passes.

## Verification

- **Tests:** 152 passed (including 6 inconsistent-tool runner tests added after run 4).
- **Mutation battery run 4** (all 71 mutants: 24 v1 + 47 new incl. 10 runner + 11 stage-record; `mutants_srb_run4.json` 6d2f4b2b; the unmutated copy passed first): 66/71.
  - 4 misses were test gaps in the record step (S01 npz↔sidecar, S02 record roster, S04 regress PASS, S09 anchor json link): the fake tools were always consistent, so the record checks were never exercised. Fixed with inconsistent-tool switches and 6 tests.
  - **Targeted run 5** (`--only` the 5 misses; `mutants_srb_run5_targeted.json` f06d6cf6; baseline 152 passed): S01 / S02 / S04 / S09 now detected. Adding tests can only add detections, so the other 66 stand.
  - **N17 (equivalent, documented):** `"pass": not diffs and compared == len(req) and compared > 0`. Every required key is either compared or produces a diff (missing from the reference / not produced), and len(req) ≥ 3 (graded nDCG), so the count terms follow from `not diffs`. They are kept as a redundant safeguard.
  - **Totals:** 70 / 71 detected + 1 documented equivalent.
  - Equivalent mutant not included: `srb_stage.record`'s own output-set assertion. The record builds exactly that set by construction.
  - Not tested: a time-of-check / time-of-use swap between hashing and loading, which a single-threaded test cannot inject. The design removes it by loading the hashed bytes, and a spy test confirms that.
- **Earlier runs:** run 3 was stopped at 12/69 after the N05 miss (row-count checks); that test gap is now covered. The partial log is kept as `srb_mutants3_partial_killed.log`.

## Pins and manifest

- `manifest/SRB_MANIFEST_s42_v2.json` c7726de2. v1 0862ec15 is kept.
- `PINS_SRB_s42_v2.txt` 59615018 (79 lines, verify OK). It covers the traced and source-derived read set:
  - SRB tools, tests and the runner;
  - manifest v2 and the D6 provenance;
  - the OH old npz / audit;
  - every `baseline/*.py`;
  - the SR import closure;
  - what `build_axes('coco')` reads (setting1 ID lists, instances_val2014 categories, COCO 2014 captions, two lexicons);
  - the CURRENT code with its sidecar / V4 / compat;
  - the reference pair and its output record;
  - the SR cache index files.

  Not pinned: the feature array (observed by the pilot and enforced afterwards) and the 14 checkpoints without an earlier record.

## Execution requests (separately, in this order)

1. `run_srb.sh anchor`, then `run_srb.sh regress`. Report both before anything else runs.
2. `run_srb.sh extract14`, then `run_srb.sh score`.

Limits: CPU 8 threads, `ulimit -v` 32 GiB, per-step timeouts (extract 600 s, anchor 300 s, regress 900 s, score 3600 s, record / check 120 s), per-stage output caps, stop at the first failure, no retry, no overwrite.
