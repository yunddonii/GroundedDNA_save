# CURT official stage — v2 amendment (sidecar identity fix), 2026-12-03

Scope: supervision groundeddna-45, items 1-4, after the v1 step-1 refusal (`verification/STEP1_REFUSAL_20261203.txt`).
No training artefact, shared training source, runner, scorer, encoder, table, projection, metric, endpoint, population or
reference control changed. Nothing official was opened or hashed while preparing v2. The runner's MAN_SHA is still `__FILL__`.

## Preserved v1 (unchanged bytes)
| file | sha256 |
|---|---|
| `v1_preserved/curt_verify_v1.py` | 0c06f969… |
| `v1_preserved/v1_test_curt_verify.py` | 44de9c98… |
| `v1_preserved/PINS_CURT_v1_0d7a15df.txt` | 0d7a15df… |
| `v1_preserved/CURT_OFFICIAL_PACKAGE_20261203_v1_ca5f5a40.md` (package doc, still the live one: ca5f5a40) | ca5f5a40… |
| `verification/STEP1_REFUSAL_20261203.txt` (incident) | unchanged |
| `../ADDENDUM_CURT_OFFICIAL_REPORTING_20261203.md` (stays attached) | 87f5ef96… |

## Changed files (exact; diffs in `diffs/`)
| file | v1 → v2 | diff |
|---|---|---|
| `curt_verify.py` | 0c06f969 → **7fd50348**bc16fe65883af4cfee128a6a4a2164c06c3d371d482fe9cf5394176e | `diffs/curt_verify_v2_vs_v1.diff` d23b36b4 |
| `tests/test_curt_verify.py` | 44de9c98 → **03acace7**2fea2c171d27e9ec99859281dd7e8dd1a9e20fb4dd6e7f1764aa4205 | `diffs/test_curt_verify_v2_vs_v1.diff` 75835c07 |
| `PINS_CURT.txt` | 0d7a15df → **dfea4a5e**11c52b7719f51b8a2744dd9228a3535dc7db79e6ccf9b2cd4f51d401 | `diffs/PINS_CURT_v2_vs_v1.diff` b29e1e98 (exactly the two lines above) |

Unchanged and bound as before: `run_curt_official.sh` be1fedc6 (MAN_SHA `__FILL__`; reads `$T/PINS_CURT.txt`, no PIN sha inside),
`curt_table.py`, `curt_interp.py`, `remote_test_codes.py`, `curt_closure.py`, `curt_wiring.py`, stageT scorers.

### curt_verify.py changes
1. `sidecar_identity(ep, d, tag, s)` (item 1). The run tag / random_seed / dataset come from the FINAL weights' sidecar `extra`
   (train_siglip2.py 2860-2890). The endpoint (e044) sidecar `extra` must have `checkpoint_role == "epoch_checkpoint_slim"` (1616-1626).
   Both extras are kept in each target record as `sidecar_extra = {endpoint, final}`. All v1 checks stay: both sidecars' checkpoint
   sha / epoch 44 / epsilon schedule (`expect`), final sha == e044 sha, endpoint args.txt == run args.txt, args rule, run_identity,
   source identity, population and part-C bindings.
2. `bind_training(files)` (item 2). The v1 per-seed preflight moved into one function. `build` (the `manifest` command) calls it
   FIRST, before any official file is hashed. Only then does `build` hash the population lists, part-C files and stored / ROT / CPDT
   records, as v1 did. A training-only defect now stops `manifest` before any official access.
3. `static_training(m)` is the training-only part of v1 `static`. `static` = `static_training` + the part-C binding check + population
   + reference consistency, as in v1. **Declared addition:** `static_training` also re-applies `sidecar_identity` and compares it with
   the target's `sidecar_extra`. This is the same identity function, so static now re-checks what build checked (v1 static did not
   check the run identity in the sidecar at all).
4. `preflight OUT.json` (item 2), the offline replay. It installs an audit hook (`_official_refusal`) that records every opened path and
   raises PermissionError for the population lists, part-C files, stored official records, ROT / CPDT official outputs, this stage's
   out/official, /data, and any `test.txt` / `database.txt`. It then runs the same `bind_training` + `static_training` and writes a
   labelled record by exclusive create: kind "TRAINING-ONLY preflight replay (not an official manifest …)", verdict, the `ran` and
   `deferred_official_dependent` lists, targets, source identity, files and opened paths. It never writes a manifest.

### Test changes (item 3)
- The fixture now writes the two REAL extra shapes. Endpoint: `{checkpoint_role: epoch_checkpoint_slim, excluded: …}`. Final:
  `{dataset, num_codons_per_codebook, num_semantic_parts, random_seed, tag}`. Both were copied from the refit runs' sidecars.
- `test_v1_identity_line_fails_on_the_real_shape_and_v2_passes`. The preserved v1 builder (sha checked 0c06f969) fails on that tree
  at its identity line (`assert sc.get("tag") == tag …`) with `(…/epoch_ckpt/e044, {checkpoint_role…})`, and writes no manifest.
  The v2 builder passes the same tree, then `load` + `static` pass and each target keeps both extras.
- Negatives, each refused AT its own check (`test_build_refuses_at_the_named_check`, plus `test_build_refuses`): wrong final tag,
  seed and dataset; wrong endpoint role; the old invented endpoint shape; final ≠ e044 checkpoint sha. The v1 negatives are kept
  (epoch 43, run_identity seed, args, cells, run dirs, ROT pin / population).
- `test_static_rechecks_sidecar_identity`: a changed or missing `sidecar_extra` fails static.
- Preflight runs in a subprocess, one interpreter each, because audit hooks cannot be removed. Three tests:
  - OK replay: no opened path is official, every official probe is refused after the replay, nothing is created under out/official.
  - Positive control: a binding that would hash an official list is refused DURING the replay, and no record is written.
  - Refusals on five mutated trees: role, final tag, v1 shape, final sha, args.

## Results
| check | result | record |
|---|---|---|
| focused file `tests/test_curt_verify.py` | 187 passed (35 of them sidecar / preflight / build-refusal) | (scratch run) |
| package tests dir (+ unchanged `test_curt_table.py`) | **201 passed, rc 0**, PIN dfea4a5e at run time | `verification/TESTS_CURT_V2_20261203.log` b04571e6 |
| mutants (whole condition disabled, scratch copies via CURT_VERIFY_DIR) | **4/4 detected**: M1 role → 6 tests fail (the role mutant asked for); M2 final identity → 7; M3 hook no-op → 2 (both preflight tests); M4 static re-check → 1 | `verification/MUTANTS_CURT_V2_20261203.json` ba25622f (+ .log, `mk_mutants_v2.py`) |
| import closure re-run | PASS, 102 files, **identical to the 16:00 r2 closure** (PIN = these 102 + 14 package/test files, same 116 paths as v1) | `verification/closure/CURT_CLOSURE_20261203_v2.json` 7d8b5575 |
| PIN v2 | 116 entries; `(cd / && sha256sum --check --strict --quiet PINS_CURT.txt)` rc 0 | `PINS_CURT.txt` dfea4a5e |
| **three-seed offline replay** (real refit runs; `curt_verify.py preflight`, PIN v2 in place) | **TRAINING PREFLIGHT OK**, bad = [], rc 0 (17:18:11–17:18:13). 52 files opened = the 52 files bound; none official, none under /data, no test / database list. Per seed: e044 sha = final sha (s42 cd8038ce, s43 a438b982, s44 f1dfc02c); endpoint extra = slim role; final extra tag / seed / dataset = RFR_s{42,43,44} / MSCOCO; run_identity seed matches; 8 core sources clean (sha = PINS_CURT = PINS_ROT, before launch; none late); PINS_CURT bound at dfea4a5e | `verification/PREFLIGHT_V2_TRAINING_20261203.json` 79af3186 (+ .log 350d755a) |

Not run: no broader repository suite, no GPU smoke, no training, no model forward. No official list, lexicon / caption,
historical official record, reference NPZ or official manifest was opened or hashed.

Deferred to the released manifest only (as recorded in the replay): population lists vs the ROT manifest, part-C files vs the ROT
manifest, stored 11-09 records, ROT / CPDT reference records + CS embedding + control npz, static's population / part-C / reference
checks, and the entry / phase gates.

## v2 released sequence (package doc section 11; only step 0's PIN literal differs)
- step 0 (v2 source-only identity / absence): `cells_ok` present; `sha256sum < PINS_CURT.txt` = **dfea4a5e11c52b7719f51b8a2744dd9228a3535dc7db79e6ccf9b2cd4f51d401**;
  `(cd / && sha256sum --check --strict --quiet PINS_CURT.txt)`; no `out/official_manifest.json`, no `out/official`; runner MAN_SHA `__FILL__`;
  runner sha be1fedc6.
- steps 1-6 unchanged: manifest → static → MAN_SHA substitution only → plan → exclusive PRELAUNCH record (PIN, manifest, final runner
  sha, nvidia-smi) → one `all` on three distinct idle GPUs, outer timeout 21600. Each step needs the previous step's rc 0. No
  overwrite, retry or re-pin after the manifest. On any refusal, stop and report.
