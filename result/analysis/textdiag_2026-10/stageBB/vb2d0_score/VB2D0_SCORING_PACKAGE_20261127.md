# VB2D0 scoring package — SR and D3 at the fixed endpoints (2026-11-27)

**Contract:** `stageBB/d0/VB2D0_SCORING_PRENOTE_20261127.md` (144c1653, accepted before any result). Nothing in this package changes it.

**Status:** nothing has been scored. Owner checks that ran, all read-only:
- byte hashing for the manifests and PINs;
- the two all-entry static identity checks;
- one import trace (a model build with no forward);
- a fake-runner check with stub tools.

**Reviews already applied:** supervision 9947109a (D1 endpoint-only, D2 PIN producer, D3 completion gate, G1V16 binding) and 5ad4dfd0 (weight-decay condition in the completion gate). The first draft is kept in `draft0_preserved/`.

## 1. Inputs (all bound by bytes)

**Cells** (run 18:46:31–19:46:24, rc 0; wrapper post PIN / inputs rc 0). Endpoint checkpoint sha (bytes = runtime sidecar):

| arm | COCO e044 | NUS e009 | Flickr e009 |
|---|---|---|---|
| FZ (11-25) | 7b008039 | 1893ba10 | e2bb1ddf |
| VB2 (11-25) | 34b5bc19 | 4c18af14 | 3ff6a636 |
| VB2D0 (11-27) | 547fa6f7 | 93d761bf | d81ce18b |
| CTRL (CURRENT, SR only) | 27c73d2c | — | — |

**G1V16 evidence** (in the SR PIN at full sha; the PIN builder refuses if either changed):
- `stageBB/out/G1V16_smoke/vb2/g1v16_ok.json` — bd76fdd00f9b8c3a1765f7ee32328ff2745c2a38a8fc29903a8c3e4221833c79
- `stageV8/r7_checks/tmux/g1v16_vb2.status` — 5f38b39f4f8add9ba8c803cd58caf6cc50bfedc594f9fa63dc957c8151c6da17
- Scope: the VB2 Flickr s42 epochs 0–1 smoke was reproduced bit for bit on the current tree. This is not equivalence for COCO / NUS or over the full horizon. Every VB2D0 − VB2 / FZ statement carries this.

## 2. SR (`sr/`; runner adapted from the accepted TCRTSR runner, diff `run_vb2d0_sr_vs_run_tcrtsr.diff`)

**Manifest** `vb2d0_sr_manifest.json` (4aa515cc), 10 entries in run order:
1. `CTRL_coco_s42_e044` first. This is the positive control: its extraction must equal the stored attempt-2 code f44f7eb0 **bitwise**, and its legacy mAP@R must equal .6260096562198882.
2. Then FZ, VB2, VB2D0 for coco (e044), nus (e009), flickr (e009).

**Per-entry sequence:**
1. Identity check.
2. Extraction: the BIOG wrapper + the unchanged `stageSR/sr_codes.py`, CPU, 8 threads, HF offline.
3. `sr_score --compat --expect <reference>`.
4. `vb2d0_sr_check verify` (the gate).

**New gate for the suffix models (`mideval_gate`).** SR has not extracted vision-suffix models before. So each FZ / VB2 / VB2D0 extraction's legacy mAP@R must equal, within 1e-9, the D-a mideval value of the **same epoch checkpoint**. The manifest checks that the mideval file's `result_dir` and epoch are the entry's; the file is pinned. The values:

| | COCO | NUS | Flickr |
|---|---|---|---|
| FZ | .6120486088 | .6907090492 | .7428349415 |
| VB2 | .6149828936 | .6865751944 | .7432349838 |
| VB2D0 | .6325964828 | .6961387200 | .7284166793 |

**The rest of the gate, per entry:** wrapper mode BIOG; device cpu; the same run and epoch dir; checkpoint sha; epoch; `n_query` / `n_gallery` as the entry says (COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500); legacy = compat within 1e-9; every imported source pinned.

**Scoring.** Per dataset, `sr_score` with paired bootstrap for VB2D0 vs VB2 (primary) and VB2D0 vs FZ (secondary): 6 scorings.

**Table** `VB2D0_SR_TABLE.md` (`vb2d0_sr_table.py`; the interval and integer-count helpers are the accepted `stageSR/tcsr/tcsr_table.py`, imported unchanged). Its rows:
- A-layer AP per axis: COCO O, O-p (sensitivity), A, L; NUS / Flickr object, scene.
- Own-slot AP: COCO slot1/O, slot3/A, slot4/L; NUS / Flickr slot1/object, slot4/scene.
- Own-slot E1 / precision / lift and U1 as point values with supports.
- Coverage per axis.
- Flickr is marked PROVISIONAL and excluded from every reading.
- The G1V16 scope sentence is printed in the table.

**PIN** `PINS_VB2D0_SR.txt` (0c70f1e4, 302 entries; JSON a4587ab6):
- 99 sources = the TCRTSR import allowlist ∪ every `.py` of `PINS_BB_VTB2` (incl. `dna_utils/clip_suffix_identity.py`); none changed.
- 195 data = the SR population / caption / label files, the `_pfx10` caches and snapshot identity files, every entry's checkpoint / runtime / args / config, the CTRL code + sidecar, the 9 mideval references, the G1V16 evidence, and the manifest.
- 8 own files.

**Owner checks (read-only).**
- **Static identity, all entries** (`static_real_20261127.log`): 10 / 10 ok (file = runtime sidecar = manifest = PIN; references pinned; outputs absent).
- **Import trace** (`owner_preflight_trace_VB2D0_flickr_20261127.json`; script `owner_preflight_trace_imports.py`):
  - What it ran: under the real BIOG wrapper, the extraction's own setup for `VB2D0_flickr` — imports, model build with the suffix module, checkpoint load, dataset on the `_pfx10` cache, one dataset item — with **no forward**.
  - Result: 31 imported sources, 0 not pinned, 0 hash differences; n_query 500 / n_gallery 4500.
  - The wrapper exited 3 = "never saw a deployment forward", which is the intended proof that no forward ran.
  - Limit: imports that happen only inside the forward are not traced before clearance.
- **Fake runner** (`tests/fake_runner_check.sh`, log `tests/fake_runner_20261127.log`): 39 / 39.
  - Normal: 10 extractions, CTRL first, 10 verify records, 6 scorings, the table.
  - Refusals: pins 3 / manifest sha 2 / output exists 4 / static 5 / entry 5, each with 0 extractions.
  - Stops: extraction 10, compat 11 and verify 12 stop after 1 extraction with 0 scorings; scoring 13 stops at the first scoring; table 14; a pin changed during the run gives 12.
  - The REAL checker stops a stale record in the last or the first entry with 0 extractions.
  - Positive control: three mutated runners (no static, verify not gating, no post pins) each make it FAIL.

**Budget.** CPU only, 8 threads. Expected 45–75 min:
- 10 extractions at about 3–6 min each (the D-a mideval scorer on the same checkpoints took under 8 min at 4 threads);
- 6 scorings at about 1–2 min each.

Hard limits: 7200 s per extraction (Flickr 3600), 1800 s compat, 2400 s per scoring; output cap 600 MiB. The run stops at the first failure, with no retry and no overwrite.

## 3. D3 (`d3/`; the accepted tool unchanged)

**Wrapper** `vb2d0_d3.py` (6d58e880) loads `stageSR/diag3/d3/d3_shift.py` (886af97b, sha-checked) and registers one arm: VB2D0 = the VB2 expectations (vision suffix on, blocks 10,11 trained, text suffix off; vision part). The definitions (rel, radial, orth_rel; all-tensor and matrices-only aggregates), the FZ negative control, the block-swap control, and the byte check of every checkpoint are `d3_shift.run` itself.

**Manifest** `vb2d0_d3_manifest.json` (b1520174): exactly the 9 fixed endpoints (FZ / VB2 / VB2D0 × Flickr e009, NUS e009, COCO e044), FZ first. No other epoch is listed, read or hashed.

**Gates after the run** (`REPRODUCTION_GATE.json`; rc 0 only if both hold):
- **Reproduction:** the 3 VB2 endpoint rows equal the same 3 rows of the stored accepted D3 result (`out_d3_s42/D3_shift.json`, d697e5e0 fixed in the runner): the same checkpoint sha, and every per-tensor value and aggregate within relative 1e-12 (exactness reported).
- **Completion:**
  - exactly the 9 (arm, dataset, epoch) keys, no duplicate or extra;
  - the FZ control on its 3 endpoints, all exactly zero;
  - the reproduction passed;
  - the 3 VB2D0 rows present and finite;
  - every VB2D0 row's args `weight_decay` parses as a finite 0.0 and every VB2 row's as 0.06.

**PIN** `PINS_VB2D0_D3.txt` (a3bd5e28, 67 entries): the 31 entries of the accepted `PINS_D3` (tool, identity module, snapshot files; unchanged), the stored D3 result, the manifest, the 9 rows' checkpoint / runtime / args, and this stage's files. The builder checks its row producer's exit status and requires 27 row paths (synthetic test 15 / 15, including the draft's defect reproduced).

**Owner static check** (`static_real_20261127.log`, read-only, with the pinned tool's own functions): 9 / 9.
- sidecar / args / cache consistent;
- checkpoint bytes = record;
- arm flags ok;
- weight_decay 0.06 for FZ / VB2 and 0.0 for VB2D0.

**Budget.** CPU, 8 threads, `ulimit -v` 32 GiB (as the accepted run). Expected under 1 min (the accepted run did 39 rows in 26 s). Timeout 3600 s; output cap 50 MiB.

## 4. Tests

- **SR tests:** 22 passed. They cover run folders of the 3 datasets; the mideval gate and 7 gate refusals; an unknown reference kind; static pin of the mideval file; schema; the manifest's mideval binding; the table on the REAL scorer output format for all 3 datasets (renamed copies of stored attempt-2 scorings); table refusals; runner wiring.
- **D3 tests:** 33 passed. They cover the arm rule; a tool sha refusal; the real `check_arm_args`; the 3-row reproduction (pass, last-bit tolerance reported inexact, real difference, missing / extra row, another checkpoint); the completion gate (VB2D0 missing, duplicate, extra epoch / dataset, FZ control, failed reproduction, non-finite, weight decay 8 + 3 cases); a manifest that never reads a non-endpoint checkpoint and refuses changed endpoint bytes; the PIN builder shell test.
- **Mutation:** run 4, 32 / 32 (`mutants_vb2d0_score_run4.json` 53f1d0cd): each caught by a named test, 0 broken. Runs 1–3 are kept (run 2 missed D15 / D16; tests added).

## 5. Reading (unchanged from the pre-note)

- Single seed, descriptive. No adoption gate. The D-a / D-b 0/3 verdicts and every earlier failed gate stand.
- Shared meaning (E1 / precision / lift) and unshared collisions (U1) are read separately. No composite, no average over axes.
- Flickr is provisional.
- D3: Adam with coupled L2. A parameter shift is not a function change. If the shrink remains without decay, it is not explained by the decay alone. If it disappears, only that association is recorded.
- No other arm, seed, epoch or refit follows.

## 6. Request

Technical clearance for ONE run each (independent; D3 first is suggested because it takes about a minute):

```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh vb2d0_d3_20261127 \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/d3/run_vb2d0_d3.sh

GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh vb2d0_sr_20261127 \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/sr/run_vb2d0_sr.sh
```

**Outputs:** `d3/out_d3/{D3_shift.json, D3_TABLE.md, REPRODUCTION_GATE.json}`; `sr/out/{codes, verify, score, VB2D0_SR_TABLE.md, VB2D0_SR_TABLE.json}`.

## Fixed files

| file | sha256 (first 8) |
|---|---|
| `sr/PINS_VB2D0_SR.txt` (302) / `.json` | 0c70f1e4 / a4587ab6 |
| `sr/vb2d0_sr_manifest.json` / `.py` | 4aa515cc / 839be086 |
| `sr/vb2d0_sr_check.py` / `vb2d0_sr_table.py` | b7a69f71 / bd3c5e32 |
| `sr/run_vb2d0_sr.sh` / `make_vb2d0_sr_pins.py` | 4304a895 / 6162f58d |
| `sr/tests/test_vb2d0_sr.py` / `tests/fake_runner_check.sh` | c33ed66e / e50dffaf |
| `d3/PINS_VB2D0_D3.txt` (67) | a3bd5e28 |
| `d3/vb2d0_d3_manifest.json` / `.py` | b1520174 / 8d0517cc |
| `d3/vb2d0_d3.py` / `run_vb2d0_d3.sh` | 6d58e880 / f70b6350 |
| `d3/make_vb2d0_d3_pins.sh` / `tests/test_vb2d0_d3.py` / `tests/test_make_d3_pins.sh` | 36bb017e / e3a9f3d8 / b6439e47 |
