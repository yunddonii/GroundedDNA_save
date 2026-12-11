# ROT official-stage package: CPD + RO seed 42 (prepared 2026-12-03, NOT run)

**Request.** A NEW release for one official-test stage. The CPDT permits are consumed; this package re-uses the reviewed CPDT access
route (remote images, GF scoring) under its own manifest, PIN and runner. Nothing in this package has touched official data: no
official list, label, image, code or result value was read, and no tool was run on the official split. The refit (stageROT/refit,
another agent) is still training (tmux `rotrf_20261203`), so the manifest is a template (section 9).

## 1. Scope and endpoint rule
- Model: CPD + RO = CPD base (`--routing_plan_detach_pool`) + `--free_router_readout per_slot_lowrank --free_router_readout_rank 192`.
  Refit seed 42 on COCO / NUS / Flickr (tags `td1_{coco_V6c1fK64apG0PSLT10W15,nus_V6fK64apG0PS,flickr_V6fK64apG0PS}CPDRORF_N59_s42`),
  full training rows (val 0), stop e059, epoch checkpoints every 5.
- **Reported model = L = e059**, fixed before any test value from `stageRO/score/out/RO_VERDICT_CPDXB.md` (sha a59ea238; binding R2:
  L is a seed-expansion candidate 2/3, P is not). **P** (COCO e044, NUS / Flickr e009) is reported as well. No selection after any test value.
- (B) official retrieval mAP and (C) interpretability on the official split. Both are descriptive; no test, no verdict.

## 2. (B) frozen retrieval definition (same as the recorded CURRENT / CPD official values)
- Codes: raw `base_indices` [N, 15] from the encoder -> **GF 15-nt projection** `stageRA/slot_aware_projection.py`
  (sha a490b42fdae96bdc01636a17ed42927daf7578802fa52715a192a81d4b1e6e16; `gf_batch_project_to_valid`, GC .40-.60, max run 3,
  policy `dp_base_hamming_global_first_v1`; projection failure -> that row set is UNESTABLISHED).
- Population: query = all official query rows (setting1 `test.txt`, order kept), gallery = all official database rows (`database.txt`).
  N: COCO 5,000 / 107,218; NUS 2,100 / 193,734; Flickr 2,000 / 23,000 (gate-checked).
- **mAP@5000**: nucleotide Hamming; each query ranks the database by numpy stable argsort (ties in database order); AP over the top
  5,000 with the CalcTopMap denominator = number of relevant items found in the top 5,000 (AP 0 when none); relevance = label Jaccard > 0;
  mean over ALL queries. Code: `scripts/apply_bio_projection.map_at_r` (fe03d2b3) + `baseline/base_model._ap_at_r` (b468fd92) through
  `stageT/terminal_compare.py` (a628d127), cross-checked against `stageT/score_test_codes_gf.py` (221b1eec) -> `evaluation_siglip2`
  (72b4d24d): |diff| <= 1e-6 (mAP), <= 1e-9 (U/N). This is exactly how CURRENT (11-09) and CPD (CPDT 11-30) were scored.
- Table B holds this one metric only (plus U/N and pair collision). No legacy-raw, tie-aware SR, native-DNA or NDB value enters it.

## 3. Phases (`run_rot_official.sh all "G1 G2 G3"`, once)
Every phase: entry gate (`rot_verify.py entry`: manifest sha + every bound file rehashed) + `PINS_ROT.txt` verify; previous phase's
`<phase>_ok.json` required; exclusive outputs (`out/official` must not exist at start); no retry; first failure exits with its code.

| phase | content | gate / output |
|---|---|---|
| static | `rot_verify.py static` (no official data) | structure 3 x (P, L), args rule re-applied, PCs pass, part-C files bound |
| ctrl (G1, G2) | CURRENT NUS / Flickr s42 e009 re-encoded through the remote path, first 2,100 / 2,000 query and db rows | `ctrl_ok.json`: paths + labels identical, base / codebook rows identical >= .999 (exact counts), report, resolution |
| encode (G1 COCO, G2 NUS, G3 Flickr) | one process per dataset loads P and L and encodes query + db once | `encode_ok.json`: N, [N,15] 0..3, [N,5], unique paths, report runs = [P, L], limit 0, epoch / epsilon resolution = manifest `expect`, **readout wiring** (per_slot_lowrank, rank 192, w_c [4,192,768], w_o [4,768,192], no w_v) per endpoint, every loaded file pinned |
| score (CPU) | `score_test_codes_gf.py` on RO P, L + CURRENT NUS / Flickr stored codes (copied, sha-checked) | `score_ok.json`: all scored, GF policy, no projection failure, CURRENT re-score = 11-09 record (<= 1e-6 / 1e-9) |
| compare (CPU) | `terminal_compare.py`, ours_on = [RO P, RO L], ours_off = CURRENT copies (NUS / Flickr), no baselines | `compare_<ds>.json` |
| interp | embed (G1, COCO captions of all official rows) -> SR x 3 datasets (CPU, parallel) -> CS (COCO, CPU) | `interp_ok.json`: models RO_P, RO_L scored, population kind official with the encode N, CS G3 pass |
| table | `rot_table.py` (contracts first) | `ROT_TABLE_B.{json,md}`, `ROT_TABLE_C.{json,md}` |
| post | PIN re-verify | |

rc: 2 usage, 3 gate / PIN / static, 4 output exists, 6 /home free < 22 GiB, 7 GPU busy, 8 output cap (3 GiB), 20 ctrl, 21 encode,
22 score, 23 compare, 25 embed, 26 SR, 27 CS, 28 interp gate, 24 table. Every child has its own timeout; outer timeout in the launch
command. The runner exits with the failing phase's code.

## 4. Tool diffs (`diffs/`; originals copied to `orig_cpdt/`, CPDT files untouched)
| file (sha8) | basis | change |
|---|---|---|
| remote_test_codes.py 644cbd5d | stageCPDT 15c638bc (diff 54c7add9, +57/-2) | (a) encode_report `wiring` per endpoint; (b) PC2R (validation rows via remote path -> GF -> vs roscore code / sidecar, routing mode recorded); encode loop, ListDS, Loader, PC1 / PC2 unchanged |
| rot_verify.py c2f1181d | cpdt_verify c1d81e8c (31c7b0ed, +195/-44) | targets 3 x (P, L); args rule; builder from refit `cells_ok.json`; CPD reference codes + part-C files bound; `static`, `template`, `wiring_ok`, `interp` gate; ctrl / encode / score conditions kept |
| rot_table.py 334c3963 | cpdt_table 6a3f3974 (5b29fd70, +129/-44) | contracts kept for stored / CPDT records; new `ro` contract ([P, L], seed 42); table B rows per endpoint; separate table C |
| rot_closure.py fd1243e6 | cpdt_closure aec55ad7 (9a0a8e2f) | tool list only |
| run_rot_official.sh 2df7f073 (template, MAN_SHA `__FILL__`) | run_cpdt_official fe288adb (6e5090b4) | static + interp phases, 2 endpoints per dataset, cap, rc 25-28 |
| rot_embed.py 5731c546 | stageCS/cs_embed 516cd0d3 (3be5dab8) | population rows; 0-caption rows kept with n_caps 0; caption vectors stored only for G3 rows |
| rot_interp.py 60a328d8 | new | population wiring, chunked A layer, grouped pair counting, CS; calls the reviewed SR / CS / tcsr functions |
| rot_wiring.py, pc_interp_validation.py, run_rot_mutants.py, bench_scale.py, tests/ (3) | new / adapted | verification only |
Unchanged and pinned: sr_score 9742a530, sr_metrics f2016dcc, sr_axes 044f330c, sr_data a85ff089, sr_text 1d4b7f72, cs_score 9c0776df,
tcsr_table 36860ff6, dense_test_codes c89b7e29, score_test_codes d996ad4a, the core model files (current RO-applied tree, = PINS_ROSCORE).

## 5. (C) frozen definitions (validation definitions; only the population changes)
- **Population**: query = official query rows, gallery = official database rows (as in section 2); annotation table = query rows then
  gallery rows; a query path in the gallery stops the stage. Labels come from setting1 test.txt / database.txt and must equal each code
  file's labels row by row; canonical paths must equal the list order (`sr_score.canon_path`, root /home/yschoi/GroundedDNA/dataset/<DS>).
- **Codes**: the same GF 15-nt codes; slot m codon = nt 3m..3m+2 (slot 0 global).
- **SR A layer** (contract v2 / `sr_score`): per axis, judged = both rows observed (>= 1 element), relevant = judged and >= 1 shared
  element; 15-nt Hamming; tie-aware AP@R (exact expectation over tie orders), R 5,000, denominator min(n relevant judged, 5,000);
  queries with no judged or no relevant item are excluded and counted (`ap_n`); P@10 / P@100 with K' = min(K, n judged); exact chance.
  COCO axes O, O-p (sensitivity), A, L; NUS / Flickr object, scene, ambiguous (report only).
- **Graded**: gain = mean Jaccard over axes observed on both sides (COCO O, A, L; NUS / Flickr object, scene); judged = >= 1 such axis;
  tie-aware nDCG@10 / 100 / 1000, linear gain, log2 discount, exact chance; judged-exclusion rate; observed-axis-count distribution.
- **Own-slot pairs** (COCO slot1/O, slot3/A, slot4/L; NUS / Flickr slot1/object, slot4/scene): equal = same slot codon;
  S = #(share & judged), E = #(equal & judged), J = #judged, TP = #(equal & share & judged); precision = TP/E, E1 = TP/S,
  U1 = (E-TP)/(J-S), lift = precision/(S/J); NA only when the own denominator is 0; exact integer counts (grouped by codon and element
  pattern, never materialising the 5,000 x 107,218 pair matrices), passed through `tcsr_table.pair_metrics`. A higher U1 is not better.
- **Dictionaries / sources** (fit on the declared training side only, frozen 11-25, never refit): `stageSR/lexicon_action.txt` d1ebb7e9
  (90 words), `lexicon_place.txt` 44d9a04c (59 + 9), built from opt_train captions only (build_lexicons.py; PRENOTE_SR.md 26c612e1);
  consensus >= 2 captions (A, L); sr_text tokenisation / plural rule; COCO 80 names from instances_val2014 (alphabetical = setting1
  columns); NUS / Flickr groups from sr_data. Captions: /home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted
  (train dd8c9636, val 7da4cc45; PROVENANCE abf890e4); row -> COCO id by `sr_data.coco_key` (images/<split>/COCO_<split>_<id>.jpg), all
  captions of the image. No learned decoder, no probe; nothing is fitted on any official label or caption.
- **CS** (Stage CS, PREREGISTRATION_CS 614a0f2b): all-mpnet-base-v2 snapshot e8c3b32e (safetensors 78c0197b, asserted), max length 384,
  mean pooling, L2 per caption, m = float64 mean of the caption vectors (stored float32), s(q,g) = m_q . m_g; tie-aware s@10 (primary),
  s@50, s@100; s_rand(q) = mean over the gallery of s(q, .); companion s@10 - s_rand; caption-oracle row as a reference ceiling; gate G3
  (50 sampled pairs, <= 1e-5).
- **Coverage / support / missingness** (reported, fixed now): COCO per side rows with 0 captions, < 5 captions, caption-count histogram,
  rows without O / O-p / A / L / A1 / L1; NUS / Flickr rows without any label / per group; per axis coverage, judged-exclusion rate,
  queries without a judged item, effective n. A row without captions has no A / L elements (unobserved, so unjudged for those axes).
  CS: rows with 0 captions are removed from both sides for every model; > 1 % such rows -> CS "not established". An input whose paths /
  labels / codes do not match the population is **unavailable** (recorded with its reason; no reorder, no replacement); RO_P and RO_L
  must be scored or the phase fails (rc 28).
- **Axis status** (never changed by results): COCO O, A, L valid, O-p sensitivity; NUS object, scene valid, ambiguous report only;
  **Flickr all axes provisional = not established**, never in any primary aggregate. No aggregate across axes or datasets is formed.
- **Rows of table C**: CPD + RO P, L; CPD s42 / s43 / s44 P (CPDT official codes, on /home); CURRENT s42 / s43 / s44 P for NUS / Flickr
  (stored codes on /home); CURRENT COCO **unavailable** (official codes on /data, EIO); baselines **unavailable** (official codes EIO;
  no baseline test interpretability).

## 6. Verification (all on the pinned bytes unless stated)
| check | result | record (sha8) |
|---|---|---|
| focused tests (3 files) | **124 passed**, 6.9 s (basetemp in scratchpad, deleted) | verification/TESTS_ROT_20261203.log 5c7aaaa5 |
| mutants (new wiring) | **18/18 detected**, positive control ok (131 s) | MUTANTS_ROT_20261203.json 99ec7516 |
| (B) PC1 / PC2 / PC2R, CPD + RO validation e059, GPUs 3 / 4 / 5 (idle checked) | **3/3 pass**. PC1: paths / labels same, residual / dense max abs 0, global 2.4e-4 / 4.9e-4 / 4.9e-4. PC2 (log.csv): diff 0 / 0. PC2R: every val and opt_train code row bitwise = roscore code (1000+9000, 1050+9450, 500+4500), legacy mAP@R diff 0, unique diff 0, routing mode `free_router` only | pc/pc_coco 72c3c14d, pc_nus c352a26d, pc_flickr 6da93784 (run 11:31-11:39, remote_test_codes 644cbd5d = PIN) |
| readout wiring, no forward | 6/6 endpoints (P, L x 3): built from args.txt, key sets and shapes equal, w_c / w_o, no w_v; negatives: base ckpt into RO model and RO ckpt into shared model both raise `readout mismatch`; static evidence of caption-free student routing (extraction 108 / 125, model 5123, 6011-6015) | WIRING_CHECK_20261203.json e095f850 |
| (C) SR population wiring vs roscore CPD + RO e059 SR record | **exact** for 3 datasets: every A-layer field, graded, coverage, own-slot blocks, every per-query array (7 / 6 / 6) | pc_interp/pc_sr_validation.json a87c13f5 |
| (C) axes vs sr_axes.build_axes rows | identical matrices and vocabularies, every axis | pc_axes_validation.json d2e01e4d |
| (C) CS vs Stage CS CURRENT s42 / s43 / s44 | abs diff 0 (chunk 256 and 1000), oracle 0, G3 pass | pc_cs_validation.json 6c25b9ec |
| (C) re-embedding (GPU 5) vs stored Stage CS embedding | mean vectors bitwise equal, G3 caption vectors 0, CS diff 0 (29.5 s, 50,029 captions) | pc_embed_validation.json 30acf665 |
| harness can fail | SR fed the base code -> FAIL x 3; CS fed s43 as s42 -> FAIL (2.4e-3) | PC_HARNESS_NEGATIVE_20261203.json 32b42929 |
| import closure | PASS, 8 tool processes, union 102 files (20 main-tree files loaded during expansion, pinned conservatively); failed_inner: accimage (optional), slot_aware_projection by bare name inside pc2r (PC only; the file itself is pinned) | closure/ROT_CLOSURE_20261203.json ec3976a5 |
| PIN | 110 files, verify OK before (11:45:58) and after (11:50:37) the final runs | PINS_ROT.txt 3e7f96f3 |
| runner | `bash -n` ok; `plan` / `all` refuse with rc 3 while MAN_SHA is unfilled; `models` helper resolves 5 / 8 / 8 model pairs on a synthetic manifest | |

**Failures found (fixed, kept visible):** PC comparator crashed on list fields (TypeError) before any record; the first benchmark run
mis-built its sub-table (IndexError; rerun); a test fixture asked s@50 of a 48-item gallery; the interp gate raised KeyError instead of
failing on a missing model (real bug, fixed with a test); mutant run 1: positive control failed (pytest basetemp parent missing);
run 2: 15/18 - three tests did not isolate their condition (row swap also caught by the label check; REFIT constants used by the test
itself; the training-length phrase also present in a row key) -> tests isolated, run 3 and the final run 18/18. Design change before
the PIN: an unmatched reference input is recorded as unavailable instead of stopping every model's SR. The axes control was written to
call `sr_axes.build_axes`, which reads the official path lists for an overlap assertion; this was caught before it ran: the control
replaces that function by an empty set and installs an open() guard (every validation run of rot_interp / rot_embed also installs it).
**Gaps:** the runner was not run end to end (needs official data); phases were exercised by their children on validation / synthetic
data, plus the bash checks above. Mutants cover 18 conditions, not every line.

## 7. Time / GPU / disk (estimates)
- From CPDT 11-30 (same tools): ctrl ~2 min (2 GPUs); encode 44 min for 3 models / dataset -> ~40-45 min for 2 (image decoding
  dominates; PC2R measured 50-67 images/s); score ~15 min; compare ~8 min.
- interp: embedding ~112k images / ~0.56 M captions on 1 GPU ~6 min (Stage CS 50k captions in 29.5 s). SR, synthetic full-size
  benchmark (8 threads): COCO A layer + graded ~3.6 min per model, pairs 4 s; NUS ~2.6 min per model, pairs 0.7 s; peak RSS 3.6 GB ->
  COCO 5 models ~20 min, NUS 8 models ~21 min, in parallel; CS ~20 s per model. Total stage ~2 h; outer timeout 28,800 s.
- GPUs: 3 for ctrl / encode / embed; the refit currently uses GPUs 0-2 -> check with nvidia-smi right before launch (the runner rechecks).
- Disk: ~1.0 GB codes + 0.35 GB embedding + small JSON -> ~1.4 GB; cap 3 GiB; /home floor 22 GiB (now ~32 GB free; the refit writes ~2 GB).

## 8. Interpretation limits (fixed now, printed in the tables)
- Descriptive only; CPD + RO is one seed; CPD / CURRENT three seeds; no test; nothing selected by the tables.
- CURRENT / CPD official values exist only at P. RO L vs them **crosses endpoints and includes a training-length difference**
  (60 epochs vs 45 / 10); it is **not an isolated RO effect**. Only RO P vs CPD P (s42) shares the endpoint. No CPD L refit is added.
  The matched own-base validation comparison (stageRO) stays the intervention evidence.
- NUS / Flickr splits were exposed in development; COCO official split was read for CURRENT (11-05 / 11-09) and CPD (11-30); this is
  the third read. Previously exposed test comparisons are **not a fresh held-out confirmation**.
- Baselines and CURRENT are stored 11-09 records, CPD the stored CPDT record; not re-scored together (CURRENT NUS / Flickr re-scored as control).
- SR = shared-annotation proxy (label overlap / caption-word overlap), **not semantic equivalence**; A is an action-word proxy, not a
  relation test; CS uses an evaluator not trained in our pipeline and can be dominated by object words. SR and CS are reported apart
  from mAP@R. Flickr SR axes are not established.

## 9. Still a template
- `out/official_manifest.json` does not exist (shape: `out/official_manifest.TEMPLATE.json` ebd8d184). `run_rot_official.sh` has
  `MAN_SHA=__FILL__`. Steps after the refit:
  1. stageROT/refit writes a passing `cells_ok.json` (tags above, endpoints e004..e059).
  2. `python -I rot_verify.py manifest out/official_manifest.json <cells_ok.json>` (exclusive). It asserts per dataset: one run dir, a
     passing cell, endpoint args.txt = run args.txt, the **args rule** vs the RO validation run's args.txt (only tag, date,
     save_{result,log,model_state}_path differ, plus val_split_ratio 0.0, selection_mode refit, evaluation False, final_epoch_eval True;
     required readout per_slot_lowrank / 192, teacher_only False, plan detach True, anchors, Gumbel False, siglip_cos, 5 slots, seed 42,
     stop 59, epoch / lr horizon 60, checkpoint every 5, codon_input_mix top1), sidecar expectations at P and L; binds checkpoints, args,
     sidecars, PCs, part-C files, the stored records and the CPD reference codes by sha.
  3. `python -I rot_verify.py static out/official_manifest.json <sha>`; fill MAN_SHA in the runner; report the runner sha.
  4. `run_rot_official.sh plan` (read-only); PIN verify; supervision release.
  5. Launch (once, GPUs checked idle): `GDNA_TMUX_STATE_DIR=<TD>/stageROT/official/tmux bash <TD>/stageT2CT/tmux_local_run.sh
     rot_official_<date> timeout --kill-after=120 28800 bash <TD>/stageROT/official/run_rot_official.sh all "G1 G2 G3"`.

## 10. Open points
1. The builder hashes the bytes (never parses values) of stored official files: CPDT CPD codes and compare JSONs, stageT
   terminal_compare JSONs, CURRENT stored codes (CPDT precedent). If supervision prefers, these can be bound only inside the released stage.
2. Unmatched reference input -> per-model "unavailable" (no reorder). CS coverage threshold 1 %.
3. The args rule follows the CPD refit recipe (evaluation False, final_epoch_eval True), which equals the refit agent's
   `args_diff_rotrf` rule; any other refit args make the builder refuse (package revision, not a waiver).
4. Table C includes CPD s43 / s44 and CURRENT s43 / s44 reference rows (all stored on /home); only s42 is seed-matched to RO.

## 11. Disclosure: what was read
- CPDT: package doc, tools, tests, manifest (structure and file list), PRELAUNCH record, `.status` files, `[cpdt]` timestamp lines of
  the runner log, names and sizes in `stageCPDT/out/official` (no JSON or npz there opened). CPDT PIN re-verified (3 core files now
  differ: the RO application; = PINS_ROSCORE).
- stageRO: RO_VERDICT_CPDXB.md, RO_SCORE_PACKAGE, roscore CPD + RO e059 codes / compat / sidecars / SR score JSON and per-query arrays
  (validation values; some printed). stageSR / stageCS / tcsr tools, PRENOTE_SR (lexicon + S3 parts), eval contract v2 (sections 0-5),
  CS pre-registration, CS_RESULTS_20261202.json (validation), Stage CS embedding.
- Run records: args.txt of the RO validation, CPDXB, CPDRF and CURRENT runs; RO validation sidecars; checkpoints loaded (wiring: no
  forward; PC: training rows); log.csv epoch 59 eval values through PC2.
- stageROT/refit (read only, not modified): gen_rotrf.py header, one command file, args_diff_rotrf.py header + JSON, check_rotrf.py header.
- Data: COCO setting1 train.txt (first line printed once; training rows through sr_data); setting1 directory listings (sizes); caption
  JSONs (training rows kept). test.txt / database.txt were never opened or hashed. Not opened: stageT/out/test_coco_refit_pds_q10.json,
  stageTA/out/quarantine_unread/.
- Written outside stageROT/official: nothing (bytecode caches of my own files deleted; one `rm` of failed benchmark logs by glob was
  blocked by a safety check and redone by explicit names).
