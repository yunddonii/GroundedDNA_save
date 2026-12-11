# ROT official-stage package: CPD + RO seed 42 (2026-12-03; post-review amendment 12:0x KST; NOT run)

**Status.** Supervision gave a conditional release, effective after the source-only post-review fixes (section 12) and the refit's
terminal success. This is a NEW package and release; the CPDT permits are consumed. It re-uses the reviewed CPDT access route
(remote images, GF scoring) under its own manifest, PIN and runner. No official list, label, image, code or result has been opened,
read or hashed for this package, and no tool has run on the official split. The refit (stageROT/refit, another agent; tmux
`rotrf_20261203`) is still training, so the manifest does not exist yet (section 9).

**Access boundary.** Building the manifest hashes the bytes of official artefacts (the six setting1 population lists, stored CPDT / stageT
official codes and comparison records), and `entry`, `static`, `plan` and every phase gate re-hash them. No value is parsed, but this
IS official access. Order: source-only amendment -> synthetic fixtures -> PIN freeze (done, before any manifest). After the refit ends,
the released sequence is: manifest binding -> static -> MAN_SHA substitution -> plan -> one `all` launch (section 9). None of these is
preparation.

## 1. Scope and endpoint rule
- Model: CPD + RO = CPD base (`--routing_plan_detach_pool`) + `--free_router_readout per_slot_lowrank --free_router_readout_rank 192`.
  Refit seed 42 on COCO / NUS / Flickr (tags `td1_{coco_V6c1fK64apG0PSLT10W15,nus_V6fK64apG0PS,flickr_V6fK64apG0PS}CPDRORF_N59_s42`),
  full training rows (val 0), stop e059, epoch checkpoints every 5.
- **Reported model = L = e059**, fixed before any test value from `stageRO/score/out/RO_VERDICT_CPDXB.md` (sha a59ea238; binding R2:
  L is a seed-expansion candidate 2/3, P is not). **P** (COCO e044, NUS / Flickr e009) is reported separately. P and L are two
  checkpoints of the SAME seed-42 refit: never averaged, never treated as seeds. No selection after any test value; no adoption.
- (B) official retrieval mAP and (C) interpretability on the official split. Both are descriptive; no test, no verdict.

## 2. (B) frozen retrieval definition (same as the recorded CURRENT / CPD official values)
- Codes: raw `base_indices` [N, 15] -> **GF 15-nt projection** `stageRA/slot_aware_projection.py`
  (sha a490b42fdae96bdc01636a17ed42927daf7578802fa52715a192a81d4b1e6e16; `gf_batch_project_to_valid`, GC .40-.60, max run 3,
  policy `dp_base_hamming_global_first_v1`; a projection failure makes that code set UNESTABLISHED).
- Population: query = all official query rows, gallery = all official database rows, list order kept; the six lists are bound by sha
  (section 5). N: COCO 5,000 / 107,218; NUS 2,100 / 193,734; Flickr 2,000 / 23,000 (gate-checked).
- **mAP@5000**: nucleotide Hamming; each query ranks the database by numpy stable argsort (ties in database order); AP over the top
  5,000 with the CalcTopMap denominator = number of relevant items found in the top 5,000 (AP 0 when none); relevance = label Jaccard > 0;
  mean over ALL queries. Code: `scripts/apply_bio_projection.map_at_r` (fe03d2b3) + `baseline/base_model._ap_at_r` (b468fd92) via
  `stageT/terminal_compare.py` (a628d127), cross-checked with `stageT/score_test_codes_gf.py` (221b1eec) -> `evaluation_siglip2`
  (72b4d24d): |diff| <= 1e-6 (mAP), <= 1e-9 (U/N). This is how CURRENT (11-09) and CPD (CPDT 11-30) were scored.
- Table B holds this one metric only (plus U/N and pair collision). No legacy-raw, tie-aware SR, native-DNA or NDB value enters it.
  Differences are absolute: +0.01 = +1 percentage point (pp), not +1 %.

## 3. Phases (`run_rot_official.sh all "G1 G2 G3"`, once, released sequence)
Every phase: entry gate (`rot_verify.py entry`: manifest sha + every bound file rehashed, official artefacts included) + `PINS_ROT.txt`
verify; previous phase's `<phase>_ok.json` required; exclusive outputs (`out/official` must not exist at start); no retry; the first
failure exits with its code.

| phase | content | gate / output |
|---|---|---|
| static | `rot_verify.py static` (rehashes official lists / stored files) | structure 3 x (P, L), args rule re-applied, PCs pass, part-C files bound, **exactly the six population lists with matching sha, each endpoint resolving them** |
| ctrl (G1, G2) | CURRENT NUS / Flickr s42 e009 re-encoded through the remote path, first 2,100 / 2,000 query and db rows | `ctrl_ok.json`: paths + labels identical, base / codebook rows identical >= .999 (exact counts), report, resolution |
| encode (G1 COCO, G2 NUS, G3 Flickr) | one process per dataset loads P and L and encodes query + db once | `encode_ok.json`: N, [N,15] 0..3, [N,5], unique paths, report runs = [P, L], limit 0, epoch / epsilon resolution = manifest `expect`, readout wiring (per_slot_lowrank, rank 192, w_c [4,192,768], w_o [4,768,192], no w_v), every loaded file pinned |
| score (CPU) | `score_test_codes_gf.py` on RO P, L + CURRENT NUS / Flickr stored codes (copied, sha-checked) | `score_ok.json`: all scored, GF policy, no projection failure, CURRENT re-score = 11-09 record (<= 1e-6 / 1e-9) |
| compare (CPU) | `terminal_compare.py`, ours_on = [RO P, RO L], ours_off = CURRENT copies (NUS / Flickr), no baselines | `compare_<ds>.json` |
| interp | embed (G1, COCO captions of all official rows) -> SR x 3 (CPU, parallel) -> CS (COCO, CPU) | `interp_ok.json`: RO_P, RO_L scored, population kind official with the encode N, CS G3 pass |
| table | `rot_table.py` (contracts first) | `ROT_TABLE_B.{json,md}`, `ROT_TABLE_C.{json,md}` |
| post | PIN re-verify | |

rc: 2 usage, 3 gate / PIN / static (also an unfilled MAN_SHA), 4 output exists, 6 /home free < 22 GiB, 7 GPU busy, 8 output cap
(3 GiB), 20 ctrl, 21 encode, 22 score, 23 compare, 25 embed, 26 SR, 27 CS, 28 interp gate, 24 table. Every child has its own timeout;
outer timeout in the launch command. The runner exits with the failing phase's code.

## 4. Tool diffs (`diffs/`; originals in `orig_cpdt/`, CPDT files untouched)
| file (sha8) | basis | change |
|---|---|---|
| remote_test_codes.py 644cbd5d | stageCPDT 15c638bc (54c7add9, +57/-2) | (a) encode_report `wiring` per endpoint; (b) PC2R; encode loop, ListDS, Loader, PC1 / PC2 unchanged |
| rot_verify.py c569b8dc | cpdt_verify c1d81e8c (31c7b0ed) + post-review (03cfe241, +53/-11) | targets 3 x (P, L); args rule; builder from refit `cells_ok.json`; CPD reference codes, part-C files and the six population lists bound; `static` (requires exactly the six lists), `template`, `wiring_ok`, `interp` gate; ctrl / encode / score conditions kept |
| rot_table.py f993066e | cpdt_table 6a3f3974 (5b29fd70) + post-review (242da3bf, +19/-7) | contracts kept for stored / CPDT records; `ro` contract ([P, L], seed 42); table B rows per endpoint with pp differences; separate table C; CS exclusions per side |
| run_rot_official.sh 3f2f0cc6 (MAN_SHA `__FILL__`) | run_cpdt_official fe288adb (6e5090b4) + post-review comments only (6e0d8c65) | static + interp phases, 2 endpoints per dataset, cap, rc 25-28 |
| rot_closure.py fd1243e6 | cpdt_closure aec55ad7 (9a0a8e2f) | tool list only |
| rot_embed.py 5731c546 | stageCS/cs_embed 516cd0d3 (3be5dab8) | population rows; 0-caption rows kept with n_caps 0; caption vectors only for G3 rows |
| rot_interp.py 60a328d8 | new | population wiring, chunked A layer, grouped pair counting, CS; calls the reviewed SR / CS / tcsr functions |
| rot_wiring.py, pc_interp_validation.py, run_rot_mutants.py, bench_scale.py, tests/ (3) | new / adapted | verification only |
Unchanged and pinned: sr_score 9742a530, sr_metrics f2016dcc, sr_axes 044f330c, sr_data a85ff089, sr_text 1d4b7f72, cs_score 9c0776df,
tcsr_table 36860ff6, dense_test_codes c89b7e29, score_test_codes d996ad4a, the core model files (current RO-applied tree, = PINS_ROSCORE).

## 5. (C) frozen definitions (validation definitions; only the population changes)
- **Population (frozen, post-review 1)**: the six lists the encoder (`dataloaders.ImgRtvDataset`: `<dataset_dir>/<dataset>/setting1/
  {test,database}.txt`, dataset_dir `/home/yschoi/GroundedDNA/dataset` in every bound args.txt) and rot_interp (`sr_data.SETTING1`) open:
  `/home/yschoi/GroundedDNA/dataset/{MSCOCO,NUSWIDE,Flickr25k}/setting1/{test,database}.txt`. The manifest binds them by sha
  (`population_lists` + `files`); `static` refuses a missing or extra list, a sha mismatch or an endpoint whose args resolve another list.
  Query = test.txt rows, gallery = database.txt rows, list order; annotation table = query rows then gallery rows; a query path in the
  gallery stops the stage. Labels come from these lists and must equal each code file's labels row by row; canonical paths must equal
  the list order (`sr_score.canon_path`, root /home/yschoi/GroundedDNA/dataset/<DS>).
- **Codes**: the same GF 15-nt codes; slot m codon = nt 3m..3m+2 (slot 0 global).
- **SR A layer** (contract v2 / `sr_score`): per axis, judged = both rows observed (>= 1 element), relevant = judged and >= 1 shared
  element; 15-nt Hamming; tie-aware AP@R (exact expectation over tie orders), R 5,000, denominator min(n relevant judged, 5,000);
  queries with no judged or no relevant item are excluded and counted (`ap_n`); P@10 / P@100 with K' = min(K, n judged); exact chance.
  COCO axes O, O-p (sensitivity), A, L; NUS / Flickr object, scene, ambiguous (report only).
- **Graded**: gain = mean Jaccard over axes observed on both sides (COCO O, A, L; NUS / Flickr object, scene); judged = >= 1 such axis;
  tie-aware nDCG@10 / 100 / 1000, linear gain, log2 discount, exact chance; judged-exclusion rate; observed-axis-count distribution.
- **Own-slot pairs** (COCO slot1/O, slot3/A, slot4/L; NUS / Flickr slot1/object, slot4/scene): equal = same slot codon;
  S = #(share & judged), E = #(equal & judged), J = #judged, TP = #(equal & share & judged); precision = TP/E, E1 = TP/S,
  U1 = (E-TP)/(J-S), lift = precision/(S/J); NA only when the own denominator is 0; exact integer counts grouped by codon and element
  pattern (the pair matrices are never materialised), passed through `tcsr_table.pair_metrics`. A higher U1 is not better.
- **Dictionaries / sources** (fit on the declared training side only, frozen 11-25, never refit): `stageSR/lexicon_action.txt` d1ebb7e9
  (90 words), `lexicon_place.txt` 44d9a04c (59 + 9), built from opt_train captions only (build_lexicons.py; PRENOTE_SR.md 26c612e1);
  consensus >= 2 captions (A, L); sr_text tokenisation / plural rule; COCO 80 names from instances_val2014 (alphabetical = setting1
  columns); NUS / Flickr groups from sr_data. Captions: /home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted
  (train dd8c9636, val 7da4cc45; PROVENANCE abf890e4); row -> COCO id by `sr_data.coco_key`, all captions of the image. No learned
  decoder, no probe; nothing is fitted on any official label or caption; evaluation labels and captions are used only inside the
  released stage.
- **CS** (Stage CS, PREREGISTRATION_CS 614a0f2b): all-mpnet-base-v2 snapshot e8c3b32e (safetensors 78c0197b, asserted), max length 384,
  mean pooling, L2 per caption, m = float64 mean of the caption vectors (stored float32), s(q,g) = m_q . m_g; tie-aware s@10 (primary),
  s@50, s@100; s_rand(q) = mean over the gallery of s(q, .); companion s@10 - s_rand; caption-oracle row as a reference ceiling; G3
  (50 sampled pairs, <= 1e-5).
- **Coverage / support / missingness** (reported, fixed now): COCO per side rows with 0 captions, < 5 captions, caption-count histogram,
  rows without O / O-p / A / L / A1 / L1; NUS / Flickr rows without any label / per group; per axis coverage, judged-exclusion rate,
  queries without a judged item, effective n. A row without captions has no A / L elements (unobserved, so unjudged for those axes).
  CS: rows with 0 captions are removed from both sides for every model. The 1 % "not established" threshold uses query + gallery rows
  combined as its denominator; query and gallery exclusion counts and rates are reported separately. CS covers caption-covered rows only
  and does not establish >= 99 % query coverage. An input whose paths / labels / codes do not match the population is **unavailable**
  (recorded with its reason; no reorder, no replacement); RO_P and RO_L must be scored or the phase fails (rc 28).
- **Axis status** (never changed by results): COCO O, A, L valid, O-p sensitivity; NUS object, scene valid, ambiguous report only;
  **Flickr all axes provisional = not established**, never in any primary aggregate. No aggregate across axes or datasets is formed.
- **Rows of table C**: CPD + RO P, L; CPD s42 / s43 / s44 P (CPDT official codes, on /home); CURRENT s42 / s43 / s44 P for NUS / Flickr
  (stored codes on /home); CURRENT COCO **unavailable** (official codes on /data, EIO); baselines **unavailable** (official codes EIO).

## 6. Verification
Before review (v1 bytes; rot_interp, rot_embed, remote_test_codes, rot_wiring, pc_interp_validation unchanged since):
| check | result | record (sha8) |
|---|---|---|
| focused tests (3 files) | 124 passed | verification/TESTS_ROT_20261203.log 5c7aaaa5 |
| mutants (new wiring) | 18/18 detected, positive control ok | MUTANTS_ROT_20261203.json 99ec7516 |
| (B) PC1 / PC2 / PC2R, CPD + RO validation e059, GPUs 3 / 4 / 5 (idle checked) | 3/3 pass; PC2R: every val and opt_train code row bitwise = roscore code, legacy mAP@R diff 0, unique diff 0, routing `free_router` only | pc/pc_coco 72c3c14d, pc_nus c352a26d, pc_flickr 6da93784 |
| readout wiring, no forward | 6/6 endpoints; both swapped-checkpoint negatives raise `readout mismatch` | WIRING_CHECK_20261203.json e095f850 |
| (C) SR / axes / CS / re-embedding on the validation population | exact (every field, every per-query array; embedding bitwise) | pc_interp/*: a87c13f5, d2e01e4d, 6c25b9ec, 30acf665 |
| harness can fail | SR fed the base code -> FAIL x 3; CS s43 as s42 -> FAIL | PC_HARNESS_NEGATIVE_20261203.json 32b42929 |
| import closure | PASS, union 102 files (unchanged by the amendment: no import changed) | closure/ROT_CLOSURE_20261203.json ec3976a5 |

After review (post-review sources, PIN v2):
| check | result | record |
|---|---|---|
| focused tests on the changed parts (test_rot_verify.py, test_rot_table.py; fake manifest tree and FAKE list files in tmp; the real lists are never opened) | **100 passed** (1.3 s); includes: complete membership passes; omitted list refused; extra list refused; `population_lists` altered refused; sha mismatch refused; endpoint resolving another list refused; edited fake list rejected by load and by static's rehash; template lists the six exact paths with `__FILL__`; reporting-contract phrases; CS per-side rates | verification/TESTS_ROT_POSTREVIEW_20261203.log f60823b4 |
| runner | `bash -n` ok; `plan` refuses (rc 3, MAN_SHA unfilled); non-comment lines unchanged | |
| PIN v2 | 110 files, same paths as v1; exactly rot_verify.py, rot_table.py and the two test files changed; `sha256sum --check --strict` OK before and after the tests; run_rot_official.sh not in it | PINS_ROT.txt 26b75117 (v1 kept: PINS_ROT_v1_3e7f96f3_superseded_postreview.txt) |
No new full suite and no new mutant campaign (as instructed); the v1 mutants do not cover the post-review lines.

**Failures found earlier (fixed):** PC comparator TypeError on lists; benchmark sub-table IndexError; a fixture asking s@50 of a 48-item
gallery; interp gate KeyError on a missing model (real bug); mutant run 1 positive control failed (basetemp parent), run 2 15/18 (three
non-isolating tests). The axes control was first written to call `sr_axes.build_axes`, which reads the official path lists; caught
before it ran and replaced (every validation run installs an open() guard on test.txt / database.txt). **Gaps:** the runner was not run
end to end (needs official data); the mutants cover 18 v1 conditions, not every line.

## 7. Time / GPU / disk (estimates)
- From CPDT 11-30 (same tools): ctrl ~2 min (2 GPUs); encode 44 min for 3 models / dataset -> ~40-45 min for 2; score ~15 min; compare ~8 min.
- interp: embedding ~112k images / ~0.56 M captions on 1 GPU ~6 min. SR (synthetic full-size benchmark, 8 threads): COCO ~3.6 min per
  model, NUS ~2.6 min, pairs seconds, peak RSS 3.6 GB -> ~20 min per dataset in parallel; CS ~20 s per model. Total ~2 h; outer
  timeout 28,800 s.
- GPUs: 3 for ctrl / encode / embed; the refit uses GPUs 0-2 now -> nvidia-smi right before launch (the runner rechecks).
- Disk: ~1.4 GB; cap 3 GiB; /home floor 22 GiB (now ~32 GB free).

## 8. Interpretation limits and reporting contract (fixed now; printed in the table captions)
- Descriptive only; CPD + RO is one seed (42); CPD / CURRENT three seeds; no test; nothing selected; no adoption.
- L = e059 is the reported model; P is reported separately; both are checkpoints of the same seed-42 refit and are never averaged as if
  they were seeds. The seed 43 / 44 reference rows are descriptive; seed-42-matched differences are shown separately.
- CURRENT / CPD official values exist only at P. RO L vs them **crosses endpoints and includes a training-length difference**
  (60 epochs vs 45 / 10); it is **not an isolated RO effect**. Only RO P vs CPD P (s42) shares the endpoint. No CPD L refit is added.
  The matched own-base validation comparison (stageRO) stays the intervention evidence.
- Absolute differences: +0.01 = +1 percentage point, not +1 %.
- Historical exposure: NUS / Flickr splits were exposed in development; COCO official split was read for CURRENT (11-05 / 11-09) and
  CPD (11-30); this is the third read. Previously exposed test comparisons are **not a fresh held-out confirmation**.
- Baselines and CURRENT are stored 11-09 records, CPD the stored CPDT record; not re-scored together (CURRENT NUS / Flickr re-scored as control).
- Part C measures how the codes associate with annotation / caption semantics; it does **not** show direct natural-language decoding,
  role binding or causal faithfulness. SR relevance is label / caption-word overlap, **not semantic equivalence**; A is an action-word
  proxy, not a relation test; CS uses an evaluator not trained in our pipeline and can be dominated by object words. Flickr SR axes are
  not established. CURRENT COCO and baseline interpretability are unavailable.
- CS covers caption-covered rows only; its 1 % threshold uses query + gallery combined; it does not establish >= 99 % query coverage.

## 9. Released sequence (after the refit's passing cells_ok.json; run by the coordinator; every step is official access)
```
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; O=$TD/stageROT/official; PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
CELLS=<cells_ok.json written by stageROT/refit/check_rotrf.py cells>       # confirm the path with the refit agent
cd /home/yschoi/gdna_textdiag
# 0. identity before binding (source PIN frozen before any manifest)
[ "$(sha256sum < $O/PINS_ROT.txt | cut -d' ' -f1)" = 26b75117d384f01d161e263688357b7f5283b580468a3ddc92ae1119a3aef4e3 ] && (cd / && sha256sum --check --strict --quiet $O/PINS_ROT.txt) && [ ! -e $O/out/official_manifest.json ] && [ ! -e $O/out/official ] && echo identity OK
# 1. manifest binding (hashes the six lists, stored official codes / records, checkpoints, PIN)
timeout 3600 env -u PYTHONPATH $PY -I $O/rot_verify.py manifest $O/out/official_manifest.json "$CELLS"
MS=$(sha256sum < $O/out/official_manifest.json | cut -d' ' -f1); echo "manifest $MS"
# 2. static
timeout 3600 env -u PYTHONPATH $PY -I $O/rot_verify.py static $O/out/official_manifest.json $MS
# 3. MAN_SHA substitution (the runner then binds the manifest; record the runner sha in the prelaunch record)
sed -i "s/^MAN_SHA=__FILL__ /MAN_SHA=$MS /" $O/run_rot_official.sh && grep -c "^MAN_SHA=$MS " $O/run_rot_official.sh && bash -n $O/run_rot_official.sh && sha256sum $O/run_rot_official.sh
# 4. plan (no child; re-hashes the manifest files)
timeout 3600 bash $O/run_rot_official.sh plan
# 5. one launch, three idle GPUs (check first; the runner rechecks)
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader
GDNA_TMUX_STATE_DIR=$O/tmux bash $TD/stageT2CT/tmux_local_run.sh rot_official_$(date +%Y%m%d) timeout --kill-after=120 28800 bash $O/run_rot_official.sh all "G1 G2 G3"
```
Any refusal stops the sequence (no retry, no edit of a bound file). The manifest builder asserts per dataset: one run dir, a passing
cell, endpoint args.txt = run args.txt, the args rule vs the RO validation run (only tag, date, save_{result,log,model_state}_path
differ, plus val_split_ratio 0.0, selection_mode refit, evaluation False, final_epoch_eval True; readout per_slot_lowrank / 192,
teacher_only False, plan detach True, anchors, Gumbel False, siglip_cos, 5 slots, seed 42, stop 59, epoch / lr horizon 60, checkpoint
every 5, codon_input_mix top1) and the sidecar expectations at P and L. Template of the shape: `out/official_manifest.TEMPLATE.json`
(887f5338). **Identity chain (acyclic):** PINS_ROT.txt (sources; frozen now; runner excluded) <- manifest (binds the PIN sha) <- runner
(binds MAN_SHA) <- prelaunch record (binds the final runner sha). No repin after the manifest is built.

## 10. Open points
1. Unmatched reference input -> per-model "unavailable" (no reorder). CS threshold 1 % (query + gallery denominator).
2. The args rule follows the CPD refit recipe (= the refit agent's `args_diff_rotrf` rule); any other refit args make the builder
   refuse (package revision, not a waiver).
3. Table C includes CPD s43 / s44 and CURRENT s43 / s44 reference rows; only s42 is seed-matched to RO.

## 11. Disclosure: what was read
- CPDT: package doc, tools, tests, manifest (structure and file list), PRELAUNCH record, `.status` files, `[cpdt]` timestamp lines of
  the runner log, names and sizes in `stageCPDT/out/official` (no JSON or npz there opened). CPDT PIN re-verified (3 core files differ:
  the RO application; = PINS_ROSCORE).
- stageRO: RO_VERDICT_CPDXB.md, RO_SCORE_PACKAGE, roscore CPD + RO e059 codes / compat / sidecars / SR score JSON and per-query arrays
  (validation values; some printed). stageSR / stageCS / tcsr tools, PRENOTE_SR (lexicon + S3 parts), eval contract v2 (sections 0-5),
  CS pre-registration, CS_RESULTS_20261202.json (validation), Stage CS embedding.
- Run records: args.txt of the RO validation, CPDXB, CPDRF and CURRENT runs; RO validation sidecars; checkpoints loaded (wiring: no
  forward; PC: training rows); log.csv epoch 59 eval values through PC2.
- stageROT/refit (read only, not modified): gen_rotrf.py header, one command file, args_diff_rotrf.py header + JSON, check_rotrf.py header.
- Data: COCO setting1 train.txt (first line printed once; training rows through sr_data); setting1 directory listings (sizes) and
  `readlink -f` of the dataset / setting1 directories (post-review, to state the exact list paths; no list opened); caption JSONs
  (training rows kept). test.txt / database.txt were never opened or hashed. Not opened: stageT/out/test_coco_refit_pds_q10.json,
  stageTA/out/quarantine_unread/.
- Written outside stageROT/official: nothing (own bytecode caches deleted).

## 12. Post-review amendment record (2026-12-03, source-only; after the conditional release)
- Preserved before editing: `verification/submitted_67195461/` (package doc 67195461, PINS_ROT 3e7f96f3, template ebd8d184,
  rot_verify c2f1181d, rot_table 334c3963, run_rot_official 2df7f073, the two test files) with `SHA256SUMS` (a21e52ad).
- 1 Population frozen: rot_verify `POP_LISTS` / `pop_lists`, builder binds the six lists, template lists them (`__FILL__`), static
  requires exactly them (`population_bad`). Populations, rows, metrics, endpoints and dictionaries unchanged.
- 2 Access boundary corrected in this doc, rot_verify's docstring and the runner comments (no behaviour change in the runner).
- 3 Identity chain kept: runner outside the PIN; PIN v2 frozen now, before any manifest.
- 4 Reporting contract in this doc and the table captions (rot_table LIMITS_B / LIMITS_C; pp formatting; CS per-side rates).
- Diffs: `diffs/postreview_rot_verify.py.diff` 03cfe241, `postreview_rot_table.py.diff` 242da3bf, `postreview_run_rot_official.sh.diff`
  6e0d8c65, `postreview_test_rot_verify.py.diff` 85229f62, `postreview_test_rot_table.py.diff` 99bf8fe5,
  `postreview_official_manifest.TEMPLATE.json.diff` 2c4af3b9, `postreview_ROT_OFFICIAL_PACKAGE_20261203.md.diff`.
- Final: PINS_ROT.txt 26b75117d384f01d161e263688357b7f5283b580468a3ddc92ae1119a3aef4e3; run_rot_official.sh
  3f2f0cc6f4b606bebedf59c6ca5fde731387523ec37dd7c373b99f59060dc158 (MAN_SHA `__FILL__`); template
  887f53381b599dfc8ece9d46ff3bbf44a2b51fcb15a2d4038db751d38981f28f.
