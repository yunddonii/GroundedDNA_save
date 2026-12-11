# PRENOTE_SR — SR evaluation tooling prepared under contract v2 (no real run extracted or scored)

Contract: /home/yschoi/GroundedDNA/docs/research_supervision_20261031/eval_contract_SR_20261125.md
  sha256 57a126ea4b67516d68bbed5af42c46fdfb6c7cc7b9086613177e1e017fd1aaa9 (v2)
Supervision audit: docs/research_supervision_20261113/audit_SR_W_BB_plans_20261125.txt section A.

**No real checkpoint was extracted or scored. No GPU was used. No existing file was edited.** Only the setting1 train
split was read (COCO 10,000 / NUS 10,500 / Flickr 5,000); official query rows and DB rows outside the train split are
never read (asserted; NUS / Flickr DBs contain their whole train split by protocol, COCO DB none).

## Lexicons (opt_train captions only; frozen before any scoring)
Candidates: build_lexicons.py -> lexicon_build/ (9,000 opt_train images, 45,026 captions; 118 action, 239 place unigram,
53 place bigram candidates at >= 20 images). Curation: curate_lexicons.py (every candidate classified once, asserted),
notes and context evidence in CURATION_NOTES.md.
| file | entries | sha256 |
|---|---|---|
| lexicon_action.txt | 90 | d1ebb7e9905a1019ee4dd37556a54e7f22861e4c8c229b38ce903dcd80cd1a63 |
| lexicon_action_excluded.txt | 28 | c157824369d3ee38a6cab9b0e7ce2dc4641e62f864a8c029cf440f88d89ab4b6 |
| lexicon_place.txt | 59 unigram + 9 bigram | 44d9a04ca560266931a3c46300e61a68f5bee1578b64bf1e4c19773eef5ca264 |
| lexicon_place_excluded.txt | 224 | c981b54d05dd90431ddda41e5a8cba6a093488b0cfc7d870462b6ab2d720ed23 |
| lexicon_sha256.json | | 50694c65e15e32923fc4b4e57cc8fffa12bbf211f2c2e9f62bbee509030887bf |
| lexicon_build/candidates_meta.json | | 9175e0cdde1dc63350573d807cbc35f6bb833af0ac530172e099e7a74b510906 |
Rebuilding the candidates with the final code (after the sr_data official-row guard change) gives byte-identical tsv files.

## Tools
| file | role | sha256 |
|---|---|---|
| sr_text.py | tokenisation, plural rule, candidates, matching, consensus | 1d4b7f72883ed5eb3aeefa62f232dffbda5d40673a1ae75ea5ebd11639f0dfd3 |
| sr_data.py | train-split data access + official-row guards | ac36084e4eb9c90c7c4951203a261fc98e9be454309c78519d17dc042b8d0836 |
| build_lexicons.py | candidates from opt_train | 6696a7674835090e183eaf5af54b837a03e6cb9d977fcb26fc2638db782b320b |
| curate_lexicons.py | curation decisions | af4b60380326c3e74769cffef1be005c00d9057522d5a0bf0fe5b07a1b6b7c2e |
| sr_metrics.py | tie-aware AP@R / P@K / nDCG, exact chance, legacy compat, pair metrics, selectivity, bootstrap | 29c6ece4c2ad313bd5ef37aa8ebc5ecbabf114a2f38295cbd3ac5660abec6d25 |
| sr_axes.py | element sets, judged masks, graded gain | 044f330c31d92698a36a3cc3603442e4aeba052ac3c024cc9c7378a02fd97380 |
| sr_codes.py | extraction for LATER (BIOG wrapper, offline_mideval split) — static checks only | 827551ca0a749af198afc07b309d66d594b55c1540ac041791e428845fc2e336 |
| sr_score.py | tables + --compat (V4) | 5705ab91995cf6679b6c76c2ea34f757c4b683584132421088212f8e9d0e548c |
| run_mutants.py | V6 battery on temporary copies | ddc1adbaac190d278f11327dbaa533c12abf183f7c02e643e5ccf28294dd98b3 |
| tests/conftest.py, test_sr_metrics.py, test_sr_data_axes.py | 998fbcce / 371ef464 / c96f25cf | |

## Tests (tests_full_final.log)
Command: cd stageSR && OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m pytest -q -p no:cacheprovider tests/
Result: 105 passed, rc 0.
- V1 hand cases (5/6, rank-1-only = 1, perfect = 1, all-tied closed form, t = 1 term = 0).
- V2 brute force over every in-tie ordering (N <= 8): cutoff inside a tie, singleton ties, zero relevant, zero judged,
  r == t, K > N_judged, unjudged items interleaved, 300 random cases; AP@R, P@K, nDCG.
- V3 all-tied closed form = brute force.
- legacy_ap_at_r == evaluation_siglip2._ap_at_r and legacy relevance == _compute_relevance on random cases;
  Hamming == dna_code_utils.base_hamming_distance; compat() == evaluate_retrieval mAP@R on synthetic codes
  (|diff| <= 1e-12). These are the building blocks of V4; V4 itself (on CPD s42 codes vs offline_mideval) needs the
  real extraction and is NOT done.
- V7: cache image_ids[:N] == train.txt order for all three; train ∩ official query = 0; Flickr cache rows 5000-6499 are
  DB-only rows and never returned; COCO captions cover 10,000 / 10,000 train rows (5-6 each); COCO train.txt columns
  == instance categories in alphabetical order on all 10,000 train rows.
- V5 (sanity, reported): an oracle slot code beats chance on its own axis on NUS; a random code is reported only.
## Mutants (mutants_result.json, MUTANT_EXPECT.json from an observed run; real files' sha256 unchanged before/after)
Command: python run_mutants.py --expect MUTANT_EXPECT.json --out mutants_result.json  -> ALL DETECTED, rc 0
| mutant | failing tests |
|---|---|
| a tie-aware -> stable order | 21 |
| b judged mask does not restrict the ranked gallery | 4 |
| c query rows allowed in the gallery | 1 |
| d lexicon rows taken from validation | 1 |
| e t = 1 term computed as 0/0 | 9 |

## Deviations / clarifications for the supervision
1. Contract 3.2 example bigrams "living room" and "parking lot" cannot be generated: every -ing token is a stop token,
   so "living" / "parking" end the run. "room" is still matched anywhere (unigram), so "living room" images get "room".
   Followed the rule as written; no bigram was added by hand.
2. Action exclusion went beyond nouns to prepositions (during, including), the passive auxiliary (being), descriptive
   / stative participles (containing, surrounding, featuring, missing) and one misspelling (siting). Light verbs
   (going, getting, having, making, ...) were kept as verbs.
3. The plural rule maps tennis -> "tenni" and similar; it is applied identically to lexicon and captions, so matching
   is consistent (the lexicon stores "tenni court").
4. The official-row guard is "train ∩ official query = 0 and no DB-only row is read", not "train ∩ DB = 0": NUS and
   Flickr DBs contain their entire train split by protocol (measured).
5. The B-layer "hybrid" ordering uses distance = 16 * slot Hamming + other-12-nt Hamming (lexicographic).
6. sr_codes.py asserts that it runs under the BIOG wrapper and that --out ends with .npz; it also records the legacy
   evaluate_retrieval mAP@R of the same arrays, so V4 can compare three values (stored offline_mideval, in-run legacy,
   SR --compat).
## Not done (needs the supervision's execution confirmation)
Real extraction (sr_codes.py on CPD / CURRENT / text-OFF checkpoints), V4 on real codes, first scoring, CLIP k-means-64
cluster file (interface only in sr_score.py --clip_kmeans).

Written 2026-11-25 01:54:27 KST


---
# Follow-up 2026-11-25 02:58:07 KST — audit_prefix_SR_WD_BB_followup_20261125.txt section 3 (S1–S4)

Still **no real checkpoint was extracted or scored, no GPU used, no file outside stageSR/ edited**; out/codes/ is empty.
The tool table above is superseded by the hashes below.

## S1 — BIOG wrapper proof (sr_codes.py)
- `verify_biog_wrapper()` replaces the name check. It requires: the active `SigLIP2SemanticOTModel.forward` is defined in
  stageRA/postbio_score.py (code object file), its module globals belong to that file, global `MODE == "BIOG"` exactly,
  the wrapped `_orig_forward` comes from model_siglip2.py, and postbio_score.py / slot_aware_projection.py match pinned
  sha256 (8ab862b1f69d7fde… / a490b42fdae96bdc…). The detected record (mode, files, hashes) goes into the sidecar as
  `wrapper`. The `--require_wrapper` option is removed; the call is an unconditional statement of main() (AST-tested).
- Tests: wrong mode (PASS, BIO, BIOG_NOGLOBAL, missing) refused; a same-named `_forward` defined elsewhere refused;
  foreign globals refused; wrong wrapped function refused; pin mismatch refused; `--require_wrapper ""` is an argparse
  error; and the REAL wrapper run with a dummy scorer (imports model_siglip2, no checkpoint, CPU) accepts BIOG and
  refuses PASS / BIO.

## S2 — same population and order before pairing (sr_score.py, sr_metrics.py)
- `check_internal()`: per input, no duplicate path / row on either side, rows inside the train split, row i <-> path i
  agree with train.txt order, query and gallery disjoint. Used by score_model and by --compat.
- `check_same_population()`: every model (and a CLIP k-means input, which must carry q/g_paths and q/g_rows) holds
  identical q_paths, g_paths, q_rows, g_rows in identical order; called in main() before any scoring or bootstrap; the
  result JSON records `population_check`.
- `paired_bootstrap()` refuses a length mismatch (zip would truncate).
- Fixtures: swapped order, missing gallery row, duplicate query row, row/path mismatch within one model, CLIP k-means
  in a different order and without ids, bootstrap length mismatch.

## S3 — prospective amendment of the action lexicon; scope; limits
- The supervision accepted (audit section 3) the broader action exclusions — prepositions (during, including), the
  passive auxiliary (being), stative / descriptive participles (containing, surrounding, featuring, missing), noun
  modifiers and nouns, and one misspelling (siting) — as a prospective amendment fixed before any model score.
  Reasons and opt_train context counts: CURATION_NOTES.md (sha256 ef0be0e49a50d99c…), per-word reasons:
  lexicon_action_excluded.txt (c157824369d3ee38…), lexicon_place_excluded.txt (c981b54d05dd9043…).
- Lexicons are UNCHANGED: lexicon_action.txt d1ebb7e9905a1019ee4dd37556a54e7f22861e4c8c229b38ce903dcd80cd1a63,
  lexicon_place.txt 44d9a04ca560266931a3c46300e61a68f5bee1578b64bf1e4c19773eef5ca264.
- Scope: A (action words) is a limited-vocabulary, caption-consensus (>= 2 of 5-6 captions) ACTION PROXY. It is not full
  action ground truth and not a relation (subject, predicate, object) test; L is a limited place-word proxy.
- Limitation kept visible: the simple plural rule changes some singular words (tennis -> "tenni", so the bigram is
  stored as "tenni court"); it is applied identically to lexicon and captions, so matching is consistent, but the
  normalised forms are not dictionary words. "living room" / "parking lot" cannot be generated (the -ing stop rule);
  "room" is matched as a unigram.
- No lexicon, exclusion list, threshold or rule will be reselected or edited after any result is seen.
- Reporting commitments (implemented in sr_score.py and tested): graded nDCG@10/100/1000 with its exact chance level
  (`ndcg{K}_chance`, all judged items in one tie; brute-force tested), and for every binary axis the annotation-only
  judged-exclusion rate (`coverage[axis].judged_exclusion_rate_mean`) and the number of queries with no judged gallery.
- V4 gate: before ANY SR scoring of a run, all three values — the stored offline_mideval eval_mAP_at_R, the legacy
  evaluate_retrieval value computed during extraction (sidecar), and the SR --compat value — must agree within 1e-9,
  together with equal query / gallery sizes, epoch, checkpoint sha256, result_dir, CPU device and wrapper mode BIOG
  (v4_check.py; a 2e-9 deviation fails, tested; loosening TOL is a detected mutant).

## S4 — extraction manifest and launcher (written, NOT run)
- build_extract_manifest.py -> out/extract_manifest.json: 21 entries, 0 problems. Run dirs resolved like
  stageV8/run_step.sh rdir(); checkpoints = the scorers' end-epoch slim checkpoints (COCO epoch_ckpt/e044,
  NUS / Flickr e009) with sha256 of the checkpoint, args.txt and runtime.json; per-extraction timeout (COCO / NUS
  7200 s, Flickr 3600 s), 8 threads; pinned tool hashes.
- Stored V4 reference = exactly one BIOG offline_mideval record in the arm's canonical directory: CPD
  stageV8/out/CPD/mideval; CURRENT stageV7/out_v4/CURRENT/mideval (the digest-pinned reference stageV8/compare_step.py
  uses); text-OFF stageRA/ctlw/out/mideval (COCO) and stageVG/out/mideval (NUS / Flickr). Other BIOG records of the same
  CURRENT checkpoints exist in stages that scored post-hoc PATCHED models (stageDGH, stageGR G / GR, stageRK R1-R4,
  stageRA rcd) and legitimately differ; they are listed under other_records and not used. Every CURRENT canonical value
  is reproduced exactly by 2-8 other records (stageRA/postbio/mideval_lam, stageRK R0, ...).
- run_sr_extract.sh: pre-check (21 entries, 0 problems, tool hashes unchanged, no output exists, >= 22 GB free) ->
  sequential loop: refuse any existing output, checkpoint sha256 must match, CPU only (CUDA_VISIBLE_DEVICES empty,
  OMP/MKL threads from the manifest), `timeout --kill-after=60`, postbio_score.py --mode BIOG -- sr_codes.py, then
  sr_score.py --compat --expect <stored>, then v4_check.py; stop on the first failure with a distinct exit code
  (4 output exists, 5 hash, 10 extraction, 11 compat, 12 V4); no retry. Tested refusals (manifest problem, existing
  output, changed tool, checkpoint hash) all stop before any extraction starts (asserted: no per-entry start line,
  no log file); the happy path is never exercised in tests.

## Tests and mutants after the follow-up
- Full suite: `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python -m pytest -q -p no:cacheprovider tests/` -> 136 passed, rc 0
  (tests_followup_final.log 288a87263c8d608f…).
- Mutant battery: `python run_mutants.py --expect MUTANT_EXPECT.json --out mutants_result.json` -> ALL DETECTED, rc 0,
  real files unchanged before / after (mutants_final3.log). Earlier records kept: MUTANT_EXPECT_v1.json,
  mutants_result_v1.json, mutants_result_v2_prechance.json.
| mutant | failing tests |
|---|---|
| a tie-aware -> stable | 21 |
| b judged mask not restricting the ranking | 4 |
| c query rows allowed in the gallery | 1 |
| d lexicon rows from validation | 1 |
| e t = 1 term as 0/0 | 9 |
| f wrapper mode check bypassed | 6 (incl. the real-wrapper PASS / BIO runs) |
| g order check bypassed (sorted comparison) | 2 |
| h bootstrap length check removed | 1 |
| i V4 tolerance loosened to 1e-6 | 1 |

## Hashes (sha256)
- sr_codes.py 161a0efac5774eb1ac1952baab0a7711672a6669509c95a0ea637abbf35cdbf8
- sr_score.py 59f1a64fd0633f02c948b92df746de4739986da9e076b9202fec89edc09ea82f
- sr_metrics.py f2016dcc875e6211a7f90ea481b2b90f25a8c01936589f6cebf1ec3946ae5ec6
- sr_axes.py 044f330c31d92698a36a3cc3603442e4aeba052ac3c024cc9c7378a02fd97380
- sr_data.py ac36084e4eb9c90c7c4951203a261fc98e9be454309c78519d17dc042b8d0836
- sr_text.py 1d4b7f72883ed5eb3aeefa62f232dffbda5d40673a1ae75ea5ebd11639f0dfd3
- v4_check.py 3535a48ec3d0de51ac99a24f0b834e1ba48f7f6f4e658e5f36fcf9d5b150298b
- build_extract_manifest.py 5661b49ebb62f0bb5a72222b3dd0dab80f7838c189b47e7fdd6ffd8ad5b7c788
- run_sr_extract.sh a2040d1320f1b84c1d8cea2f5aee8822fb189de25c556f151e0ec5084500ca05
- run_mutants.py c1d09804b3f49e79ddf39724073b19ff5db400f267642e21aea76cdf5c86e332
- tests/conftest.py 998fbcceeeacf3f65ad9ef6b7f27e5dbb2920d748f3746a67aa367582d84a3f3
- tests/test_sr_metrics.py 371ef4648c44f53f729d7a1efa344bbb2a747b2b314784d2b5197f42ae6bd92f
- tests/test_sr_data_axes.py 29408e2e88a1a9fdb40ac5d814ae1c09c286f7549b9c25d2d6d3fe098f1fdc8c
- tests/test_sr_followup.py 900ffe8c3708a9a825d853833d5864f600570e88395556f374a3314f8aaa1f05
- MUTANT_EXPECT.json 3bc656deaedee008270199419715e914b1fb2148ab48e2c168bd6f278157e2da
- mutants_result.json 223bd31e2f8c0011255f822d2d25800d42f49c7d427b822599432680aee33a98
- out/extract_manifest.json 97680caf7b4b302d14c37388ccedfa34a34cd528579ab15bdf664fe68ae2b81a
- lexicon_action.txt d1ebb7e9905a1019ee4dd37556a54e7f22861e4c8c229b38ce903dcd80cd1a63
- lexicon_place.txt 44d9a04ca560266931a3c46300e61a68f5bee1578b64bf1e4c19773eef5ca264


---
# Follow-up 2026-11-25 04:14:40 KST — audit_WD_results_SR_identity_BB_control_20261125.txt section 3 (S3 identity, S4 pins)

Still **no real checkpoint extracted or scored, no GPU, no file outside stageSR/ edited**; out/codes/ is empty. The
experiment set and the canonical V4 reference records are unchanged (CPD stageV8/out/CPD/mideval; CURRENT
stageV7/out_v4/CURRENT/mideval; OFF stageRA/ctlw/out/mideval for COCO, stageVG/out/mideval for NUS / Flickr); other_records
are never reselected; the 1e-9 tolerance is unchanged. Hash tables in earlier sections are superseded by the list below.

## S3 — identity right before each extraction and in the preflight (sr_preflight.py, run_sr_extract.sh)
- The checks moved into sr_preflight.py (the launcher calls the helper next to itself; both are pinned and each verifies
  its own running file).
- preflight (before anything runs): the manifest's REAL structure — exactly 21 entries (count fields are not trusted),
  no duplicate (arm, dataset, seed), the exact set {CPD 42; CURRENT 42, 43, 44; OFF 42, 43, 44} x {coco, nus, flickr}
  (dataset key "flickr" = Flickr25k, as in the manifest), no duplicate output path, no per-entry problem, every required
  field present; the pins file hash = the manifest's pins.sha256; every pinned source and data file; the launcher and
  the helper themselves; every entry's stored reference JSON = stored_record_sha256; all outputs absent; >= 22 GB free.
- entry check (right before EACH extraction): the pins again, then that entry's checkpoint, args.txt, runtime sidecar
  (<checkpoint>.runtime.json, what apply_inference_epoch reads) and the run's config.pt (read by
  dna_utils/args_txt_sign.py inside parse_args_txt) against the manifest hashes, and absent outputs. A failure exits 5
  before the extraction command line is reached. A matching V4 value never substitutes for these checks.

## S4 — pinned sources (PINS_SR.json, built by build_sr_pins.py; the manifest records its path and sha256)
- 63 sources:
  - 43 = the worktree shared-source list of stageWD/PINS_WD.json; the build aborts if any current hash differs from the
    WD pin (none differed).
  - 29 traced: the real import set when sr_codes.py's import statements run under the real stageRA/postbio_score.py
    --mode BIOG wrapper (dummy scorer, no checkpoint). New beyond the WD list: extraction_siglip2.py,
    scripts/slot_role_probe.py, stageRA/postbio_score.py, stageRA/slot_aware_projection.py, stageSR/sr_codes.py and
    two MAIN-tree files, /home/yschoi/GroundedDNA/evaluation_siglip2.py and /home/yschoi/GroundedDNA/val_split.py
    (scripts/slot_role_probe.py prepends the main tree to sys.path, so these resolve there — as they did when the stored
    offline_mideval references were made).
  - 2 runtime-only: /home/yschoi/GroundedDNA/scripts/regen_viz_routing.py (imported by parse_args_txt at call time,
    main tree) and the worktree dna_utils/args_txt_sign.py (loaded by file path, never in sys.modules).
  - 13 SR tools: sr_codes, sr_score, sr_metrics, sr_axes, sr_data, sr_text, v4_check, sr_preflight,
    build_extract_manifest, build_sr_pins, run_sr_extract.sh, lexicon_action.txt, lexicon_place.txt.
  (Group sizes overlap; 63 unique paths.)
- 33 data files: meta.json, image_ids.json, opt_train_rows.npy, train_all_rows.npy, has_text.bool.npy of the six caches
  the 21 runs name in their args.txt (v6c1f / v6f for CPD and CURRENT, s2cap / s2cond for text-OFF), plus setting1
  train.txt of the three datasets.
- Lazy imports a static trace cannot see are closed after extraction: sr_codes.py records every imported module file
  (outside the Python environment) with its sha256 in the sidecar; v4_check.py fails if any is not pinned with the same
  hash (item imported_sources_pinned). The shared-source freeze holds until the SR extraction ends.
- The read-only preflight and three entry checks on the real manifest return ok (no extraction run).

## Fixtures (tests/test_sr_identity.py; fake files only)
- Positive control: the untampered fake environment passes the helper's preflight and entry checks (the launcher is
  never run on an untampered environment).
- Each of these stops before any extraction and leaves no output (no file under the fake out/ and no per-entry start
  line; the start-line marker is checked against the launcher's real echo format):
  tampered args.txt / runtime sidecar / config.pt / checkpoint -> exit 5 with the matching message;
  tampered stored reference JSON / pinned shared source / pinned data file / pins file -> exit 2;
  tampered launcher copy -> exit 2 "launcher hash differs"; tampered helper copy -> exit 2;
  manifest with a duplicate entry, a missing entry, a wrong seed (45), a duplicate output path, a per-entry problem,
  or a lying count field -> exit 2 with the specific message; an existing output -> exit 2.

## Tests and mutants after this follow-up
- Full suite: 152 passed, rc 0 (tests_identity_run1.log).
- Mutant battery: 24 mutants, ALL DETECTED, rc 0, real files unchanged before / after (mutants_final4.log,
  mutants_result.json). New mutants, each disabling one whole check: j args.txt, k runtime sidecar, l config.pt,
  m checkpoint, n stored record, o pinned files, p launcher self-hash, q helper self-hash, r pins-file hash, s entry
  count, t duplicate entry, u exact set, v duplicate output, w per-entry problem, x unpinned-import item in v4_check.
  Earlier records kept: MUTANT_EXPECT_v1/_v2.json, mutants_result_v1/_v2(_prechance).json.

## Hashes (sha256)
- sr_preflight.py 5c90950f61ee02e809bc69baf07f8e12cb2100b80a89a381d2441bab345d401f
- run_sr_extract.sh bc53ff2cafa0c8f43e505b6f4df28113d776ac20b40955e82ddf2bc59a771b1a
- sr_codes.py 7916f03ef27177995d3ea1a7581ff8cabcc1973efbce75d69cd45b9918445f50
- v4_check.py a612245d7bf736c276b1bb56b7a725cbef3162440445cab0f544f3df52ace920
- build_sr_pins.py 0ab944b74d1dc7462ad00f7dde9422933ef06c92b1373db74e869a475a62c60d
- build_extract_manifest.py 6d5417146bdbf9f76331b9aff2d328fb5704fca0991f4e69d6a3cd67127db407
- PINS_SR.json 9a2b2237e7a6dc7b16e760f765435d7b23f1d0d0003899d230e29bf83b3ce687
- out/extract_manifest.json 780ec3dcec7949e7a639a745b1cc1848e6fa67ba6aa4869d970bd73e933f3fda
- run_mutants.py 3c9e6d0b76c3e79528c06aa5ef306ca40095a5458a7149bb93108aa49b94f930
- MUTANT_EXPECT.json 9fe49ac7b5c2f9d3e27007a1b84cb696a2bc869cab9b55f834dedda5b46210d7
- mutants_result.json 2114488379c6e3bc43bb32f9ed38a9c93d11f49682a4dd34887c068551977b4f
- tests/test_sr_identity.py 9a558ed41f5a80a9f177a3e1f30858b37d622e4c3ec357abdd6310ff94d3f6a6
- tests/test_sr_followup.py f83fb77305e2c583b0f7fc255a465d7652623f123a418f7482b4c4545853da7d
- sr_score.py 59f1a64fd0633f02c948b92df746de4739986da9e076b9202fec89edc09ea82f
- sr_metrics.py f2016dcc875e6211a7f90ea481b2b90f25a8c01936589f6cebf1ec3946ae5ec6
- sr_axes.py 044f330c31d92698a36a3cc3603442e4aeba052ac3c024cc9c7378a02fd97380
- sr_data.py ac36084e4eb9c90c7c4951203a261fc98e9be454309c78519d17dc042b8d0836
- sr_text.py 1d4b7f72883ed5eb3aeefa62f232dffbda5d40673a1ae75ea5ebd11639f0dfd3
- lexicon_action.txt d1ebb7e9905a1019ee4dd37556a54e7f22861e4c8c229b38ce903dcd80cd1a63
- lexicon_place.txt 44d9a04ca560266931a3c46300e61a68f5bee1578b64bf1e4c19773eef5ca264


---
# Incident and fix 2026-11-25 04:58:34 KST — path format mismatch at entry 1 of the approved extraction

## Incident (reported by the coordinator; outputs left untouched)
- The approved 21-extraction run stopped at entry 1 (CPD coco s42): sr_codes.py extraction rc 0, then
  `sr_score.py --compat` failed in check_internal: `PopulationError: CPD_s42: q_rows / q_paths disagree at 1000 positions
  (first 0)`.
- Cause: the npz stores the loader's ABSOLUTE image paths (e.g.
  /home/yschoi/GroundedDNA/dataset/MSCOCO/images/train2014/COCO_train2014_000000440877.jpg) while sr_data.train_split
  returns train.txt RELATIVE paths (images/train2014/...). The row <-> image correspondence itself was right. The
  synthetic fixtures built both sides from the same relative list, so they could not see it.
- The failed outputs stageSR/out/codes/CPD_coco_s42.{npz,json,log} were not moved, edited or deleted (sha256 checked
  before and after this fix: npz 6ef71fd1ec78048a…, json b3a4d18702ec2aa7…, log ef2f917dc8c879e0…). No launcher run and
  no extraction was made for this fix. While they exist the launcher's preflight refuses ("output exists"); what to do
  with them is the supervision's / user's decision.

## Fix (stageSR only; sr_codes.py and the npz format unchanged)
- sr_data.py: DS_ROOT = fixed per-dataset image roots (/home/yschoi/GroundedDNA/dataset/{MSCOCO, NUSWIDE, Flickr25k}).
- sr_score.py: canon_path(p, root) is the ONE path form wherever npz paths meet annotation paths: a relative path is
  kept; an absolute path must start exactly with root + "/" and becomes root-relative; an absolute path under another
  root, the root itself, or a path with "..", "." or empty segments raises PopulationError. Used by check_internal
  (row <-> path), split_query_gallery (unknown path -> PopulationError, not KeyError) and check_same_population (paths
  compared in canonical form, so absolute and relative forms of the same rows are one population). The dataset root is
  passed by score_model / main / --compat. v4_check.py compares no image paths (only result_dir, a run directory), so
  it needed no change. Diff: sr_score_pathfix_20261125.diff.
- Fixtures (tests/test_sr_paths.py) in the REAL producer format: the literal first two q_paths / q_rows of the failed
  npz (also compared read-only with that file), and paths rebuilt as root + "/" + train.txt path:
  1000 real-format query rows pass; the literal rows pass; another root (/home/yschoi/gdna_textdiag/..., /data/...),
  a prefix collision (MSCOCOX), the bare root, "..", an empty segment, a one-character-different file name and the
  wrong dataset root are refused; swapped order is still refused; absolute and relative forms give identical
  score_model results; `sr_score.py --compat` accepts a real-format npz and refuses another root.
- Mutants: y (canonicalisation removed) reproduces the incident message exactly on the 1000-row real-format fixture
  (`PopulationError: CPD_s42: q_rows / q_paths disagree at 1000 positions (first 0)`); z (root check removed).
- Pins: build_sr_pins.py rebuilt PINS_SR.json; the 50 non-stageSR sources (worktree shared, main-tree and stageRA
  files) and the 33 data files are identical to the previous pins (PINS_SR_v1.json); only stageSR sr_data.py and
  sr_score.py changed; launcher and helper hashes unchanged. The manifest was rebuilt because its pins sha256 changed:
  all 21 entries are identical to out/extract_manifest_v1.json; only "pins" and "tool_sha256" (sr_data, sr_score)
  changed.
- Tests: 167 passed, rc 0 (tests_paths_final.log). Mutant battery: 26 mutants ALL DETECTED, rc 0, real files unchanged
  (mutants_final5.log). Earlier records kept: MUTANT_EXPECT_v3.json, mutants_result_v3.json.

## Hashes (sha256)
- sr_score.py 9742a53082ad9965103a8841279955237516dfa1cca4041ba0ea7ab2c8818aa6
- sr_data.py a85ff08971ce19db9f1ba874ca09dc6703e911d6e7d21d84eea1ea1256422282
- PINS_SR.json bd41f4044fa50bb33e7c2cd18f9b6702dd1a78ee68995693952c046ab9b11129
- out/extract_manifest.json 05a757e01aa61d8843d7b2cf3a18eb15d98a23968b4f5edcf1686fff74cf0e2c
- tests/test_sr_paths.py 2507a196df4077c7538f4c8b467669c4f09b0be573eda38bb12b30af58153f96
- tests/test_sr_followup.py 0a346d2a434a5ac028bff7b130d0c76ada42ee0e89aace2f8ce40bdcd5e1947f
- tests/test_sr_data_axes.py 2eb9bb0d2be72720c58f00a1f6da0c04c282188b120458a2af4bfb4a5ae3717f
- run_mutants.py bd2aff06d47b2128e3e4630365c10d46adf0514c12b294a03e41a2357282d056
- MUTANT_EXPECT.json f5a5e043dd699c548e7469197b829ef2977d9b52d517087aa353debe97b22491
- mutants_result.json f0e5bfd440d3362f43107e0248044b679f432e12016f3afcaf5cb533c08678c0
- sr_score_pathfix_20261125.diff ef5af599fa35445d903421fe146a7efbe19428631e1da9d97817b6c6e77bc617
- sr_preflight.py 5c90950f61ee02e809bc69baf07f8e12cb2100b80a89a381d2441bab345d401f
- run_sr_extract.sh bc53ff2cafa0c8f43e505b6f4df28113d776ac20b40955e82ddf2bc59a771b1a
- sr_codes.py 7916f03ef27177995d3ea1a7581ff8cabcc1973efbce75d69cd45b9918445f50
- v4_check.py a612245d7bf736c276b1bb56b7a725cbef3162440445cab0f544f3df52ace920


---
# Attempt-2 bundle 2026-11-25 05:01:20 KST — audit_SR_attempt1_path_failure_recovery_20261125.txt §3-4 (prepared, NOT run)

- Attempt 1 records are kept in place and byte-identical: out/codes/CPD_coco_s42.{npz,json,log} (sha256 6ef71fd1…,
  b3a4d187…, ef2f917d…), PINS_SR_v1.json 9a2b2237…, out/extract_manifest_v1.json 780ec3dc…; the sr_extract21
  cmd / log / status were not touched. PINS_SR.json bd41f404… and out/extract_manifest.json 05a757e0… are unchanged.
- New, empty output folder: out/codes_attempt2_20261125/ (0 entries).
- New pin file PINS_SR_attempt2_20261125.json = byte copy of PINS_SR.json (same sha256): 63 sources (50 non-stageSR
  shared / main-tree / stageRA files and 33 data files unchanged from attempt 1; stageSR sr_data.py a85ff089… and
  sr_score.py 9742a530… at the fixed versions), launcher bc53ff2c… and helper 5c90950f… unchanged.
- New manifest out/extract_manifest_attempt2_20261125.json: the same 21 entries (checkpoints, args / runtime / config
  sha256, canonical V4 reference records and values, threads, timeouts); only out_npz moved into
  out/codes_attempt2_20261125/ (the .json / .log / _compat / _v4 outputs derive from it) and pins.path points at
  PINS_SR_attempt2_20261125.json. No other string in it points into out/codes/.
- Change record attempt2_manifest_changes_20261125.json (attempt2_change_record.py): v1 -> current = pins.sha256 +
  tool_sha256 of sr_data.py and sr_score.py (3 fields); current -> attempt2 = 21 out_npz + pins.path (22 fields);
  v1 -> attempt2 = 21 out_npz + pins.path + pins.sha256 + the two tool hashes (25 fields); all entries equal v1 except
  out_npz.
- No code changed for attempt 2: run_sr_extract.sh, sr_preflight.py, sr_codes.py and v4_check.py are unchanged; the
  preflight reads the output paths and the pin path from the manifest.
- Read-only preflight against the attempt-2 manifest: `[sr-extract] pre-check ok` (rc 0; no "output exists"). No
  launcher run, no extraction. Planned tmux name per the audit: sr_extract21_attempt2_20261125.
- Test / mutant status (code unchanged since the path fix): full suite 167 passed, rc 0 (tests_attempt2_status.log,
  rerun now); mutant battery 26 / 26 detected, rc 0 (mutants_final5.log, run after the path fix on the same code;
  not rerun).
- This failure was an evaluation-input format error; it is not evidence about model performance.

## Hashes (sha256)
- PINS_SR_attempt2_20261125.json bd41f4044fa50bb33e7c2cd18f9b6702dd1a78ee68995693952c046ab9b11129
- out/extract_manifest_attempt2_20261125.json feab366c5b1f7ff93ff719878d0348ce252638f189da08a3f090cda4de64f5c7
- attempt2_manifest_changes_20261125.json 7916bc3199485cb7998b95a7567a6b3a103bd8d7579c4ad0f3dad9be9c321a93
- attempt2_change_record.py c7bd85a4733f8783527a92226f4c80723a61ddb40c22c0da9746a0b35b1ddf55
- tests_attempt2_status.log d3989734dc7ea2231500e90227cea7b1422aa5c849ed6be1a4af2cefc243364a
