# RO / TSOT: isolated implementation report (2026-12-03, 02:3x-02:5x KST)

Design: `DESIGN_RO_TSOT.md` (v1 + Amendment 1). The work ran on an isolated snapshot: no GPU, no training, nothing applied to the shared tree.
The shared-tree sources still have their copy-time sha256 (re-checked after all work). The only shared-tree writes are under
`result/analysis/textdiag_2026-10/stageRO/`: this report, `src_diffs_20261203/`, `mutants_ro_tsot_20261203.json`,
`gen_ro_tsot_cmds.py` and `cmdgen_20261203/`.

## 1. Snapshot
- Edited snapshot: `/home/yschoi/gdna_ro_dev/src_20261203/`. Its `COPY_MANIFEST.json` (sha256 `4aa003ee…c852`) was written at 02:33:52 KST,
  before any edit. Source: `/home/yschoi/gdna_textdiag` working tree at HEAD `81344702` plus its uncommitted changes. The copied files
  config / dataloaders / loss / model / models/semantic_router / train were ` M` in git, and two tests were untracked. Each file's sha was
  checked at the source before the copy, after the copy, and at the source again.
- File selection: the import closure of model / config / loss / train / extraction plus 12 router test modules, traced from `sys.modules`
  at the end of a pytest session on a scratch copy (259 passed), plus `pytest.ini`.
- Unmodified reference: `/home/yschoi/gdna_ro_dev/src_20261203_pristine/`, made read-only. All 37 manifest shas were verified on both copies.

| file | sha256 at copy | now |
|---|---|---|
| `config.py` | `a4ca33ee4ffcfa2e27356656cf54ebfd380c7ab09442f1a1fc6f2e70ce804189` | EDITED -> `9d1600ba7b54aa6c` |
| `dataloaders.py` | `bcea1dd52efc38ba0fc62089e14bf1f1aaa6ad97de25985524dc03e70b1bce6b` | unchanged |
| `dna_utils/__init__.py` | `385d762dc0332908c18c3a5beb1ba9421e51d49a106c4feba967cd70ec2152be` | unchanged |
| `dna_utils/anchor_memory.py` | `5557052ef461b4dac9410008c555b65c10096bbe390c61f03b38119aff895b43` | unchanged |
| `dna_utils/bio_constraints.py` | `d523a9a2ee11c976c85a3c0a6fcbd682fd2652053dbff793433bdf30d74b0a59` | unchanged |
| `dna_utils/csv_logger.py` | `68450e316bf775989f547b2593131e767e24903b3bef0893bda7a27055cb8d6f` | unchanged |
| `dna_utils/dna_code_utils.py` | `fa634b9a8cf05db7160f936c24ae72b51c39a828caed64343f64ea12c9251888` | unchanged |
| `dna_utils/runtime_state.py` | `cdab32494012f3f7199c7f05af81af547f5ddcbeb2131e166787dab94d26e333` | unchanged |
| `dna_utils/text_description_processor.py` | `e2028a9d007de711eebcb1b00e7a5fcb37e593d06c28231f3fa9bbf0a0541221` | unchanged |
| `dna_utils/training_utils.py` | `f1a6ef9a0383312e4d52e0d693656c778ea620e53e69dc61f75d2510946cddb8` | unchanged |
| `dna_utils/visualization.py` | `f71796319f19915371ae1ba12e25f6fa37a30429860c6d84a15aa222607c25bd` | unchanged |
| `dna_utils/vlm_qwen25_descriptions.py` | `0f8df8be6fc69282b4b50ebf65f799c84c250bb7d63b11a4b64683d4aaf05fee` | unchanged |
| `extraction_siglip2.py` | `cf7d920597751bfacb6755df4889082b6be1821751ba1888c60de0702ac303ee` | unchanged |
| `loss_siglip2.py` | `edb8498ff90a7f4d497ee8a0b5004067c4cd238b2cd46b0eba5d929c81ffc5fa` | unchanged |
| `model_siglip2.py` | `59972fbb7506bce4e08050122e74d3c2ec18f8925daa459e203fc99757ab2b2e` | EDITED -> `ff5c96138c479e69` |
| `models/__init__.py` | `18106eb4dc331c9fbad2734a6e7bf5bc4d1870ba6cde514e9361baee10978444` | unchanged |
| `models/adapters.py` | `a36a49fc3981ccc955dcd4b303f81ce95b214fb0b657d8ee13c2f758e8d9aa59` | unchanged |
| `models/pretrained_backbone.py` | `e86953f0760c8f46649b2152b0d2e812053f549da75b9c5a97de05fbd5801b3f` | unchanged |
| `models/pretrained_backbone_clip.py` | `c0237e43c6fcbd3fb9221bd147648b2e42fa59df280e5919d1699f4c33d4580a` | unchanged |
| `models/semantic_router.py` | `728ac11ea40ec1ef09e0c28ba654820f1b195d26d8e1bc9f89b1762553279bde` | unchanged |
| `models/sparse_ot.py` | `6fa00dcc68f27834bf93638cbeb94cfbe6b81f2fbc8e14b49fed403db77b1d25` | unchanged |
| `models/text_encoder.py` | `0ed8d4f6db5ce87f0f5c18ccc804a631fe0c2502ff218630c91b7217938c0a7b` | unchanged |
| `models/visual_encoder.py` | `9d38599dcd07377c3e4b8f89a1da4f5965515529023761c26dae587592cf8565` | unchanged |
| `pytest.ini` | `e31e217851acd43548796e171efe172b33c37efbac1a2c8c30fcc33639e6ca98` | unchanged |
| `tests/test_anchor_source.py` | `100630b6be5354b7c634d7dd4a4c8100b2a79678239b4627fc9dc89f464232cf` | unchanged |
| `tests/test_epoch_checkpoint.py` | `76565e94fd786fc586f7eb1acf770e0032df258eb687441af86ee4718dd306d1` | unchanged |
| `tests/test_free_router.py` | `08b9a25dadba8abe05e9f18bb99848b40e9f2be05782667e00b7bd05c97f6492` | unchanged |
| `tests/test_plan_detach_with_selective_distill.py` | `0824507b76a649a173727e3cb72531e0581158666d66beb3898895bc1c2ed2a8` | unchanged |
| `tests/test_plan_distill_select.py` | `a656f3e0364bb8b1ec75a51d6dcb00bc8819b53a5054f0cca722e38d5d6a8ef5` | unchanged |
| `tests/test_routing_dustbin.py` | `fc2e3e672bd8e593422b1014b6b3985e76551d49422b3b40224e301fa9b468a9` | unchanged |
| `tests/test_routing_key_source.py` | `af185c29d4ddc84f6e178e5a09d3b078a193b9af6539835ef4a85bdaf9ac2e00` | unchanged |
| `tests/test_routing_pool_hard.py` | `d800bcba2b8fef9c7bb55aacb2fced15cbf18c8784136eb2e4e334ce0aabf683` | unchanged |
| `tests/test_routing_space.py` | `1c444a2d3bad10e2a1704fd284ffb64351877f60ca2d56950afe5e183b9c8045` | unchanged |
| `tests/test_routing_sparse_ot.py` | `040de3e31ffd4396e792ecb871c7f09c48323849e5c719cf96f61cefdce4d164` | unchanged |
| `tests/test_student_ss.py` | `2274f3ea8ddb590005b6db516651653d79fbb9cc8cac3f2e4fbeccf03978d0bc` | unchanged |
| `tests/test_train_routing_mode.py` | `0a3791921f300ba95b85f1d0f0633ff37c29519f3351f6278452ce47c7d415c2` | unchanged |
| `train_siglip2.py` | `a0f4fef71acd40055844bf7e7acf04d401a1607cb8d91b2fc186cb578d27579f` | EDITED -> `b712251934f3f971` |

New files in the snapshot: `tests/test_ro_tsot.py` (`223a85f4…`) and `tests/ro_tsot_bitid_dump.py` (`6b14242d…`). The second is a
subprocess helper, not a test module.

## 2. Per-file diff summary (full diffs in `src_diffs_20261203/`)
- `model_siglip2.py` (+69 / -6)
  - `FreeAnchorRouter` takes `readout` and `rank`. In `per_slot_lowrank` mode it holds `w_c [L,r,D]` and `w_o [L,D,r]` and no `w_v`.
  - Initialisation: one orthonormal U (reduced QR of a draw from the router's own generator, made AFTER the queries / W_k draws, with
    signs fixed). `W_c[m] = U^T`, `W_o[m] = U`. This gives identical initial readout matrices across slots; queries and inputs differ.
  - Forward: `u = attn @ LN(k)`, then `a = q + W_o[m] W_c[m] u_m`. The shared-mode code path is textually unchanged.
  - `_load_from_state_dict` adds a `readout mismatch` error, which torch raises also under strict=False. A shared model refuses w_c / w_o.
    A per-slot model refuses w_v, and refuses a checkpoint that holds a student but lacks w_c or w_o.
  - Model build passes `readout` / `rank` (None-safe). It refuses per_slot without `--free_router anchors`.
  - `self.routing_sparse_ot_teacher_only` is new; the model refuses it without gamma.
  - The router-kwargs block sets `_tsot_gamma` instead of `router_kwargs["sparse_ot_gamma"]` when teacher-only is on.
  - A new `elif _tsot_gamma is not None and routing_mode == "text":` branch builds the teacher call: base kwargs minus the 3 adaptive
    top-p keys, plus gamma. `router_kwargs` itself is left untouched, so the student and ground calls are unchanged.
- `config.py` (+22): `--free_router_readout {shared,per_slot_lowrank}` (default shared), `--free_router_readout_rank` (default 192) and
  `--routing_sparse_ot_teacher_only` (store_true).
- `train_siglip2.py` (+46 / -3)
  - `_validate_routing_space_args`:
    - teacher-only without gamma -> refused;
    - under teacher-only, `--no_routing_adaptive_topp` -> refused (this is the SOT-everywhere setting);
    - missing `--routing_adaptive_topp` -> refused;
    - train_routing_mode != text, disable_text_supervision, anchor_mix, anchor_ss_p > 0, or bidirectional_prune_only -> refused;
    - `--plan_distill_target` other than postmask -> refused (Amendment 1 item 2);
    - all other SOT refusals still apply. The SOT-everywhere guard ("replaces the top-p mask: add --no_routing_adaptive_topp") is unchanged
      when teacher-only is off.
  - `_validate_free_router_args`: per_slot without `--free_router anchors` -> refused; rank < 1 -> refused; a non-default rank with the
    shared readout (inert) -> refused. The upper bound rank <= D is checked at model build.
- `loss_siglip2.py`, `models/semantic_router.py`, `models/sparse_ot.py`: unchanged.

### TSOT: which plan each output comes from
| forward | router call | kwargs | routing_matrix -> pooling / `local_routing_matrix` / `ot_cost` (Wasserstein) / postmask distill target | `routing_matrix_premask` |
|---|---|---|---|---|
| caption-routed training (`routing_mode == "text"`) | teacher (main) | base - {adaptive_topp_min, _max, _use_entropy} + `sparse_ot_gamma = 400 x current eps` | quadratic UOT plan (exact zeros); the pooling reads it detached under CPD | entropic plan, pre-sparse (feeds the teacher side of `free_plan_agree`, the slot-diversity loss, and the premask target, which TSOT refuses) |
| same forward | student (aux) | base kwargs (entropic + top-p kwargs) | not used | entropic student plan = `free_plan_premask` (the student side of distillation) |
| same forward | ground (only if lambda_ground_distill > 0; 0 in the arms) | base kwargs, gamma popped | not used | entropic |
| caption-free: eval / validation / extraction / deployment, training no-caption forwards, stage 2, codebook-mean | main | base kwargs | entropic + confidence-adaptive top-p (bit-identical to the base model, tested) | entropic |

`free_plan_agree` keeps its existing meaning: the pre-mask entropic teacher vs the student. It is NOT agreement with the sparse target
(Amendment 1 item 3), and no new diagnostic was added.

## 3. Tests (CPU, `GDNA_NUM_SEMANTIC_PARTS=5`, basetemp under the scratchpad, deleted afterwards)
- `tests/test_ro_tsot.py`: 33 passed.
  - Default bit-identity (separate processes, edited tree vs pristine). Three configs: CUR-B-like, CPD-like (+plan_detach_pool) and
    SOT-everywhere. Flags are implicit, and also explicit at their defaults. Compared: global RNG after build, the caption-routed training
    outputs (48 leaves), the loss dict, every parameter gradient after backward, the state_dict, the caption-free training forward and the
    eval forward. All `torch.equal`.
  - RO:
    - shapes; readout = 1,179,648 parameters at D 768 / r 192 / L 4, vs 589,824 for W_v;
    - init: U^T U = I, initial readout matrices identical across slots, queries / W_k / LN byte-identical to the shared mode, no global RNG
      consumed, every non-student parameter of the model identical;
    - forward formula and slot ownership: perturbing W_c[1] changes anchor 1 only;
    - the plan-distillation gradient reaches w_c / w_o / queries and only the student, with different gradients per slot;
    - deployment routes with the RO anchors (formula checked on the hooked input);
    - checkpoint round trip; mode mismatch raises in both directions, with strict True and False, and for a partial checkpoint;
    - model-level and validator refusals.
  - TSOT:
    - per-call kwargs: the teacher has gamma and no top-p; the student and caption-free calls have the base top-p and no gamma;
    - the caption-routed plan has exact zeros and equals the SOT-everywhere teacher plan, ot_cost and pooled tokens; it differs from the
      base top-p plan;
    - premask and `free_plan_premask` are unchanged;
    - caption-free training and eval output trees equal the base model's bit for bit, while the SOT-everywhere eval differs;
    - `loss_plan_distill` (postmask) equals SOT-everywhere's and differs from the base;
    - validator accepts the arm and refuses 11 cases; SOT-everywhere validation is unchanged; the full arm argv passes both validators.
- Regression subset (12 existing router test modules + new): 292 passed at 5 slots. At 6 slots, 6 failed / 286 passed; the same 6 tests
  (`test_routing_dustbin` x2, `test_routing_pool_hard` x4, 5-slot fixtures) also fail on the pristine copy (253 passed / 6 failed there).

## 4. Paired must-fail mutants (`mutants_ro_tsot_20261203.json`, runner `src_diffs_20261203/run_ro_tsot_mutants.py.txt`)
Each mutant ran on its own scratch copy, with expected failing tests declared before the run. Positive control (unmutated copy, all 23
paired tests): passed. Detection = rc 1, every declared node FAILED, and no collection error.

| id | mutation | paired test(s) | result |
|---|---|---|---|
| M1 | RO forward uses slot 0's W_c for every slot | forward formula / slot ownership | detected (1 failed) |
| M2 | extra draw from the student generator before the queries (per_slot) | init / queries identical / RNG | detected |
| M3 | readout-mismatch guard disabled | checkpoint mismatch | detected |
| M4 | RO validator accepts per_slot without --free_router anchors | RO validator refusals | detected (1 of 3) |
| M5 | TSOT teacher branch never taken | kwargs / sparse plan / postmask target | detected (3 failed) |
| M6 | TSOT gamma on every call | kwargs / caption-free = base | detected (2 failed) |
| M7 | TSOT validator accepts --no_routing_adaptive_topp | TSOT validator refusals | detected (1 of 11) |
| M8 | without the flag, the caption-routed call drops top-p | default bit-identity vs pristine | detected (3 configs failed) |

## 5. Commands (`gen_ro_tsot_cmds.py` -> `cmdgen_20261203/`; manifest `RO_TSOT_CMD_MANIFEST.json` sha `069eff52…`)
- Arm flags: RO = `--free_router_readout per_slot_lowrank --free_router_readout_rank 192`; TSOT = `--routing_sparse_ot_gamma_per_eps 400
  --routing_sparse_ot_teacher_only`.
- Each arm command is its own base command with exactly two changes: the tag (`…{CURB|CPDXB}{RO|TSOT}_N59_s42`) and the arm flags appended
  at the end. Smokes also change `--stop_after_epoch 59` to `1` (2 epochs) and use the tag `…{BASE}{ARM}SMK_N1_s42`.
- 12 cells + 4 Flickr smokes. Token diffs are in `cmd_diffs/*.diff`. Example (CUR-B COCO, TSOT):
  ```
  -td1_coco_V6c1fK64apG0PSLT10W15CURB_N59_s42
  +td1_coco_V6c1fK64apG0PSLT10W15CURBTSOT_N59_s42
   --disable_global_gate
  +--routing_sparse_ot_gamma_per_eps
  +400
  +--routing_sparse_ot_teacher_only
  ```
- Parsed-args diff vs the base (snapshot parser), asserted to be exactly:
  - RO: `free_router_readout` shared -> per_slot_lowrank;
  - TSOT: `routing_sparse_ot_gamma_per_eps` None -> 400, `routing_sparse_ot_teacher_only` False -> True;
  - plus `tag`, and for smokes `stop_after_epoch` 59 -> 1.
- Validation: every base, arm and smoke argv passes the trainer's 13 startup validators, in `main()` order (AST-checked), under the edited
  snapshot. 4 negative controls were all refused: TSOT without top-p, TSOT + `--no_routing_adaptive_topp`, TSOT with a premask target, and
  RO with `--free_router none`.
- Lineage pinned per entry (Amendment 1 item 4):
  - the base cmd (path, sha). For CPD-B it also equals the GREUSE-recorded command sha.
  - the lineage record: CUR-B = `stageT2CT/out/curb/CURB_OK.json` (`8ce7da4b…`, pass); CPD-B = `stageT2CT/manifests/GREUSE_MANIFEST.json`
    (`18f533c4…`, complete).
  - the base run dir, plus the shas of its args.txt and log.csv and of the epoch checkpoints with their runtime sidecars at
    primary = e044 (COCO) or e009 (NUS / Flickr) and longer = e059.
  - the expected new args.txt keys, since the base args.txt predate the flags.

| base | dataset | base cmd sha | P ckpt | L ckpt (e059) |
|---|---|---|---|---|
| CURB | coco | 3f9e09b6 | e044 27c73d2c | cb286cd1 |
| CURB | nus | 2ad73438 | e009 13704ca9 | 6db5a36e |
| CURB | flickr | b92e3327 | e009 e911ce85 | 75be1c4a |
| CPDXB | coco | ac4386f5 | e044 00b59de1 | 6fbf65f1 |
| CPDXB | nus | f77e35d1 | e009 ba7081d9 | 9e837eb0 |
| CPDXB | flickr | d1896b5c | e009 d409cd8b | 3f13fb08 |

The commands go through `storage_entry_r7.py`, which execs `/home/yschoi/gdna_textdiag/train_siglip2.py`. They are valid only after the
snapshot edits are applied to the shared tree (design order step 3). Nothing was launched.

## 6. Open questions / notes for review
1. Application (step 3): the 3 edited files are the only source changes. After application, every new run's args.txt gains 3 keys
   (`free_router_readout`, `free_router_readout_rank`, `routing_sparse_ot_teacher_only`). Args-comparison checkers and nest gates against
   older runs must treat them as new keys, as T2CT did for `codon_input_mix`.
2. The bit-identity test needs an unmodified reference tree (env `RO_TSOT_PRISTINE_TREE`, default the pristine snapshot). For the shared-tree
   regression, point it at a pre-application copy, or drop it from the shared suite (it fails loudly, never skips, when the path is missing).
3. No real-composition model build was done on CPU (real CLIP dims, packed cache, whitening npz). The Flickr smokes must confirm:
   - the router accepts the real teacher kwargs: part_mask present, no cost_bias, dustbin off;
   - the sparse-solver time at B 64 / N 196 / M 4. It now runs in teacher calls only;
   - the RO parameter count at D 768 (readout 1,179,648);
   - args.txt shows both flags active.
   Smokes stop at epoch 1, so no epoch checkpoint is written (every 5); only the final checkpoint.
4. In RO, both bases also have `--lambda_anchor_distill 1.0`, whose gradient reaches the RO readout too, as it reached W_v before. The arm is
   read as one bundle (rank 192 + parameter count + identity -> projection init), per Amendment 1.
5. With TSOT, the train / deploy pooling mismatch is by design: training pools from the sparse plan; deployment and validation pool from
   entropic + top-p. Under CPD the pooling reads the sparse plan detached, and the Wasserstein gradient flows through the solver's implicit
   step (as in SOT).
6. The per-slot mode raises on any readout-key mismatch. A checkpoint with no `free_router.*` tensors still loads under strict=False with
   missing keys, which is the existing torch behaviour.
7. Tag names (`CURBRO`, `CPDXBTSOT`, `…SMK_N1`) are a proposal and can be renamed before launch.
