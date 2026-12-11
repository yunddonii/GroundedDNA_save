# NDB implementation report: nine baselines trained as 15-base codes (CPU-only work)

Written 2026-12-02 22:36 KST. This implements `NDB_SPEC.md` (sha256 `d7d21972…`), including the owner sign-off in §6 and the supervision corrections of the same night.

**Where the work was done.**
- All work is in the isolated copy `/home/yschoi/gdna_ndb_dev/` (2.7 MB).
- Nothing under `/home/yschoi/GroundedDNA` or `/home/yschoi/gdna_textdiag` was edited. The only file written there is this report.
- No GPU was used, nothing was trained, and nothing was extracted from real features.
- The only real-data reads were split metadata in check C11 (split files, cache `image_ids`, the SR template's `q_paths` / `g_paths`).
- Two CPU dry-runs of the driver did hash `visual_global*.npy` from the substitute Flickr cache.

## 1. Copied files

- `COPY_MANIFEST.json` (sha256 `fae9adb4…`) was written **before any edit**. For every file it records the source path, sha256, size and source mtime.
- A pristine second copy is kept at `/home/yschoi/gdna_ndb_dev/_orig/` (read-only, `chmod a-w`, never edited). It is the reference for the binary-invariance checks.
- 60 files were copied: `baseline/*.py`, `dna_utils/*.py`, `scripts/{__init__, run_modern_baseline_p0, run_baseline_p0_matrix, baseline_val_select_p0, aggregate_baseline_p0_matrix, extract_flat_baseline, apply_bio_projection}.py` and `val_split.py`.
- Not copied:
  - `baseline/lib/`: only `MBE.py` imports it.
  - `dataloaders.py`: imported lazily for CIFAR10 only.
  - Docs, results, datasets and caches.
- The main-tree sources carry uncommitted changes; these copies are of the current working-tree bytes.
- `scripts/baseline_val_select_p0.py` is `8ca1de02…`, the same selector pin the D6 campaign log recorded.

Source sha256 (first 12 hex digits) of every copied file:

```
baseline/ACHNet.py 8c3985431d71           baseline/ADSH.py 7185af8c1622
baseline/BiHalf.py b41d9dc79ae5           baseline/CIBHash.py ce1a1e3fde2c
baseline/CIMON.py 6f7a4864d3c2            baseline/CRH.py ef09c8d29989
baseline/CSQ.py 3d64cabc4035              baseline/CroVCA.py 58f71fb4411a
baseline/DFH.py 29b93f9b4f9e              baseline/DPSH.py d09ed343c34e
baseline/DUHEG.py 13aef213bf1a            baseline/GreedyHash.py 5d80dca3034f
baseline/HHCH.py 72c1f745dc9b             baseline/HashNet.py b4a0a35e726b
baseline/MBE.py 4a2efac88df4              baseline/MLS3RDUH.py 98c8e29b488b
baseline/OH.py 53edb7e0081b               baseline/OHnet.py e87b0a844481
baseline/OrthoHash.py 3af9d240b1b8        baseline/SDC.py bf2e13936866
baseline/SPQ.py 86a576537580              baseline/UMRCH.py c747aca825d1
baseline/__init__.py e3b0c44298fc         baseline/asset_provenance.py 1db2f256a7a3
baseline/base_model.py 67ca331cf720       baseline/cache_provenance.py 3e137fa7a518
baseline/compute_unique_codes.py 16a8a8125cef  baseline/execution_environment.py f4aaec1cb72d
baseline/modern_unsupervised.py ed6a982523e1   baseline/native_dna.py 3a0c49c4b49b
dna_utils/__init__.py b20f32c8266c        dna_utils/ablation_spec.py 057fc4fcb314
dna_utils/arch_exp.py c77f5da16086        dna_utils/bio_constraints.py f7863bd363eb
dna_utils/bit_slice.py 6408ed0f2e84       dna_utils/cache_provenance.py 144f6c0e5151
dna_utils/csv_logger.py 68450e316bf7      dna_utils/dissection_iou.py b4eb54d46a8e
dna_utils/dna_code_utils.py fa634b9a8cf0  dna_utils/extraction_validation.py bd126a04aac5
dna_utils/flat_geometry.py 4c89632d344f   dna_utils/gc_policy.py 3262c0b68eee
dna_utils/gpu_lease.py 01f1564258fc       dna_utils/native_protocol.py 8d88fc4c3142
dna_utils/run_identity.py 1ffc4e6b29f3    dna_utils/runtime_environment.py a78d51dbb134
dna_utils/runtime_state.py cdab32494012   dna_utils/text_description_processor.py e2028a9d007d
dna_utils/train_only_codon_metric.py 4356b30deb21  dna_utils/training_utils.py f1a6ef9a0383
dna_utils/visualization.py f71796319f19   dna_utils/vlm_qwen25_descriptions.py 0f8df8be6fc6
scripts/__init__.py e3b0c44298fc          scripts/aggregate_baseline_p0_matrix.py 9f41f298bfe1
scripts/apply_bio_projection.py 8086b16f14ac  scripts/baseline_val_select_p0.py 8ca1de02401f
scripts/extract_flat_baseline.py 6b647b45bd02 scripts/run_baseline_p0_matrix.py 370b61d1a2f9
scripts/run_modern_baseline_p0.py 3035d2cd75ab val_split.py 95e415c6f43b
```

## 2. Changes (unified diff against `_orig/`)

**Edited files.** Line counts are added / removed. Every quaternary branch is guarded by `code_alphabet == quaternary`, so the binary path runs the original statements.

| file (new sha12) | +/− | what changed |
|---|---|---|
| `baseline/base_model.py` (29ee8dab678a) | +69 / −1 | Imports `quaternary`. Adds `--code_alphabet` with `default=SUPPRESS`, so the key is absent from binary configs; `main()` also drops an explicit `binary`. The shared Linear head width comes from `Q.head_width` (equals `bit` for binary). Adds `_extract_bases` (argmax → int8 [N,15]), `evaluate_base_index_retrieval_model` (raw nucleotide Hamming), and a quaternary branch of `start_eval_process`. |
| `baseline/BiHalf.py` (11aa88a1c267) | +23 / −4 | Head 60 logits. `training_codes` uses the balanced Hungarian assignment `Q.bihalf_quaternary_assign`. Proxy penalty is logged as Σ‖z−t‖²/(N·15). Inference returns `base_logits` (argmax). |
| `baseline/CIBHash.py` (e183e56a45ab) | +30 / −7 | `quaternary_codes(logits)` gives a deterministic argmax t forward and identity-to-s backward. Categorical KL with the opposite view detached; NT-Xent unchanged. |
| `baseline/CIMON.py` (cbd643cfd793) | +22 / −6 | v = s replaces tanh. H_s = ⟨s,s⟩/(45/4). New `SEM_CON_Loss_Quaternary` computes W·\|S\|·(1.5·(H − (2S+1)/3))² with W and S from the original arrays. NCE on normalize(s). |
| `baseline/GreedyHash.py` (f336a2abdfb7) | +61 / −9 | Code = z + (t − z).detach() (identity backward in z). `greedyhash_quaternary_loss`: same half-pair cosine MSE, plus 0.1·mean ‖z_ij − t_ij‖³ per position. |
| `baseline/HHCH.py` (937768561a6d) | +48 / −15 | Quaternary training branch: s feeds the hyperbolic head; quantiser compares s against t. |
| `baseline/modern_unsupervised.py` (e7305a40a6f1) | +75 / −7 | SDC head: BN on 60 logits, `continuous_code` = z, plus `quantization_target` = t. `sdc_loss(..., quantization_target=None)`: binary still uses sign(codes). HHCH head: 60 logits without tanh, `encode_hash` = s, projection `Linear(45,128)`. `hhch_quaternary_quantization_loss` = ½·2·Σ logcosh(‖s−t‖); `hhch_loss_quaternary`. |
| `baseline/MLS3RDUH.py` (3704e1b39be5) | +16 / −3 | s replaces tanh. `LogCoshLossQuaternary` = logcosh(1.5·(H_s − (2S+1)/3)), sum / B². |
| `baseline/OH.py` (2b36688b7e3f) | +50 / −13 | Binary head 60 logits; code = s + (t − s).detach() (probability-backward). Overview similarity is ⟨t, T⟩ / (15·τ). B queue initialised with uniform random **valid** t codes. Inference returns `base_logits`. Binary keeps `bit` as code width and match normaliser. |
| `baseline/SDC.py` (cf91490298f3) | +9 / −0 | Passes `quantization_target` (first view) to `sdc_loss`. |
| `baseline/CroVCA.py` (585624409350) | +66 / −10 | BN on 60 logits; `continuous_code` = z. `crovca_quaternary_loss`: symmetric per-position CE against the detached argmax teacher, summed and divided by B·30; MCR on z with b = 45. |
| `scripts/baseline_val_select_p0.py` (cb64022cd3eb) | +31 / −1 | Quaternary checkpoints are scored by raw 15-base mAP@R on argmax bases (no projection). The binary entry is `None`. `bit_pair_mapping` text is stated per arm. |
| `scripts/run_modern_baseline_p0.py` (d23b3a702001) | +13 / −0 | `--code-alphabet {binary,quaternary}`. Quaternary appends `--code_alphabet quaternary` to the trainer extra, adds `_q4` to the trial slug, and requires `validation_sensitivity`. Binary commands and digests are unchanged. |

**New files.**

| file | lines | purpose |
|---|---|---|
| `baseline/quaternary.py` (106df113f566) | 250 | The shared representation: H, z / s / t, canonical map, `head_width`, categorical KL, rotated floor/ceil quotas, Hungarian assignment plus the custom BiHalf backward, valid random hard codes, T(S), κ. |
| `ndb/ndb_extract_estar.py` | 132 | E\* codes for the SR population as raw int8 bases. Binary: sign then packing. Quaternary: argmax. |
| `ndb/apply_gf.py` | 55 | The **same** `gf_batch_project_to_valid`, imported read-only from stageRA, in its own process. |
| `ndb/run_ndb_lane.sh` | — | One GPU per lane: driver `--stage selection` → extraction → GF, run per cell. Per-cell timeout; exits with the child status; writes `rc=` lines. |
| `ndb/harness.py`, `ndb/probe_cli.py`, `ndb/tests/{conftest,test_ndb_checks}.py`, `ndb/mutants.json`, `ndb/run_mutants.py` | — | Tests and mutants (§3). |

## 3. Tests: 31 passed; 11 of 11 paired mutants detected

**How they were run.**

```
CUDA_VISIBLE_DEVICES="" python -m pytest -p no:cacheprovider --basetemp=<scratchpad>/ndb_pytest/full ndb/tests/test_ndb_checks.py
python ndb/run_mutants.py --work <scratchpad>/ndb_pytest/mutants --out ndb/MUTANT_RESULTS.json
```

- The suite took 164 s; the mutants took 2 min 21 s. Both ran sequentially.
- Each basetemp was deleted afterwards.
- Each mutant ran on its own copy, with one exact-once string replacement.
- A mutant counts as detected only if pytest exits 1 **and** the target node is `FAILED`.
- An unmutated control copy passed all target nodes first (11 passed).

| check | tests | result | paired mutant (file) | detected by |
|---|---|---|---|---|
| C1 binary default path | 9 × `test_c1_binary_invariance[m]`, plus `test_c1_binary_cli_and_config_unchanged` | pass | M1: OH binary `match_norm = bit*2` (OH.py) | loss list differs (16.8… vs 17.6…) |
| C2 canonical map + packing | `test_c2_…` | pass | M2: `as_positions` reshaped column-major (quaternary.py) | base array mismatch |
| C3 basis H | `test_c3_…` | pass | M3: third column normalised by √11 (quaternary.py) | HᵀH ≠ I |
| C4 shape / finite / gradient | 9 × `test_c4_quaternary_training_step[m]`, plus `test_c4_gradient_surrogates_and_continuous_terms` | pass | M4: GreedyHash code = t + 0·z, so no gradient (GreedyHash.py) | STE gradient ≠ gradient of z |
| C5 SDC soft range + quantisation formula | `test_c5_…` | pass | M5: `sdc_loss` ignores the quantisation target (modern_unsupervised.py) | quantisation ≠ mean(1 − cos(z,t)) |
| C6 CIMON weights unchanged | `test_c6_…` | pass | M6: weights from \|T(S)\| instead of \|S\| (CIMON.py) | formula mismatch |
| C7 CIBHash detach, per direction | `test_c7_…` | pass | M7: detach removed (quaternary.py) | view-2 gradient ≠ 0 |
| C8 BiHalf quotas | `test_c8_…` | pass | M8: quota `<=` remainder (quaternary.py) | quota spread 2 ≠ 1 |
| C9 coding rate at actual dimension | `test_c9_…` | pass | M9: MCR on 60-d logits (CroVCA.py) | ≠ direct b = 45 logdet |
| C10 OH queue | `test_c10_…` | pass | M10: B queue randn (OH.py) | rows are not valid vertices |
| C11 split identity | 3 × `test_c11_…[ds]` | pass | M11: carve seed + 1 (val_split.py) | membership differs |

What each check verifies (all on CPU):

- **C1.** See §4. Also verified:
  - the parsed trainer configs of all nine methods,
  - the config `main()` hands to `init_experiment` (both without the flag and with an explicit `--code_alphabet binary`),
  - the driver's binary extra, trial names and stage-1 trainer command for 27 method × dataset cells.

  All are identical to `_orig`. The quaternary driver facts carry the flag and the `_q4` slug.
- **C2.**
  - Bit pairs → bases agree across `bm.signed_bits_to_base_indices` and the three SR packers (loaded verbatim via `ast` from `stageLDC/ldc.py`, `srb_dna_rescore.py`, `nf_common.py`).
  - Argmax of one_hot(k) = k, and logit column 4j+k gives position j / base k.
  - Letters and GC table agree: `bio_constraints` A=0 C=1 G=2 T=3, `_IS_GC=[0,1,1,0]`, and the GF module's own `_IS_GC` matches.
  - `_extract_bases` returns int8 [N,15] in 0..3.
- **C3.**
  - HᵀH = I and HHᵀ = I − 11ᵀ/4.
  - Hard cosine = 1 − 4d/(3L): exhaustive at L=2, 500 sampled pairs at L=15.
  - All nine quaternary loss terms and their input gradients are unchanged under a random 3×3 rotation of H.
- **C4.**
  - A real `_train_model` epoch per method on synthetic features gives finite losses and non-zero gradients.
  - The offset gradient Σ_k ∂L/∂ℓ_jk is 7e-12 to 7e-9 (< 1e-5).
  - Probe shapes are [16,15,4] (60 for the shared heads).
  - STE gradients: CIBHash / OH equal the s-gradient; GreedyHash equals the z-gradient; BiHalf matches the custom backward formula.
  - Seven continuous terms pass a float64 `gradcheck`.
- **C5.**
  - Counterexample p=[.4,.2,.2,.2], q=[.1,.3,.3,.3] gives cos = −1.
  - z reaches −1, while the hard minimum is −1/3.
  - Beta(5,5) mass below −1/3 is 0.14485, both from the CDF and from 1e5 `_sdc_beta_quantiles`.
  - Formula check only, with no binary-equality gate: calibration with the same targets, order, pairing and L1, and quantisation = mean(1 − cos(z,t)).
- **C6.**
  - S₁, S₂, W₁, W₂ are byte-equal between the binary and quaternary runs.
  - The κ form equals the H′ form.
  - A negative pair keeps its full weight W.
- **C7.**
  - KL(p₁‖sg p₂) gives zero gradient to view 2 and non-zero to view 1. This is tested per direction, as corrected.
  - KL(p,p) = 0 and KL ≥ 0.
  - The forward pass is deterministic and the RNG state is unchanged.
- **C8.**
  - For N = 1..33 and all 15 positions: counts equal the quotas, Σ = N, spread ≤ 1, rotated by position.
  - Hungarian equals brute force for N ≤ 8.
  - The assignment is invariant to a per-row offset.
  - The 2-class transport reproduces today's Bi-half sort split.
- **C9.**
  - MCR diversity equals a direct float64 logdet with b = 45; the matrix is positive definite.
  - The rate is finite for 256 uniform hard codes.
  - Uniform logits give alignment ln 2.
- **C10.**
  - Every B-queue row is a valid vertex.
  - Softmax(⟨t,T⟩/(15τ)) equals softmax(match/(15τ)).
  - `overview` matches a manual computation.
- **C11.** Carved val / opt-train on the substitute caches are 500/4500 (Flickr), 1050/9450 (NUS) and 1000/9000 (COCO). They match the SR template `q_paths` / `g_paths` **in order**.

## 4. Binary invariance per method

For each method, `ndb/harness.py` ran the method's **real** `_train_model` for one epoch on a fixed synthetic batch (CPU, 1 thread, seed 0), once with `_orig/` and once with the edited copy. Only logging, evaluation and checkpoint writing were stubbed.

| method | steps | logged losses | gradients (all params, every step) | final params + buffers | probe codes |
|---|---|---|---|---|---|
| bihalf | 3 (32,32,6) | identical | identical | identical | identical |
| cibhash | 2 | identical | identical | identical | identical |
| cimon | 4 (+ S/W identical) | identical | identical | identical | identical |
| greedyhash | 3 | identical | identical | identical | identical |
| hhch | 2 | identical | identical | identical | identical |
| mls3rduh | 1 | identical | identical | identical | identical |
| oh | 2 | identical | identical | identical | identical |
| sdc (paper_cache2v) | 2 | identical | identical | identical | identical |
| crovca | 1 | identical | identical | identical | identical |

All comparisons are exact (`==` / `torch.equal`), and the binary config never contains `code_alphabet`.

The harness uses test-only overrides, identical in both arms, purely to keep CPU runs small:
- CIMON `num_clusters` = 8
- HHCH clusters = [8, 4, 2]
- synthetic N per method

## 5. Smoke run: GreedyHash, Flickr, both arms, 10 epochs, one GPU

```
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv     # pick an idle GPU <G>
mkdir -p /home/yschoi/gdna_ndb_runs/smoke/logs
tmux new-session -d -s ndb_smoke "bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G> /home/yschoi/gdna_ndb_runs/smoke 10 greedyhash:Flickr25k:binary greedyhash:Flickr25k:quaternary; echo rc=\$? > /home/yschoi/gdna_ndb_runs/smoke/logs/tmux.status"
```

The lane script runs this command per cell, from `/home/yschoi/gdna_ndb_dev`, with `CUDA_VISIBLE_DEVICES=<G>`:

```
python scripts/run_modern_baseline_p0.py --protocol-mode validation_sensitivity --stage selection \
  --variant greedyhash --dataset Flickr25k --bit 30 --seed 42 --device cuda:0 \
  --cache-dir /home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f --dataset-root /home/yschoi/GroundedDNA/dataset \
  --model-root /home/yschoi/gdna_ndb_runs/smoke/params --result-root .../smoke/result --compress-root .../smoke/compress \
  --code-alphabet {binary|quaternary} --allow-main-ineligible-smoke --max-epoch 10 --allow-nonstandard-protocol
```

It then runs `ndb/ndb_extract_estar.py --selection-json <result>/<day>/<trial>/p0_selection_only.json …` and `ndb/apply_gf.py`. Both were dry-run checked on CPU; the binary command carries no `--code_alphabet`.

**Pass criteria.**
- `rc=0` for both cells in `logs/lane_gpu<G>.status` and `tmux.status`.
- `epoch_004.pth` and `epoch_009.pth` exist for both trials (`greedyhash_flickr25k_…`, `greedyhash_q4_flickr25k_…`).
- `eval_val_epoch_{004,009}.json`: quaternary has `code_alphabet: quaternary` and `base_4ary`; binary has `base_2bit`.
- `p0_selection_only.json` has `best_epoch` ∈ {4, 9}; the quaternary per-epoch entries are tagged `quaternary`.
- The binary `config.json` has no `code_alphabet`.
- `codes/*_s42.npz` hold `q_bases` [500,15] and `g_bases` [4500,15], int8, values 0..3.
- `_gf.npz` compliance is 1.0.
- No `Traceback` in `logs/*.log`.

Expected time: a few minutes per arm. The measured binary GreedyHash Flickr stage 1 took 1.5 min for 60 epochs; start-up, selector, extraction and GF are not yet measured.

## 6. Full matched run: 9 methods × 3 datasets × 2 arms, seed 42 (54 cells)

Each lane is one GPU, and the lanes are balanced by measured stage-1 time (longest first). Lanes 0, 2 and 4 run the binary arm; lanes 1, 3 and 5 run the quaternary arm. Use `-` for the author horizon. Replace `<Gi>` with idle GPUs after checking `nvidia-smi`.

```
mkdir -p /home/yschoi/gdna_ndb_runs/full/logs
L=/home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh; O=/home/yschoi/gdna_ndb_runs/full
tmux new-session -d -s ndb_l0 "bash $L <G0> $O - cimon:MSCOCO:binary hhch:NUSWIDE:binary bihalf:MSCOCO:binary mls3rduh:NUSWIDE:binary mls3rduh:MSCOCO:binary cibhash:MSCOCO:binary sdc-paper:Flickr25k:binary cibhash:Flickr25k:binary crovca:NUSWIDE:binary; echo rc=\$? > $O/logs/tmux_l0.status"
tmux new-session -d -s ndb_l1 "bash $L <G1> $O - cimon:MSCOCO:quaternary hhch:NUSWIDE:quaternary bihalf:MSCOCO:quaternary mls3rduh:NUSWIDE:quaternary mls3rduh:MSCOCO:quaternary cibhash:MSCOCO:quaternary sdc-paper:Flickr25k:quaternary cibhash:Flickr25k:quaternary crovca:NUSWIDE:quaternary; echo rc=\$? > $O/logs/tmux_l1.status"
tmux new-session -d -s ndb_l2 "bash $L <G2> $O - cimon:NUSWIDE:binary hhch:MSCOCO:binary oh:Flickr25k:binary sdc-paper:NUSWIDE:binary bihalf:NUSWIDE:binary greedyhash:MSCOCO:binary bihalf:Flickr25k:binary mls3rduh:Flickr25k:binary crovca:MSCOCO:binary; echo rc=\$? > $O/logs/tmux_l2.status"
tmux new-session -d -s ndb_l3 "bash $L <G3> $O - cimon:NUSWIDE:quaternary hhch:MSCOCO:quaternary oh:Flickr25k:quaternary sdc-paper:NUSWIDE:quaternary bihalf:NUSWIDE:quaternary greedyhash:MSCOCO:quaternary bihalf:Flickr25k:quaternary mls3rduh:Flickr25k:quaternary crovca:MSCOCO:quaternary; echo rc=\$? > $O/logs/tmux_l3.status"
tmux new-session -d -s ndb_l4 "bash $L <G4> $O - oh:NUSWIDE:binary oh:MSCOCO:binary cimon:Flickr25k:binary hhch:Flickr25k:binary sdc-paper:MSCOCO:binary cibhash:NUSWIDE:binary greedyhash:NUSWIDE:binary greedyhash:Flickr25k:binary crovca:Flickr25k:binary; echo rc=\$? > $O/logs/tmux_l4.status"
tmux new-session -d -s ndb_l5 "bash $L <G5> $O - oh:NUSWIDE:quaternary oh:MSCOCO:quaternary cimon:Flickr25k:quaternary hhch:Flickr25k:quaternary sdc-paper:MSCOCO:quaternary cibhash:NUSWIDE:quaternary greedyhash:NUSWIDE:quaternary greedyhash:Flickr25k:quaternary crovca:Flickr25k:quaternary; echo rc=\$? > $O/logs/tmux_l5.status"
```

**Expected wall time.**
- The measured D6 binary stage-1 total is about 151 GPU-min per arm: COCO 62, NUS 61, Flickr 29.
  - The largest cells are CIMON COCO / NUS at about 18 min each, then OH at 12–13 min and HHCH at 10–11 min.
- I assumed the quaternary arm costs about the same. BiHalf adds 15 Hungarian solves of 32×32 per step on CPU; this was not measured on GPU.
- With an assumed ~3 min per cell for start-up, selector, extraction and GF (not measured), the total is ≈ 464 GPU-min.
- On 6 lanes that is **≈ 77 min wall**. On 3 GPUs, concatenate the lane pairs: ≈ 2.6 h.

**Disk.**
- Every-5-epoch checkpoints are kept. The unpruned peak is ≈ 24.5 GB, of which OH is ≈ 20.5 GB (85 MB × 40 × 6).
- Free space on `/` is 69 GB now.
- The non-E\* OH checkpoints can be pruned after each selection.

## 7. Not implemented as specified, or still open

1. **Substitute caches are ineligible for the driver's main panel.** The decode-failure audit fails: meta lacks the failed-decode count and indices, and `hf_provenance` is a string. Every NDB run therefore needs `--allow-main-ineligible-smoke` and is labelled main-ineligible, consistent with a substitute-feature exploratory study. Both arms carry the same label.
2. **The matrix runner is not used or edited.** `run_baseline_p0_matrix.py` pins implementation digests and expects stage-all (refit / extraction) manifests. `ndb/run_ndb_lane.sh` replaces it.
   - `/data/…/tmux_run.sh` cannot be read (EIO), so plain `tmux` plus `rc=` status files are used.
   - The lane script and the quaternary path through `start_eval_process`, the selector, `ndb_extract_estar.py` and `apply_gf.py` were **not executed** on CPU, because supervision limited synthetic work to the named properties. They are dry-run / parse-checked only, and the §5 smoke is their first execution.
3. **Supervision reporting notes.**
   - CIMON / MLS3RDUH κ = 3/2 restores the residual **range**, not loss or gradient equivalence. The effective H′ = (2/15)Σ_j p_aj·p_bj − 1 is **−1/2 under uniform categorical predictions**, versus binary's neutral 0. This baseline shift is part of the adaptation.
   - The BiHalf N·15 proxy denominator is as accepted. Rotated quotas balance each position (spread ≤ 1) but **do not promise equal per-base totals across positions**.
   - SDC calibration and NT-Xent keep their formulas, targets, order and pairing, but their values and gradients differ from binary (45 vs 30 dims). There is no equality gate.
4. **Inference rule.** BiHalf quaternary inference is the argmax of the unconstrained logits, not the batch assignment. This mirrors the release's sign(U).
5. **GPU memory was not measured.** The quaternary heads add at most 0.5 MB of parameters (OH 2048×30 extra).
6. **D6 source pins.** The copied driver files are the current main-tree working copies. `run_modern_baseline_p0.py` (`3035d2cd`) and `run_baseline_p0_matrix.py` (`370b61d1`) are not the D6 consumer pin `003d1001`; I did not check which file that pin names. The binary rerun is therefore today's code on the substitute cache, not a bit-for-bit replay of D6.

## 8. Addendum (2026-12-02 23:00 KST): pre-launch mechanical fixes

These are the two fixes supervision asked for. No model maths changed and no test campaign was added. All work was CPU-only in `/home/yschoi/gdna_ndb_dev`.

### 8.1 `ndb/run_ndb_lane.sh` v2

- New sha256: `9e78d06548a5…`. The v1 sha256 was `4312a542f382…`.
- The full unified diff is in `/home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.v1_to_v2.diff` (sha256 `e48afdb5…`): +147 / −33 lines, effectively a rewrite of the control flow.
- The per-cell steps are unchanged: driver `--stage selection` → `ndb_extract_estar.py`, which re-checks the E\* checkpoint sha256 recorded in the selection JSON → `apply_gf.py`.

What changed:

- **New usage:** `run_ndb_lane.sh GPU LANE_ROOT SMOKE_EPOCHS|- EXEC_MANIFEST_SHA256 CELL...`. Cell specs are validated before anything else runs.
- **Lane root rules.**
  - `LANE_ROOT` must not exist (rc 6). It is created with `mkdir` (exclusive), and all of the lane's params, results, codes and logs live under it.
  - The six lanes use `/home/yschoi/gdna_ndb_runs/full/lane{0..5}`. `/home/yschoi/gdna_ndb_runs/full` itself must not exist before launch; the launch block checks this.
- **Removed `ls -t | head -1`.** Each cell now needs:
  - **0** selection-JSON candidates for its trial tag, no log and no codes before the driver runs (otherwise rc 8);
  - **exactly 1** candidate after the driver succeeds (0 gives rc 3, several give rc 9).

  The tag pattern is `<slug>[_q4]_<dataset>_30b_P0s1_seed42_p*`, so the binary and `_q4` trials cannot match each other.
- **Selection record:** `{"cell", "rc", "selection_json", "best_epoch"}` is appended to `LANE_ROOT/logs/lane_selection.jsonl` for every cell.
- **No overwrites:** `set -o noclobber`. Each cell log is created exclusively; extraction and GF already refuse existing outputs.
- **Executed-code manifest:**
  - `ndb/EXEC_MANIFEST.json` must hash to the given sha256, and `ndb/verify_exec_manifest.py` must match every file. This is checked at lane start (a mismatch means no cell runs, rc 7, every cell listed as not started) and again at lane end or on a signal.
  - An end mismatch writes `lane_results=INELIGIBLE`.
  - Both results go to the lane status.
- **Status:** `LANE_ROOT/logs/lane.status` gets:
  - `start` and `rc=` lines per cell,
  - `failed_cells=` and `not_started_cells=`,
  - both manifest results,
  - `lane done rc= reason=`.

  The lane exits with the last non-zero cell rc.
- **Signals:** each step runs in the background followed by `wait`, so SIGTERM / INT / HUP (for example from your outer `timeout 14400`) reaches the trap at once. The trap:
  - sends TERM to the running step (`timeout` forwards it to the driver / trainer group),
  - records the cell as `interrupted_<SIG>`,
  - writes the summary and the end-manifest result,
  - exits with 124.
- **Per-cell timeouts:** 3 h for the driver, 1 h each for extraction and GF.
- **Full-run cell check:** the driver itself enforces the complete author-horizon 5-epoch grid and normal exit (`_load_verified_selection_artifact`, expected horizon / period). The smoke-only epoch-004 / 009 / best-9 criteria do not apply to the full run.

### 8.2 `ndb/EXEC_MANIFEST.json`

- sha256 **`35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643`**, **42 files**.
- Built by `ndb/build_exec_manifest.py` (sha256 `b20065c7…`). It traces the real import sets in fresh interpreters using `runpy` with a non-main name, so no `main()` runs, plus the lazy imports the code reaches:
  - **Process 1 (25 files under `gdna_ndb_dev`):** the driver, `python -m baseline.base_model` with all nine method modules, the selector and `ndb_extract_estar.py`.
    - `baseline/{__init__, base_model, quaternary, modern_unsupervised, asset_provenance, cache_provenance, execution_environment}` and the nine method files.
    - `dna_utils/{__init__, runtime_environment, bio_constraints, csv_logger, dna_code_utils, text_description_processor, training_utils, visualization, vlm_qwen25_descriptions}`.
    - `val_split.py`.
  - **Process 2:** `apply_gf.py` → `stageRA/slot_aware_projection.py` plus the **8 textdiag `dna_utils` files** it really loads: `__init__`, `bio_constraints` (`d523a9a2…`, the textdiag worktree's own copy), `csv_logger`, `dna_code_utils`, `text_description_processor`, `training_utils`, `visualization`, `vlm_qwen25_descriptions`.
  - **Explicit:** `run_ndb_lane.sh`, `verify_exec_manifest.py`, `apply_gf.py`, `ndb_extract_estar.py`, the driver, the selector, and the wrapper `stageT2CT/tmux_local_run.sh` (`ada5d874…`).
- Interpreter and torch / numpy / scipy / scikit-learn versions are recorded but not verified.
- The builder refuses to include anything from `_orig/`, and process 1 loaded no textdiag modules.
- **Freeze requirement:** the 8 textdiag `dna_utils` files, `slot_aware_projection.py` and the wrapper live in the shared textdiag tree. They must not change during the run; if they do, the end check marks that lane ineligible.

### 8.3 Dry checks (CPU only; scratch roots, since deleted)

| check | command (essentials) | result |
|---|---|---|
| (a) **pre-existing lane root** | lane with an existing scratch root holding a sentinel file | rc 6, "lane root … already exists; refusing"; root contents untouched (only the sentinel); nothing ran |
| (b) wrong manifest sha | fresh scratch root, expected sha = 0…0, 2 cells | rc 7; `exec_manifest_start=MISMATCH`, refusing to start, `not_started_cells=` both cells, end `MISMATCH` → `lane_results=INELIGIBLE` |
| (c1) start OK, failure bookkeeping | GPU hidden (`GPU=""`), 1 cell | `exec_manifest_start=OK files=42 ok=42`; the driver ran, and the trainer refused at its CUDA check (no training, 0 checkpoints); cell `rc=1`; JSONL `{"rc": 1, "selection_json": null}`; `failed_cells` lists it; `not_started_cells=none`; end OK |
| (c2) outer timeout | `timeout -s TERM 6` around a 2-cell lane, GPU hidden | first cell `rc=interrupted_TERM`, `not_started_cells=` second cell, end OK, `lane done rc=124 reason=signal_TERM`; no surviving processes |

### 8.4 The six launch commands

Before launching:
- Pick six idle GPUs with `nvidia-smi`.
- Check `/home/yschoi/gdna_ndb_runs/full` does not exist: `test ! -e /home/yschoi/gdna_ndb_runs/full`.
- Create a new state directory: `mkdir /home/yschoi/gdna_ndb_runs/tmux_full`.

Each lane is wrapped in `timeout 14400` inside your wrapper. Replace `<G0>`–`<G5>` with the GPU ids.

```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_ndb_runs/tmux_full /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh ndb_full_l0 timeout 14400 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G0> /home/yschoi/gdna_ndb_runs/full/lane0 - 35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643 cimon:MSCOCO:binary hhch:NUSWIDE:binary bihalf:MSCOCO:binary mls3rduh:NUSWIDE:binary mls3rduh:MSCOCO:binary cibhash:MSCOCO:binary sdc-paper:Flickr25k:binary cibhash:Flickr25k:binary crovca:NUSWIDE:binary
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_ndb_runs/tmux_full /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh ndb_full_l1 timeout 14400 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G1> /home/yschoi/gdna_ndb_runs/full/lane1 - 35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643 cimon:MSCOCO:quaternary hhch:NUSWIDE:quaternary bihalf:MSCOCO:quaternary mls3rduh:NUSWIDE:quaternary mls3rduh:MSCOCO:quaternary cibhash:MSCOCO:quaternary sdc-paper:Flickr25k:quaternary cibhash:Flickr25k:quaternary crovca:NUSWIDE:quaternary
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_ndb_runs/tmux_full /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh ndb_full_l2 timeout 14400 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G2> /home/yschoi/gdna_ndb_runs/full/lane2 - 35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643 cimon:NUSWIDE:binary hhch:MSCOCO:binary oh:Flickr25k:binary sdc-paper:NUSWIDE:binary bihalf:NUSWIDE:binary greedyhash:MSCOCO:binary bihalf:Flickr25k:binary mls3rduh:Flickr25k:binary crovca:MSCOCO:binary
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_ndb_runs/tmux_full /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh ndb_full_l3 timeout 14400 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G3> /home/yschoi/gdna_ndb_runs/full/lane3 - 35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643 cimon:NUSWIDE:quaternary hhch:MSCOCO:quaternary oh:Flickr25k:quaternary sdc-paper:NUSWIDE:quaternary bihalf:NUSWIDE:quaternary greedyhash:MSCOCO:quaternary bihalf:Flickr25k:quaternary mls3rduh:Flickr25k:quaternary crovca:MSCOCO:quaternary
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_ndb_runs/tmux_full /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh ndb_full_l4 timeout 14400 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G4> /home/yschoi/gdna_ndb_runs/full/lane4 - 35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643 oh:NUSWIDE:binary oh:MSCOCO:binary cimon:Flickr25k:binary hhch:Flickr25k:binary sdc-paper:MSCOCO:binary cibhash:NUSWIDE:binary greedyhash:NUSWIDE:binary greedyhash:Flickr25k:binary crovca:Flickr25k:binary
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_ndb_runs/tmux_full /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh ndb_full_l5 timeout 14400 bash /home/yschoi/gdna_ndb_dev/ndb/run_ndb_lane.sh <G5> /home/yschoi/gdna_ndb_runs/full/lane5 - 35e62335b3fec23705d2bb01b249840efecb996881859a567e66d53930cb3643 oh:NUSWIDE:quaternary oh:MSCOCO:quaternary cimon:Flickr25k:quaternary hhch:Flickr25k:quaternary sdc-paper:MSCOCO:quaternary cibhash:NUSWIDE:quaternary greedyhash:NUSWIDE:quaternary greedyhash:Flickr25k:quaternary crovca:Flickr25k:quaternary
```

Expected lane wall time: about 77 min each, far inside `timeout 14400`.

Per-lane evidence after the run:
- `full/lane<i>/logs/lane.status`: `rc=` per cell, `failed_cells=`, `not_started_cells=`, `exec_manifest_start/end=`.
- `full/lane<i>/logs/lane_selection.jsonl`.
- `full/lane<i>/codes/*_s42{,_gf}.npz`.
- The wrapper's `tmux_full/ndb_full_l<i>.status`.

### 8.5 Wording corrections to §§1–7

1. **"Raw 15-base mAP@R" (the E\* criterion).** It is the stable-sort AP@R of the baseline evaluator (`_evaluate_distance_matrix`). This is separate from the final tie-aware AP@R used for GF codes downstream.
2. **What `--allow-main-ineligible-smoke` bypasses (§7.1).** Two gaps on the substitute caches: the decode-failure record gap and the immutable HF-provenance gap. The NDB run is an exploratory comparison of today's code on the substitute cache. It is not a D6 reproduction.
3. **MLS3RDUH is an adaptation, not an analogue.** It has the same target remap / κ adaptation and the same −1/2 neutral-point shift as CIMON (§7.3).
4. **Official split files are read.** The driver's provenance step hashes `train.txt`, `test.txt` and `database.txt`. So "no official file access at all" is wrong; the correct statement is "no evaluation on the official test split" (stage 1 / `--stage selection` only).
