# Main-folder source replacement and old PIN files (2026-12-12)

The integration of `text-diag-2026-09` into `main` also updates the working folder `/home/yschoi/GroundedDNA` (the
"main folder" of the machine that ran the experiments): 13 source files are replaced and 5 are added, all taken from
the worktree `/home/yschoi/gdna_textdiag`. Stored PIN files of earlier stages name some of the replaced files by their
main-folder path. This note connects the old identities to the backup and to the new identities.

Status of this note: it was generated on 2026-12-12 08:00:09 KST, **before** the copy, and it is part of the records commit. The copy
tool refuses to run unless every old hash below matches the live file, and the push that publishes this note is made only
after the copy passed its checks. So when this note is read on `origin/main`, the hashes below are the ones that were
replaced. The time of the replacement and the per-path receipt are local records (section 5).

## 1. Rules

- Old PIN files, results and manifests are not changed. They stay the evidence of their runs.
- After the copy an old PIN file that names a replaced main-folder path no longer verifies there. That is expected. It is
  not repaired by editing the old hash or by skipping an identity check.
- Running an old scorer or tool against the updated main-folder files is **not** the same pinned reproduction as the
  recorded run. To replay an old run, bind the old source bytes explicitly (the commit or the backup named below).
- New use of the updated files needs a new PIN record and separate outputs. Old numbers are not relabelled.
- The old files are not restored into the main folder automatically.
- No number was re-measured for this integration.

## 2. Replaced files

Main folder before the copy: branch `arch-exp-2026-09`, HEAD `a2c58842192cad618616194e7033ad4cbc238797` (remote branches holding that commit: origin/arch-exp-2026-09).
Backup folder: `/home/yschoi/gdna_backups/merge_20261212` (local).

| File (main-folder path) | Old sha256 | Old bytes are held by | Backup of the old file | New sha256 | Stored PIN files naming it |
|---|---|---|---|---|---|
| `config.py` | `e7e74ed5c94a844b6e6c55c752519bf665c47eec807e2c92eab9164cd8b298d9` | commit `a2c58842` (git blob `3316dee3ae32`) | `before/config.py` | `0b4e952e89f79189ddbb305d783f1b1f7db215c0f552ded2da844e5fa542138e` | 0 |
| `dataloaders.py` | `fa7545908664502a5a4f20fe8d3441b42d5f441653d1310dc4fbf08c1bb14e27` | commit `a2c58842` (git blob `16917ab2bccc`) | `before/dataloaders.py` | `bcea1dd52efc38ba0fc62089e14bf1f1aaa6ad97de25985524dc03e70b1bce6b` | 8 files (8 record the old hash, 0 only another hash); 8 lines |
| `dna_utils/__init__.py` | `b20f32c8266c4bbdd4efa88fc1ce23bb17cacd7c76fa7ddcdd04437275c082e3` | commit `a2c58842` (git blob `3c3918a2e217`) | `before/dna_utils/__init__.py` | `385d762dc0332908c18c3a5beb1ba9421e51d49a106c4feba967cd70ec2152be` | 0 |
| `dna_utils/bio_constraints.py` | `f7863bd363ebe42989f232f550a0af837dde088abf01bada8a0c281f6f164030` | commit `a2c58842` (git blob `b7dc6e806b3d`) | `before/dna_utils/bio_constraints.py` | `d523a9a2ee11c976c85a3c0a6fcbd682fd2652053dbff793433bdf30d74b0a59` | 0 |
| `evaluation_siglip2.py` | `7cca26a04b1edc156955fdb721237c6cc69b3b60265b70606c241fb33619911d` | commit `a2c58842` (git blob `247b91539018`) | `before/evaluation_siglip2.py` | `72b4d24de0175b3c3c9b72f44c1040681c59134c9443c3762e770400adf505a0` | 123 files (118 record the old hash, 5 only another hash); 126 lines |
| `extraction_siglip2.py` | `1d10b3b0e065179f72e477edb98a37be77890040410c6b8a6f1fafc82ed9aab6` | commit `a2c58842` (git blob `a9fbc82ca087`) | `before/extraction_siglip2.py` | `cf7d920597751bfacb6755df4889082b6be1821751ba1888c60de0702ac303ee` | 0 |
| `loss_siglip2.py` | `e5af68a079ae95a9099f0f3a4015354895032223952362bcee9b320091c155ab` | commit `a2c58842` (git blob `b6606e5f333d`) | `before/loss_siglip2.py` | `5b9b712a7c4524dad78ec1758db016cb843ffe946c8f43a0d35b389f232d5640` | 0 |
| `model_siglip2.py` | `303e3f7b1f7e9ce961a0f9d18eb73b9c3278bfc9cf8a9de0dd561a03d54a00fa` | commit `a2c58842` (git blob `ba6253cb1bb4`) | `before/model_siglip2.py` | `98c510401924ecd3922a428bc948c8107387ca8210e504845658bfd6466ac0bb` | 8 files (8 record the old hash, 0 only another hash); 8 lines |
| `models/adapters.py` | `0aa62a08472ef29662480023747caf661104d70b006f14311be7ffc165c68c4a` | commit `a2c58842` (git blob `e2ed874baad7`) | `before/models/adapters.py` | `a36a49fc3981ccc955dcd4b303f81ce95b214fb0b657d8ee13c2f758e8d9aa59` | 8 files (8 record the old hash, 0 only another hash); 8 lines |
| `models/semantic_router.py` | `a332a95ec9dca63e4399036af46dd9b80f1e28be798d1ec18bddb259db045718` | commit `a2c58842` (git blob `2d6b20841c03`) | `before/models/semantic_router.py` | `94cfcf233ac9f52176720139384a0d80dad460fc9d2f874665afe7b1a6146bb6` | 8 files (8 record the old hash, 0 only another hash); 8 lines |
| `scripts/regen_viz_routing.py` | `60dda0c67a6e1955c159e690400720e87d6c3324c983e5d07a63a6821d9e1fc0` | commit `a2c58842` (git blob `ca3dc40d5183`) | `before/scripts/regen_viz_routing.py` | `6d8b08d527e967af8ad10c82d6ff9f1ecedb829095904e572b63529ff6dfb153` | 136 files (129 record the old hash, 7 only another hash); 139 lines |
| `scripts/slot_role_probe.py` | `380f6147f629dc2e416c2d1e2a2e5319ce7ec11a8227606007ef954cf642b88d` | commit `a2c58842` (git blob `0e91c6b81986`) | `before/scripts/slot_role_probe.py` | `bbd6571c7b1c635d67495f060eb8ae985e7a6ac88c52458cf4fc0190a5051cfe` | 0 |
| `train_siglip2.py` | `ac77f5b66ef13aa15ad254b2479e60d47966bb9b236f6d07e54766c911405684` | no commit (uncommitted variant; git blob id `911ba027b876`); backup and patch only | `before/train_siglip2.py` | `39b208302337f98ebfcc4e3f9102323cd0446ba5a1cbaead708a0ed18fd3aa38` | 0 |

The new bytes are the worktree files of the code commit on `text-diag-2026-09`, which the merge brings to `main`.

## 3. Added files

| File | sha256 |
|---|---|
| `dna_utils/anchor_memory.py` | `5557052ef461b4dac9410008c555b65c10096bbe390c61f03b38119aff895b43` |
| `dna_utils/args_txt_sign.py` | `e890542004efbd9f048e3a475e1aeabb1e94c78903324e475becf279837d8544` |
| `dna_utils/caption_relation.py` | `6bbeb458350f5b10410641b883472a55d5b83f081d1242fdc2f7ff74fae67e48` |
| `dna_utils/clip_suffix_identity.py` | `0c6344867bf6d69d6ea339febee3142e4431856566e707830cf080f3c7c6fef9` |
| `models/sparse_ot.py` | `6fa00dcc68f27834bf93638cbeb94cfbe6b81f2fbc8e14b49fed403db77b1d25` |

## 4. The two files that most stage tools read from the main folder

- `evaluation_siglip2.py`: old `7cca26a04b1edc156955fdb721237c6cc69b3b60265b70606c241fb33619911d` -> backup `/home/yschoi/gdna_backups/merge_20261212/before/evaluation_siglip2.py` -> new `72b4d24de0175b3c3c9b72f44c1040681c59134c9443c3762e770400adf505a0`.
  The new version adds a projection-policy argument (the old policy `dp_base_hamming_v1` stays the default), checks base-index
  arrays before casting, and gives a non-default policy its own metadata and output suffix. The default path is kept,
  but this is a change of behaviour and of accepted input; it is not a proof of numerical equality.
- `scripts/regen_viz_routing.py`: old `60dda0c67a6e1955c159e690400720e87d6c3324c983e5d07a63a6821d9e1fc0` -> backup `/home/yschoi/gdna_backups/merge_20261212/before/scripts/regen_viz_routing.py` -> new `6d8b08d527e967af8ad10c82d6ff9f1ecedb829095904e572b63529ff6dfb153`.
  The new version loads the `dna_utils/args_txt_sign.py` helper of the same tree and repairs a sign that `args.txt` cannot express,
  using a nearby `config.pt` when it can be read; without one the values are left as parsed.

## 5. Time of the replacement and receipt (local records)

These are written after the commit that carries this note, so they are not in the repository:

- copy journal (intent and done line per path, with times): `/home/yschoi/GroundedDNA/docs/research_supervision_20261031/merge_20261212/run/G_copy_journal.jsonl`
- receipt (per path: times, backup re-verified against the old hash, live file re-verified against the new hash):
  `/home/yschoi/GroundedDNA/docs/research_supervision_20261031/merge_20261212/run/G_SOURCE_PIN_TRANSITION_RECEIPT_20261212.md`
- the uncommitted lines that `train_siglip2.py` carried in the main folder: `/home/yschoi/gdna_backups/merge_20261212/train_siglip2.roleA_uncommitted.patch`

## 6. Stored PIN files that name a replaced main-folder path

Scanned: 353 PIN-like text files under `result/analysis/textdiag_2026-10/` (names containing `pin`; only files with a publication role were opened).
Paths are relative to that folder, one line per PIN file. `old` = every line of the file that names the path records the
old hash of section 2; `mixed` = one such line records the old hash and another line a different hash; `other` = no such
line records the old hash (an earlier state of the file, or no hash on the line).
The counts are what this scan matched (file names containing `pin`, files with a publication role, lines that name the
absolute main-folder path). They are cross-reference metadata, not an audited census of every record that depends on
these files.

### `dataloaders.py` (8 files, 8 lines)

```
old    stageCPDT/PINS_CPDT.txt
old    stageCPDT/PINS_CPDT_v1_d1456024_superseded_table_edit.txt
old    stageCPDT/PINS_CPDT_v2_9b1f6074_superseded_resolution_contract.txt
old    stageCURT/official/PINS_CURT.txt
old    stageCURT/official/v1_preserved/PINS_CURT_v1_0d7a15df.txt
old    stageROT/official/PINS_ROT.txt
old    stageROT/official/PINS_ROT_v1_3e7f96f3_superseded_postreview.txt
old    stageROT/official/verification/submitted_67195461/PINS_ROT.txt
```

### `evaluation_siglip2.py` (123 files, 126 lines)

```
old    stageBB/PINS_BB_FZ.txt
old    stageBB/PINS_BB_FZ_v3_f307e8a0.txt
old    stageBB/PINS_BB_VB2.txt
old    stageBB/PINS_BB_VB2_v3_4cb8d93a.txt
old    stageBB/PINS_BB_VTB2.txt
old    stageBB/PINS_BB_VTB2_v1_00a4f352.txt
old    stageBB/d0/PINS_BB_VB2D0.txt
old    stageBB/d0/PINS_BB_VB2D0_v2.txt
old    stageBB/d0/PINS_BB_VB2D0_v3.txt
old    stageBB/g1v16/PINS_G1V16.txt
other  stageBB/g1v16/gates_only_ref_pin_check_20261127.json
old    stageBB/g1v16/v1_preserved/PINS_G1V16_v1.txt
other  stageBB/make_bb_pins.sh
other  stageBB/out/ET2_20261125/ref_pin_check_VB2.json
other  stageBB/out/G1V15_smoke/fz/ref_pin_check.json
other  stageBB/out/G1V16_smoke/vb2/ref_pin_check.json
old    stageBB/vb2d0_score/draft0_preserved/unsubmitted_sr_pin_before_fake_runner/PINS_VB2D0_SR.json
old    stageBB/vb2d0_score/draft0_preserved/unsubmitted_sr_pin_before_fake_runner/PINS_VB2D0_SR.txt
old    stageBB/vb2d0_score/sr/PINS_VB2D0_SR.json
old    stageBB/vb2d0_score/sr/PINS_VB2D0_SR.txt
old    stageBB/wx/PINS_WX.txt
old    stageBB/wx/v1_preserved/PINS_WX_v1.txt
old    stageBB/wx/v1_preserved/PINS_WX_v1_in_place_360a46f4.txt
old    stageBB/wx/v2_preserved/PINS_WX_v2.txt
old    stageBI/PINS_BI.json
old    stageBI/PINS_BI.txt
old    stageCJ/PINS_CJ.txt
old    stageCJ/out/cells/PINS_at_start.txt
old    stageCJ/out/smoke/PINS_at_start.txt
old    stageEK/PINS_EK.txt
old    stageEK/PINS_EK_v1_a658e0b2.txt
old    stageEK/out/cells_BU0DE0/PINS_at_start.txt
old    stageEK/out/cells_BU0TKE/PINS_at_start.txt
old    stageEK/out/smoke/PINS_at_start.txt
old    stageLRM/PINS_LRM.txt
old    stageLRM/out/cells/PINS_at_start.txt
old    stageLRM/out/smoke/PINS_at_start.txt
old    stageMAQ/PINS_MAQ.txt
old    stageMAQ/PINS_MAQ_pre_b8a5111d_unused.txt
old    stageMAQ/PINS_MAQ_v1_02a4a4ac.txt
old    stageMAQ/PINS_MAQ_v2_ea3aa743_run1.txt
old    stageMAQ/PINS_MAQ_v2pre_beb57ea4_unused.txt
old    stageQR/PINS_QR.txt
old    stageQR/out/cells_BU0DN0/PINS_at_start.txt
old    stageQR/out/cells_BU0QU0/PINS_at_start.txt
old    stageQR/out/smoke/PINS_at_start.txt
old    stageRO/score/PINS_ROSCORE.json
old    stageRO/score/PINS_ROSCORE.txt
old    stageRO/score/verification/submitted_8e1c039f/PINS_ROSCORE.json
old    stageRO/score/verification/submitted_8e1c039f/PINS_ROSCORE.txt
old    stageRO/score/verification/superseded_pin_303edbd0/PINS_ROSCORE.json
old    stageRO/score/verification/superseded_pin_303edbd0/PINS_ROSCORE.txt
mixed  stageSR/PINS_SR.json
mixed  stageSR/PINS_SR_attempt2_20261125.json
mixed  stageSR/PINS_SR_v1.json
old    stageSR/diag3/b0/PINS_B0.txt
old    stageSR/diag3/b0/PINS_B0_v1_eaf5e15b.txt
old    stageSR/diag3/b0/v1_preserved/PINS_B0_v1_eaf5e15b.txt
old    stageSR/tcrt/PINS_TCRT.txt
old    stageSR/tcrt/PINS_TCRT_v1_a76048e7.txt
old    stageSR/tcrt/v1_preserved/PINS_TCRT_v1_a76048e7.txt
old    stageSR/tcrtsr/PINS_TCRTSR.json
old    stageSR/tcrtsr/PINS_TCRTSR.txt
old    stageSR/tcsr/PINS_TCSR.json
old    stageSR/tcsr/PINS_TCSR.txt
old    stageSR/tcsr/PINS_TCSR_v0_1f9228d5_superseded.json
old    stageSR/tcsr/PINS_TCSR_v0_7faec3d2_superseded.txt
old    stageSR/tcsr/PINS_TCSR_v1_00761370_superseded.json
old    stageSR/tcsr/PINS_TCSR_v1_80f5d728_superseded.txt
old    stageSR/tcsr/v1_preserved/PINS_TCSR_v1_00761370.json
old    stageSR/tcsr/v1_preserved/PINS_TCSR_v1_80f5d728.txt
old    stageT2C/PINS_T2C.txt
old    stageT2CT/PINS_T2CT_CPDT2.txt
old    stageT2CT/PINS_T2CT_CURB.txt
old    stageT2CT/PINS_T2CT_CURT2.txt
old    stageT2CT/PINS_T2CT_GATE1.txt
old    stageT2CT/out/cpdt2/PINS_at_start.txt
old    stageT2CT/out/curb/PINS_at_start.txt
old    stageT2CT/out/curt2/PINS_at_start.txt
old    stageT2CT/out/gate1/PINS_at_start.txt
old    stageT2CT/score/PINS_T2SCORE.json
old    stageT2CT/score/PINS_T2SCORE.txt
old    stageTCX/PINS_TCX.txt
old    stageTCX/PINS_TCX_draft1_438ee145.txt
old    stageTCX/PINS_TCX_v1_98c4fa57.txt
old    stageTCX/PINS_TCX_v2_38e83d07.txt
old    stageTCX/PINS_TCX_v2pre2_eaa599d1_unused.txt
old    stageTCX/PINS_TCX_v2pre_90118c0b_unused.txt
old    stageTCX/PINS_TCX_v3pre2_1eb7533a_unused_G4_would_fail.txt
old    stageTCX/PINS_TCX_v3pre_25d8c484_unused.txt
old    stageTCX/out/smoke/PINS_at_smoke.txt
old    stageTCX/score/PINS_TCXSCORE.json
old    stageTCX/score/PINS_TCXSCORE.txt
old    stageTE/PINS_TE.txt
old    stageTE/PINS_TE_v1_78305581.txt
old    stageTE/out/cells/PINS_at_start.txt
old    stageTE/out/smoke/PINS_at_start.txt
old    stageTE/sr/PINS_TESR.json
old    stageTE/sr/PINS_TESR.txt
old    stageTF/PINS_TF.txt
old    stageTF/PINS_TF_v1_5bba9a8f.txt
old    stageTF/PINS_TF_v2_23183efb.txt
old    stageTF/PINS_TF_v3_6ccdafc4.txt
old    stageTF/PINS_TF_v4_2546e066.txt
old    stageTF/PINS_TF_v5_2ab7e622.txt
old    stageTF/out/cells/PINS_at_start.txt
old    stageTF/out/smoke/PINS_at_start.txt
old    stageTF/out/smoke_recheck_v2/PINS_at_start.txt
old    stageTF/sr/PINS_TFSR.json
old    stageTF/sr/PINS_TFSR.txt
old    stageTK/PINS_TK.txt
old    stageTK/out/cells/PINS_at_start.txt
old    stageTK/out/smoke/PINS_at_start.txt
old    stageTR/PINS_TR.txt
old    stageTR/out/cells/PINS_at_start.txt
old    stageTR/out/smoke/PINS_at_start.txt
old    stageTW/PINS_TW.txt
old    stageTW/PINS_TW_v1_039b0b1a.txt
old    stageTW/out/cells/PINS_at_start.txt
old    stageTW/out/smoke/PINS_at_start.txt
old    stageTW/probe/out_final/PINS_at_start.txt
old    stageTW/sr/PINS_TWSR.json
old    stageTW/sr/PINS_TWSR.txt
```

### `model_siglip2.py` (8 files, 8 lines)

```
old    stageCPDT/PINS_CPDT.txt
old    stageCPDT/PINS_CPDT_v1_d1456024_superseded_table_edit.txt
old    stageCPDT/PINS_CPDT_v2_9b1f6074_superseded_resolution_contract.txt
old    stageCURT/official/PINS_CURT.txt
old    stageCURT/official/v1_preserved/PINS_CURT_v1_0d7a15df.txt
old    stageROT/official/PINS_ROT.txt
old    stageROT/official/PINS_ROT_v1_3e7f96f3_superseded_postreview.txt
old    stageROT/official/verification/submitted_67195461/PINS_ROT.txt
```

### `models/adapters.py` (8 files, 8 lines)

```
old    stageCPDT/PINS_CPDT.txt
old    stageCPDT/PINS_CPDT_v1_d1456024_superseded_table_edit.txt
old    stageCPDT/PINS_CPDT_v2_9b1f6074_superseded_resolution_contract.txt
old    stageCURT/official/PINS_CURT.txt
old    stageCURT/official/v1_preserved/PINS_CURT_v1_0d7a15df.txt
old    stageROT/official/PINS_ROT.txt
old    stageROT/official/PINS_ROT_v1_3e7f96f3_superseded_postreview.txt
old    stageROT/official/verification/submitted_67195461/PINS_ROT.txt
```

### `models/semantic_router.py` (8 files, 8 lines)

```
old    stageCPDT/PINS_CPDT.txt
old    stageCPDT/PINS_CPDT_v1_d1456024_superseded_table_edit.txt
old    stageCPDT/PINS_CPDT_v2_9b1f6074_superseded_resolution_contract.txt
old    stageCURT/official/PINS_CURT.txt
old    stageCURT/official/v1_preserved/PINS_CURT_v1_0d7a15df.txt
old    stageROT/official/PINS_ROT.txt
old    stageROT/official/PINS_ROT_v1_3e7f96f3_superseded_postreview.txt
old    stageROT/official/verification/submitted_67195461/PINS_ROT.txt
```

### `scripts/regen_viz_routing.py` (136 files, 139 lines)

```
old    stageBB/PINS_BB_FZ.txt
old    stageBB/PINS_BB_FZ_v3_f307e8a0.txt
old    stageBB/PINS_BB_NEARFIX_20261125.txt
old    stageBB/PINS_BB_REALPATH_20261125.txt
old    stageBB/PINS_BB_REALPATH_20261125_v1_38a1328d.txt
old    stageBB/PINS_BB_VB2.txt
old    stageBB/PINS_BB_VB2_v3_4cb8d93a.txt
old    stageBB/PINS_BB_VTB2.txt
old    stageBB/PINS_BB_VTB2_v1_00a4f352.txt
old    stageBB/d0/PINS_BB_VB2D0.txt
old    stageBB/d0/PINS_BB_VB2D0_v2.txt
old    stageBB/d0/PINS_BB_VB2D0_v3.txt
old    stageBB/g1v16/PINS_G1V16.txt
other  stageBB/g1v16/gates_only_ref_pin_check_20261127.json
old    stageBB/g1v16/v1_preserved/PINS_G1V16_v1.txt
other  stageBB/make_bb_pins.sh
other  stageBB/make_nearfix_pins.sh
other  stageBB/out/ET2_20261125/ref_pin_check_VB2.json
other  stageBB/out/G1V15_smoke/fz/ref_pin_check.json
other  stageBB/out/G1V16_smoke/vb2/ref_pin_check.json
other  stageBB/realpath_dev_20261125/make_bb_pins_7714dca3_superseded.sh
old    stageBB/vb2d0_score/draft0_preserved/unsubmitted_sr_pin_before_fake_runner/PINS_VB2D0_SR.json
old    stageBB/vb2d0_score/draft0_preserved/unsubmitted_sr_pin_before_fake_runner/PINS_VB2D0_SR.txt
old    stageBB/vb2d0_score/sr/PINS_VB2D0_SR.json
old    stageBB/vb2d0_score/sr/PINS_VB2D0_SR.txt
old    stageBB/wx/PINS_WX.txt
old    stageBB/wx/v1_preserved/PINS_WX_v1.txt
old    stageBB/wx/v1_preserved/PINS_WX_v1_in_place_360a46f4.txt
old    stageBB/wx/v2_preserved/PINS_WX_v2.txt
old    stageBI/PINS_BI.json
old    stageBI/PINS_BI.txt
old    stageCJ/PINS_CJ.txt
old    stageCJ/out/cells/PINS_at_start.txt
old    stageCJ/out/smoke/PINS_at_start.txt
old    stageCPDT/PINS_CPDT.txt
old    stageCPDT/PINS_CPDT_v1_d1456024_superseded_table_edit.txt
old    stageCPDT/PINS_CPDT_v2_9b1f6074_superseded_resolution_contract.txt
old    stageCURT/official/PINS_CURT.txt
old    stageCURT/official/v1_preserved/PINS_CURT_v1_0d7a15df.txt
old    stageEK/PINS_EK.txt
old    stageEK/PINS_EK_v1_a658e0b2.txt
old    stageEK/out/cells_BU0DE0/PINS_at_start.txt
old    stageEK/out/cells_BU0TKE/PINS_at_start.txt
old    stageEK/out/smoke/PINS_at_start.txt
old    stageLRM/PINS_LRM.txt
old    stageLRM/out/cells/PINS_at_start.txt
old    stageLRM/out/smoke/PINS_at_start.txt
old    stageMAQ/PINS_MAQ.txt
old    stageMAQ/PINS_MAQ_pre_b8a5111d_unused.txt
old    stageMAQ/PINS_MAQ_v1_02a4a4ac.txt
old    stageMAQ/PINS_MAQ_v2_ea3aa743_run1.txt
old    stageMAQ/PINS_MAQ_v2pre_beb57ea4_unused.txt
old    stageQR/PINS_QR.txt
old    stageQR/out/cells_BU0DN0/PINS_at_start.txt
old    stageQR/out/cells_BU0QU0/PINS_at_start.txt
old    stageQR/out/smoke/PINS_at_start.txt
old    stageRO/score/PINS_ROSCORE.json
old    stageRO/score/PINS_ROSCORE.txt
old    stageRO/score/verification/submitted_8e1c039f/PINS_ROSCORE.json
old    stageRO/score/verification/submitted_8e1c039f/PINS_ROSCORE.txt
old    stageRO/score/verification/superseded_pin_303edbd0/PINS_ROSCORE.json
old    stageRO/score/verification/superseded_pin_303edbd0/PINS_ROSCORE.txt
old    stageROT/official/PINS_ROT.txt
old    stageROT/official/PINS_ROT_v1_3e7f96f3_superseded_postreview.txt
old    stageROT/official/verification/submitted_67195461/PINS_ROT.txt
mixed  stageSR/PINS_SR.json
mixed  stageSR/PINS_SR_attempt2_20261125.json
mixed  stageSR/PINS_SR_v1.json
old    stageSR/diag3/b0/PINS_B0.txt
old    stageSR/diag3/b0/PINS_B0_v1_eaf5e15b.txt
old    stageSR/diag3/b0/v1_preserved/PINS_B0_v1_eaf5e15b.txt
old    stageSR/tcrt/PINS_TCRT.txt
old    stageSR/tcrt/PINS_TCRT_v1_a76048e7.txt
old    stageSR/tcrt/v1_preserved/PINS_TCRT_v1_a76048e7.txt
old    stageSR/tcrtsr/PINS_TCRTSR.json
old    stageSR/tcrtsr/PINS_TCRTSR.txt
old    stageSR/tcsr/PINS_TCSR.json
old    stageSR/tcsr/PINS_TCSR.txt
old    stageSR/tcsr/PINS_TCSR_v0_1f9228d5_superseded.json
old    stageSR/tcsr/PINS_TCSR_v0_7faec3d2_superseded.txt
old    stageSR/tcsr/PINS_TCSR_v1_00761370_superseded.json
old    stageSR/tcsr/PINS_TCSR_v1_80f5d728_superseded.txt
old    stageSR/tcsr/v1_preserved/PINS_TCSR_v1_00761370.json
old    stageSR/tcsr/v1_preserved/PINS_TCSR_v1_80f5d728.txt
old    stageT2C/PINS_T2C.txt
old    stageT2CT/PINS_T2CT_CPDT2.txt
old    stageT2CT/PINS_T2CT_CURB.txt
old    stageT2CT/PINS_T2CT_CURT2.txt
old    stageT2CT/PINS_T2CT_GATE1.txt
old    stageT2CT/out/cpdt2/PINS_at_start.txt
old    stageT2CT/out/curb/PINS_at_start.txt
old    stageT2CT/out/curt2/PINS_at_start.txt
old    stageT2CT/out/gate1/PINS_at_start.txt
old    stageT2CT/score/PINS_T2SCORE.json
old    stageT2CT/score/PINS_T2SCORE.txt
old    stageTCX/PINS_TCX.txt
old    stageTCX/PINS_TCX_draft1_438ee145.txt
old    stageTCX/PINS_TCX_v1_98c4fa57.txt
old    stageTCX/PINS_TCX_v2_38e83d07.txt
old    stageTCX/PINS_TCX_v2pre2_eaa599d1_unused.txt
old    stageTCX/PINS_TCX_v2pre_90118c0b_unused.txt
old    stageTCX/PINS_TCX_v3pre2_1eb7533a_unused_G4_would_fail.txt
old    stageTCX/PINS_TCX_v3pre_25d8c484_unused.txt
old    stageTCX/out/smoke/PINS_at_smoke.txt
old    stageTCX/score/PINS_TCXSCORE.json
old    stageTCX/score/PINS_TCXSCORE.txt
old    stageTE/PINS_TE.txt
old    stageTE/PINS_TE_v1_78305581.txt
old    stageTE/out/cells/PINS_at_start.txt
old    stageTE/out/smoke/PINS_at_start.txt
old    stageTE/sr/PINS_TESR.json
old    stageTE/sr/PINS_TESR.txt
old    stageTF/PINS_TF.txt
old    stageTF/PINS_TF_v1_5bba9a8f.txt
old    stageTF/PINS_TF_v2_23183efb.txt
old    stageTF/PINS_TF_v3_6ccdafc4.txt
old    stageTF/PINS_TF_v4_2546e066.txt
old    stageTF/PINS_TF_v5_2ab7e622.txt
old    stageTF/out/cells/PINS_at_start.txt
old    stageTF/out/smoke/PINS_at_start.txt
old    stageTF/out/smoke_recheck_v2/PINS_at_start.txt
old    stageTF/sr/PINS_TFSR.json
old    stageTF/sr/PINS_TFSR.txt
old    stageTK/PINS_TK.txt
old    stageTK/out/cells/PINS_at_start.txt
old    stageTK/out/smoke/PINS_at_start.txt
old    stageTR/PINS_TR.txt
old    stageTR/out/cells/PINS_at_start.txt
old    stageTR/out/smoke/PINS_at_start.txt
old    stageTW/PINS_TW.txt
old    stageTW/PINS_TW_v1_039b0b1a.txt
old    stageTW/out/cells/PINS_at_start.txt
old    stageTW/out/smoke/PINS_at_start.txt
old    stageTW/probe/out_final/PINS_at_start.txt
old    stageTW/sr/PINS_TWSR.json
old    stageTW/sr/PINS_TWSR.txt
```

