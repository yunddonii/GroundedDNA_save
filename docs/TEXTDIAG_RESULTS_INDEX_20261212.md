# Text-path results index (2026-12-12)

This file is the entry point to the text-path line (`text-diag-2026-09`) after its merge into `main`. It says what is in the
repository, where each result is recorded, and what is not here. It is generated from `docs/MODI_PROJECT_LOG.md` (the log of
record) and from the publication manifest; it does not re-evaluate any experiment.

## 1. Current recipe

- **CURRENT-BU0** = CURRENT + `--lambda_bu 0.0` (user decision 2026-12-05). Later stages test single changes against it; none has
  been adopted. Merging the code into `main` is repository integration, not a model adoption.
- Recorded commands: `result/analysis/textdiag_2026-10/stageLRM/cmds/td1_{coco_V6c1fK64apG0PSLT10W15,nus_V6fK64apG0PS,flickr_V6fK64apG0PS}BU0_N59_s{42,43,44}.cmd`.
- Model / trainer source: the tree of commit `1af24b98b6228838a419c9053481c6621d8ad7a6` (`config.py`, `model_siglip2.py`, `loss_siglip2.py`,
  `train_siglip2.py`, `dataloaders.py`, `models/`, `dna_utils/`).
- Commands for the `GroundedDNA` folder without the storage wrapper, and what changes without it:
  `docs/textdiag_merge_20261212/DIRECT_G_CURRENT_BU0_20261212.md`.
- As of this file no official-test evaluation of CURRENT-BU0 has been run. Official-test numbers quoted in the log belong to
  earlier recipes and baselines and were produced under explicit user orders.

## 2. How to read the records

- Validation and official test are different populations. Unless an entry says official, a number is from the validation split
  (queries from the 10 % validation rows, gallery from the optimisation-train rows).
- Retrieval guards on RAW codes are reported separately from interpretability (SR) on the final 15-nt BIOG DNA and local slots.
- Routing sparsity (how many slots a patch feeds) is reported separately from semantic gain; one does not imply the other.
- Verdicts follow the pre-registered rule of each stage. With three seeds they are rule outcomes, not significance tests.
- A failed step stays failed in the record even when a later recovery or continuation finished.
- Paths such as `/home/yschoi/gdna_textdiag/...` inside scripts and PIN files are the locations where the runs were executed.

## 3. What is published and what is not

Published by the records commit: 4707 files, 47.5 MiB (exact list with roles and hashes:
`docs/textdiag_merge_20261212/C2_publication_manifest.tsv`).

| Role | Files |
|---|---|
| source_protocol | 2688 |
| validation_report | 470 |
| provenance_metadata | 1236 |
| failure_evidence | 313 |

Not published (they stay on the machine that ran the experiments; counts by reason in
`docs/textdiag_merge_20261212/C2_excluded_summary.tsv`):

| Reason | Files |
|---|---|
| json_without_declared_reporting_role (per-run scorer output or other) | 23534 |
| bulk_log | 22758 |
| payload_or_binary_extension | 1575 |
| extensionless_partition_or_list | 646 |
| official_access_stage_non_source_file (results, logs, reports not newly published) | 497 |
| bytecode_or_test_cache | 388 |
| txt_without_declared_role | 160 |
| per_example_or_bulk_jsonl | 125 |
| disposition:exclude_copied_official_values | 3 |
| phaseB:per_example_scale_array | 2 |
| preserved_file_of_unlisted_type | 2 |
| sealed_or_quarantine_path (never opened) | 2 |
| phaseB:not_utf8_text | 1 |
| tabular_without_declared_role | 1 |
| phaseB:json_parse_error | 1 |

- This is **not** an upload of all raw results. Per-run scorer outputs, bulk logs, arrays, checkpoints, figures, caption
  caches, feature caches, datasets and the run directories under `result/` of the main folder are not in the repository.
- Result, log and report files of the stages that touched the official test splits or re-scored official code sets (stageT,
  TA, CPDT, CURT, FAX, GM, NOT, ROT) are not newly published; their scripts, commands, pre-run documents, PIN files and status
  markers are.
- Sealed and quarantined files were excluded by path and were never opened.
- A clone lets the code and the reports be inspected. It is not a self-contained data / checkpoint distribution and does not by
  itself reproduce the numbers.

### 3.1 Official-test summary values in published files

Aggregate official-test summaries (means over seeds, per-seed aggregates, ranks) appear in 7 published files of two ruled
classes. In both classes the values had already been released and reported to the user when each evaluation was run.
Publishing the files is not a new evaluation, not a recomputed ranking and not a new claim.

Class `historical_lab_record_with_released_aggregate_summaries` (2 files): `result/analysis/textdiag_2026-10/STATE.md`, `docs/MODI_PROJECT_LOG.md`.

- Ordinary lab-history documents, kept as history. The entries that hold such lines are listed in
  `docs/textdiag_merge_20261212/C2_official_summary_authority.tsv`; the heading of each entry names the user order or the
  supervision permit under which that evaluation was run.
- Before this merge the remote held older versions of the two documents without any of these lines, so this is the first time
  the lines are on the remote.

Class `ordinary_document_or_source_with_user_released_aggregate_summaries` (5 files): `result/analysis/textdiag_2026-10/stageNUS/NUS_HYPOTHESES.md`, `result/analysis/textdiag_2026-10/stageNUS/NUS_HYPOTHESES_v1_b70ef822.md`, `result/analysis/textdiag_2026-10/stageVIZ/fig3b.py`, `result/analysis/textdiag_2026-10/stageVIZ/fig3c.py`, `docs/PAPER_CLAIM_TABLE_2026-11-05.md`.

- Ordinary analysis notes, a dated claim table and figure sources that quote the same released summaries. The hypothesis
  notes (and their preserved first version) and the claim table are records of their dates; they are not newly verified
  statements. Where the claim table and a later official update differ, the project log is the record.
- `stageVIZ/fig3b.py` and `stageVIZ/fig3c.py` are published because `fig3d.py` imports `fig3c` and `fig3ro.py` names both as
  code references. Publishing the source is no permission to run the scripts or to read official outputs, and the data
  files they load are not in the repository.
- The per-file line counts (working tree, previous commit, remote branch before the merge) are in the manifest; a count of
  `absent` or 0 at the remote branch means the lines are on the remote for the first time.

For both classes:

- The provenance of the individual numbers is as reported by the experiment owner. The supervision reviewed the
  classification, not every number.
- Official result files, tables, codes, features and per-example data of the official stages are not published. Three test
  files of stageCURT whose fixtures copy stored official values stay unpublished (reasons starting with `disposition:` in the
  excluded summary); they are kept unchanged on the machine that ran the experiments.
- Also published with a note: `result/analysis/textdiag_2026-10/stageV6/PREREGISTRATION.md` (tracked file; its 2 flagged line(s) are already in the outgoing history (HEAD 1af24b98); this update adds 14 line(s), removes 0, 0 of them flagged (git diff HEAD, checked at build): reported to supervision 2026-12-12 as a separate item).

### 3.2 Existing-history payload

- Class `historical_nonreport_payload_exception`: `result/analysis/textdiag_2026-10/stageS0/d7_targets.npz` (263,902 bytes by git metadata, git blob `0107efcd02f6ca7e1688eb6b0cad5bf05ca3467b`, added by commit `85ea093c1c8378b490fd0a416c151e47948a5244`; remote branches that held that commit
  before this merge: none). It was committed before this merge and is carried only because the history is preserved. It
  is not part of the records commit, it is not a reviewed report, and it admits no other array, cache or checkpoint.
  Provenance limit: owner description: train2014; by source: COCO2014 instance-based (d7_pointing.py supports instances_train2014 and instances_val2014 by image filename); payload content not inspected.

## 4. PIN files after the folder update

PIN files record the bytes at run time and are not rewritten. The folder update replaces 13 files and adds 5 in the main
folder, so PIN files that name main-folder paths (`evaluation_siglip2.py`, `scripts/regen_viz_routing.py`) no longer verify
there. That mismatch is expected. It is not repaired by editing old hashes or by skipping an identity check.

- Old PIN files, results and manifests stay unchanged as the evidence of their runs.
- Running an old scorer against the updated main-folder files is not the same pinned reproduction as the recorded run.
  A replay of an old run needs the old source bytes bound explicitly (the verified backup, or the commit that holds them).
  New use of the updated files needs a new PIN record and separate outputs. Old numbers are not relabelled.
- The old files are not restored into the main folder automatically.
- Old hash, backup location and new hash of every replaced file, and which stored PIN files name them:
  `docs/textdiag_merge_20261212/G_SOURCE_PIN_TRANSITION_20261212.md`. Outputs on the updated path were not re-measured.

## 5. Stage TE (closed 2026-12-12)

Stage TE asked one question: does moving only ONE end of the confidence-adaptive top-p window by one .05 step show the
contribution pattern better than the CURRENT-BU0 window? It is a validation-only screen. It is not an adoption and not a paper table.

- Design: four neighbours per dataset (lower end down, lower end up, upper end down, upper end up; the COCO and Flickr
  upper-end-up arm stops at .99), 3 datasets, seeds 42 / 43 / 44, so 36 training cells. Each run is read at the primary
  endpoint P (COCO e044, NUS and Flickr e009) and at the long endpoint L (e059). The rules were fixed in
  `PREREGISTRATION_TE.md` and `PREREGISTRATION_TE_AMEND1.md` before any run.
- Execution: one chain, one attempt, 2026-12-12 00:51:55–07:13:07 KST, exit status 0. 36 of 36 cells and 90 of 90 SR entries
  finished. No step was retried.
- Sparsity (the intent of the change): the validation mean effective k moved in the expected direction in 72 of 72 readings.
  k and the one-slot share both moved as expected in 65 of 72 (7 partial, 0 not met).
- Retrieval guard: 20 of 24 arm × dataset × endpoint cells pass D1–D4. Four fail: three on Flickr at P, one on NUS at L.
- Fixed semantic rule (SR contract v2.2, R1–R5 at P and at L): 1 of 12 neighbours is admissible.
  - COCO: the window (.60, .95) is retained.
  - Flickr: the window (.60, .95) is retained.
  - NUS: the lower-end-down neighbour (.35, .80) is the only admissible one, so it is rule-preferred among the four tested
    windows. It is **not adopted**. It gains object own-slot AP at both endpoints. At L it loses scene precision, whole-DNA
    scene AP and trainer validation mAP@R. The preference depends on the rule as fixed (sensitivity in section 5 of the close-out).
- CURRENT-BU0 is unchanged and no round 2 was run. Whether the NUS window changes is a user decision that was open when this
  file was generated.
- Limits: 3 seeds; P and L are two epochs of the same runs; bootstrap marks are uncorrected; four neighbours per dataset
  without multiplicity correction; the selection used validation labels.
- No official-test or sealed data was read by this stage.

Records (under `result/analysis/textdiag_2026-10/stageTE/`):

| File | Content |
|---|---|
| `TE_CLOSEOUT_20261212.md` | close-out: intent, measure and expected direction, fulfilment in three separate statements, limits, identities |
| `sr/TE_RESULTS_20261212.md`, `sr/TE_RESULTS_20261212.json` | generated report and its values (both layers; per arm, dataset, endpoint and seed) |
| `out/table/TABLE_TE.md`, `out/table/TABLE_TE.json` | layer-1 table (retrieval guards D1–D4, routing sparsity) |
| `PREREGISTRATION_TE.md`, `PREREGISTRATION_TE_AMEND1.md`, `TE_PACKAGE_20261212.md` | rules and package fixed before the run |
| `PINS_TE.txt`, `sr/PINS_TESR.txt` | source identities at run time |
| `cmds/`, `chain_te.sh`, `run_te.sh`, `sr/run_te_sr.sh`, `sr/te_results.py` | the exact commands and scripts |

Not published for this stage: the per-run scorer output JSON files under `sr/out/` (702 files, among them 36 score files and 18
pair summaries), bulk training and scorer logs (358), arrays (108) and two launch-record files. They stay on the machine
that ran the experiments. For stage TF the score files and pair summaries are published as declared evidence; no such rule was
declared for stage TE, so the stage-TE numbers in the repository are those of the report and table files above.

## 6. Entries of the current line (since 2026-12-05), newest first

Each line is the heading of a project-log entry, unchanged. Read the entry itself for tables and limits.

- `MODI:23` **2026-12-12** [stage TE round 1 completed: one chain, one attempt (key TE_chain_once_20261212, now spent; tmux te_chain_20261212, 00:51:55–07:13:07 KST, rc 0, 22,872 s)] 🟡 One end of the confidence-adaptive top-p window moved by one .05 step (a down / a up / b down / b up). COCO and Flickr keep the proposed window. On NUS the neighbour AD (.35, .80) is the only admissible one: rule-preferred among the four tested windows, not adopted, with losses next to its gains. Each end acts as a sparsity knob (k direction 72/72). CURRENT-BU0 unchanged.
- `MODI:127` **2026-12-11** [stage TF round 1 completed after the AMEND2 recovery: precheck run 2 56/56, preserved-smoke recheck once (20:04:45–20:05:26, rc 0), continuation steps 2–6 once (key TF_preserved_smoke_recheck_and_steps2_6_once_20261211, now spent; tmux tf_cont_20261211, 20:06:39–23:26:46 KST, rc 0)] 🟡 All three datasets keep the proposed window. Neither neighbour (S = one .05 step sparser, D = one .05 step denser) is admissible under the fixed R1–R5 rule. The sparsity direction was met 3/3 seeds everywhere. No adoption; CURRENT-BU0 unchanged.
- `MODI:200` **2026-12-11** [stage TF round 1, the one chain launch (key TF_chain_round1_once_after_reporting_pins_and_disk_20261211, now spent): tmux tf_chain_20261211, 19:44:54–19:46:13 KST, chain rc 31 = stopped at step 1 (smoke check)] 🔴 Technical stop before any TF cell. Both smoke cells trained (rc 0); the smoke implementation check failed for BU0TFD on one item. No TF result exists; nothing about the windows can be read. No retry
- `MODI:229` **2026-12-11** [user order 12-11 "1. DISK 공간 확보를 위해서 **완전 폐기된** 실험들에 대한 Checkpoint와 **더이상 완전 사용하지 않을** checkpoint들을 삭제해줘. 2. DISK 관련 오류는 해결됐어?" → checkpoint cleanup, same method as 2026-12-06] 🟡 Housekeeping, no experiment. 2,305 weight files deleted (68,386 MiB) in one run, 19:40:13–19:43:17 KST, rc 0; all 401 folders kept with args, logs, config.pt, sidecars and codes; /home free 33,604 → 101,992 MiB
- `MODI:268` **2026-12-11** [user order 12-11 "(a) 진행하지 말고, 각 데이터셋 마다 "contribution"에 적절한 양상을 보여주는, top-p 하이퍼파라미터 값을 제시해줘. 그리고 이것을 감사 에이전트에게 "검증"받아. (b) 해제. 반드시 세 개의 데이터셋에서 해석성 평가를 해야 해."] 🟡 (a) Per-dataset top-p window proposal from stored stage-TW evidence (post hoc rule): keep the current window on all three (COCO (.60, .95) clear, NUS (.40, .80) weak, Flickr (.60, .95) clear) — submitted for supervision verification; (b) SR contract v2.2: Flickr provisional lifted, equivalence check C1–C6 PASS. Nothing run on GPU; no training, no new codes, no official / sealed test, no adoption
- `MODI:356` **2026-12-10** [user order 12-10 "1. 사물 축이 왜 떨어졌는지 분석해줘 2. 왜 자꾸 Flicker는 해석성 평가에서 빠지는 거야? … Flicker에서도 해석성 변화를 추적하고 브리핑해줘"] 🟡 Stage TW follow-up (post hoc, descriptive): COCO slot-1 object loss and Flickr re-read with the confirmed columns
- `MODI:435` **2026-12-10** [user order 12-10 "top-p mask 전략 관련 하이퍼파라미터를 튜닝하는 과정이 필요하겠네. 감사 에이전트와 논의하여 … (늘릴지 혹은 줄일지) 각 데이터셋 마다 한 번씩만 설정 값을 바꿔보고 결과를 지켜보자. 결과는 (검색, 해석성, 그리고 confidence를 갖고 patch가 배분되는지)를 지켜보자." → stage TW arm BU0TW: CURRENT-BU0 with ONLY the confidence-adaptive top-p window lowered (COCO / Flickr (.60, .95) → (.40, .80); NUS (.40, .80) → (.30, .70)); TR full-range flag off (this is not the TR arm), 3 datasets × seeds 42/43/44, P + L, validation only] 🟡 Intended change met: fewer slots per patch on the deployment route and on the training route, 18/18 seed × endpoint each. Pre-registered D1–D4: no harm on all three datasets at P and at L. Confidence ordering (higher q1 → fewer slots) holds in both arms; it was already present in BU0 and its strength did not rise everywhere. Interpretability changes by axis, not uniformly: COCO place and NUS scene own-slot AP up, COCO object down. Not an adoption; CURRENT-BU0 stays the final recipe
- `MODI:517` **2026-12-10** [user order 12-09 item 3 "우선, 범위를 고쳐서 실험해보자. 현재 tau의 상한이 1이 아니니까. 어떻게 고칠 수 있는지 억지스러운 설계가 아니라 "자연스러운 설계"를 구축해줘." → stage TR arm BU0TPR: CURRENT-BU0 + `--routing_adaptive_topp_full_range` (router block 4e: confidence signal s̃ = (1 − q_max) / (1 − 1/M), clamped to [0, 1], so tau = tau_min + s̃ (tau_max − tau_min) spans the declared window; windows unchanged), 3 datasets × seeds 42/43/44, validation only] 🟡 Implementation met (M1). Intended change visible in the trained runs: NUS now keeps all 4 slots on some validation patches (M2 met, 3/3 seeds at P and at L) and mean effective k is higher in every seed of every dataset × endpoint cell (M3 met, 6/6 cells). Pre-registered D1–D4: no harm on all three datasets at P and at L. The fix runs against the mask's original sparsity intent (more slots kept); no gain is claimed. Not an adoption; CURRENT-BU0 stays the final recipe
- `MODI:605` **2026-12-09** [user order "1. entropy-adaptive top-k를 실험해보자." → stage TK arm BU0ETK: CURRENT-BU0 + `--no_routing_adaptive_topp --routing_entropy_adaptive_topk` (router block 4f′: per patch keep the k = clamp(round(exp H(q)), 1, 4) largest slots and rescale to the row mass, instead of the confidence-adaptive top-p mask), 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4: harm on NUS at P (D2: all three seeds' dmAP@R < 0, mean −.0062); no harm on COCO and Flickr at P; no harm on all three at L. The rule keeps MORE slots than the top-p mask (val effective k at P: COCO 2.97 → 3.59, NUS 1.98 → 3.53, Flickr 3.11 → 3.70) and the unique-code ratio falls in all 6 dataset × endpoint cells. Not an adoption; CURRENT-BU0 stays the final recipe
- `MODI:657` **2026-12-09** [user decisions: "cosine 유지 (권장)" after the BI report and the text_code_kl discussion; earlier "임시폴더+conda 압축 (권장)" for the TK cells' disk floor] 🟢 `text_code_kl` stays cosine (CURRENT-BU0 unchanged; no Euclidean switch, no removal arm). Disk: this session's scratchpad (81,986 files, ~5.1 GB) and the conda tarballs in ~/.conda/pkgs (379 files, 3.99 GB) were deleted; the 27,600 MiB cells floor was kept
- `MODI:666` **2026-12-09** [user order "2. BU0에서 해석성을 확인해보고, `text_code_kl` 손실함수에 대해서 다시 논의해보자." → stage BI: SR interpretability of CURRENT-BU0 on validation (final BIOG DNA, 15 nt), with two comparison families F1 = BU0 − CURB (bu removal) and F2 = BU0TKE − BU0 (Euclidean text_code_kl, the whole EK change); CPU, no training] 🟡 BU0's own slot reads its axis above chance in 42/42 axis × endpoint × seed readings and better than the other local slots in 39/42 (all 3 exceptions are provisional Flickr scene). Neither comparison is a uniform change: F1 lowers COCO own-slot AP at P on all three axes (−.006 to −.011) and raises label-disjoint full-code collisions (mean, 6/6); F2 raises COCO place at e059 (+.032, 3/3 intervals > 0) and NUS scene at both endpoints, and lowers COCO object (−.018 P / −.007 L) and Flickr scene. Descriptive; no verdict, no adoption
- `MODI:722` **2026-12-09** [user question "모든 실험은 `result` 폴더에 기록되고 있던 것 아니었어? 내가 처음에 지시했던 사항이 분명히 있을 텐데." → recording correction for the user order of 2026-10-09] 🟢 Main-tree stage bundles had stopped after 2026-11-04; 82 bundles added and 17 run directories moved. No metric computed, no model or source change
- `MODI:747` **2026-12-08** [user order "3. Euclidean text_code_kl 학습을 진행해보자." → stage EK arm BU0TKE: CURRENT-BU0 + `--text_code_kl_geometry euclidean` (text_code_kl logits −‖z − c_k‖² / (2τ · sg‖z‖ · sg s_m), row-shifted; the caption target and the image distribution both switch), 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4: no harm on all three datasets at P and at L. Retrieval changes are small and seed-mixed (mean dmAP@R −.0049 … +.0089); the consistent change is in codeword usage (training-EMA effective codewords higher in 5/6 cells, every seed). Effect of the whole change, not of the metric alone (AMENDMENT1 A3). Not an adoption; CURRENT-BU0 stays the final recipe
- `MODI:801` **2026-12-08** [user order "1. L_dna에서 L_entropy만 0으로 하고 실험을 해보자." → stage EK arm BU0DE0: CURRENT-BU0 + `--dna_entropy_weight 0.0` (L_dna = .3 × base balance; only the per-position entropy half removed), 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4: harm on COCO at P (D1: mean dmAP@R −.0112 < −.008; D2–D4 pass), no harm on NUS and Flickr at P; no harm on all three at L. Not an adoption; CURRENT-BU0 stays the final recipe
- `MODI:840` **2026-12-07** [user order "5. `text_code_kl` Euclid 진단을 진행해보자." → stage ED0: does text_code_kl's cosine geometry name a different codeword than the Euclidean quantizer? CURRENT-BU0, training-free, CPU, opt-train only] 🟡 Yes, often on the text side: on the 6 primary states the cosine mode of the caption differs from the caption's Euclidean codeword in 1,896 / 12,288 slot observations (15.4 %; per slot 4.5–36.3 %), image side 1,136 / 12,288 (9.2 %); confidence-weighted text disagreement reaches .21–.30 at P on NUS and Flickr. Descriptive; no model change
- `MODI:883` **2026-12-07** [user orders, ~15:2x KST, after the CC0 / top-p / bio briefing] 🟢 Decisions: F2 not adoptable (codon interpretability is the contribution); top-p to be fixed so it behaves as intended; ED0 to run; dna / quant redundancy to be resolved; no full paper table until every model detail is checked
- `MODI:900` **2026-12-07** [user order "#1, #3에 대한 기술 내용을 프로젝트 로그에 상세히 남겨줘."] 🟡 Technical description of the confidence-adaptive top-p mask in CURRENT-BU0: #1 the signal never reaches tau_max (NUS can never keep 4 slots); #3 the masked plan is not the UOT solution and the "Wasserstein" scalar is a masked routing alignment cost; the 12-06 "works as intended" claim (#2) withdrawn
- `MODI:970` **2026-12-06** [user orders "5. constrained coding을 시도해보자 …" and "우선 CC0 진단을 시도하자." → stage CC0: training-free constrained decoding of the saved CURRENT-BU0 codeword IDs, validation only, CPU] 🟡 Probability-aware legal decoding (F2) beats the current projection GF in all 6 dataset × endpoint cells (mean ΔmAP@R +.003 to +.009, Δunique +.006 to +.013); fixed per-slot codon sets (F1) fail the pre-registered rule vs GF in 3 / 6 cells. Not an adoption; nothing in the model or the main table changes
- `MODI:1014` **2026-12-06** [user order "3. … 현재 모델에서 빼보는 실험을 진행해보자. 그리고 결과를 확인한 뒤 제거 여부를 논의하자." → stage QR arm BU0QU0: CURRENT-BU0 + `--lambda_quant 0.0`, 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4: harm on NUS at P (D1 + D2), no harm on COCO and Flickr at P; no harm on all three at L. Not an adoption; removal is discussed with the user together with BU0DN0 and QD
- `MODI:1049` **2026-12-06** [user order "2. … 우선, 디스크를 정리해줘. '확실하게 폐기된 실행의 checkpoint만'을 지워서 공간을 확보해줘. '폴더'는 남겨서 이후에 추적은 가능하게 해줘." → checkpoint cleanup of closed, not-adopted run families] 🟡 Housekeeping, no experiment. 497 checkpoint files deleted (23,024 MiB); all 44 run folders kept with args.txt and log.csv; /home free 45,581 MiB after
- `MODI:1069` **2026-12-06** [user order "3. … 현재 모델에서 빼보는 실험을 진행해보자. 그리고 결과를 확인한 뒤 제거 여부를 논의하자." → stage QR arm BU0DN0: CURRENT-BU0 + `--lambda_dna 0.0` (whole dna term = entropy + η .3 × base balance), 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4: no harm on all three datasets at P and at L. Unique code rate fell in 18/18 seed × cell pairs (−.0002 to −.056; D3 bound not crossed). Not an adoption; removal is discussed with the user; QU0 waits for a disk decision
- `MODI:1100` **2026-12-06** [user order "3. quant와 dna가 역할이 겹친다면 … gradient를 한 번 측정해보고" → stage QD: per-term gradients of quant and dna on CURRENT-BU0, no training] 🟡 Descriptive only. Same direction, different weight by position: quant matters only where the codon is undecided; entropy dominates confident positions. A gradient size does not decide whether a term is needed (the removal arms QR do)
- `MODI:1121` **2026-12-06** [user order "2. Sinkhorn iteration 수를 수정해서 차이를 확인하는 과정을 바로 착수" → stage SI: iteration count of the router's Sinkhorn on CURRENT-BU0, no training, no source change] 🟡 Pre-registered verdict NOT ESTABLISHED (gate G2 failed at the float32 level: my threshold error). Descriptive: with 20 iterations the top-p kept set equals a 2000-iteration reference everywhere measured, and the deployment codes barely change between 10, 20, 50 and 200 iterations
- `MODI:1143` **2026-12-05** [user order "만약, codon_joint의 가중치를 아주 미세하게 키우면 어떻게 되는지 학습 후 평가해줘. 모델은 bu를 제거한 모델로." → stage CJ: BU0 + lambda_codon_joint +.01, 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered harm rule: harm on Flickr at P (D1 + D2), no harm on all three at L. Soft codon balance (val codon_joint) moved toward even in all six dataset × endpoint cells (3/3 seeds each); training-EMA codeword balance did not move consistently. Not an adoption; final choice stays CURRENT-BU0
- `MODI:1206` **2026-12-05** [user decision "최종 모델에서는 bu를 완전히 제거하자." (recorded 15:52:28 KST)] 🟢 Final recipe = CURRENT-BU0 = CURRENT + `--lambda_bu 0.0` (the LRM BU0 arm). This replaces the 12-03 choice "CURRENT final" in this one weight only. Every existing official / refit / SR / decoding number belongs to CURRENT (BU-on)
- `MODI:1275` **2026-12-05** [user order "2번을 우선 진행하자" → LRM: CURRENT without the bu term (BU0) and, separately, without the quant term (QU0), 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4 rule: BU0 has no rule failure on all three datasets at P and at L; QU0 fails D1 + D2 on NUS and Flickr at P and at L. GF-DNA retrieval and SR / interpretability not measured; not an adoption decision; CURRENT stays final

## 7. All project-log entries

| Date | Status | Entry (title part of the heading) | Line |
|---|---|---|---|
| 2026-12-12 | analysis / superseded | stage TE round 1 completed: one chain, one attempt (key TE_chain_once_20261212, now spent; tmux te_chain_20261212, 00:51:55–07:13:07 KST, rc 0, 22,872 s) | 23 |
| 2026-12-11 | analysis / superseded | stage TF round 1 completed after the AMEND2 recovery: precheck run 2 56/56, preserved-smoke recheck once (20:04:45–20:05:26, rc 0), continuation steps 2–6 once (key TF_preserved_smoke_recheck_and_steps2_6_once_20261211, now spent; … | 127 |
| 2026-12-11 | negative / reverted | stage TF round 1, the one chain launch (key TF_chain_round1_once_after_reporting_pins_and_disk_20261211, now spent): tmux tf_chain_20261211, 19:44:54–19:46:13 KST, chain rc 31 = stopped at step 1 (smoke check) | 200 |
| 2026-12-11 | analysis / superseded | user order 12-11 "1. DISK 공간 확보를 위해서 **완전 폐기된** 실험들에 대한 Checkpoint와 **더이상 완전 사용하지 않을** checkpoint들을 삭제해줘. 2. DISK 관련 오류는 해결됐어?" → checkpoint cleanup, same method as 2026-12-06 | 229 |
| 2026-12-11 | analysis / superseded | user order 12-11 "(a) 진행하지 말고, 각 데이터셋 마다 "contribution"에 적절한 양상을 보여주는, top-p 하이퍼파라미터 값을 제시해줘. 그리고 이것을 감사 에이전트에게 "검증"받아. (b) 해제. 반드시 세 개의 데이터셋에서 해석성 평가를 해야 해." | 268 |
| 2026-12-10 | analysis / superseded | user order 12-10 "1. 사물 축이 왜 떨어졌는지 분석해줘 2. 왜 자꾸 Flicker는 해석성 평가에서 빠지는 거야? … Flicker에서도 해석성 변화를 추적하고 브리핑해줘" | 356 |
| 2026-12-10 | analysis / superseded | user order 12-10 "top-p mask 전략 관련 하이퍼파라미터를 튜닝하는 과정이 필요하겠네. 감사 에이전트와 논의하여 … (늘릴지 혹은 줄일지) 각 데이터셋 마다 한 번씩만 설정 값을 바꿔보고 결과를 지켜보자. 결과는 (검색, 해석성, 그리고 confidence를 갖고 patch가 배분되는지)를 지켜보자." → stage TW arm BU0TW: CURRENT-BU0 with ONLY the c … | 435 |
| 2026-12-10 | analysis / superseded | user order 12-09 item 3 "우선, 범위를 고쳐서 실험해보자. 현재 tau의 상한이 1이 아니니까. 어떻게 고칠 수 있는지 억지스러운 설계가 아니라 "자연스러운 설계"를 구축해줘." → stage TR arm BU0TPR: CURRENT-BU0 + `--routing_adaptive_topp_full_range` (router block 4e: confidence signal s̃ = (1 − … | 517 |
| 2026-12-09 | analysis / superseded | user order "1. entropy-adaptive top-k를 실험해보자." → stage TK arm BU0ETK: CURRENT-BU0 + `--no_routing_adaptive_topp --routing_entropy_adaptive_topk` (router block 4f′: per patch keep the k = clamp(round(exp H(q)), 1, 4) largest slots  … | 605 |
| 2026-12-09 | active | user decisions: "cosine 유지 (권장)" after the BI report and the text_code_kl discussion; earlier "임시폴더+conda 압축 (권장)" for the TK cells' disk floor | 657 |
| 2026-12-09 | analysis / superseded | user order "2. BU0에서 해석성을 확인해보고, `text_code_kl` 손실함수에 대해서 다시 논의해보자." → stage BI: SR interpretability of CURRENT-BU0 on validation (final BIOG DNA, 15 nt), with two comparison families F1 = BU0 − CURB (bu removal) and F2 = BU0TKE − … | 666 |
| 2026-12-09 | active | user question "모든 실험은 `result` 폴더에 기록되고 있던 것 아니었어? 내가 처음에 지시했던 사항이 분명히 있을 텐데." → recording correction for the user order of 2026-10-09 | 722 |
| 2026-12-08 | analysis / superseded | user order "3. Euclidean text_code_kl 학습을 진행해보자." → stage EK arm BU0TKE: CURRENT-BU0 + `--text_code_kl_geometry euclidean` (text_code_kl logits −‖z − c_k‖² / (2τ · sg‖z‖ · sg s_m), row-shifted; the caption target and the image dis … | 747 |
| 2026-12-08 | analysis / superseded | user order "1. L_dna에서 L_entropy만 0으로 하고 실험을 해보자." → stage EK arm BU0DE0: CURRENT-BU0 + `--dna_entropy_weight 0.0` (L_dna = .3 × base balance; only the per-position entropy half removed), 3 datasets × seeds 42/43/44, validation on … | 801 |
| 2026-12-07 | analysis / superseded | user order "5. `text_code_kl` Euclid 진단을 진행해보자." → stage ED0: does text_code_kl's cosine geometry name a different codeword than the Euclidean quantizer? CURRENT-BU0, training-free, CPU, opt-train only | 840 |
| 2026-12-07 | active | user orders, ~15:2x KST, after the CC0 / top-p / bio briefing | 883 |
| 2026-12-07 | analysis / superseded | user order "#1, #3에 대한 기술 내용을 프로젝트 로그에 상세히 남겨줘." | 900 |
| 2026-12-06 | analysis / superseded | user orders "5. constrained coding을 시도해보자 …" and "우선 CC0 진단을 시도하자." → stage CC0: training-free constrained decoding of the saved CURRENT-BU0 codeword IDs, validation only, CPU | 970 |
| 2026-12-06 | analysis / superseded | user order "3. … 현재 모델에서 빼보는 실험을 진행해보자. 그리고 결과를 확인한 뒤 제거 여부를 논의하자." → stage QR arm BU0QU0: CURRENT-BU0 + `--lambda_quant 0.0`, 3 datasets × seeds 42/43/44, validation only | 1014 |
| 2026-12-06 | analysis / superseded | user order "2. … 우선, 디스크를 정리해줘. '확실하게 폐기된 실행의 checkpoint만'을 지워서 공간을 확보해줘. '폴더'는 남겨서 이후에 추적은 가능하게 해줘." → checkpoint cleanup of closed, not-adopted run families | 1049 |
| 2026-12-06 | analysis / superseded | user order "3. … 현재 모델에서 빼보는 실험을 진행해보자. 그리고 결과를 확인한 뒤 제거 여부를 논의하자." → stage QR arm BU0DN0: CURRENT-BU0 + `--lambda_dna 0.0` (whole dna term = entropy + η .3 × base balance), 3 datasets × seeds 42/43/44, validation only | 1069 |
| 2026-12-06 | analysis / superseded | user order "3. quant와 dna가 역할이 겹친다면 … gradient를 한 번 측정해보고" → stage QD: per-term gradients of quant and dna on CURRENT-BU0, no training | 1100 |
| 2026-12-06 | analysis / superseded | user order "2. Sinkhorn iteration 수를 수정해서 차이를 확인하는 과정을 바로 착수" → stage SI: iteration count of the router's Sinkhorn on CURRENT-BU0, no training, no source change | 1121 |
| 2026-12-05 | analysis / superseded | user order "만약, codon_joint의 가중치를 아주 미세하게 키우면 어떻게 되는지 학습 후 평가해줘. 모델은 bu를 제거한 모델로." → stage CJ: BU0 + lambda_codon_joint +.01, 3 datasets × seeds 42/43/44, validation only | 1143 |
| 2026-12-05 | active | user decision "최종 모델에서는 bu를 완전히 제거하자." (recorded 15:52:28 KST) | 1206 |
| 2026-12-05 | analysis / superseded | user order "2번을 우선 진행하자" → LRM: CURRENT without the bu term (BU0) and, separately, without the quant term (QU0), 3 datasets × seeds 42/43/44, validation only | 1275 |
| 2026-12-04 | active | user order "1. DNA24·PRIMO 공식 test 3 seed 진행해줘" → NOT: native DNA baselines DNA24-15 / PRIMO-15, training (A) + official retrieval (B), 3 datasets × seeds 42/43/44, once each under supervision releases | 1331 |
| 2026-12-03 | active | user order "1. refit을 해줘" → CURT: CURRENT MS-COCO refit repeat (RFR, s42/43/44) + official retrieval (B) and interpretability (C), once, under supervision releases | 1385 |
| 2026-12-03 | active | user decisions: "1. DNA24·PRIMO 공식 test 3 seed 진행해줘 2. DNA baseline이 너무 적지는 않은가? 3. NDB는 제외할거야." | 1423 |
| 2026-12-03 | active | user decision: "중단하고 CURRENT 모델을 최종 모델로 할게." | 1446 |
| 2026-12-03 | analysis / superseded | direct user order item 1 (test part): CPD + RO seed 42 refit (A) and official retrieval (B) + interpretability (C), once each under supervision releases | 1458 |
| 2026-12-03 | analysis / superseded | direct user order "1 진행": broader visual + paired comparison CURRENT P vs CPD + RO L after the user's fig3ro impression, validation | 1485 |
| 2026-12-03 | analysis / superseded | direct user order item 1 (figure part): fig3 for CPD + RO vs binary baselines and vs DNA baselines, one png each, VALIDATION split (user choice), COCO + NUS in each | 1506 |
| 2026-12-03 | analysis / superseded | direct user order "1번과 2번을 동시에 진행해줘": student-router arms RO (per-slot low-rank readout) and TSOT (teacher-only sparse OT), each on both bases CURRENT (CURB) and CPD (CPDXB), seed 42, stop 59 | 1522 |
| 2026-12-03 | analysis / superseded | direct user order: why CURRENT is not 1st-2nd on NUS among unsupervised binary / DNA baselines — hypotheses with supervision, CPU diagnostics on stored validation codes | 1616 |
| 2026-12-03 | analysis / superseded | direct user order 12-03 item 1: native-DNA predecessors (DNA24, PRIMO, Koike 2024 / 2026) at 15 bases vs CURRENT, validation | 1655 |
| 2026-12-03 | analysis / superseded | direct user order 12-02 item 3 (baselines trained to emit 15-nt DNA) + 12-03 item 1 (fig3-style visuals, interpretability, mAP vs CURRENT) | 1685 |
| 2026-12-03 | analysis / superseded | direct user order "v7c pilot을 돌린 후 결과를 보고 다시 논의하자": prompt axes_v7c, COCO, old500 greedy + fresh500 greedy / sampled | 1725 |
| 2026-12-02 | negative / reverted | night-4 [direct user order "v7b로 세 데이터셋 pilot 다시 진행하자" + carry the v6 similarity lessons into the rules: prompt axes_v7b, same 500 opt_train rows, greedy + sampled] | 1764 |
| 2026-12-02 | negative / reverted | night-3 [direct user order "세 데이터셋에 대해서 COCO 안으로 caption 500장 pilot 진행하자": prompt axes_v7 (main entity / partner + link / activity or state / setting) on COCO, NUS, Flickr, 500 opt_train images each] | 1810 |
| 2026-12-02 | analysis / superseded | night-2 [direct user order (3 items): collision-arm design review; human-text analysis and four local axes per dataset; baselines trained to emit 15-nt DNA] | 1845 |
| 2026-12-02 | analysis / superseded | late [direct user order items 1-2 (review with supervision): photographic-attribute axes (composition / mood / material); Hamming-0 collisions] | 1871 |
| 2026-12-02 | analysis / superseded | late [direct user order item 3 "5번 평가를 실제로 계산하자": Stage CS, caption similarity of the Hamming top-k on COCO validation] | 1920 |
| 2026-12-02 | analysis / superseded | night [direct user order (5 items): Flickr scene prompt, Sparse OT teacher, 4-head W_c, fig3 + a second baseline, human-caption similarity evaluation] | 1957 |
| 2026-12-02 | analysis / superseded | direct user order 2026-12-02 evening: Flickr scene-axis caption examples; T1 / T2 student-attention diagnostics on fixed checkpoints | 2000 |
| 2026-12-01 | analysis / superseded | late [user follow-up questions (6) on the 12-01 results: Flickr axis fit, student-anchor input and cause, state-word evaluation gap, fine-grained CLIP text, B on final DNA and the gap to SDC, legacy vs tie mAP@R] | 2076 |
| 2026-12-01 | analysis / superseded | direct user order 2026-12-01 (6 items): official MIRFLICKR annotations, Flickr slot-2 axis options, student-anchor similarity, codon cases, same-projection rule, detail-condition retrieval (B) without a human panel | 2136 |
| 2026-12-01 | analysis / superseded | direct user order 2026-11-30 item 2b: VB2D0 vs matched FZ, COCO, seeds 42 / 43 / 44, stop 59 (primary e044, long endpoint e059) | 2195 |
| 2026-12-01 | analysis / superseded | direct user order 2026-11-30 ~23:27 KST, items 1 / 2a / 3 / 4 / 5: Flickr condition-axis definition, VB2D0 action-word foil test, router diagnostics on the fixed CURRENT, interpretation figures, validation label-disjoint collision | 2242 |
| 2026-11-30 | - | [official evaluation, one run (permit CPDT_official_once_20261130, clearance 88bf1e26; local launcher v2): CPD = CURRENT + `--routing_plan_detach_pool`, refit 9 → official codes through a remote-image encode path → same GF 15-nt m … | 2382 |
| 2026-11-30 | negative / reverted | T2CT scoring once (permit T2CT_scoring_once_20261130, groundeddna-79, clearance 72e26d89; CPU, 6 streams): CUR-T2 − CUR-B and CPD-T2 − CPD-B, COCO / NUS / Flickr × seeds 42 / 43 / 44, P and L (e059) | 2451 |
| 2026-11-30 | active | T2CT CPD-T2 9 run once (permit T2CT_CPDT29_once_20261130, groundeddna-25, clearance f4d0474b; local launcher v2): TCX BASE XB(ds, s) + `--codon_input_mix top2_weighted`, stop 59, COCO / NUS / Flickr × seeds 42 / 43 / 44 | 2518 |
| 2026-11-30 | active | T2CT CUR-T2 9 run once (permit T2CT_CURT29_once_20261130, groundeddna-25, clearance 9e9f6e66; local launcher v2): CUR-B(ds, s) + `--codon_input_mix top2_weighted`, stop 59, COCO / NUS / Flickr × seeds 42 / 43 / 44 | 2544 |
| 2026-11-29 | active | T2CT CUR-B 9 + G-nest v2 run once (permit T2CT_CURB9_GNEST_once_20261129, groundeddna-b6, clearance 9b18ccb9; local launcher v2): CURRENT recipe, flag omitted (top1), stop 59, COCO / NUS / Flickr × seeds 42 / 43 / 44 | 2569 |
| 2026-11-29 | active | T2CT gate 1 run once (permit T2CT_gate1_once_20261129, groundeddna-42; local launcher v2): G-off + G-mech, Flickr CPD s42 epochs 0-4 | 2614 |
| 2026-11-29 | analysis / superseded | T2CT gate-1 package prepared and submitted (G-off + G-mech, Flickr CPD s42 epochs 0-4); no real run | 2652 |
| 2026-11-29 | active | T2CT source: `--codon_input_mix {top1, top2_weighted}` applied once to the shared tree (approval T2CT_apply1_postregression_20261129, groundeddna-1a); post-apply CPU regression once | 2693 |
| 2026-11-29 | analysis / superseded | T2C main1: top-2 codeword weighted-sum codon input, training-free what-if; CURRENT s42 and CPD s42 × COCO e044 / NUS e009 / Flickr e009; CPU; cleared once by supervision groundeddna-80 (T2C_main1_20261129, record 09468a4d) on the  … | 2742 |
| 2026-11-29 | analysis / superseded | T2C smoke1: top-2 codeword what-if, CURRENT s42 COCO e044 only; CPU, no training; cleared once by supervision groundeddna-9a (T2C_smoke1_20261129, record 96a9fbcf) on package cec08857 / prereg 159a8c9d / AMEND1 020a4098 / manifest … | 2809 |
| 2026-11-29 | analysis / superseded | NF_DNA_run1: NUS-WIDE + Flickr25k baselines in DNA space, seed 42, validation / opt_train; COCO control first; CPU, no training; cleared once by supervision groundeddna-27 (NF_DNA_run1_20261129) on package 4d110e87 / manifest 9203 … | 2836 |
| 2026-11-29 | analysis / superseded | [no run; records only] CURRENT vs CPD on interpretability (user question), from stored SR / TCX score JSONs; 3 seeds each, same scorer and population | 2883 |
| 2026-11-29 | analysis / superseded | SRB-DNA: the 15 COCO-s42 SRB baseline code files rescored in DNA space on the same SR population (validation 1000 / opt_train 9000), user correction "baseline도 똑같은 DNA 코드로 계산해야해"; re-scoring of stored arrays only, CPU; tmux srbdna … | 2919 |
| 2026-11-29 | negative / reverted | TCX final scoring: SR extraction 63 + paired TC − BASE 30 + tables 10 + D-a 72 + pre-registered verdict, CPU; cleared once by supervision (groundeddna-19) on package 43848aba / manifest ea7244e9 / PINS_TCXSCORE b710163e (JSON a249 … | 2969 |
| 2026-11-29 | analysis / superseded | MAQ run2: query-side multi-codeword retrieval diagnostic (recovery of run1), CPD s42 primary endpoints (COCO e044, NUS / Flickr e009), CPU; cleared once, conditional on the TCX end, by supervision (groundeddna-dd) on PINS_MAQ v3 6 … | 3044 |
| 2026-11-28 | active | TCX cells: CPD base (XB) and CPD + centered τ (XT) × COCO / NUS / Flickr × seeds 42 / 43 / 44 = 18 cells, all stop 59 (stop-only longer-length design; lr horizon 60, Sinkhorn horizon COCO 45 / NUS·Flickr 10 unchanged); cleared onc … | 3092 |
| 2026-11-28 | negative / reverted | MAQ run1: query-side multi-codeword retrieval diagnostic, CPU, cleared once by supervision (groundeddna-e9) on PINS_MAQ ea3aa743; tmux maq_run1_20261128 21:42:22–21:42:31 KST (10 s), rc 10 | 3122 |
| 2026-11-28 | active | TCX smoke: COCO CPD + centered τ s42 epochs 0–4 (GPU 0) + Flickr CPD base s42 epochs 0–14 (GPU 1), the stop-only longer-length design (user order 11-28 "긴 길이의 epoch을 추가해서 확인"); cleared by supervision "TCX v2 기술 검토" (groundeddna-85 … | 3143 |
| 2026-11-27 | - | [no run; records only] User's three design ideas discussed with supervision (similarity-mimicking loss, per-slot patch-distribution entropy, several nearest codewords per slot): literature survey + history check + supervision revi … | 3171 |
| 2026-11-27 | analysis / superseded | VB2D0 SR: human-label retrieval scoring of VB2D0 (suffix weight decay 0) against VB2 (primary) and FZ (secondary), seed 42, endpoints COCO e044 / NUS e009 / Flickr e009; 10 CPU extractions (CTRL first) + 6 paired scorings; cleared … | 3189 |
| 2026-11-27 | active | VB2D0 D3: relative parameter shift of the vision suffix (blocks 10–11) vs the pretrained snapshot at the 9 fixed endpoints (FZ / VB2 / VB2D0 × Flickr e009, NUS e009, COCO e044), accepted tool d3_shift 886af97b unchanged; cleared b … | 3252 |
| 2026-11-27 | active | VB2D0 cells: VB2 + suffix weight decay 0 (user order "1과 2 진행." item 1; A05 §5a), COCO / NUS / Flickr seed 42; cleared by audit dc03f19d; guarded wrapper launch_cells_guarded_20261127.sh (6b96fe68); tmux v8bb_VB2D0_cells 18:46:31– … | 3289 |
| 2026-11-27 | active | G1V16: VB2 Flickr smoke (epochs 0–1) re-run on the CURRENT (post-D-b) tree vs the 11-25 pre-D-b VB2 smoke; cleared by audit 49a66663 §1; tmux g1v16_vb2 18:39:45–18:41:49 KST (124 s; cell 80 s, GPU 2), rc 0; PINS_G1V16 b8b1e1ad, ma … | 3329 |
| 2026-11-27 | active | WX: whitening diagnostic of the existing VTB2 checkpoints (user order "1과 2 진행." item 2; v3 cleared by audit b7320b4a §2), tmux wx_whiten_20261127 18:11:00–18:18:57 KST (478 s), rc 0; PINS_WX 9935897b before / after; no training,  … | 3349 |
| 2026-11-27 | active | VB2D0 smoke recovery re-check (supervision fa18c088 F1 + F2; v3 cleared by audit b7320b4a): checker v3 42980a48 on the PRESERVED smoke outputs, no retraining, tmux v8bb_VB2D0_recover 18:09:11–18:09:45 KST (34 s), rc 0; PINS_BB_VB2 … | 3397 |
| 2026-11-27 | negative / reverted | VB2D0 smoke (decay-0 contrast, A05 §5a): VB2 + --weight_decay 0.0, Flickr epochs 0–1, one approved run (audit 78e8d221), tmux v8bb_VB2D0_smoke, 16:38:57–16:44:03 KST (306 s), rc 1; PINS_BB_VB2D0 a62b73ac 209/209 before and after | 3417 |
| 2026-11-27 | analysis / superseded | TCRTSR: SR scoring of TC26 vs B26 (same current source; one recorded flag, cibhash_dynamic_tau_space raw → centered), COCO s42/43/44, e044 primary + fixed e019 / e004 sensitivity, one approved CPU run (audit_TCRT_complete_TCRTSR_c … | 3440 |
| 2026-11-27 | analysis / superseded | TCRT six cells: B26 (10-22 v6 base command) and TC26 (+ --cibhash_dynamic_tau_space centered) × COCO s42/43/44 on the current source, one approved run (audit_TCRT_six_cells_clearance_20261127 7be57596), tmux tcrt_cells_20261127, 0 … | 3508 |
| 2026-11-27 | analysis / superseded | TCRT smoke: TC26 (v6 base + --cibhash_dynamic_tau_space centered, current source) COCO s42 epochs 0–4, one approved run (audit_TCRT_smoke_clearance_20261127 26886a69), tmux tcrt_smoke_20261126, 02:48:35–02:53:44 KST (309 s; cell 2 … | 3543 |
| 2026-11-26 | negative / reverted | TCSR: zero-training SR re-score of TC vs matched v6 BASE, COCO e044, one approved CPU run (audit_TCSR_v2_clearance 554f9a6c), tmux sr_tcsr_coco_20261126, 22:38:24–22:42:32 KST (248 s), rc 5; stopped at the TC_s42 entry check | 3574 |
| 2026-11-26 | analysis / superseded | B0 v2: caption-side target quality reference, CURRENT s42 COCO e044, one approved CPU run, tmux sr_b0_s42_20261126, 18:33:17–18:33:51 KST (34 s; tool 29.4 s), rc 0; PINS_B0 55a4e597 before and after | 3602 |
| 2026-11-26 | analysis / superseded | D3: relative parameter shift of the stage-BB CLIP suffix blocks 10–11, one approved CPU run, tmux sr_d3_s42_20261126, 18:06:56–18:07:24 KST (28 s), rc 0; PINS_D3 677b6584 before and after | 3672 |
| 2026-11-26 | analysis / superseded | SRB-s42: extract14 → score, one approved chain, tmux sr_srb_extract14_score_v2_20261126, 14:51:18–14:53:59 KST (161 s), rc 0; extract14 14/14 rc 0 (14:51:20–14:52:36), score rc 0 (81 s); PINS_SRB_s42_v2 59615018 verified before an … | 3747 |
| 2026-11-26 | analysis / superseded | SRB-s42 limited pilot: OH e199 anchor → CURRENT s42 regress, one approved chain, tmux sr_srb_anchor_regress_v2_20261126, 00:52:47–00:53:10 KST, rc 0; PINS_SRB_s42_v2 59615018 verified before and after. CPU only, no training, no te … | 3812 |
| 2026-11-25 | analysis / superseded | diagnostic D-1 / D-2 on the existing CURRENT s42 COCO code (sha256 f44f7eb0…), SR population (1,000 validation queries / 9,000 opt_train gallery). One approved CPU run, tmux sr_d1d2_s42_v2, 23:20:18–23:20:41 KST (inner 20 s), rc 0 … | 3839 |
| 2026-11-25 | negative / reverted | stage BB D-b: VTB2 = CLIP vision AND text blocks 10–11 trained (suffix lr 1e-5) vs FZ (same layer-10 prefix path, both frozen), seed 42, three datasets; smoke 16:45–16:50, cells + scoring 17:10:37–18:13:21 KST, every step rc 0; ta … | 3906 |
| 2026-11-25 | negative / reverted | stage BB D-b checks: G1V15 (text flags off, bit identity) PASS on both arms; E-T2 (same weights: text prefix + frozen text suffix vs cached text) PASS on Flickr, FAIL on NUS (one pre-set loss gate), COCO not run. One approved chai … | 3965 |
| 2026-11-25 | analysis / superseded | stage BB D-b source: CLIP text blocks 10–11 as a trainable suffix (default off), built in an isolated snapshot, reviewed (pkg1 → pkg2), applied once to the shared tree (14:14:25–14:14:26 KST, rc 0). No training, no real-weight for … | 4020 |
| 2026-11-25 | analysis / superseded | stage BB D-b preparation: text-prefix builder (CPU synthetic tests 104, mutation run 4 50 / 50 with one documented equivalent mutant; runs 1–3 kept) + 64-row sample (11:34:37–11:35:20 KST, GPU 0, rc 0) + full build of the three tr … | 4071 |
| 2026-11-25 | negative / reverted | stage BB D-a: CLIP vision blocks 10–11 trained (VB2, suffix lr 1e-5) vs the same layer-10 prefix path with the blocks frozen (FZ); no source change during the run (144-line pins FZ 90895d9f / VB2 90001075, re-verified after the ru … | 4119 |
| 2026-11-25 | analysis / superseded | stage BB, backbone-adaptation preparation (plan_backbone_adaptation_20261125.md v2.1 §5): layer-10 prefix caches; default-off source applied to the worktree; G1V14; FZ / VB2 Flickr smokes (epochs 0–1) with a near-scorer recovery;  … | 4202 |
| 2026-11-25 | analysis / superseded | stage SR, first semantic-retrieval scoring under contract v2.1: no training; CPU only; validation queries × opt_train gallery (COCO 1,000 / 9,000, NUS 1,050 / 9,450, Flickr 500 / 4,500); 21 code files = CPD s42 + CURRENT s42–44 +  … | 4238 |
| 2026-11-25 | analysis / superseded | stage WD, Wasserstein gradient diagnosis: no training; CPU only; 14 checkpoints (CPD and CURRENT seed 42: NUS e004 / e009, Flickr e004 / e009, COCO e004 / e019 / e044) × 8 fixed opt_train batches = 112 measurements; sequential lau … | 4346 |
| 2026-11-25 | negative / reverted | V8 round 10, WK3: no core source change (existing flag `--lambda_wasserstein`; arm registered in the stage tools gen / compare / check; new CPD-referenced table `stageV8/table_wk3.py` with 13 fixture tests, mutants 9 / 9) + 1 smok … | 4372 |
| 2026-11-24 | analysis / superseded | V8 round 9, CPD: no source change (existing flag `--routing_plan_detach_pool`; arm registered in the stage tools) + existing tests (14 pass) + 1 smoke cell (Flickr, epochs 0–1, 17:38:07 – 17:40:13 KST incl. scoring, 126 s) + 3 tra … | 4406 |
| 2026-11-24 | negative / reverted | V8 round 8, HPSD: no source change (the two round-7 flags together) + 3 new focused tests (294 with the related files; combination mutants 5 / 5) + 1 smoke cell (Flickr, epochs 0–1, 01:40:45 – 01:46:52 KST incl. scoring, 367 s) +  … | 4449 |
| 2026-11-23 | negative / reverted | V8 round 7, HPL / SDC: source change (two default-off flags `--routing_pool_mode hard_top1`, `--lambda_slot_recon`; 248 lines added, 9 removed vs the round-6 pinned bytes) + 33 new focused tests (291 with the related router / dist … | 4500 |
| 2026-11-21 | - | [stage GM: no training, no encode, no checkpoint. Re-scoring of the 2026-11-09 official code sets with graded-relevance metrics — 1 first-cell check (Flickr, our ON seed 42; 01:22:42 – 01:23:06 KST, 25 s) + 1 full CPU run (3 datas … | 4552 |
| 2026-11-19 | - | V8 round 6, NUL / NULG | 4603 |
| 2026-11-19 | - | [V8 round 5, TXD / TXS. Runs (validation rows only, no test): | 4683 |
| 2026-11-19 | negative / reverted | V8 round 4, CIR: source change (one new choice `--caption_relation_stage codon`, default path unchanged) + 1 new focused test (9 pass; 78 with the relation tests; sandbox mutants 6 / 6) + 1 smoke cell (Flickr, epochs 0–1, 00:26:46 … | 4751 |
| 2026-11-19 | analysis / superseded | Tier A stage 1: no training; 3 evaluation runs of frozen CURRENT COCO (seeds 42 / 43 / 44, final checkpoint e044) on GPU 5 from a read-only code snapshot — seed 42 00:05:07 – 00:05:56 KST (49 s), seeds 43 + 44 00:06:06 – 00:07:42  … | 4804 |
| 2026-11-18 | - | [V8 round 3 §4, RLO: no source change (existing flags) + 1 new focused test + 1 smoke cell (Flickr, epochs 0–1, cell 20:24:36 – 20:25:45 KST, smoke scoring done 20:26:47) + 3 training cells (seed 42 × COCO N44 / NUS N9 / Flickr N9 … | 4874 |
| 2026-11-18 | - | [V8 round 3 §2–3: source change (two default-off flags) + 1 full pytest suite (suite28, 655 s) + 1 identity cell (G1V10) + 3 smoke cells + 9 training cells (seed 42 × COCO N44 / NUS N9 / Flickr N9 × RBH, RLX, BHC; RBH 16:09:35 – 1 … | 4911 |
| 2026-11-18 | - | [V8 round 3 §1, RLA reproduction: 1 smoke cell (Flickr seed 43, epochs 0–1, new launcher path) + 6 training cells on 6 GPUs (RLA seeds 43 and 44 × COCO N44 / NUS N9 / Flickr N9; chain 15:00:15 – 15:51:29 KST, 3,094 s; tree = the R … | 4976 |
| 2026-11-17 | - | [V8 round 2 (user items 2 + 3): source change (default-off) + 1 full pytest suite (CPU, 668 s) + 1 identity cell + 7 smoke cells (Flickr, epochs 0–1; 3 stopped at the state check, repaired, rerun) + 12 training cells on 6 GPUs (se … | 5036 |
| 2026-11-17 | - | [no run; records only — two literature reviews (research agents), design discussion with the supervision, one execution spec] The user's six items after stage V8 round 1: agreed answers. Items 2 + 3 become round 2 (four arms, pre- … | 5094 |
| 2026-11-17 | - | [V8 CWQ: source change (default-off flag) + 1 full pytest suite (CPU, 653 s) + 1 identity cell + 1 smoke cell (Flickr, epochs 0–1) + 3 training cells on 3 GPUs (seed 42: COCO N44 38.0 min, NUS N9 9.3 min, Flickr N9 4.7 min; chain  … | 5115 |
| 2026-11-17 | - | [V8 CMR: 1 smoke cell (Flickr, epochs 0–1) + 3 training cells on 3 GPUs (seed 42: COCO N44 32.2 min, NUS N9 7.7 min, Flickr N9 4.1 min; chain 18:07:59 – 18:42:23 KST, 2,064 s) + CPU scoring; validation rows only, no test] Stage V8 … | 5152 |
| 2026-11-17 | - | [V8 CCOT: 1 smoke cell (Flickr, epochs 0–1, 71 s) + 3 training cells on 3 GPUs (seed 42: COCO N44 48.7 min, NUS N9 11.2 min, Flickr N9 5.7 min; chain 16:56:14 – 17:47:20 KST, 3,066 s) + CPU scoring of the 3 cells + 3 CPU usage rea … | 5185 |
| 2026-11-17 | - | [U2 v4: 3 training cells on 3 GPUs (U2ST seed 42: COCO N44, NUS N9, Flickr N9; chain 2026-11-16 22:29:07 – 2026-11-17 06:04:57 KST, 27,350 s) + CPU re-scoring of CURRENT seeds 42–44 + CPU scoring of the 3 cells; validation rows on … | 5225 |
| 2026-11-14 | - | [U2 v3 = U2S: 3 gate runs on 3 GPUs (G1 + 2 Flickr smokes, epochs 0–2; 17:10:17–17:27:50 KST, 1,053 s) + 4 CPU usage reads + 3 CPU report-only diagnostic forwards; no cell, no scorer] Stage V7 U2S (spherical local quantisation): t … | 5283 |
| 2026-11-14 | - | [no training, no model run on data; source change + tests + one full pytest suite (CPU, 647 s)] Stage V7 U2S (spherical local quantisation) implemented behind a default-off flag and verified; v3 protocol with armwise admission wri … | 5307 |
| 2026-11-14 | - | [no training; 5 CPU diagnostic forwards on the stored U2 v2 gate runs, about 25 s each, run twice with identical numbers] Stage V7 U2 cause diagnostic (post-hoc and exploratory, not a pre-registered test): the initial codeword con … | 5326 |
| 2026-11-13 | - | [U2 v2: 3 gate runs on 3 GPUs (G1 + 2 Flickr smokes, epochs 0–2) + 4 CPU usage reads on the corrected source; no cell, no scorer] Stage V7 U2 v2: with the CUDA-RNG defect fixed, the index-usage gate fails again on both arms with t … | 5367 |
| 2026-11-13 | - | [3 gate runs on 3 GPUs (G1 + 2 Flickr smokes, 2 epochs each) + 4 CPU usage reads; no cell, no scorer] Stage V7 U2 (rigid text-anchored local codebooks): the pre-registered index-usage gate fails on both arms, so the U2 line stops  … | 5414 |
| 2026-11-12 | - | [no training; 5 CPU/GPU what-if runs on existing checkpoints, 42–79 s each] Stage V7 step 0 for the user's five-step redesign: routing from a text-derived codebook without captions or a student does not pass its gate. The user's l … | 5484 |
| 2026-11-09 | - | [official evaluation, one run: COCO 6 encodes on 6 GPUs + GF scoring + 9-baseline comparison; NUS / Flickr 2 CPU comparisons] R1+R2 on the frozen CURRENT: every comparison complete, and no dataset meets the retrieval floor. COCO O … | 5537 |
| 2026-11-08 | - | [no run; records only] Supervision review of the post-deadline PDS / SVT / SPT results: STPD and SBPD are invalid_implementation (validation captions reach the training target's EMA); PPD, SVPD, SV, NDT and SPT are retired at 0 /  … | 5568 |
| 2026-11-08 | - | [1 smoke + 3 cells, seed 42; 12 CPU scorer calls] SPT (soft visual target + Plan Detach with the dynamic temperature kept on the local slots, through a pinned loss overlay): screen 0 / 3, advance 0 / 3. COCO gets most of its mAP s … | 5596 |
| 2026-11-07 | - | [2 smokes + 6 cells, seed 42; 24 CPU scorer calls] SVT (soft visual target without Plan Detach; CURRENT with the local dynamic temperature off): screen 0 / 3 on both arms, advance 0 / 3. The collision drop of the soft visual path  … | 5626 |
| 2026-11-07 | - | [4 smokes + 12 cells, seed 42; 48 + 8 CPU scorer calls] PDS (Plan Detach added to Pair BCE + Uncertainty, and to soft NT-Xent on CURRENT): screen 0 / 3 on all four arms, advance 0 / 3. The soft visual target lowers total and label … | 5658 |
| 2026-11-07 | - | [no run; records only] Deadline final report and the separate PDV / CDV follow-up: CURRENT is the final fixed recipe; the whole contribution is unmet. | 5700 |
| 2026-11-07 | - | [2 smokes + 6 cells, seed 42; 24 CPU scorer calls] PDV / CDV (Dense Slot Values added to Pair BCE + Uncertainty and to CURRENT): screen 0 / 3 on both arms, advance 0 / 3. PFK's S4 gain did not carry over. On NUS and Flickr total c … | 5712 |
| 2026-11-06 | - | [2 smokes + 6 cells, seed 42; 24 CPU scorer calls] PFK / FK (frozen routing setting added to Pair BCE + Uncertainty and to CURRENT): screen 0 / 3 on both arms, advance 0 / 3. PFK is the first arm on which total and label-condition … | 5747 |
| 2026-11-05 | - | [2 smokes + 6 refit cells, seeds 42-44; no scorer] COCO terminal refit: all complete as training metadata. No official image, code, label or value was used, and this is not a performance result. Encode and score were not run. | 5782 |
| 2026-11-05 | - | [no training; 24 CPU scorer calls on 18 existing checkpoints] VG: three validation gaps on the frozen CURRENT recipe closed. Validity 1.0 and length 15 on CURRENT opt_train DB codes, 9 / 9. NUS and Flickr BIOG ON beats OFF by +.04 … | 5791 |
| 2026-11-05 | - | [no run; records only] Selection freeze resumed: CURRENT is the submission recipe, PCT / PCR retired, remaining gaps separated from the recipe freeze. | 5816 |
| 2026-11-05 | - | [6 cells, seeds 43-44; 30 CPU scorer calls] PCR: PCT repeated on two more seeds: the 3-seed means miss the screen on 3 / 3 datasets, no single seed passes (0 / 9), advance 0 / 3. S4 rises in all 9 pairs, but less on COCO and NUS t … | 5826 |
| 2026-11-05 | - | [1 smoke + 3 cells, seed 42; 12 CPU scorer calls] PCT: CURRENT with only the text-DNA CE replaced by a relation-based pair BCE: screen 0 / 3, but S4 rises by .155-.179 on all three datasets with codon AP near flat and retrieval up … | 5871 |
| 2026-11-05 | - | [1 smoke + 3 cells, seed 42; 12 CPU scorer calls] PCS: PCM1 with its two new BCE terms scaled to the old force on the first batch: screen 0 / 3. This fixed first-batch scale correction did not recover semantics; that does not show … | 5909 |
| 2026-11-05 | - | [2 smokes + 6 cells, seed 42; 24 CPU scorer calls] PCM0 / PCM1 (pair BCE with a caption relation on the clean first forward; no local second-view term): screen 0 / 3 on both arms, semantic guards fail. Codeword-tuple collisions fa … | 5949 |
| 2026-11-05 | - | [2 smokes + 3 cells, seed 42; 14 CPU scorer calls] T2-V1 (first forward clean instead of aug0): misses the screen on 3 / 3 datasets. Pair collision falls on NUS and Flickr and rises on COCO; the U/N gain stays below +.010 on all t … | 6001 |
| 2026-11-05 | - | [no training, no model forward; CPU only] NT-Xent hypothesis review, supervision corrections, D1-lite and CPU replay: no new performance result. Several of my review claims were too strong and are corrected; same-row collision sta … | 6043 |
| 2026-11-05 | - | [2 cells, Flickr seed 42; 17 CPU scorer jobs] FIXED-SGP × proj_lr .0005 (the user's tuning question: SGP held fixed, one different existing hyperparameter halved): fails both guard sets. Retrieval rises (+.0187 / +.0201) but own l … | 6097 |
| 2026-11-04 | - | [2 cells, Flickr seed 42; 8 CPU scorer jobs] FIXED-FNE × λ_text_hash_ntxent .025 (the user's tuning question: FNE-LEO full exclusion held fixed, one different existing hyperparameter halved): fails both guard sets. Against same-h  … | 6139 |
| 2026-11-04 | - | [no training; 24 CPU scorer jobs; COCO seeds 42-44] FIXED-K16 × existing W .05 (the user's tuning question: R4K16 held fixed, one different existing hyperparameter varied, λ_wasserstein .05 vs CURRENT .15, using the already traine … | 6173 |
| 2026-11-04 | - | [no training; 36 CPU scorer jobs; seeds 42-44] R4K16-3S (the fixed R4 with K = 16, deploy-only; all nine CURRENT parents): pair collision falls on 9 / 9 seed-dataset pairs and every control is clean, but COCO fails the guard (S4 − … | 6208 |
| 2026-11-03 | - | [3 cells, seed 42, from scratch] Addendum FNE-LEO (local lexical-element-overlap negative exclusion in the per-slot pre-VQ instance NT-Xent): fails the screen guard on 3 / 3 datasets — each misses the near P(share / d = 1) protect … | 6260 |
| 2026-11-03 | - | [no training; 30 CPU scorer jobs; seeds 43 / 44 added to 42] R4-REPEAT (the fixed deploy-only K8 cluster UOT + CURRENT top-p on the existing seed-43 / 44 parents): the diversity gain repeats on every seed and dataset (U/N +.011 …  … | 6323 |
| 2026-11-03 | - | [6 cells, seed 42, from scratch] Addendum PEV (patch evidence before codeword selection; MEAN vs LSE aggregation of centered-L2 patch–codeword scores): both arms fail the screen guard on 3 / 3 datasets. MEAN (a hard-forward identi … | 6355 |
| 2026-11-03 | - | [6 cells, seed 42, from scratch; revision r2] Addendum SIB (semantic-neighbourhood conditional-IB surrogate; SIB0 beta 0 / SIB beta .1): replacing the local instance NT-Xent and the diagonal text-DNA NT-Xent with pseudo-caption-gr … | 6406 |
| 2026-11-03 | - | [사용자 문제 제기·코드 감사 완료] 의미 축에 맞지 않는 증강·instance contrastive 가정과 정보 병목의 역할 재정의 | 6459 |
| 2026-11-03 | - | [3 cells, seed 42, from scratch] Addendum IA (independent attention reader: frozen CLIP dense keys, one image-only 512-d query in training and deployment, adapter values, patch-direction softmax tau .01, no UOT / top-p / plan / Wa … | 6515 |
| 2026-11-03 | - | [6 heads, seed 42; 200 steps each] Addendum GR (global residual): a global-codon head that reads only the part of the pre-VQ global feature NOT explained by the four final local codons (GR) separates far more collisions than the m … | 6572 |
| 2026-11-03 | - | [6 cells, seeds 42–44] Addendum P5W: on the SELECTED recipe (COCO T10W15 N44, Flickr N9) the axis-permutation control FOLLOWS on 3 / 3 seeds — under the joint four-axis permutation the primary-object code meaning moves to slot 4 ( … | 6623 |
| 2026-11-03 | - | [3 cells, seed 42, from scratch] Addendum RGS8 (fine-patch caption teacher + K8 region router for the image-only student and deployment only): the reported final saved non-student tensors equal the parent's, damage is much smaller … | 6658 |
| 2026-11-03 | - | [3 cells, seed 42, from scratch] Addendum RG8 (region-unit routing K = 8 + the current top-p at every router call): the no-fit R4 gain does NOT survive training — S4 falls .10–.19 on all three datasets, retrieval −.0135 / −.0020 / … | 6693 |
| 2026-11-02 | - | [no training; seed 42; 16 scoring jobs] Router screen R4 (K = 8 region units + the CURRENT adaptive top-p): without retraining, unique (+.018 / +.036 / +.017), tuple U_K and pair collision improve over R0 on all three datasets wit … | 6732 |
| 2026-11-02 | - | [no training; seed 42; 40 scoring jobs] Router screen R0–R3: removing the post-plan top-p (R1) or aggregating patches into per-image k-means regions before the same UOT (R2 K = 4, R3 K = 8) lowers S4, unique and object grounding a … | 6762 |
| 2026-11-02 | - | [3 cells, seed 42; 200 steps each] Addendum DGH (direct global head): reading the pre-VQ global token and the parent's final local 12 nt, a new head that picks a feasible global codon moves the global codon on 72–85 % of images an … | 6802 |
| 2026-11-02 | - | [no training; seed 42; ~30 s per dataset] GD-MECHANISM: on a fixed paired-view bank the GLOBAL-DNA stage lowered its own objective only on NUS (−.004 / −.008) and raised it on Flickr (+.027 / +.022); enumerating all 64 global code … | 6851 |
| 2026-11-02 | - | [3 cells, seed 42; 200 steps each] Addendum GLOBAL-DNA: training only the global branch (global_adapter + codon_heads[0]) with the full-DNA NT-Xent on the final global-first DNA, local path frozen, does NOT pass its seed-42 expans … | 6868 |
| 2026-11-02 | - | [CPU only, no training; 9 working parents + 3 identity controls] Addendum RCP-R0: recentring the local codewords on deployment tokens with the caption-routed (teacher) membership does NOT bring the deployment assignment closer to  … | 6916 |
| 2026-11-02 | - | [record of 2026-11-01 results; 3 cells + existing outputs] Addendum CTLW and the bidirectional absolute rates: the COCO working recipe T10W15 beats a Wasserstein-matched OFF system control on every BIOG reading (retrieval +.0965,  … | 6955 |
| 2026-11-01 | - | [3 cells] Addendum DW (seed-42 screen): writing the local codebook EMA from caption-free tokens during training does NOT pass its cost gate — COCO T10W15 gains retrieval (+.0115) but loses diversity (U/N −.076) and S4 (−.046), NUS … | 6994 |
| 2026-11-01 | - | [no training] Addendum RCD: re-centring the local codewords once on deployment-path tokens raises global-first retrieval on every checkpoint (COCO +.029, COCO T10W15 +.014, NUS +.009, Flickr +.014; 12 / 12 seeds positive) but lowe … | 7025 |
| 2026-11-01 | - | [no training] EMA codebook diagnosis (user request) + diagnostics A / B: the EMA codewords sit at the caption-routed TRAINING tokens, the deployment tokens are displaced from them, and re-fitting the centres to deployment tokens o … | 7053 |
| 2026-11-01 | - | [no training] Collision decomposition and NUS retrieval diagnosis: 80-91 % of the duplicate DNA already exists as identical 5-codeword tuples (codon-head merging 7-17 %, projection 2-3 %), and 91-97 % of colliding pairs share a da … | 7085 |
| 2026-11-01 | - | [offline diagnostic, no network retraining] Addendum G6c: the HQ r1.1 metric does NOT pass its gate — codon-only decoding rises by only +.006 / +.013 / +.007 (bar +.02) — so the HQ path ends; outside every rule, re-estimating the  … | 7113 |
| 2026-10-31 | - | [36 cells] Addendum LAMD (per-dataset loss weights; user 10-31: common = architecture / training method / loss ON-OFF, weights per dataset): MS-COCO selects text .10 / Wasserstein .15 (val mAP@R on the global-first DNA +.021, S4 + … | 7146 |
| 2026-10-31 | - | [offline diagnostic, no network retraining] Addendum G6b: re-quantising the frozen tokens in a VISUAL space keeps retrieval on all three datasets, and an equal-weight visual + word-score space with one-to-one codons (hyb BIJ) keep … | 7188 |
| 2026-10-31 | - | [source change, no training] Common evaluator: explicit bio-projection policy (global-first) applied; a compatibility regression in the first version found and fixed; full suite = the 43 known failures, 0 new; source pin amend20 | 7225 |
| 2026-10-31 | - | [evaluation, no training] Addenda P15B and COMP: P1-P5 hold on the adopted global-first DNA exactly as on the raw bases (COCO / NUS 5 of 5; Flickr all but P4 "sunset"; the axis-permutation control P5 follows on all three, Flickr o … | 7261 |
| 2026-10-31 | - | [27 cells] Addendum LAM (plan v5 stage B, loss-weight grid): no grid point is acceptable on all three datasets — each dataset keeps its own weights; text .10 / Wasserstein .15 passes the screen on COCO only, and text .10 / Wassers … | 7290 |
| 2026-10-31 | - | [official test, read once] Addendum TEST-OFF: on the official test, text supervision beats the matched text-OFF model by +.046 (NUS-WIDE) and +.038 (Flickr25K) BIO mAP@R under the adopted projection, every seed positive (old proje … | 7324 |
| 2026-10-31 | - | [supervised offline diagnostic, no network retraining] Addendum GATE G6: re-quantising the trained slot tokens in the word-score space at deployment raises codon decoding (+.026 … +.076), S4 (up to .72 → .95 on NUS) and unique, bu … | 7346 |
| 2026-10-31 | - | [supervised offline diagnostic, no network retraining] Addendum GATE G5: the same 64 states partitioned in a text-learned space keep more meaning — k-means on ridge-predicted axis-word scores raises codon-free decoding AP by +.049 … | 7394 |
| 2026-10-31 | - | [diagnostics, no training] Addendum GATE: none of the three training-free gates opens a full-training direction — the global codon already carries retrieval (removing it costs −.026 / −.011 / −.005), a one-to-one codeword→codon ma … | 7428 |
| 2026-10-31 | - | [scoring, no training] Addenda PB-DEC / PB-NEAR: on the adopted global-first DNA, (1) codon-only decoding keeps its accuracy (BIOG − RAW ≥ −.026, scene largest; coverage ≥ .986) and the text model beats its matched OFF on every ax … | 7464 |
| 2026-10-31 | - | [21 cells] Addendum CB2: SG and P do not carry over — no arm is "promising" on all three datasets; both help MS-COCO, both lower NUS-WIDE (action axis −16 … −27 % own lift, S4 −.05 … −.06, 3/3 seeds for SG), and on Flickr25K the c … | 7506 |
| 2026-10-30 | - | [12 cells] Addendum CB (cause separation for the external review, MS-COCO N44): relaxing the patch marginal alone does not help (S: S4 −.073; SN without top-p: −.131); grounded keys + relaxed marginal (SG) and text_code_kl on the  … | 7551 |
| 2026-10-30 | - | [re-scoring, no training] Addendum BP-REPROJ: the 30-bit baseline matrix re-projected with the adopted global-first rule (user principle: the same rule for every method) — controls exact in 81 of 81 cells; baselines move −.004 … + … | 7578 |
| 2026-10-30 | - | [official test, re-scored under the adopted projection] NUS-WIDE / Flickr25K ON codes (encoded 10-29) with the global-first projection: BIO mAP@R .8065 ± .0037 / .8438 ± .0034 (old projection .8087 / .8430); raw mAP@R identical to … | 7614 |
| 2026-10-30 | - | [decision] The global-first projection is adopted as our model's bio projection (user: "이 수정을 채택하자") | 7633 |
| 2026-10-30 | - | [scoring, no training] Addendum PB: every interpretability reading so far was taken on the raw bases, not on the bio-projected DNA the paper reports; the evaluator's DP projection puts its tie-broken edits at the END of the code,  … | 7647 |
| 2026-10-30 | - | [note] The sealed COCO test result was partly exposed to an outside review agent; contents unchanged, values not passed to this line | 7684 |
| 2026-10-30 | - | [scoring, no training] Addendum UA (plan v5 stage A): no single training + deployment choice passes all three datasets — the retrieval guard (나) blocks all 7 candidates on MS-COCO and NUS-WIDE, and the COCO action axis blocks 6 of … | 7696 |
| 2026-10-30 | - | [3 cells, reported] Addendum PDSTC: Centered-Caption Temperature on top of PDS adds nothing — Code-to-Word AP −.001 (its own mechanism), retrieval −.0097 vs PDS (guard −.008 missed), primary axis below on 2 of 3 seeds; against the … | 7739 |
| 2026-10-30 | - | [note] The COCO official test of "PDS + Deploy-time Sparse OT" was scored automatically before the user's 10-29 decision could stop it; its values are sealed unread | 7763 |
| 2026-10-29 | - | [official test, read once] Addendum TEST-FLICKR: the text-path Flickr25K final (refit v6 base) reaches BIO mAP@R .8430 ± .0029 — level with the anchor model (.8434 ± .0066, −.0004) and above every 30-bit baseline (best: OH .8366 ± … | 7773 |
| 2026-10-29 | - | [housekeeping] COCO val2014 restored: the 16 unreadable DB images replaced from the identical remote copy; the folder swapped, the damaged one kept | 7799 |
| 2026-10-29 | - | [scoring, no training] Addendum PDSQ-R: "PDS training + Deploy-time Sparse OT (γ 10)" passes every item against the v6 base — it replaces PDS as the MS-COCO final (user decision 1); val mAP@R .6293 (+.022 vs base, −.006 vs the anc … | 7811 |
| 2026-10-29 | - | [housekeeping] /data cleanup: 42 unused cache directories deleted (1,093 GB), user decision | 7850 |
| 2026-10-29 | - | [refit] Addendum RF-C: MS-COCO PDS (Plan Detach + Selective Plan Distillation, N44) refit on the full training split — 3 of 3 cells rc 0; official query codes written, the DB encode stopped on 16 unreadable images (disk/filesystem … | 7861 |
| 2026-10-29 | - | [official test, read once] Addendum TEST-NUS: the text-path NUS-WIDE final (refit v6 base) reaches BIO mAP@R .8087 ± .0034 on the official test — above every 30-bit baseline (best: OH .8053 ± .0019, +.003) but below the anchor mod … | 7884 |
| 2026-10-29 | - | [refit + test path] Addendum RF-NF: NUS-WIDE and Flickr25K finals (v6 base, N9) refit on the full training split; official codes written by a validated dense-feature encode path (codes only); the scorer validated by a positive con … | 7920 |
| 2026-10-29 | - | [scoring, no training] Addendum PDNQ (reported): Deploy-time Sparse OT on the NUS Plan Detach finals also adds on top — Mean Slot Specificity +.011, Unique Code Rate +.011, Slot Similarity −.027 (3/3 seeds each), retrieval +.001,  … | 7946 |
| 2026-10-29 | - | [3 cells] Addendum PDS (Plan Detach + Selective Plan Distillation, MS-COCO N44): every item passes except the scene axis — mechanism (deployed slots per patch −.51), Mean Slot Specificity +.036, retrieval +.023 (.630, .006 below t … | 7995 |
| 2026-10-29 | - | [3 cells, reported] Addendum PDF (Plan Detach on Flickr25K N9): the same pattern as NUS — Train-Deploy Agreement +.095 (3/3), retrieval unchanged (+.001), Mean Slot Specificity −.058; condition and scene axes below −.05 on 2 of 3  … | 8049 |
| 2026-10-29 | - | [3 cells] Addendum PDN (Plan Detach on NUS-WIDE N9): the mechanism repeats (Train-Deploy Agreement +.122, 3/3 seeds) and retrieval rises a little (+.008), but Mean Slot Specificity falls (S4 −.047), the slot-cosine guard is missed … | 8071 |
| 2026-10-29 | - | [scoring, no training] Addendum PDQ: Deploy-time Sparse OT adds on top of Plan Detach — on the three Plan Detach finals, replacing only the deployed plan by the quadratic UOT plan (γ 10) raises Mean Slot Specificity +.038 and Uniq … | 8113 |
| 2026-10-29 | - | [diagnostic, no training] Addendum WG: the Wasserstein term's gradient share in Sparse OT is ~1/15 of the base's early (e004) but .58 of it at the end (e044) — by the pre-registered rule (≤ .5 at both) no Lower Wasserstein Weight  … | 8165 |
| 2026-10-29 | - | [3 cells] Addendum SOT (quadratic-regularised UOT plan instead of entropic + top-p, MS-COCO N44): the claim holds and retrieval rises (codon S4 +.094 and val mAP@R +.0135, both 3/3 seeds; unique +.028, slot cosine −.086), but the  … | 8189 |
| 2026-10-29 | - | [diagnostic, no training] Stage SOT steps 1–3b: sparse OT fitted to the router (survey, solver, training-free what-if, deployment-only scoring) — replacing the deployed plan by a quadratic-regularised UOT plan (no top-p) on the tr … | 8245 |
| 2026-10-29 | - | [3 cells] Addendum PDT (OT plan detached in slot pooling, MS-COCO N44): every item passes except the scene-axis guard — retrieval +.023 (3/3 seeds), Train-Deploy Agreement +.14, deployed slots per patch −.25, caption-routed and de … | 8308 |
| 2026-10-28 | - | [scoring, no training] 1-3 follow-up: the codeword-memory routing is NOT adoptable — at the same retrieval it loses a quarter to a third of the Slot Specificity on every dataset (S4 −.15 / −.25 / −.15 with OT; −.15 / −.23 / −.06 w … | 8353 |
| 2026-10-28 | - | [6 cells] Addenda SN / TC (MS-COCO N44): neither arm is carried forward. NEG (same-image slot negatives in the two-view term) makes the slots nearly orthogonal (slot cosine .74 → .13) but loses retrieval (−.038), Slot Specificity  … | 8383 |
| 2026-10-28 | - | [plan, no results] Plan v3: the hypothesis map (H0–H9 with the experiments that tested each) and the run order SN/TC → 1-3 follow-up → PDT (plan detach in pooling) → sparse OT | 8432 |
| 2026-10-28 | - | [diagnostic, no training] 1-3 what-if: routing at inference with each codebook's codewords as a memory (no student) gets within .02–.04 of the trained student's Train-Deploy Agreement; the hard argmax version brings slot similarit … | 8445 |
| 2026-10-28 | - | [diagnostic, no training] Stage R2: the per-slot two-view term (cibhash) is NOT satisfied through the shared slot component — its instance signal is carried by the slot-specific residual alone (9/9 base seeds); dynamic τ spans 1.1 … | 8479 |
| 2026-10-28 | - | [design record, no results] How to describe the AA2 router if it is adopted: a retrieval step with query = caption, key = frozen dense CLIP patch embedding, value = adapter patch embedding, and entropic OT as the retrieval rule; a … | 8576 |
| 2026-10-28 | - | [3 cells] Addendum TV (per-slot t↔v on the residual-value base, MS-COCO N44): NOT carried forward. Without dense values the t↔v term costs little retrieval (−.004) and raises Slot Similarity only +.03 (vs +.07 with DV), but it sti … | 8609 |
| 2026-10-28 | - | [9 cells] Addendum DV (dense slot values, MS-COCO N44): none of the three arms is carried forward. DV (dense keys + values) sharpens caption routing (.50 → .60) but not deployment, makes the slots more alike (Slot Similarity .74 → … | 8665 |
| 2026-10-28 | - | [tool + validation, no training] Slot CLIPScore built and validated on MS-COCO: its ranking of 18 checkpoints follows the GT-based Object Entry Rate (Spearman ρ object .91, other object .87; pre-registered pass ≥ .5), every run se … | 8709 |
| 2026-10-28 | - | [analysis, no training] Step 0 for the per-slot text↔visual contrastive (t↔v) on the residual-value COCO base: its plan gradient does not point at the named objects (r ≈ 0, like the two-view term), its adapter gradient at λ 1 is 3 … | 8738 |
| 2026-10-27 | - | [design record, no results] Where the v6 line stands after addenda U–LR2, what every rejected change had in common, and the next candidates (user request; metric names per METRIC_NAMES.md) | 8759 |
| 2026-10-27 | - | [6 cells] Addendum LR2: an intermediate cosine horizon (20; LR at the stop = 58 % of the maximum) on NUS / Flickr N9 — the retrieval gain of LR1 disappears (Δ mAP@R +.003 / −.003) while codon S4 still falls (−.044 / −.069) and one … | 8807 |
| 2026-10-27 | - | [code fix, no training] args.txt minus sign: every dash-splitting reader read a negative setting back as positive; repaired from the run's `config.pt` in the three readers of this tree; no recorded result changes | 8840 |
| 2026-10-26 | - | [9 cells] Addendum LR1: cosine LR horizon aligned to the stop (N+1) instead of 60 — retrieval rises on every seed of every dataset (+.006 / +.008 / +.011), but the codon interpretability readings fall on NUS and Flickr (S4 −.06 /  … | 8865 |
| 2026-10-26 | - | [analysis, no training] Why the scene axis fell under AA2: the scene slot did what it was asked (background share of its input .64 → .79, primary .12 → .03) and kept its own sharing on scene-only pairs; the fall comes from the oth … | 8886 |
| 2026-10-26 | - | [6 cells] Addendum AA2 (frozen CLIP-space routing with a CLIP-scale epsilon, MS-COCO N44): the prior-work fix works once ε matches the space — the named object's patches now enter the named slot with probability .62 / .48 (base .4 … | 8906 |
| 2026-10-26 | - | [analysis, no training] Why CLIP's last-layer patch tokens point away from the caption's object: the inversion lives in the residual stream (already at layer 6 and growing with depth), where background patches carry the image-leve … | 8931 |
| 2026-10-25 | - | [6 cells + analysis] Addenda AA / AB (grounded routing, MS-COCO N44): both raise the top-1 grounding (deployed .44 → .62 structural, → .48 loss; caption-routed .50 → .76 / .56) and retrieval (+.029 / +.032), but the plans become n … | 8955 |
| 2026-10-25 | - | [analysis, no training] Step 0 for grounded routing: the frozen dense CLIP space also grounds the scene caption (background → slot 4: AUC .72, top-1 .47 vs the trained router's .57 / .30); with the older Stage-S1 captions the same … | 8990 |
| 2026-10-23 | - | [analysis, no training] Why only half of a named object's patches pick the named slot first: the routing keys (CLIP last-layer residual patch tokens) point AWAY from the caption's object in CLIP's own space (AUC .26), the trained  … | 9007 |
| 2026-10-23 | - | [6 cells] Addendum Z-C (D3 confirmation on MS-COCO): mechanism, claim and four of five guards pass by wide margins (deployed slots per patch −.46, S4 +.07, mAP@R +.009, unique +.03, slot cosine −.11), but the action axis R falls − … | 9027 |
| 2026-10-23 | - | [analysis, no training] Inference-time what-if for the two routing knobs (COCO s42 N44): relaxing the slot marginal (λ_b 1 → .3 → .1) leaves the slot masses and the grounding essentially unchanged; a sharper top-p window raises th … | 9052 |
| 2026-10-23 | - | [analysis, no training] Router grounding: under caption routing the OT plan does take the patches the slot's caption names — target patches enter the right slot with probability .44–.48 (chance .25), the choice follows the caption … | 9069 |
| 2026-10-22 | - | [12 cells] Addendum Z (D3, selective plan distillation): the student routes more sharply at deployment and every claim/guard item moves the right way (S4 +.02/+.03, deployed slot cosine −.07, unique +.02/+.03, mAP@R ±.003), but th … | 9091 |
| 2026-10-22 | - | [analysis, no training] Router analysis: the OT does not keep only a few "primary" patches — every patch carries equal mass and caption routing splits the image into distinct, grounded regions; the blur appears at deployment, wher … | 9114 |
| 2026-10-22 | - | [12 cells] Addendum Y (D1 + D2): student-routed scheduled sampling closes the train/deploy codeword gap (+.17–.22) but by making the TRAINING slot tokens collapse (slot cosine .58 → .92 on NUS); codon S4 falls, unique −.05…−.14 —  … | 9143 |
| 2026-10-22 | - | [9 cells] Addendum X: MS-COCO with the chosen C1 slot 2 on the filled cache — P1–P5 pass at both lengths (N44, N39), the permutation control follows | 9180 |
| 2026-10-22 | - | [fill + 18 cells] Addendum W: no empty caption rows (cause: a dropped closing brace and empty fields), NUS-WIDE / Flickr25K rerun on the filled caches with the adopted recipe — NUS passes P1–P5 at both lengths, Flickr P1–P3 + P5 ( … | 9203 |
| 2026-10-22 | - | [6 cells + rebuild] Addendum V: MS-COCO slot 2 as one object — C1 (largest other thing) and C2 (object the primary uses) both pass P1–P4 at N44; the pre-registered rule chooses C1 (mean slot-2 R +.70 vs +.52); the list it replaces … | 9238 |
| 2026-10-22 | - | [12 cells] Addendum U: per-slot fixed-statistic centering (each slot's anchor from its own caption only) replaces the per-image axis centering — pre-registered verdict ADOPT on both datasets (retrieval unchanged, no axis worse by  … | 9267 |
| 2026-10-22 | - | [caption pilot, no training] MS-COCO slot 2 as one object: C1 (largest other thing) and C2 (the object the primary uses) both pass G1–G6; C2 is further from the scene (noun overlap .036 vs .068) and names held / used / ridden thin … | 9305 |
| 2026-10-22 | - | [18 cells + rebuild] axes_v6 base on NUS-WIDE and Flickr25K: unified captions + rebuilt caches; P1–P3 and P5 pass at both lengths on both datasets, P4 passes on NUS (fails on Flickr, sunset); every axis R > 0 on all 12 runs, retri … | 9333 |
| 2026-10-22 | - | [decision + caption pilot] NUS-WIDE / Flickr25K axes fixed at r1 (full generation started); MS-COCO r2 (person primaries by age group and sex, list clean-up (b)) meets the person checks, list still fails G3 (list~scene .138) and G … | 9371 |
| 2026-10-21 | - | [caption pilot, no training] axes_v6 unified per-dataset captions: after the one allowed revision (r1) NUS-WIDE and Flickr25K pass all six gates; MS-COCO fails G3 (primary~list .124, half of it "person") and G4 (list self-consiste … | 9404 |
| 2026-10-21 | - | [9 cells] Addendum R2: per-slot projections (CAS) for the CLIP-style text adapters — pre-registered choice for the rebuild is the MLP adapters (neither CLIP-style form keeps the scene axis on 2 of 3 datasets), although CAS improve … | 9441 |
| 2026-10-21 | - | [decision] Final per-dataset axes approved for the unified (v6) caption rebuild | 9480 |
| 2026-10-21 | - | [diagnostic, no training] Step 0 for R3: at the slot tokens the visual instance term and the text terms are of similar size and ORTHOGONAL (no conflict); the visual instance term dominates the shared visual adapter, most at epoch  … | 9499 |
| 2026-10-21 | - | [9 cells + gates] Addendum R: CLIP-Adapter-style text adapters — pre-registered verdict ADOPT (P1 / P2 hold everywhere; retrieval and interpretability not worse on Flickr and COCO), but the scene-axis R falls on 8 of 9 seeds and N … | 9529 |
| 2026-10-21 | - | [analysis, no training] Prompt questions (global caption unused by the recipe; COCO primary captions are singular; a viewpoint axis would be a few-state slot) and an architecture review against the cross-modal transfer literature | 9561 |
| 2026-10-21 | - | [decision] Official test once, after the unified rebuild; axes to be fixed soon | 9603 |
| 2026-10-20 | - | [15 cells, Flickr25K] Addendum Q: the condition axis on Flickr passes P1, P2, P3 and the permutation at N4 and N9; P4 misses only on sunset (and sky at N4) | 9611 |
| 2026-10-20 | - | [analysis, no training] Cross-axis noun overlap in the current captions, and what a noun-free activity / relation field would keep | 9640 |
| 2026-10-20 | - | [analysis] 30-bit DNA baselines located (user request): they exist only under the official-test protocol; no record pairs with our validation numbers | 9674 |
| 2026-10-20 | - | [plan] Future task recorded: once the axis set is fixed, regenerate every caption field with ONE prompt version and rebuild the caches in one pass | 9690 |
| 2026-10-20 | - | [analysis, no training] Activity / relation axis: half of its captions carry no action (static "stands beside X"), the verbs that exist follow the primary object, and the phrase embedding is dominated by the other object it names | 9701 |
| 2026-10-20 | - | [analysis, no training] NUS retrieval against other baselines: on the same validation split the condition-axis model is in the baselines' band (below at the registered lengths, level at epoch 4); no comparable official-test number … | 9741 |
| 2026-10-20 | - | [analysis, no training] COCO axes proposal {primary object identity / object colour-texture / relation to surrounding objects / place-background}: two of the four are the strongest axes we have; the colour-texture and relation axe … | 9769 |
| 2026-10-20 | - | [reference] Summary of the survey's cross-modal transfer section (Fan et al., "Inter-modal Interactions in Multimodal Learning: A Comprehensive Survey", ACM Computing Surveys 37(4), Article 111, 2025; `papers/ACM_Computing_Surveys … | 9790 |
| 2026-10-20 | - | [9 cells, MS-COCO] Stage PD addendum P: with the **list of the other things** in slot 2, COCO P-TXT passes at both lengths for the first time, but the list axis itself is not slot-specific (P3 fails, its sharing splits between slo … | 9831 |
| 2026-10-20 | - | [analysis, literature] The text-path problems read as cross-modal transfer (Fan et al., "Inter-modal Interactions in Multimodal Learning: A Comprehensive Survey", ACM CSUR 37(4) 111, 2025) | 9868 |
| 2026-10-20 | - | [9 cells, NUS-WIDE] Stage PD addendum P: with the sky / weather / time / light **condition** axis in slot 2, K64apG0 passes every pre-registered reading at both lengths — the condition slot carries sky / clouds / sunset above text … | 9897 |
| 2026-10-20 | - | [captions, no training] Slot-2 axis pilots (addendum O + amendment O-1): the sky / weather / time / light **condition** axis passes all five gates on NUS-WIDE after one prompt revision; Flickr25K passes four, and G3 fails only thr … | 9935 |
| 2026-10-19 | - | [analysis, no training] Is a "sky / weather / time / lighting" axis the background axis we removed before? History check | 9990 |
| 2026-10-19 | - | [analysis, no training] A "relation of the main object to its surroundings" axis instead of the secondary object: it would duplicate the existing activity/relation axis and is the least image-predictable content measured | 10015 |
| 2026-10-19 | - | [analysis, no training] Dataset label taxonomy and a replacement concept for the secondary-object axis: "sky / weather / time of day / lighting" is frequent in the NUS-WIDE and Flickr25K labels, highly image-predictable, almost ne … | 10029 |
| 2026-10-19 | - | [analysis, no training] Replacement candidates for the secondary-object axis and a prediction for an "image-determined second object" caption rule: no candidate is as image-predictable as the primary object or the scene; the GT se … | 10061 |
| 2026-10-17 | - | [analysis, no training] Three diagnoses of the K64apG0 candidate: (1) the secondary-object axis is learned by the caption-routed teacher but is NOT carried to the deployed (caption-free) codes — the student cannot tell from the im … | 10099 |
| 2026-10-16 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum N: plan step 2 and the axis-permutation control both pass. (A) Codon → caption-word decoding of the deployed codes beats the matched text- … | 10165 |
| 2026-10-16 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum M: NUS N14 — K64apG0 passes P-TXT against its matched text-OFF on 3/3 seeds again (codon +.350 / +.367 / +.519, T .15); with N9 (addendum  … | 10219 |
| 2026-10-16 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum L: K64apG0 against its MATCHED text-OFF. NUS N9: P-TXT passes on 3/3 seeds at codon and codeword level (Δ object R +.38 … +.53, T .15). CO … | 10246 |
| 2026-10-16 | - | [decision + analysis, no training] K64apG0 adopted as the interpretability-centred candidate; check against the plan's claim ladder ("text supervision creates interpretability") | 10305 |
| 2026-10-16 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum K (COCO N44, on K64ap): removing the global codeword from the local codons (G0) makes each codon a function of its codeword and cuts per-s … | 10346 |
| 2026-10-15 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda I/J (COCO N44). I: the online anchor + plan student on K64 (K64ap) keeps K64m's retrieval and object specificity and makes the deployed slo … | 10430 |
| 2026-10-15 | - | [housekeeping, no results] Checkpoints of discarded settings deleted (203.6 GB freed; disk 99 % → 76 %) | 10496 |
| 2026-10-15 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda F/G/H (COCO N44; H also NUS N9). F: a short stage 2 collapses code diversity within 5 epochs. G: codebook size 64 raises retrieval by .020  … | 10515 |
| 2026-10-15 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum D: student router WITHOUT teaching (offline on the frozen S2c networks). The offline control reproduces the online PD1 (ΔS_obj +.007 COCO, … | 10576 |
| 2026-10-15 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum E: epoch sensitivity with 5-epoch checkpoints (PD1m at COCO N44, NUS N19, Flickr N19). Base retrieval is best at the FIRST checkpoint (epo … | 10649 |
| 2026-10-14 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum C: post-mask teacher target (PD1m). Same verdicts as PD1 (pooled and object-axis readings pass, primary 3/3 fails, retrieval up, health ok … | 10706 |
| 2026-10-14 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda A/B: PD1 holds its N39 readings at COCO N44 and at both NUS lengths. The pre-declared secondary stability reading (pooled AND object-axis,  … | 10743 |
| 2026-10-13 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD: caption-free student router + transport-plan distillation (StableMoE two-stage / Learning by Cheating), COCO N39. Neither arm passes the primary 3 … | 10866 |
| 2026-10-13 | - | [analysis, branch text-diag-2026-09 — no training] Dataset image and label characteristics (Flickr25k, NUS-WIDE, MS-COCO; CIFAR-10 for contrast): what each benchmark's retrieval relevance is made of, and what that means for the te … | 10921 |
| 2026-10-13 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ addendum 3, K1d0 stability (COCO N44, NUS N4 and N9, Flickr N4; S2c base): NOT stable by the pre-registered rule. The primary 3/3 reading fails in … | 10952 |
| 2026-10-13 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ addendum 2 (COCO N39, S2c/S2n bases): the K1′d control WITHOUT sharing (K1d0 — the existing own-caption `text_code_kl` simply applied to the capti … | 11008 |
| 2026-10-13 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage T1/T2: the text-similarity contrastive temperature (v42) strengthened (α .3 → .9; raw or whitened caption space) and the per-slot contrastive moved ha … | 11038 |
| 2026-10-13 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ follow-up (COCO N44, NUS N4/N9, Flickr N4; S2c base): the pre-registered stability rule is NOT met — no arm passes P-DELTA_obj on 3/3 seeds at a s … | 11067 |
| 2026-10-13 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ screen (COCO N39): the soft-shared text→code target applied to the caption-free (deployment) forward, with the global gate OFF, makes the deployed … | 11111 |
| 2026-10-10 | - | [analysis, no training] K1′ pre-checks: (1) similar axis phrases do point to images sharing the axis element — 2–6× more often than visually similar images — but only if the soft sharing concentrates on a few nearest batch-mates;  … | 11151 |
| 2026-10-10 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S2: one prompt for four distinct axis captions (primary object / secondary object / action-relation / scene; countable things vs spread-out stuff; col … | 11189 |
| 2026-10-09 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S1v: dense slot VALUES as well as dense routing keys. The S1 side effects disappear (unique codes +.05–.11 over the base, the four slot codes less red … | 11293 |
| 2026-10-09 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S2-0: the EXISTING scene captions in slot 4 instead of the colour captions. The pre-registered swap verdict is NOT supported (scene specificity and re … | 11353 |
| 2026-10-09 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S1: ClearCLIP-style dense routing keys (router cost only) do not make the slot codes object-specific on any dataset; the trained router's object groun … | 11369 |
| 2026-10-09 | - | [analysis, no training] Stage S0 input-side diagnostics: the router's current patch keys point AWAY from the named object, ClearCLIP-style dense keys point at it (mass ratio .37 vs 8.33) — S1 passes its pre-registered gate; the fo … | 11424 |
| 2026-10-09 | - | [design record, no results] Plan v2.1 after the critical re-review of plan v2: root causes R1–R5, candidate remedies K1–K7 with feasibility verdicts, user decisions (K1 deferred; claim scope = object/scene axes on MS-COCO/NUS-WIDE … | 11491 |
| 2026-10-09 | - | [design record, no results] Text-path modification plan v2: the input side (patch-to-slot grounding, axis-caption distinctness) is the only part no campaign has touched; primary dataset moves to MS-COCO (masks + headroom) | 11497 |
| 2026-10-09 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage L: training length. Every Stage 1–3 Flickr variation re-run to N = 19 (and B1 at N = 9): retrieval falls on every arm, the codebooks mature (dead → 0, … | 11502 |
| 2026-10-08 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-D (plan 4d): `text_hash_ntxent` is not removable on either base (codon S and retrieval fall); `xmodal_commit` is removable on the P-mem+SS base by t … | 11529 |
| 2026-10-08 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-A (plan 4a): removing the local slots' instance-contrastive term collapses the local codebooks (dead .47–.61, unique .13–.35) on both bases; the cod … | 11543 |
| 2026-10-08 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-G: removing (G0) or weakening (G1) the codon-stage global gate on B1 and on P-mem+SS. The deployed codon S FALLS on both bases: the global codeword  … | 11557 |
| 2026-10-08 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 3-C: image-conditioned routing anchors (caption-memory projection / predictor head, scheduled sampling, MIX control). Train/deploy codeword agreement  … | 11572 |
| 2026-10-08 | - | [design record + pilot of the attribute step, no training] Stage 2 step 2 cannot be done by the 8B VLM as "concept abstraction": it copies phrases; replaced by a non-VLM exact dedupe + direct attribute grouping on phrase samples.  … | 11597 |
| 2026-10-07 | - | [design record, no results] Stage 2 caption redesign: four VLM prompts fixed after a history review (PROJECT_LOG prompt issues V1–V9) and a literature review; user decisions (a) no relation-avoidance wording, (b) field length "abo … | 11640 |
| 2026-10-07 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 3 arm N1 (TD, text-dropout path consistency): fails P-DELTA at the codon level; the codon-level text effect of B1 depends on `xmodal_commit`; the cons … | 11703 |
| 2026-10-07 | - | [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 1: baseline, text-OFF and two clean-ups at the approved recipe. Text keeps retrieval (OFF −.013 / −.032 / −.054) and gives a small codon-level slot si … | 11808 |
| 2026-10-06 | - | [analysis, no training, CPU only] Stage 0 complete (D0/D2/D3/D4/D5/D6): the deployed codes carry no detectable slot-specific signal at 500–1,050 rows; the training-time text-routed codes do (S .14–.24 on 12/12 seed–dataset cells), … | 11929 |
| 2026-10-05 | - | [analysis, no training, CPU only] D1: 45 never-scored exploratory checkpoints on the A1/A2/A3 instrument — the constructed-membership form (ac2) moves own−other lift by only ≈ +.5 (Flickr) / +1 to +1.7 (NUS) and not at all on MS-C … | 12041 |
| 2026-10-05 | - | [design record, no results] Approved modification plan: weakest intervention first; codebooks read as prototype banks; loss-term review (14 nominal weights, 10 real terms) | 12089 |
| 2026-10-01 | - | [design record, no results] Literature survey for the two levers: repeatable per-axis caption tokens and structural blocks on slot redundancy; encoder replacement declined | 12160 |
| 2026-09-29 | - | [analysis, no training, CPU only] Text-path diagnostics A0/A1/A2/A3: caption-similar images share codes 4–14× more often than random pairs, but equally in every slot and equally without any text supervision | 12206 |
| 2026-09-29 | - | [design record, no results] What the text path can and cannot be credited with, from the existing evidence | 12298 |

## 8. Stage folders

Folders under `result/analysis/textdiag_2026-10/`. Counts are files published by the records commit (files tracked before it are not counted).

| Stage folder | source / protocol | reports | provenance | failure evidence | Main reports |
|---|---|---|---|---|---|
| _docs | 0 | 2 | 0 | 0 | - |
| _root | 4 | 1 | 2 | 3 | - |
| cleanup_20261124 | 10 | 0 | 1 | 0 | - |
| cleanup_20261206 | 2 | 0 | 0 | 0 | - |
| cleanup_20261211 | 3 | 0 | 1 | 1 | - |
| mirror_20261209_tmux | 3 | 0 | 1 | 1 | - |
| review_20261206 | 5 | 0 | 0 | 5 | - |
| review_20261207 | 2 | 0 | 0 | 0 | - |
| review_20261208 | 2 | 0 | 0 | 0 | - |
| review_20261209 | 3 | 0 | 0 | 4 | - |
| stageAN | 5 | 3 | 1 | 0 | - |
| stageAT | 7 | 3 | 2 | 0 | `stageAT/out/AT_RESULTS_20261202.md`; `stageAT/out/AT_RESULTS_20261202_AMEND1.md` |
| stageAX | 9 | 6 | 0 | 0 | - |
| stageAX7 | 6 | 6 | 4 | 0 | `stageAX7/out/AX7B_RESULTS.md`; `stageAX7/out/AX7C_RESULTS.md`; `stageAX7/out/AX7_RESULTS.md` |
| stageBB | 206 | 13 | 134 | 4 | `stageBB/out/TABLE_BB_DA.md`; `stageBB/out/TABLE_BB_DA_AMEND1.md`; `stageBB/out/TABLE_BB_DB.md` (+6) |
| stageBI | 8 | 31 | 5 | 1 | `stageBI/out/BI_TABLE_F1_coco_e044.md`; `stageBI/out/BI_TABLE_F1_coco_e059.md`; `stageBI/out/BI_TABLE_F1_flickr_e009.md` (+12) |
| stageCC0 | 9 | 3 | 1 | 1 | `stageCC0/out/TABLE_CC0.md` |
| stageCJ | 21 | 3 | 23 | 2 | `stageCJ/out/table/TABLE_CJ.md` |
| stageCOL | 2 | 0 | 0 | 0 | - |
| stageCPDT | 27 | 0 | 10 | 0 | - |
| stageCS | 5 | 3 | 0 | 0 | `stageCS/out/CS_RESULTS_20261202.md`; `stageCS/out/CS_RESULTS_20261202_ADDENDUM.md` |
| stageCUB | 0 | 1 | 0 | 0 | - |
| stageCURT | 48 | 0 | 5 | 0 | - |
| stageD1L | 3 | 0 | 0 | 0 | - |
| stageDA | 4 | 2 | 0 | 0 | `stageDA/SUMMARY_REF_LADDER.md`; `stageDA/SUMMARY_REF_LADDER.v1_20261124_1743.md` |
| stageED0 | 10 | 3 | 1 | 1 | `stageED0/out/TABLE_ED0.md` |
| stageEK | 45 | 6 | 47 | 11 | `stageEK/out/table_BU0DE0/TABLE_EK.md`; `stageEK/out/table_BU0TKE/TABLE_EK.md` |
| stageFAX | 6 | 0 | 0 | 0 | - |
| stageFGR | 26 | 3 | 1 | 0 | `stageFGR/real/run1/FGR_SUMMARY_20261201.md` |
| stageFNE | 14 | 1 | 2 | 0 | `stageFNE/fixed_th025/SUMMARY_FIXED_FNE_TH025.md` |
| stageGF | 4 | 3 | 0 | 0 | `stageGF/out/GF_FULL_TABLE_20261201.md` |
| stageGM | 4 | 0 | 1 | 0 | - |
| stageIA | 5 | 0 | 1 | 0 | - |
| stageLDC | 5 | 3 | 1 | 0 | `stageLDC/LDC_QG_TABLE_20261201.md`; `stageLDC/LDC_TABLE_20261130.md`; `stageLDC/LDC_TABLE_20261130_v1_9d59b145.md` |
| stageLRM | 29 | 3 | 21 | 2 | `stageLRM/out/table/TABLE_LRM.md` |
| stageMAQ | 15 | 3 | 11 | 0 | `stageMAQ/MAQ_RESULTS_20261129.md`; `stageMAQ/MAQ_RESULTS_20261129_v1_48bdb0b7.md` |
| stageNDB | 17 | 6 | 3 | 5 | `stageNDB/out/NATIVE_RESULTS_20261203.md`; `stageNDB/out/NATIVE_RESULTS_20261203_ADDENDUM.md`; `stageNDB/out/NDB_RESULTS_20261203.md` |
| stageNOT | 38 | 0 | 5 | 0 | - |
| stageNUS | 1 | 4 | 1 | 0 | - |
| stageP1 | 2 | 0 | 0 | 0 | - |
| stageP5W | 6 | 0 | 0 | 0 | - |
| stagePCM | 25 | 1 | 5 | 0 | `stagePCM/SUMMARY_PCM.md` |
| stagePCR | 17 | 1 | 3 | 0 | `stagePCR/SUMMARY_PCR.md` |
| stagePCS | 18 | 2 | 5 | 0 | `stagePCS/SUMMARY_PCS.md` |
| stagePCT | 18 | 1 | 5 | 0 | `stagePCT/SUMMARY_PCT.md` |
| stagePD | 23 | 0 | 1 | 0 | - |
| stagePDS | 24 | 2 | 4 | 0 | `stagePDS/SUMMARY_PDS.md` |
| stagePDV | 15 | 2 | 4 | 0 | `stagePDV/SUMMARY_PDV.md` |
| stagePEV | 11 | 0 | 0 | 0 | - |
| stagePFK | 15 | 2 | 4 | 0 | `stagePFK/SUMMARY_PFK.md` |
| stageQD | 5 | 1 | 3 | 1 | `stageQD/out/TABLE_QD.md` |
| stageQR | 30 | 4 | 30 | 3 | `stageQR/out/table_BU0DN0/TABLE_QR.md`; `stageQR/out/table_BU0QU0/TABLE_QR.md` |
| stageRA | 1 | 0 | 0 | 0 | - |
| stageRD | 8 | 4 | 1 | 0 | `stageRD/RD_SR_TABLE_20261201.md` |
| stageRG8 | 13 | 0 | 0 | 0 | - |
| stageRGS8 | 11 | 0 | 0 | 0 | - |
| stageRO | 182 | 27 | 53 | 19 | `stageRO/score/out/RO_TABLE_CPDXB_coco_e044.md`; `stageRO/score/out/RO_TABLE_CPDXB_coco_e059.md`; `stageRO/score/out/RO_TABLE_CPDXB_flickr_e009.md` (+9) |
| stageROT | 63 | 0 | 11 | 0 | - |
| stageSI | 6 | 23 | 1 | 1 | `stageSI/out/SI_TABLE.md` |
| stageSIB | 17 | 0 | 4 | 0 | - |
| stageSPT | 15 | 1 | 4 | 0 | `stageSPT/SUMMARY_SPT.md` |
| stageSR | 186 | 20 | 51 | 11 | `stageSR/baseline/dna/out_20261129/SRB_DNA_s42_TABLE.md`; `stageSR/baseline/dna/out_20261129/SRB_DNA_s42_TABLE_v1_8e7fb445.md`; `stageSR/baseline/dna_nf/out_20261129/NF_DNA_TABLE.md` (+10) |
| stageSVT | 16 | 1 | 4 | 0 | `stageSVT/SUMMARY_SVT.md` |
| stageT | 14 | 0 | 2 | 0 | - |
| stageT2C | 13 | 3 | 7 | 0 | `stageT2C/T2C_RESULTS_TABLES_20261129.md`; `stageT2C/T2C_RESULTS_TABLES_20261129_v1_765a54c1.md` |
| stageT2CT | 110 | 48 | 64 | 0 | `stageT2CT/T2CT_GATE1_RESULTS_20261129.md`; `stageT2CT/T2CT_GATE1_RESULTS_20261129_AMEND1.md`; `stageT2CT/score/T2CT_SCORE_RESULTS_20261130.md` (+22) |
| stageTA | 4 | 0 | 0 | 0 | - |
| stageTCX | 49 | 21 | 20 | 0 | `stageTCX/score/out/TCX_TABLE_coco_e004.md`; `stageTCX/score/out/TCX_TABLE_coco_e019.md`; `stageTCX/score/out/TCX_TABLE_coco_e044.md` (+7) |
| stageTE | 85 | 5 | 34 | 17 | `stageTE/out/table/TABLE_TE.md`; `stageTE/sr/TE_RESULTS_20261212.md` |
| stageTF | 80 | 40 | 35 | 17 | `stageTF/out/table/TABLE_TF.md`; `stageTF/sr/TF_RESULTS_20261211.md` |
| stageTK | 28 | 11 | 26 | 6 | `stageTK/out/table/TABLE_TK.md` |
| stageTR | 29 | 3 | 26 | 5 | `stageTR/out/table/TABLE_TR.md` |
| stageTW | 51 | 29 | 33 | 7 | `stageTW/analysis_20261210/out_q1/ADDENDUM1_APPENDIX_TABLES_20261210.md`; `stageTW/analysis_20261210/out_q1/Q1_ROUTER_TABLE_20261210.md`; `stageTW/analysis_20261210/out_q2/Q2_FLICKR_TABLE_20261210.md` (+8) |
| stageV1 | 15 | 1 | 5 | 0 | `stageV1/SUMMARY_V1.md` |
| stageV6 | 409 | 1 | 8 | 0 | `stageV6/fixed_sgp_lr05/SUMMARY_FIXED_SGP_LR05.md` |
| stageV7 | 94 | 6 | 38 | 13 | `stageV7/out/SUMMARY_G0.md`; `stageV7/out/SUMMARY_G0_SAMESPACE_20261113.md`; `stageV7/out_v4/SUMMARY_U2.md` (+1) |
| stageV8 | 322 | 89 | 428 | 170 | `stageV8/out/CIR/TABLE12_CIR.md`; `stageV8/out/R10/TABLE_WK3.md`; `stageV8/out/R6/TABLE_R6.md` (+8) |
| stageVF | 1 | 2 | 0 | 0 | `stageVF/VF_RESULTS_20261130.md`; `stageVF/VF_RESULTS_20261130_v1_c19a723a.md` |
| stageVG | 6 | 1 | 3 | 0 | `stageVG/SUMMARY_VG.md` |
| stageVIZ | 15 | 2 | 2 | 1 | `stageVIZ/out_20261203_cmp20/CMP20_TABLE.md` |
| stageWD | 23 | 4 | 27 | 1 | `stageWD/out/prod_W_20261125_TABLE.md` |
