# LRM: CURRENT without the bu term, CURRENT without the quant term (pre-registration, 2026-12-04, before any LRM run)

## 0. Order and scope
- User order (2026-12-04): "2번을 우선 진행하자." This is item 2 of the log-based removal-candidate answer. It asks to train CURRENT with
  `--lambda_bu 0` and, separately, CURRENT with `--lambda_quant 0`, on 3 datasets x seeds 42 / 43 / 44, using the validation split.
- Training only. The trainer's in-run validation (val_split_ratio .1, val_split_seed 42) is the only evaluation. No official test /
  database list is opened, no sealed file is read, and there is no refit.
- A direct user order. Supervision is informed through the reply file. That notice is not a release request (precedent CPDT 11-30).
- No automatic retry. A failure is reported with its cause before anything else runs.

## 1. Arms (each is one change to the CUR-B command)
| arm | change to the CUR-B command | what it removes |
|---|---|---|
| BU0 | `--lambda_bu 0.0` (CUR-B uses the parser default .02) | the gradient of `loss_bu` = cb_balance + cb_uncorr (codeword use balance + decorrelation) |
| QU0 | `--lambda_quant 0.0` (CUR-B uses the parser default .05) | the gradient of `loss_quant` (codon-head commitment to the hard code) |

- How the code removes a term (loss_siglip2.py 3062-3069, 3998-4003, 4090-4093): both terms are still computed and are multiplied by
  their lambda in the total. So lambda 0 removes exactly that term's gradient. The forward pass and RNG use are unchanged. The removed
  term's CSV columns are not written, because `_build_active_loss_types` (train_siglip2.py 404, 410) lists a term only when its lambda
  is > 0.
- Tags: `td1_coco_V6c1fK64apG0PSLT10W15{BU0,QU0}_N59_s{42,43,44}`, `td1_nus_V6fK64apG0PS{BU0,QU0}_N59_s*` and
  `td1_flickr_V6fK64apG0PS{BU0,QU0}_N59_s*`. That is 18 cells. Every other argument equals the CUR-B command of the same dataset and seed:
  stop 59, `-e 60`, lr horizon 60, Sinkhorn horizon 45 / 10 / 10, and epoch checkpoints every 5 epochs.

## 2. Base and tree
- Base = CUR-B (T2CT 11-29, 9 runs). This is CURRENT run to e059. Its G-nest showed it is bit-identical to CURRENT through COCO e044
  and NUS / Flickr e009. Comparisons are paired by dataset and seed. The CUR-B runs are not rerun.
- Tree: the shared tree is the CUR-B tree plus the RO/TSOT apply of 2026-12-03 03:03:52 KST, which changed config.py,
  model_siglip2.py and train_siglip2.py.
  - The pre-apply copies in `stageRO/pre_apply_20261203/` have exactly the CUR-B pinned sha256 (a4ca33ee / 59972fbb / a0f4fef7).
  - The new flags default off (`free_router_readout shared`, rank 192, `routing_sparse_ot_teacher_only False`). Default bit-identity
    was tested on one forward / backward (stageRO report, section 3).
- **Gate R (replay, before any cell):** rerun CUR-B Flickr s42 in the current tree. The command is the CUR-B command with tag
  `td1_flickr_V6fK64apG0PSCURBRPL_N9_s42` and `--stop_after_epoch 9`. Run `stageTCX/nest_gate.py` with `--new` = CUR-B Flickr s42,
  `--ref` = the replay and `--upto 9`. Every item must pass:
  - N1: same header.
  - N2: replay rows are epochs 0..9.
  - N3: rows 0..9 are identical strings in every column.
  - N4: e004 / e009 tensors are bit-identical.
  - N5: sidecars match, and the replay's sidecars match too.
  - If Gate R fails, no cell starts and the failure is reported.
- **Arm smoke (in parallel with Gate R):** BU0 and QU0 on Flickr s42, stop 1. Required:
  - rc 0 and no Traceback;
  - args.txt equals the CUR-B Flickr s42 args except the save paths, date, tag, stop_after_epoch and the arm's lambda (0.0), plus the
    three RO/TSOT keys at their defaults;
  - the log.csv header equals the CUR-B header minus exactly the removed term's columns (BU0: train/val `loss_bu`, `loss_cb_balance`,
    `loss_cb_uncorr`; QU0: train/val `loss_quant`);
  - rows 0..1 are finite.

## 3. Endpoints and metrics (fixed now)
- Primary endpoint P: COCO e044, NUS and Flickr e009. This is the log.csv row of that epoch.
- Long endpoint L: e059, with its own verdict. It does not override P. No best-epoch selection.
- Metrics come from the trainer's validation columns at the endpoint row:
  - `eval_mAP_at_R` (retrieval);
  - `eval_unique_code_ratio` (unique codes / N);
  - `eval_dead_code_ratio_mean` (dead codewords).
- Reported only: `eval_duplicate_rate`, `eval_mean_per_codebook_unique_ratio`, `eval_mean_base_normalized_entropy`, and the remaining
  train / val loss terms.

## 4. Decision rule (per arm x dataset x endpoint; Delta = arm - CUR-B, same seed and epoch)
- D1: mean Delta mAP@R >= -.008.
- D2: not all three Delta mAP@R < 0.
- D3: mean Delta unique >= -.05.
- D4: mean Delta dead <= +.05.
- A cell is "no harm" iff D1 to D4 all hold.
- Any missing or non-finite input makes that cell NOT ESTABLISHED. It is never a pass.
- Arm verdict at P: "removal supported" iff the arm has "no harm" on all three datasets at P.
- At L, the same rule gives a separate verdict.
- This is a pre-specified rule on n = 3 seeds. It is not a significance test.
- Deviation from plan section 5-B, stated before results:
  - 5-B used mean >= base - seed SD, dead <= .30 and unique >= .45 (absolute values), plus no A3 drop.
  - Here, retrieval uses the -.008 guard used in every stage since 10-27. Code health uses relative guards, because CURRENT's
    absolute values differ by dataset.
  - Interpretability (SR, decoding AP, slot specificity) is not scored in LRM. If an arm is "removal supported", the next step is an
    interpretability check of its endpoints. Whether to run it is the user's decision. A removal is not adopted on this verdict
    alone.
- Earlier evidence, for context only (older recipes, not the base here):
  - quant removal, 3 seeds: mAP -.004 (-.019 / +.004 / +.002), dead .241 -> .206.
  - bu removal, 1 seed, Gumbel off: mAP .7636 -> .7540, dead +.069, unique -.035.

## 5. Execution
- Runner `run_lrm.sh smoke "G0 G1 G2"`, then `run_lrm.sh cells "G0 .. G5"`. The cells mode requires `out/smoke/SMOKE_OK.json`
  (pass) and the same PIN file.
- Layout: GPU i takes one (arm, seed) pair and runs COCO -> NUS -> Flickr. That is 6 queues x 3 cells.
- Per-cell timeouts (kill-after 60): COCO 7200 s, NUS 7200 s, Flickr 3600 s. CUR-B measured 3555-3661 / 3646-3780 / 1744-1806 s under
  the same six-cell load.
- Disk floor: /home >= 20000 + 18 x 800 MiB at launch. CUR-B used 778 MB per run.
- Env parity: `env -u PYTHONPATH`, `GDNA_NUM_SEMANTIC_PARTS=5` and the CUR-B entry route `stageV8/storage_entry_r7.py`.
- After the cells:
  - one run dir per tag;
  - an args check per run against CUR-B;
  - log rows 0..59, with every train_* value finite;
  - epoch checkpoints e004..e059 present;
  - sizes;
  - the PIN verified again;
  - `table_lrm.py` once -> TABLE_LRM.{md,json};
  - then MODI, STATE and the user report.
- Source is frozen for the whole chain. No edit to any pinned file while a cell or checker imports the tree.
