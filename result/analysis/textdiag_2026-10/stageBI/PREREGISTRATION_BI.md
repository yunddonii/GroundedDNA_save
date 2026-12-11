# BI pre-registration: SR interpretability of CURRENT-BU0 (and of the Euclidean text_code_kl arm) on the validation split
(2026-12-09 KST; written before any BI manifest, extraction or score exists.)

## 0. Order and scope
- User order (2026-12-09, verbatim): "1. entropy-adaptive top-k를 실험해보자. 2. BU0에서 해석성을 확인해보고, `text_code_kl` 손실함수에
  대해서 다시 논의해보자." This stage is the measurement half of item 2; the text_code_kl discussion with the user follows it (no
  model change is decided here).
- Descriptive only. No verdict, no adoption, no paper table (user decision 2026-12-07). No official / sealed test. CPU only, no
  training. Existing checkpoints only.

## 1. Arms, endpoints, population
- **CURB** = the CUR-B runs (2026-11-29, `td1_<ds>_<recipe>CURB_N59_s<seed>`): CURRENT with bu, reproduced in-tree; the same runs the
  T2CT scoring used.
- **BU0** = CURRENT-BU0 (2026-12-05, stageLRM, `...BU0_N59_s<seed>`), the final recipe.
- **BU0TKE** = BU0 + `--text_code_kl_geometry euclidean` (2026-12-08, stageEK, `...BU0TKE_N59_s<seed>`).
- (Later, a separate run of the same tools after the TK cells: BU0ETK vs BU0. Not part of this run.)
- Seeds 42 / 43 / 44; endpoints P (COCO e044, NUS e009, Flickr e009) and L (e059); no best-epoch selection.
- Population = SR attempt-2: validation query vs opt-train gallery, COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500. Flickr is
  PROVISIONAL (axes from column names without a source; reported, not read), as in every SR table so far.
- Codes = final BIOG DNA through the SR extraction path (`stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py`), CPU.

## 2. Bridge gate and identity (fixed now)
- **Bridge (CURB):** on the current tree, the CURB extraction at P and L must reproduce the stored T2CT CURB codes
  (`stageT2CT/score/out/codes/<ds>/e<ep>/CURB_<ds>_s<seed>.npz`) array by array, bitwise, and the legacy mAP@R within 1e-9
  (the T2CT stored-code gate, unchanged). It shows that the tree changes since 11-30 (EK and TK flags, default off) do not move this
  extraction. In each (dataset, endpoint) stream the three CURB entries run first; a failed bridge stops that stream (no BU0 /
  BU0TKE extraction there; its rows are NOT ESTABLISHED).
- **Every entry:** checkpoint bytes = runtime sidecar sha = manifest = PIN; runtime epoch = entry epoch; args / config unchanged;
  verify gate: wrapper mode BIOG, device cpu, same run / epoch dir, n_query / n_gallery of the dataset, legacy mAP@R (extraction) =
  compat (scorer) within 1e-9, every imported source pinned.

## 3. Readings (descriptive; the rules are the T2CT ones, tools imported unchanged)
- Two families, scored and tabled separately, paired by seed (sr_score --baseline; paired query bootstrap 1000 resamples, seed 0,
  uncorrected intervals; never pooled):
  - **F1: BU0 vs CURB** -- what removing bu did to code readability.
  - **F2: BU0TKE vs BU0** -- the Euclidean text_code_kl arm against the final recipe.
- Per family x dataset x endpoint (`t2_table.py --own_other --near_dir`): A layer (whole-DNA ranking) axis AP@R / P@10 / nDCG; B layer
  (own slot's 3-nt codon only) AP@R per axis; own - other advantage (own slot AP minus the mean of the other three local slots);
  exact-share pair metrics E1 (recall), U1 (unrelated-pair share), precision, lift; near-share pair counts (own-slot Hamming <= 1).
- D-a at P and L for every arm / seed: collision decomposition (`stageRA/collision_decomp.py`) and codeword usage (`stageV7/u2_usage.py`).
- **BU0 absolute readings** (the "check BU0" part): the BU0 column of F1 at P and L -- B-layer own-slot AP per axis with chance AP,
  own - other advantage, E1 / U1 / precision per own axis, unique-code facts from D-a.
- Summary wording: per axis, the sign pattern over the three seeds and the interval marks of the tables; "3/3 with intervals above 0"
  is the strongest statement made. No threshold turns into a verdict.

## 4. Execution
- Stage `stageBI/` derived from `stageT2CT/score/`: `bi_manifest.py` (54 entries = 3 datasets x 2 endpoints x 3 arms x 3 seeds),
  `bi_check.py` (copy of t2sr_check.py with the BI schema and arm set), `run_bi.sh` (6 streams = dataset x endpoint), `make_bi_pins.py`.
  `t2_near.py` and `t2_table.py` are used unchanged from stageT2CT/score.
- Preflight: pins, manifest sha, output absent, static identity of every entry (zero extractions on any mismatch).
- Runs once in tmux, CPU (8 threads per job), concurrently with the TK GPU cells; the source tree is the frozen TK tree (no source edit
  until both are done). Output cap 2 GiB (SR) / 200 MiB (D-a).
- Recording: tables and a short results file in stageBI; MODI entry; one plan row + `mirror_main_bundles_20261209.sh stageBI` before
  the report; supervision notified by reply-file entry before the run.
