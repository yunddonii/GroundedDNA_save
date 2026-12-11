# QR pre-registration: remove quant or dna from CURRENT-BU0 (2026-12-06; written before any QR run)

## 0. Order and scope
- User order (2026-12-06, item 3): "quant와 dna가 역할이 겹친다면, 둘 다 써야 할 필요가 없겠네? 그러면 gradient를 한 번 측정해보고,
  현재 모델에서 뺴보는 실험을 진행해보자. 그리고 결과를 확인한 뒤 제거 여부를 논의하자."
- "현재 모델" = CURRENT-BU0 (the user's final recipe, 2026-12-05). The gradient part is stageQD (done before this file:
  `stageQD/out/TABLE_QD.md`); gradient readings are reported separately and do not decide anything here (a gradient norm does not
  establish whether a term is needed).
- Validation only: the trainer's mid-eval (RAW codes, validation query vs optimization-train DB) and the training-EMA codeword usage
  buffer of the saved checkpoints. No official / sealed test, no GF-projected DNA retrieval, no SR / interpretability scoring.
- No automatic adoption. Whether to remove a term is discussed with the user after the report. The final BU0 identity and the
  attribution of earlier official numbers (CURRENT, BU-on) are unchanged by this stage.
- Known context (report only, not a base): on CUR-B (BU-on) the LRM arm QU0 (12-05) failed the retrieval guard on NUS / Flickr. That
  arm had bu on; it is not repeated or reused here.

## 1. Arms and base
Two separate one-weight-removal arms, each 3 datasets x seeds 42 / 43 / 44:
- **BU0QU0** = the BU0 command of the same dataset / seed (`stageLRM/cmds/*BU0_N59_s*.cmd`, pinned in `stageLRM/PINS_LRM.txt`)
  + `--lambda_quant 0.0`. Removes the codon commitment MSE(u, onehot(argmax u)).
- **BU0DN0** = the same BU0 command + `--lambda_dna 0.0`. Removes the whole dna term (entropy + eta .3 x base balance), not one of
  its components; the deployment hard projection (argmax, BIO) is unchanged.
- The BU0 commands do not contain either flag; both weights are .05 there (parser default, read from every BU0 args.txt). The arm
  appends the flag; `--tag` is the only other change. Everything else stays: `--lambda_bu 0.0`, stop 59, `-e 60`, lr horizon 60,
  Sinkhorn horizons, epoch checkpoints every 5, unsupervised `siglip_cos`, Gumbel off, 5 slots, `GDNA_NUM_SEMANTIC_PARTS=5`.
- **Base** = the LRM BU0 runs (12-04 / 05), paired by dataset and seed. No value other than 0 is tried; no sweep.

## 2. Tree and comparability
- The tree is the CJ tree: `sha256sum --check stageCJ/PINS_CJ.txt` 445 OK (2026-12-06 01:57 and 02:00 KST).
- Gate R2 (BU0 Flickr s42 replayed to e009 bit-identical in this tree) passed in the CJ smoke; it is bound here by PIN identity:
  `stageCJ/out/smoke/SMOKE_OK.json` pass and its `pins_sha256` = sha256(PINS_CJ.txt) now (checked by `check_qr.py smoke`). No new
  replay. Gate R2 is a limited check (one dataset / seed / prefix).
- `PINS_QR.txt` = every PINS_CJ line + the QR stage files + the CJ smoke record. The runner verifies it before and after each mode.

## 3. Endpoints, metrics and rules (fixed before any QR value is seen)
- **Endpoints.** P = COCO e044, NUS e009, Flickr e009. L = e059 (own verdict). No best-epoch selection.
- **Delta** = arm - BU0 at the same epoch, by seed; each arm judged on its own.
- **Harm rule** = the LRM D1-D4 rule unchanged, per dataset x endpoint:

  | rule | condition |
  |---|---|
  | D1 | mean dmAP@R >= -.008 |
  | D2 | not all three dmAP@R < 0 |
  | D3 | mean dunique >= -.05 |
  | D4 | mean ddead <= +.05 |

  "no harm" requires all four. A missing or non-finite main input makes the cell NOT ESTABLISHED, never a pass. Endpoint verdict:
  "no harm on all three" if every dataset is "no harm", otherwise "harm on <datasets>"; NOT ESTABLISHED if any cell is.
  "harm" means at least one of D1-D4 failed, not a demonstrated statistical deterioration.
- **Report only** (no expected direction, no verdict): mean base normalized entropy (eval), duplicate rate, val codon_joint, the
  remaining sharpening term's train value (BU0QU0: train entropy; BU0DN0: train quant), EMA effective codewords, EMA worst max ratio.
- **Reading.** "no harm on all three" at P and L means removing the term did not fail the guard on these validation readings; it is
  not evidence that the term is useless for interpretability, official retrieval or other seeds, and it is not an adoption.

## 4. Execution
- Stage directory `stageQR/` (`gen_qr.py`, `check_qr.py`, `table_qr.py`, `run_qr.sh`, `cmds/`).
- `run_qr.sh smoke "Ga Gb"`: the BU0QU0 and BU0DN0 Flickr s42 stop-1 smokes (1200 s each), then `check_qr.py smoke` (incl. the
  Gate-R2 binding) -> `SMOKE_OK.json`. The checker is validated on the real smoke output before the cells: a real pass, and mutants
  on copies (wrong weight value, a changed key, a removed column kept, a missing row, a non-finite value) that must each fail.
- `run_qr.sh cells ARM "G0..G5"` needs `SMOKE_OK.json` with the same PIN sha: G0-G2 COCO s42 / s43 / s44 (7200 s each); G3-G5 NUS
  (7200 s) then Flickr (3600 s) for s42 / s43 / s44. A queue stops at its first failure; no retry. Then `check_qr.py cells`, size
  caps (2 GiB per run), PIN verify, `CELLS_OK.json`, `table_qr.py` once.
- Order: BU0DN0 first (never run before on any parent), then BU0QU0.
- Disk: /home free floor 21,500 MiB for the smoke and 27,600 MiB per arm (20,480 + 9 runs x about 780 MiB). If the second arm
  does not fit, it waits for a disk decision; nothing is deleted by the runner.
- Supervision: scope notified by reply-file entry before the smoke (direct user order, validation only, as for LRM / CJ).
