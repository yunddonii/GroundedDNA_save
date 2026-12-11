# CJ pre-registration: BU0 + a small increase of the codon_joint weight (2026-12-05; written before any CJ run)

## 0. Order and scope
- User order (2026-12-05, after the BU0 final-recipe decision): "만약, codon_joint의 가중치를 아주 미세하게 키우면 어떻게 되는지 학습 후 평가해줘. 모델은 bu를 제거한 모델로."
- Validation only: the trainer's mid-eval (RAW codes, validation query vs optimization-train DB), plus the training-EMA codeword usage
  buffer of the saved checkpoints.
- No official / sealed test, no GF-projected DNA retrieval, no SR / interpretability scoring, no adoption.
- Whether to adopt is the user's decision after the report.

## 1. Arm and base
- **Arm BU0CJ1** = the BU0 command of the same dataset and seed (`stageLRM/cmds/*BU0_N59_s*.cmd`, pinned in `stageLRM/PINS_LRM.txt`).
  - Only two things change: `--tag`, and `--lambda_codon_joint`, replaced in place.
  - COCO .03 → .04, NUS .05 → .06, Flickr .02 → .03.
  - The step is one unit of .01, the precision the recipe uses. It is fixed here: no sweep, no second value, no tuning after results.
- **Base** = the LRM BU0 runs (12-04/05), paired by dataset and seed (42 / 43 / 44).
  - **Context (report only)** = CUR-B (CURRENT, BU-on), the same pairing.
- All BU0 settings stay, including `--lambda_bu 0.0`, stop 59, `-e 60`, the lr horizon 60, the Sinkhorn horizons and epoch checkpoints every 5.
- Unsupervised `siglip_cos`, Gumbel off, 5 slots and `GDNA_NUM_SEMANTIC_PARTS=5` are as in BU0.
- Known context: the 2026-09-15 Flickr lambda confirmation kept `lambda_codon_joint` .02 on an older (pre-v6 anchor) recipe. That is a different model, so this arm is not a repeat of it.

## 2. Tree and comparability
- The tree is the LRM tree. At preparation (2026-12-05 16:4x KST), `sha256sum --check` of `stageLRM/PINS_LRM.txt` (429 entries) returned rc 0.
- `PINS_CJ.txt` = every PINS_LRM line + the CJ stage files. The runner verifies it before and after each mode.
- **Gate R2** (in the smoke): the BU0 Flickr s42 command replayed to e009 in the current tree. `stageTCX/nest_gate.gate(new = BU0 Flickr s42, ref = replay, 9)` must pass, which requires:
  - rows 0..9 identical;
  - e004 / e009 tensors bit-identical;
  - the replay's sidecars matching.
- Gate R2 is a limited check (one dataset / seed / prefix), not a proof that all nine BU0 trajectories reproduce.

## 3. Endpoints, metrics and rules (fixed before any CJ value is seen)
- **Endpoints.** P = COCO e044, NUS e009, Flickr e009. L = e059 (own verdict). No best-epoch selection.
- **Δ** = BU0CJ1 − BU0 at the same epoch, by seed.

### Harm rule
The LRM D1–D4 rule, applied per dataset × endpoint:

| rule | condition |
|---|---|
| D1 | mean ΔmAP@R ≥ −.008 |
| D2 | not all three ΔmAP@R < 0 |
| D3 | mean Δunique ≥ −.05 |
| D4 | mean Δdead ≤ +.05 |

- "no harm" requires all four.
- A missing or non-finite main input makes the cell NOT ESTABLISHED, never a pass.
- Endpoint verdict:
  - "no harm on all three" if every dataset is "no harm";
  - otherwise "harm on <datasets>";
  - NOT ESTABLISHED if any cell is.
- "harm" means at least one of D1–D4 failed. It is not a demonstrated statistical deterioration.

### Balance outcomes
These are descriptive. The expected direction is fixed here.

| id | quantity | definition | expected |
|---|---|---|---|
| B1 | `val_loss_codon_joint` | logged, unweighted: per-slot KL(U64 ‖ batch-mean product of the 3 per-position softmaxes), validation batches | down |
| B2a | EMA effective codewords | perplexity of `quantizer.cluster_size` over active codewords, mean of the 5 codebooks, endpoint checkpoint | up |
| B2b | EMA worst-bank max ratio | max over codebooks of (most-used codeword's share × K) | down |

- Label per dataset × endpoint, from the three seed signs:
  - "toward even 3/3";
  - "away 3/3";
  - otherwise "mixed k/3 toward".
  - A zero delta does not count as toward. A non-finite input gives NA.
- Scope of these quantities:
  - B1 is a soft-distribution quantity, as the term itself is.
  - B2 is training-batch EMA (decay .99, about 100 EMA updates). Revival resets re-initialized codewords to the median usage.
  - Neither is observed occupancy of hard codewords or codons on validation / DB codes. That is not measured here.
- **Report only:**
  - `train_loss_codon_joint`, duplicate rate, mean base normalized entropy;
  - the per-seed values;
  - the same quantities as BU0CJ1 − CUR-B, to show whether the arm moves back toward the BU-on model.

### Reading
- No automatic adoption.
- A "no harm on all three" verdict together with "toward even" labels does not establish better interpretability or official retrieval.
- A lower loss or higher unique rate is not read as better interpretability.

## 4. Execution
- **Stage directory:** `stageCJ/` (`gen_cj.py`, `check_cj.py`, `table_cj.py`, `run_cj.sh`, `cmds/`).
- **`run_cj.sh smoke "Ga Gb"`:**
  - Gate R2 replay on Ga (timeout 1800 s) and the BU0CJ1 Flickr s42 stop-1 smoke on Gb (1200 s);
  - then `check_cj.py smoke`, which writes `SMOKE_OK.json`.
- **`run_cj.sh cells "G0..G5"`** needs `SMOKE_OK.json` with the same PIN sha:
  - G0–G2: COCO s42 / s43 / s44, 7200 s each.
  - G3–G5: NUS (7200 s) then Flickr (3600 s) for s42 / s43 / s44.
  - Each queue stops at its first failure. There is no retry.
  - Then `check_cj.py cells`, size caps (2 GiB per run), PIN verify, `CELLS_OK.json`, and `table_cj.py` once.
- **Disk.**
  - /home free floor: 21,500 MiB for the smoke and 27,600 MiB for the cells (20,480 + 9 runs × about 780 MiB).
  - To reach this floor, the pip download cache (`~/.cache/pip`, 5.1 GB, re-downloadable) is purged before launch and recorded in `disk/`.
- **Checker.** It is validated before the cells on the real smoke output, by:
  - a real pass;
  - mutants on copies (wrong `lambda_codon_joint`, a changed key, a missing row, a missing file, a non-finite value) that must each fail.
- **Supervision.** The scope is notified by reply-file entry before the smoke. This is a direct user order for a validation-only run (as for LRM).
