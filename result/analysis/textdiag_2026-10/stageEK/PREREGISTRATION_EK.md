# EK pre-registration: dna without its entropy half (BU0DE0) and Euclidean text_code_kl (BU0TKE) on CURRENT-BU0
(2026-12-08; written before any EK source change, command or output. The only EK file that exists before this one is
`design/norms_probe.py` and its three probe outputs, described in section 2.2.)

## 0. Orders and scope
- User orders (2026-12-08, verbatim):
  - "1. L_dna에서 L_entropy만 0으로 하고 실험을 해보자."
  - "3. Euclidean text_code_kl 학습을 진행해보자."
  - (Item 2, an explanation of entropy-adaptive top-k, is a document only; no top-p code is written in this stage.)
- Base = CURRENT-BU0 (final recipe, user decision 2026-12-05). Each arm changes one thing against BU0 and is judged on its own; the
  two changes are never combined. Validation only (trainer mid-eval RAW codes, validation query vs opt-train DB, and the training-EMA
  codeword usage buffer of the saved checkpoints). No official / sealed test, no GF-projected DNA retrieval, no SR / decoding scoring,
  no paper table (user decision 2026-12-07). No automatic adoption.

## 1. Arms
- **BU0DE0** = the BU0 command of the same dataset / seed (`stageLRM/cmds/*BU0_N59_s*.cmd`, pinned in `stageLRM/PINS_LRM.txt`)
  + `--dna_entropy_weight 0.0`. New flag, default 1.0. In `_loss_dna`:
  `L_dna = w_ent * L_ent + eta * L_bal` when w_ent != 1.0; the default path keeps the existing expression `L_ent + eta * L_bal`
  untouched. With w_ent = 0: `L_dna = .3 * L_bal`, lambda_dna .05 unchanged, so the base-balance half keeps its absolute weight
  (.05 x .3) and only the per-position entropy half is removed. `loss_entropy` is still computed and logged (unweighted value).
  Context (report only): BU0DN0 (12-06) removed the whole dna term; BU0DE0 - BU0DN0 isolates the balance half descriptively.
- **BU0TKE** = the same BU0 command + `--text_code_kl_geometry euclidean`. New flag, choices cosine (default) / euclidean.
  Definition, per local codebook m, for visual (tau_v) and caption (tau_t) tokens z, with active codewords c_k:

      logit_k = - || z - c_k ||^2 / ( 2 * tau * sg(||z||) * sg(s_m) ),   s_m = sqrt( mean over active k of ||c_k||^2 )

  (||z|| and s_m clamped at 1e-12; inactive codewords masked as now; everything else in the term unchanged: confidence
  conf = 1 - H(p_t)/log K, threshold, KL(sg(p_t) || p_v), mean over conf-pass rows, skip_global, lambda_text_code_kl.)
  Properties (proved in the tests, not assumed): (a) the argmax of every row equals the quantizer's Euclidean argmin over the active
  codewords (positive scale), so the term's target and prediction modes name the codeword the quantizer assigns; (b) expanding
  ||z - c||^2 gives logit_k = cos(z, c_k)/tau - ||c_k||^2/(2 tau ||z|| s_m) + (terms constant in k), so if every active codeword has
  norm s_m the softmax is exactly the current cosine softmax: the only difference from the cosine form is the codeword-norm term;
  (c) gradients flow to z through the c_k-dependent part only (||z||^2 and the detached scales are constants in the softmax).

## 2. Design facts fixed before any EK run
### 2.1 Code change (one tree for both arms; frozen for the whole EK chain)
- `config.py`: `--dna_entropy_weight` (float, default 1.0), `--text_code_kl_geometry` (cosine | euclidean, default cosine).
- `loss_siglip2.py`: the two branches above; default paths keep the existing expressions.
- `train_siglip2.py`: one validator, called in main() with the others. Refuses: non-finite or negative dna_entropy_weight; a
  dna_entropy_weight != 1.0 with lambda_dna = 0; euclidean with vq_distance_mode != euclidean, with lambda_text_code_kl = 0, with
  text_code_kl_share > 0, or with text_code_kl_target != own_text.
- Focused tests in `tests/` (real parser and real criterion): defaults give the same loss values as before; w_ent = 0 gives
  L_dna = eta * L_bal; euclidean = a hand computation; mode = Euclidean argmin; equal-norm codewords give the cosine value; the
  validator refusals. A few focused mutants (wrong sign, missing scale, entropy weight ignored) must make the tests fail.
- **Gate R2** (in the smoke): the BU0 Flickr s42 command replayed to e009 in the EK tree with both flags at their defaults
  (tag BU0RPLEK); `stageTCX/nest_gate.gate(new = BU0 Flickr s42, ref = replay, 9)` must pass (same header, rows 0..9 identical as
  strings, e004 / e009 tensors bit-identical, sidecars). A limited check (one dataset / seed / prefix).

### 2.2 Design-time probe (descriptive; not an outcome, not used to tune)
`design/norms_probe.py` on BU0 s42 P checkpoints (ED0 route B, opt-train batch 0, CPU): token norms ~22-28 (image) and ~25-58
(caption; Flickr caption tokens ~40-58), active-codeword rms ~18-24 (min 4.8, max 46). A plain -||z - c||^2 / (2 tau) would make the
logits roughly ||z|| times sharper than now and the caption target sharper than the image one, changing temperature and geometry at
once; dividing by ||z|| * s_m keeps the cosine scale (property b). On that batch, the mean caption confidence under the chosen rule
was .50-.86 versus .55-.91 under cosine, and every caption row passed the .2 threshold under both. The scale rule was chosen for property (b),
before any training.

## 3. Endpoints, metrics and rules (fixed now)
- Endpoints: P = COCO e044, NUS e009, Flickr e009; L = e059 (own verdict). No best-epoch selection.
- Delta = arm - BU0 at the same epoch, by seed. Each arm judged on its own.
- **Harm rule** = the LRM / QR D1-D4 rule unchanged, per dataset x endpoint: D1 mean dmAP@R >= -.008; D2 not all three dmAP@R < 0;
  D3 mean dunique >= -.05; D4 mean ddead <= +.05. "no harm" requires all four; a missing / non-finite main input = NOT ESTABLISHED.
  Endpoint verdict "no harm on all three" or "harm on <datasets>". "harm" = a rule failed, not a statistical deterioration.
- **Report only** (no expected direction, no verdict): base normalized entropy (eval), duplicate rate, val codon_joint, train
  entropy (unweighted) and train quant, train text_code_kl, EMA effective codewords, EMA worst max ratio; for BU0DE0 also the same
  readings next to BU0DN0 (descriptive).
- **Reading.** "no harm on all three" at P and L means the change did not fail the guard on these validation readings. It does not
  show better or unchanged codon interpretability, official retrieval or other seeds. For BU0TKE it does not show that the ED0
  geometry disagreement was harmful.

## 4. Execution
- Stage `stageEK/` (`gen_ek.py`, `check_ek.py`, `table_ek.py`, `run_ek.sh`, `cmds/`), derived from stageQR. `PINS_EK.txt` = the
  current tree's source files + stage files; verified before and after every mode. No source edit from the first EK cell to the
  last table.
- `run_ek.sh smoke "Ga Gb Gc"`: Gate R2 replay (1800 s) + the BU0DE0 and BU0TKE Flickr s42 stop-1 smokes (1200 s each), then
  `check_ek.py smoke` -> `SMOKE_OK.json`. Smoke checks per arm: args = BU0 args except paths / date / tag / stop / the arm flag, the
  two new keys present with defaults except the arm's own; log header = BU0 header; rows in order; train values finite; mechanism:
  BU0DE0 train_loss_dna = .3 x train_loss_base_balance in every row (rel 1e-5) and != BU0 epoch-0 train_loss_dna; BU0TKE epoch-0
  train_loss_text_code_kl != BU0's. The checker is validated on the real smoke output before the cells: a real pass, and mutants on
  copies (wrong flag value, a key changed, a row missing, a non-finite value, the BU0DE0 identity broken) that must each fail.
- `run_ek.sh cells ARM "G0..G5"`: same layout and timeouts as QR (COCO 7200 s on G0-G2; NUS 7200 s then Flickr 3600 s on G3-G5);
  a queue stops at its first failure; no retry. Then check, size caps (2 GiB per run), PIN verify, `CELLS_OK.json`, `table_ek.py`.
  Order: BU0DE0, then BU0TKE (one tmux chain; the second starts only if the first ends rc 0).
- Disk: /home free floor 21,500 MiB for the smoke, 27,600 MiB per arm. Nothing is deleted by the runner.
- Supervision: scope notified by reply-file entry before the smoke (direct user orders, validation only).
