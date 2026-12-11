# TE pre-registration AMEND1 — bounded wording corrections before the one launch
(2026-12-12 00:33 KST; written before any TE smoke, cell, code extraction or TE score exists. Source of the corrections: supervision
audit `docs/research_supervision_20261113/audit_TE_package_20261212.txt` §2 (sha 8da67096) and
`result/research_supervision_20261113/TE_package_supervision_20261212.json` (db72afd8).)

`PREREGISTRATION_TE.md` (1ab67f6a) stays as written; this file amends its wording. The old pin list `PINS_TE.txt` (78305581) is kept
under the name `PINS_TE_v1_78305581.txt`.

**Unchanged by this amendment:** the arms and window values (§1), R1–R5, admission at P AND L, the comparison set, the own axes, the
populations, the seeds, the endpoints, the selection and tie-break computations (§3), the chain steps 1–6 with their timeouts, caps and
floors (§5), and every pinned tool except the one md() sentence in A2.

## A1. "Optimum" wording (§0 lines 12–13, §7 line 137; package §1)
Replace "'Optimum' here means the best tested window among single-end .05 steps around BU0" (and the package line "'Optimum' = the best
tested window among single-end steps") by:

> The result per dataset is either a neighbour **preferred under the fixed rule among the compared settings**, or the **proposed window
> retained**. It carries **no optimality guarantee** (고정 규칙에 따라 비교된 설정 중 선호되거나 기준 설정을 유지; 최적성 보장은 아님).

"Not an adoption, not a paper table" stays. §7 "'optimum' wording as in §0" now refers to this sentence.

## A2. The generic "retained" text in te_results.py md() (wording only)
The "How to read the choice" paragraph of md() said "'retained' means no neighbour satisfied the fixed acceptance rule on this round".
That is not always the reason: choose() also returns "retained" when two or more neighbours are admissible but a required tie-break
input is missing (§3). New text:

> 'retained' means no alternative window was selected; read each neighbour's status and the 'why' text (the reason can be that no
> neighbour was admissible, or that a tie-break input was missing).

choose(), rule(), admissible(), status() and every other computation are unchanged. Preserved copy of the old file:
`sr/v1_preserved/te_results_pre_amend1_0120d8d5.py`; diff `sr/te_results_amend1_vs_pre.diff`; an AST comparison
(`sr/precheck/amend1_md_only_check.py` / `.out`) shows that md() is the only changed definition and that the change is that one string.
`te_results_vs_tf.diff` is regenerated; the old one is kept in `sr/v1_preserved/`.

## A3. Threshold-shift facts and the sparsity direction (§1 "Expected sparsity direction", §3 known properties, package §1 and §5)
At a fixed s = 1 − q_max (tau = a (1 − s) + b s, s ∈ [0, .75]):

| move | Δtau at fixed s | at s = 0 | at s = .75 |
|---|---|---|---|
| TE a-move: AD / AU | −.05 (1 − s) / +.05 (1 − s) | −.05 / +.05 (the size of the TF shift) | −.0125 / +.0125 |
| TE b-move: BD / BU | −.05 s / +.05 s (COCO / Flickr BU +.04 s) | 0 (no change) | −.0375 / +.0375 (COCO / Flickr BU +.03) |
| TF S (both ends −.05), all datasets | −.05 | −.05 | −.05 |
| TF D, NUS (.45, .85) | +.05 | +.05 | +.05 |
| TF D, COCO / Flickr (.65, .99) | +.05 − .01 s (not a constant .05) | +.05 | +.0425 |

Withdrawn: "every TE move is smaller than the TF move (.05 at every s)" (§1) and "TE moves are smaller than TF moves, so a true effect,
if any, is smaller relative to seed noise" (§3; package §1 and §5). At s = 0 an a-move equals the TF shift. No statement is made about
the size of the learned effect or its signal-to-noise ratio: training changes the distribution of s, so a threshold-shift comparison at
fixed s does not predict the effect after training.

Expected vs observed sparsity: the §1 direction (AD / BD sparser, AU / BU denser) is the **expected** direction of the mask at fixed s,
an implementation reading. The **observed** direction is measured separately after training, per seed, from val (primary) and train mean
effective k and the one-slot share, and reported as met / partial / not met. The expected direction is not evidence for the observed one,
and neither is a gain.

## A4. Environment wording (§5 last line), as in stage-TF AMEND1 A4
Replace "python `-I`":

| What runs | How Python is invoked |
|---|---|
| Training cells (`run_te.sh` line 46) | `$PY` **without** `-I`: `env -u PYTHONPATH -u POSTBIO_DUMP`, `GDNA_NUM_SEMANTIC_PARTS=5`, cwd = the worktree; the command files start `stageV8/storage_entry_r7.py --route /home/yschoi/GroundedDNA --`, which puts the explicit worktree paths on `sys.path` (inherited launcher behaviour of every BU0 / TW / TF cell). |
| Checks, tables, scoring and result tools (`gen_te --check`, `check_te`, `table_te`, the SR manifest / pins / run, `te_results`) | `-I` (and `-B` where written). |

## A5. Status wording (package header)
Replace "Nothing has run: no smoke, no cell, no extraction, no scoring" by: **before TE production** (no TE smoke, cell, code
extraction or scoring of TE runs); the **preparation checks on stored TF / TW data are complete**: the TE results code replayed on the
stored stage-TF SR outputs (precheck_te_sr) and the pair-recount rerun on stored stage-TW codes (precheck_tf_pairs_rerun_te).

## A6. Pins
- `make_pins_te.sh`: its explicit list gains `PREREGISTRATION_TE_AMEND1.md` and `make_pins_te_amend1_vs_pre.diff`; nothing else changes.
  Old copy `v1_preserved/make_pins_te_pre_amend1_8e82bba7.sh`; diff `make_pins_te_amend1_vs_pre.diff`; `make_pins_te_vs_tf.diff`
  regenerated (old copy in `v1_preserved/`). The sr/ files of A2 (`te_results_amend1_vs_pre.diff`, the AST check and its output) are
  picked up by the builder's existing sr/ and sr/precheck/ patterns.
- `PINS_TE.txt` (78305581) → renamed `PINS_TE_v1_78305581.txt`, not deleted. The new `PINS_TE.txt` is built once by the amended builder
  and verified with `sha256sum --check`. Its sha is recorded in the PRELAUNCH record, STATE.md and the reply file (not here: this file
  is itself pinned).
- No file of stageTF, the model, the trainer or the scorers changes.

## A7. Launch record (no change to the chain)
`chain_te.sh` (6ff7668e) runs once as written: steps 1–6, their timeouts and caps, stop at the first failure, no retry. It is started by
`launch_te.sh`, a once-record wrapper kept outside PINS_TE because it names the PIN sha. Before it starts tmux it refuses unless: the key
`TE_chain_once_20261212` has no consumed marker; the new PINS_TE has the recorded sha and verifies; the chain has its recorded sha; /home
has ≥ 51,200 MiB free; the 4 smoke GPUs and the 6 cell GPUs are distinct within each list, valid and without compute processes; and every
TE output (out/, sr/out, the SR manifest and its .tmp, PINS_TESR .txt / .json / .tmp, sr/run_te_sr.log / .rc, sr/TE_RESULTS_*), every
`te_chain_*` tmux record and every planned BU0TE run dir is absent. It then writes the key-consumed marker (key, time, shas, GPU lists and
snapshot, free MiB, session, absence list) and starts the chain in tmux. The chain's own refusals (runner preflight, the cells-start disk
floor, per-step output refusals) stay as they are. Its precheck lives in `launch_precheck/` (outside the pin sweep, since it also names the
PIN sha).
