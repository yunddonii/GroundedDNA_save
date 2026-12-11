# Stage TF — pre-registration AMEND1 (2026-12-11 18:20:30 KST; before any TF cell, extraction or scoring)

Amends `PREREGISTRATION_TF.md` (sha256 0e366641f080…, unchanged and kept). Source of the corrections: supervision reviews
`TF_design_selection_review_20261211.json` (34d0d9c4…), `TF_training_package_review_20261211.json` (a1e52f01…) and
`TF_SR_package_review_20261211.json` (2ba33930…; PASS, no SR fix required), and the parent decision TF_package_supervision_20261211
(received 18:22, permission key TF_chain_round1_once_after_reporting_pins_and_disk_20261211). No new experiment, arm, endpoint, gate or
threshold. The rule R1–R5, the admissibility condition and the main choice of §3 are unchanged. Fixing these rules prospectively for the
new S / D arms does not remove the history that the rule itself was designed after the stage-TW results.

Run status (replaces "Nothing has run" in TF_PACKAGE_20261211.md line 2):
- Not run: no new TF training, extraction or main scoring has been run.
- Run: the prechecks replayed stored stage-TW validation codes through the real SR v2.2 path, with outputs only in scratch.
- `run_sandboxed.sh true` in `sr/run_tf_sr.sh` only confirms that the sandbox starts. It does not re-run the blocked-file open negative
  control (that control is the 12-11 probe, 6/6 blocked, in stageSR/v22_check).

AMEND1 revision 2 (18:23): adds the run-status wording above and the A2 label note. Revision 1 is kept as
`v1_preserved/PREREGISTRATION_TF_AMEND1_v1_e3848225.md`.

## A1. §3 "no admissible neighbour" (replaces lines 78–79; TF-CLAIM-NO-LOCAL-OPTIMUM)
- Replace "no ±.05 neighbour improves the contribution pattern without a detected harm (local optimum on the shift line at this step and
  n = 3)" with: **no neighbour satisfied the fixed acceptance rule on this round; the incumbent (proposed) window is retained.**
- This does not establish a local optimum, the absence of harm, or that the neighbours are worse.
- Each neighbour is reported with one status:
  - admissible;
  - not admissible: inputs complete, rule failed;
  - NOT ESTABLISHED: some input missing.
- A chosen neighbour is described as **rule-preferred among the tested windows**, not as an optimized or certified optimum. The tested set
  is one .05 step on a one-dimensional line, with the denser COCO / Flickr upper end clipped at .99.
- Lines 87–89 (the conservative, asymmetric property of the rule) stand as written.

## A2. §3 sensitivity "P only" (replaces the "P only" item of line 86; TF-P-ONLY-SENSITIVITY-USES-L)
- "P only" means:
  1. admissibility from R1–R5 at P alone;
  2. if both neighbours pass, the larger worst-own-axis mean Δ own-slot AP at P;
  3. if equal within 1e-4, the sparser neighbour.
- L is not consulted. The final step is a declared sparsity preference, not semantic evidence.
- The main P-and-L choice is unchanged.
- The design review allowed two fixes: a genuine P-only tie comparison, or relabelling the v1 computation as "P admissibility + P/L
  tie-break". The parent decision asked only for the relabel.
- This amendment uses the genuine P-only form, which the design review listed first. It is still a reported sensitivity that does not
  feed the choice.
- The report label reads "P only (P admissibility, P tie-break, then the sparser)", so the computation and its name agree.
- Implemented in `sr/tf_results.py` v2 (a4e2156b…; v1 kept as `sr/v1_preserved/tf_results_v1_67080323.py`).

## A3. §4 report completeness (TF-REPORT-CONTEXT-COMPLETENESS)
- Next to each dataset's recommendation, the report shows per own axis and endpoint:
  - valid queries (B and A layer), chance AP, coverage, judged-exclusion rate and queries without a judged gallery;
  - share-pair and unrelated-judged-pair supports;
  - the A-layer (whole 15-nt DNA) AP for BU0 / S / D with the bootstrap marks.
- The response curve reports E1 together with own AP, own − other, precision and U1.
- Per-axis and per-endpoint results stay separate; no pooled "interpretation improvement" is reported.
- Each dataset line carries the claim form:

  > "Among the predeclared nearby windows, [candidate / the proposed window] was [preferred / retained] under the fixed conservative R1–R5
  > validation rule, with the stated per-axis trade-offs. This is a local tested-setting comparison, not proof of an optimum or test-set
  > generalization."

- Known rule limits, printed in the report:
  - R1 is own-slot AP minus the mean of the other three local slots. It is not superiority over every slot and not an improvement vs BU0.
  - R2 is an uncorrected bootstrap sign count, not formal non-inferiority.
  - R3 is the conjunction "precision down AND U1 up".
  - R5 can be met by one own axis while another metric trades off.
  - E1 and the A-layer AP are not selection gates.
  - Three seeds; P and L are endpoints of the same runs, not independent replications.

## A4. §5 environment wording (TF-PYTHON-ISOLATION-WORDING)
Replace "python `-I`" in line 117. The training entry and the check / scoring commands use Python differently:

| What runs | How Python is invoked |
|---|---|
| Training cells (`run_tf.sh` line 45) | `$PY` **without** `-I`. The cell runs `env -u PYTHONPATH -u POSTBIO_DUMP`, cwd = the worktree, and `stageV8/storage_entry_r7.py` puts the explicit worktree paths on `sys.path`. This is the inherited launcher behaviour of every BU0 / TW cell. |
| Checks, tables, scoring and the result tools (`gen_tf --check`, `check_tf`, `table_tf`, the SR steps, `tf_results`) | `-I` (and `-B` where written) |

No source change.

## A5. Checks for this amendment (outputs only in scratch, nothing trained or scored)
- `sr/precheck/precheck_tf_results_v2.py` (8da9ab90…) → `precheck_tf_results_v2.out` (6ff36c85…): ALL OK, 13 checks.
  - It keeps the v1 checks A, C and W1–W3. The whole-path Flickr tree is the one the v1 precheck scored; W1 re-checks it exactly against
    the stored TW evidence.
  - New checks:
    - C8: the P-only tie-break does not consult L;
    - C9: the three statuses;
    - C10: the "retained" reason names each status;
    - C11: the decide() wiring of the P-only tie-break;
    - W4: the support context equals the score file's coverage block;
    - W5: the report renders the support / A-layer / E1 / claim form / status;
    - W6: the Flickr P-only sensitivity.
- Mutation battery on scratch copies (`sr/precheck/mutation_tf_results_v2.out`, ca4fc691…): 8/8 detected as test failures.
- `PINS_TF.txt` is rebuilt to include this file and the v2 tools. The old list is kept as `PINS_TF_v1_5bba9a8f.txt`.
