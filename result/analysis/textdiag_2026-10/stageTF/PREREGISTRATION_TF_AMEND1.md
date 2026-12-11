# Stage TF — pre-registration AMEND1 (2026-12-11 18:20:30 KST; before any TF cell, extraction or scoring)

Amends `PREREGISTRATION_TF.md` (sha256 0e366641f080…, unchanged and kept). Source of the corrections: supervision reviews
`TF_design_selection_review_20261211.json` (34d0d9c4…), `TF_training_package_review_20261211.json` (a1e52f01…) and
`TF_SR_package_review_20261211.json` (2ba33930…; PASS, no SR fix required), and the parent decision TF_package_supervision_20261211
(record reviewed_at 18:19:03, permission key TF_chain_round1_once_after_reporting_pins_and_disk_20261211). No new experiment, arm, endpoint, gate or
threshold. The rule R1–R5, the admissibility condition and the main choice of §3 are unchanged. Fixing these rules prospectively for the
new S / D arms does not remove the history that the rule itself was designed after the stage-TW results.

Run status (replaces "Nothing has run" in TF_PACKAGE_20261211.md line 2):
- Not run: no new TF training, extraction or main scoring has been run.
- Run: the prechecks replayed stored stage-TW validation codes through the real SR v2.2 path, with outputs only in scratch.
- `run_sandboxed.sh true` in `sr/run_tf_sr.sh` only confirms that the sandbox starts. It does not re-run the blocked-file open negative
  control (that control is the 12-11 probe, 6/6 blocked, in stageSR/v22_check).

AMEND1 revision 3 (18:25:25): A2 = relabel only (as the parent decision asks), A5 updated. Revision 2 added the run-status wording above.
Earlier revisions kept: `v1_preserved/PREREGISTRATION_TF_AMEND1_v1_e3848225.md` (rev 1), `v1_preserved/PREREGISTRATION_TF_AMEND1_rev2_d16a50df.md` (rev 2).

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

## A2. §3 sensitivity "P only" → relabelled "P admission, P/L tie-break" (line 86; TF-P-ONLY-SENSITIVITY-USES-L)
- The computation is unchanged from v1: admissibility from R1–R5 at P alone; if both neighbours pass, the main tie-break (larger
  worst-own-axis mean Δ own-slot AP at P; within 1e-4 the same at L; then the sparser).
- Only its name changes, because v1 consulted L in a P tie while calling the variant "P only". It is a reported sensitivity and does not
  feed the choice. The main P-and-L choice is unchanged.
- Revision 1 of this amendment implemented a genuine P-only tie-break instead. The parent decision asked only for the relabel, so
  revision 3 restores the v1 computation. That code is kept as `sr/v1_preserved/tf_results_rev1_a4e2156b.py`.
- Implemented in `sr/tf_results.py` v2 rev2 (cd9d595a…; v1 kept as `sr/v1_preserved/tf_results_v1_67080323.py`).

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

## A5. Checks for this amendment (outputs only in scratch; no training, no extraction, no new scoring)
- One verification of the current tool: `sr/precheck/precheck_tf_results_v2.py` rev2 (19c2a22d…) → `precheck_tf_results_v2.out`
  (40005851…), ALL OK, 13 checks, run 18:24:19.
  - It keeps the v1 checks A, C and W1–W3. A and W1 show that the R1–R5 records and the choice are unchanged.
  - The whole-path Flickr tree is the one the v1 precheck scored (no new scoring). W1 re-checks that tree exactly against the stored TW
    evidence.
  - New checks:
    - C8: choose() keeps the v1 tie-break;
    - C9: the three statuses;
    - C10: the "retained" reason names each status;
    - C11: decide() wiring of the relabelled sensitivity;
    - W4: the new support columns equal the score file's coverage block;
    - W5: the report renders the support / A-layer / E1 / claim form / status;
    - W6: the relabelled Flickr sensitivity.
- Before the parent decision arrived (18:19–18:20), revision 1 was checked once and an 8-mutant battery was run on scratch copies; 8/8 were
  detected. That revision is superseded and its records are kept in `sr/precheck/v1_preserved/`. No new mutant campaign was run for
  revision 2.
- Before re-pinning, `stageTW/PINS_TW.txt` was verified, rc 0 (18:24:25–18:24:43). `PINS_TF.txt` is then rebuilt to include this file and
  the v2 tools. Earlier lists are kept: `PINS_TF_v1_5bba9a8f.txt` (original), `PINS_TF_v2_23183efb.txt` and `PINS_TF_v3_6ccdafc4.txt`
  (intermediate; both pinned an earlier AMEND1 revision).
