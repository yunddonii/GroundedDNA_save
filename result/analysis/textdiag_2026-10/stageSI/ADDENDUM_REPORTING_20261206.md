# SI reporting addendum and terminal report (2026-12-06; written after the run; the preregistration and its gates are unchanged)

Requested by supervision groundeddna-27 (cross-session, 2026-12-06): reporting-only clarifications, per-split supplement, provenance.
Nothing here changes PREREGISTRATION_SI.md, si_check.py or the A20 / G1-G3 thresholds.

## 1. Terminal status
- Run `si_full_20261206` (tmux, local wrapper v2): 01:52:48 - 02:00:38 KST, 470 s, wrapper rc 1 = si_check rc 1.
  All 12 streams rc 0 (plan 9 / 9, codes 18 / 18); nothing failed or was left unstarted.
- **Verdict (preregistered): NOT ESTABLISHED.** Gate G2 failed at 10 of 27 role x checkpoint entries. G1 18 / 18 and G3 pass.
- G2 failures, all at the float32 rounding level (relative L1, pre-mask, max over patches, 1000 vs 2000 iterations):
  COCO e004 (3 roles) 2.2e-7, COCO e044 teacher 1.2e-7, NUS e004 (3 roles) 1.8-2.8e-7, Flickr e004 (3 roles) 1.3-1.8e-7.
- Cause (my preregistration error): the G2 limit 1e-9 is below float32 resolution (machine epsilon 1.19e-7). After about 100
  iterations the solver reaches a float32 fixed point and then alternates between states about 1e-7 apart: in the COCO e004 /
  e044 teacher records n = 200, 500 and 2000 are identical, n = 100 and 1000 are identical and differ from them by 1.2-2.2e-7,
  and the change from n - 1 to n stays at about 1e-8. The smoke (Flickr e009) did not show it (1000 = 2000 exactly there).
  The threshold is not changed after the results; the stage stays NOT ESTABLISHED.

## 2. Descriptive readings (not a verdict)
- Plan, seed 42, n = 20 vs the 2000-iteration reference, 8 fixed opt-train batches x 512 images, every role:
  - share of patches whose top-p kept set changes: 0.0000 at all 27 entries; share whose top-1 slot changes: 0.0000 at all 27.
  - relative L1 of the plan: ~0 at the e004 checkpoints (epsilon .98 / .33 / .63); 8.8e-4 to 2.0e-3 mean (max 6.6e-3) at
    epsilon .1 (COCO e044 / e059, NUS and Flickr e009 / e059). At n = 50 it is 3-6e-6; at n = 100 it is at the float32 floor.
  - pooled slot tokens, max 1 - cos: <= 1.2e-7 except NUS e009 (teacher 5.2e-5, student / deploy 5.3e-6), NUS e059 teacher
    3.0e-5 and Flickr e009 student / deploy 1.3e-5. These six entries exceed the A20 plan limit 1e-6, so the plan part of A20
    would not hold even without G2.
  - W relative change: <= 2.0e-3.
- Deployment codes, 18 checkpoints (seeds 42-44, P and L), n vs 20 (A20 code part: all within its declared tolerances):
  - n = 200: codeword tuple changed for 1 of 153,000 images (Flickr s44 L, one DB image), DNA tuple for 0; |delta mAP@R| <= 1e-4,
    |delta unique| <= 1e-4, delta dead 0.
  - n = 10: up to .0003 of images change codeword (val + DB).
- Per split (supplement from the saved arrays, `si_split_report.py` -> `out/SI_SPLIT.{json,md}`; no forward, A20 gate untouched),
  summed over the 18 checkpoints:

  | n vs 20 | val codeword | val DNA | DB codeword | DB DNA |
  |---|---|---|---|---|
  | 10 | 2 / 15,300 | 2 / 15,300 | 12 / 137,700 | 11 / 137,700 |
  | 50 | 0 / 15,300 | 0 / 15,300 | 1 / 137,700 | 0 / 137,700 |
  | 200 | 0 / 15,300 | 0 / 15,300 | 1 / 137,700 | 0 / 137,700 |

## 3. Scope of the readings (supervision clarifications 1-2)
- A20 allows nonzero differences within its tolerances (up to .001 of images); the readings above are agreement within the
  declared tolerances, not exact equality.
- Full deployment codes are compared at 20 vs 10 / 50 / 200 iterations. Reference stability (1000 vs 2000) was checked only on
  the fixed seed-42 opt-train plan sample; it does not certify convergence for all val / DB images or seeds. Reaching a float32
  fixed point is floating-point stabilization, not a mathematical convergence certificate.
- Teacher / student readings reconstruct forwards of the saved checkpoints on fixed augmented view-1 opt-train batches; the
  deploy capture uses the same augmented inputs for a controlled contrast. This is not a replay of historical training forwards,
  gradients or optimization trajectories, and the gradient through the unrolled iterations is not measured.
- No official / GF-DNA / SR conclusion and no change of the iteration default follows. A training arm with another iteration
  count would need a `--sinkhorn_iters` parser entry (source change) and is a separate user decision; none is started.

## 4. Provenance
- Source identities were recorded AFTER LAUNCH (`AFTER_LAUNCH_IDENTITY_20261206.txt`, 01:57:31 KST; not a prelaunch pin) and
  recompared at terminal: si_diag 4a7d9d75, si_check bdd05d4e, run_si 45a394d6, PREREGISTRATION_SI 3b43f938, wdiag 462e2c8c,
  check_cj fdd73e1a all unchanged; `sha256sum --check stageCJ/PINS_CJ.txt` 445 OK at 01:57 and rc 0 at terminal. SI itself is
  not in PINS_CJ. This is a source-identity comparison, not a full audit of non-source files.
- Every plan output records tool 4a7d9d75 / wdiag 462e2c8c, 8 batches and roles {teacher, student, deploy} (9 / 9 checkpoints);
  every codes output records tool 4a7d9d75 and n in {10, 20, 50, 200} (18 / 18). G1 control 18 / 18 (n = 20 equals the logged
  mAP@R, unique, dead within 1e-9). No log contains a Traceback.

## 5. Erratum 1 (2026-12-06 02:30:04 KST; supervision groundeddna-a4 SI terminal review, each point re-checked against out/plan_*.json, out/SI_TABLE.json)
Sections 1-4 above stay as written; this section supersedes the wording listed here. No rerun; verdict unchanged (NOT ESTABLISHED).
- Section 1 "All 12 streams": there were 9 queues (3 CPU plan queues + 6 GPU code queues) running 27 tasks (9 plan + 18 codes), all rc 0.
- Section 2 "8 fixed opt-train batches x 512 images": 8 batches x 64 = 512 image observations per plan checkpoint (n_images 512).
- Section 1 G2 "max over patches": the maximum is over images. The cause wording ("below float32 resolution (machine epsilon 1.19e-7)",
  "reaches a float32 fixed point and then alternates") is withdrawn: the residuals are consistent with float32 numerical stabilization /
  oscillation; machine epsilon is not a general lower bound for a relative L1, equal scalar distances to the reference do not show that two
  full tensors are equal, and no rounding-only cause is proved.
- Section 2 "0.0000 at all 27 entries" for the kept set and top-1 is rounded, not exact. At n = 20 vs the reference (of 100,352 patches each):
  kept set changed 1 patch at Flickr e009 student and deploy, NUS e009 teacher, student and deploy, and 2 patches at NUS e059 teacher;
  top-1 slot changed 1 patch at COCO e044 teacher and Flickr e009 teacher. All below the .001 tolerance; this does not establish exact
  solver invariance.
- Section 2 "W relative change <= 2.0e-3" describes role x checkpoint means; the per-image maximum at n = 20 is .00662968.
- Section 2 codes: n = 200 vs n = 20 changed the codeword tuple in 1 and the raw DNA tuple in 0 of 153,000 image-checkpoint observations
  (images repeat across checkpoints and seeds; not 153,000 independent images). At n = 50 and n = 200 the mAP@R, unique and dead deltas are
  exactly 0 in all 18 reports (the "<= 1e-4" bound applies to n = 10: |dmAP@R| <= 6.0e-5, |dunique| <= 1.06e-4).
- Limits kept: fixed checkpoints, validation / opt-train, RAW codes; no training-trajectory, GF-DNA, SR or official claim.
