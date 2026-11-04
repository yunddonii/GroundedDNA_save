# PEV — critique before launch (2026-11-03)

## 1. Blocker: the fresh-init temperature rule is numerically degenerate once the EMA codebook reaches data scale

What the directive's rule gives (`calib/pev_calib_<dataset>.json`, a fresh-init copy, the first 256 half-A clean rows):

| dataset | fresh-init tau_p | fresh-init tau_c | same rule on the trained CURRENT parent (reference) | drift ratio p / c |
|---|---|---|---|---|
| MSCOCO | .00118 | .00123 | .149 / .488 | ×126 / ×395 |
| NUSWIDE | .00108 | .00127 | .114 / .367 | ×106 / ×288 |
| Flickr25k | .00116 | .00120 | .150 / .317 | ×129 / ×265 |

**Cause.** The fresh codebooks are N(0, 1/sqrt(D)) with norm ≈1.0. The trained codebooks have norm ≈22, because the EMA moves them to the patch-token scale (patch norm ≈19). The centered-L2 score is linear in C, so score spreads grow by about two orders of magnitude.

**Evidence, unit smoke on the trained Flickr parent (32 rows):**
- MEAN, fresh-init taus: pi max .992, e/tau_c std 280, text-code KL 161 (original function 1.13).
- LSE, fresh-init taus: support entropy .002 (one patch), pi max .998, text-code KL 1213.

**Evidence, from scratch: 1-epoch Flickr smoke (2 trained epochs, e0/e1) with fresh-init taus:**
- PEV-LSE degenerates within epoch 0:
  - text_code_kl 1464 / 1097 against the parent's 1.75 / 1.69;
  - total loss 80 / 60 against 4.5 / 4.3;
  - average support entropy .010, score spread / tau_p 334, e std / tau_c 1201.
- PEV-MEAN drifts:
  - text_code_kl 5.1 / 4.4 (×2.9 / ×2.6 of the parent);
  - xmodal commit 9.0 at e1 against 4.6;
  - average e std / tau_c 7.7, still rising as the codebook grows.

A fixed tau_c ~ 1e-3 makes pi one-hot. The soft STE path then carries almost no signal. The text-code KL against a one-hot pi is dominated by log(1e-300)-type terms: λ .05–.1 × 10^3 swamps every other term. This is a material numerical failure, not a style issue.

**Smallest bounded alternative.** Use the SAME rule and the SAME 256 train rows on the trained CURRENT parent state instead of a fresh-init copy. These values are already archived in each calibration file (`trained_parent_reference_only`). Selected with `PEV_TAU_SOURCE=trained_parent_reference`; run_pev.sh requires the tau source as an explicit first argument.

Properties:
- train rows only;
- no validation, outcome or checkpoint selection;
- one fixed pair per dataset for both arms.

**Evidence, 1-epoch Flickr from scratch with the reference taus:**
- MEAN: total 4.61 / 4.46, text_code_kl 2.59 / 1.90, support entropy 5.27, assignment entropy 4.16.
- LSE: total 5.01 / 4.51, text_code_kl 5.94 / 2.05, support entropy 3.76, assignment entropy 3.45.

**Unit smoke on the trained parent with the reference taus:**
- MEAN: KL .94, pi max .19.
- LSE: KL 3.85, pi max .59, support entropy .80.

**Cost.** In the first epochs the codebook is still small, so the scores are well below these taus. MEAN's pi is near-uniform early (an averaging STE) and LSE is closer to the mean early. This is a transient while the codebook norm grows (EMA decay .99). It is not a sweep.

**Not proposed:**
- per-call score standardisation (changes the score definition, adds adaptivity);
- learned or annealed temperatures (new degrees of freedom).

## 2. Other notes (no change made)

- **MEAN is a hard-forward identity, not a training identity.**
  - Same as CURRENT: k* equals the old nearest-mean index (0 / 288 mismatches on the trained parent), and the final codes equal `--pev off` 100%.
  - Different from CURRENT: CURRENT's STE sends the gradient straight to the pooled token. PEV's STE goes through pi = softmax(e / tau_c) into the patch values and the plan.
  - So PEVM vs CURRENT is not a pure aggregation contrast. PEVM vs PEVL is: same wiring and same taus.
- **The text path is unchanged.** It keeps the original lookup (text-only call, eval mode, no EMA). Its outputs in the same training forward can differ from CURRENT only through the codebook state after that forward's image EMA write: ≤1e-6 under MEAN, larger under LSE because mu differs. This happens in CURRENT too.
- **Fixed LSE NaN.** Gradients were NaN on top-p-masked patches: d log alpha at alpha = 0 met a zero weight (0 × inf). Fixed with a masked log (log of a clamped copy; −inf as a constant). Smoke gradients are finite.
- **codebook_distances for the local slots are −D·e.** Under MEAN this equals the old squared distance minus a per-(b, m) constant, so argmin / softmax(−d / T) consumers stay consistent. view_diag VQ margins for PEV runs are therefore margins of D·e.
- **The PEV mode is not in args.txt or the checkpoint,** like IA / RG8. A load without `pev_entry.py --pev <mode>` (and the same `PEV_TAU_SOURCE`) silently runs the original quantizer.
