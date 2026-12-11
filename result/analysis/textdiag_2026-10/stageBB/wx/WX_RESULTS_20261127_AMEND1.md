# WX results — AMEND1 (reporting corrections; supervision 49a66663 §2 (a)–(e))

These corrections change no number and no run. The original files stay as they are: `WX_RESULTS_20261127.md` (f132aa28), the `out/` JSONs and logs, and `PINS_WX` (9935897b). Each correction below was checked against the run log and the 6 JSONs.

**(a) Times.**
- The run started at **18:10:59** (`TMUX_RUN_START` in `wx_whiten_20261127.log`). "18:11:00" was the time of my `date` call after the launch.
- Entry durations were **54–83 s**, not "61–83 s":
  - CTRL: coco 76 s, nus 75 s, flickr 61 s;
  - VTB2: coco 82 s, nus 83 s, flickr **54 s** (18:17:50–18:18:44).

**(b) Fit check.** The largest |mean(cache) − mu| over all entries and slots is **1.5108825e-5** (VTB2_nus, slot 2). "≤ 1.5e-5" should read **≤ 1.52e-5**. This is a fit-population check, not a failed gate. The cache mean equals the fit mean to this level.

**(c) Selected-row digests.** The dataset-row digest equals the cache-row digest in all three datasets. That shows only that **the 512 selected rows, in their batch order,** have dataset index = cache row. It is not a statement about the unselected rows.

**(d) "Whitening still enlarges it."** Read instead: *the mean shift, standardized by each space's own cache spread, is larger in the whitened space than in the raw space.* The two spaces have different denominators, so this is not a statement that an absolute distance grows.

**(e) Wording of CTRL and the gradient ranges.**
- **CTRL live = cache** holds within tolerance and rounding, not bitwise: the minimum per-row cos p01 is 0.99999976, and the largest raw standardized shift is 2.7e-4. Not "identical".
- **Gradient ranges by condition** (the earlier "2.8–9.7" and "10–49 % → 65–93 %" pooled CTRL and VTB2):

| condition | gain \|g_x\| / \|g_y\| | low-variance share of \|g_y\|² | of \|g_x\|² |
|---|---|---|---|
| CTRL (frozen text suffix) | 2.91–6.55 | 10–34 % | 65–75 % |
| VTB2 | 2.78–9.70 | 24–49 % | 68–93 % |

**Unchanged.** The reading limits stand. These are distribution differences and direction-wise gradient gains at the fixed whitening. They are not a causal claim about VTB2 or E-T2, not a suffix-parameter gradient claim, not a retrieval or relation claim, and not an automatic basis for removing or refitting the whitening. The E-T2 NUS failure and every existing gate stand.
