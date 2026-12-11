# Addendum 1 to TW_FOLLOWUP_ANALYSIS_20261210.md — supervision corrections and appendix (2026-12-10)

Source: supervision review `result/research_supervision_20261113/TW_followup_supervision_20261210.json` (groundeddna-e1, 2026-12-10).
The review confirmed all runs rc 0 and 0 mismatches between the stored scalars and the report (Q1 1,073, Q2 208); no model, extraction or
score rerun was needed. This addendum corrects wording and adds appendix tables. The original report (TW_FOLLOWUP_ANALYSIS_20261210.md)
is kept unchanged. Every corrected number below was re-read from the stored JSON before writing. Appendix tables:
`out_q1/ADDENDUM1_APPENDIX_TABLES_20261210.md` (built by `addendum1_tables.py`, stdlib only, from existing JSON; no model import, forward,
score_model or bootstrap).

## Q1 corrections

1. **Whole-DNA O-p AP (Q1-WHOLE-DNA).** Point estimate up in 5/6; stored interval above 0 in 4/6 (P s42 +.0105, P s43 +.0102,
   L s42 +.0157, L s43 +.0223). P s44 is +.0029 with an interval containing 0; L s44 is −.0111 with an interval below 0.
   Replaces "the object reading of the whole code rose in 4/6", which mixed point estimates and intervals.
2. **Slot-1 partition (Q1-PARTITION).** The slot-1 codon perplexity changed by −3.4628 to +1.3754, not "±2". The number of distinct
   codons stayed the same (51-54), but the occupancy and purity changes are mixed. "Slot 1 is not coarser" is withdrawn. Purity means:
   among pairs of gallery images in the same slot-1 codon, the share that have any O label in common (person included). It is a
   gallery-internal, pair-weighted precision.
3. **Single-label queries (Q1-SINGLE-LABEL).** n_categories = 1 means the query carries ONE COCO category label. It is not an image with
   one object instance, because several instances of that category can be present. Observed: that group's mean Δ AP is below the
   overall mean in 6/6. It is not always the worst group (L s42: 3-label group +.0101 vs 1-label group +.0186). Replaces "the loss is
   largest on single-object images".
4. **Route T signs (Q1-ROUTE-T).** On the caption route, the slot-1 primary-map ratio signs are P ++− and L +++. The report said "++− at
   both endpoints", which was wrong. Route T is a fixed-checkpoint diagnostic forward with captions, not the stochastic training
   trajectory.
5. **What the router readings measure (Q1-ROUTER-SEMANTICS).**
   - eff_frac = exp(H(normalised slot weights)) / 196. It is an entropy-based effective support, not the number of nonzero patches or
     object patches.
   - The mass ratio is the concentration of normalised weight on the caption-primary-category map (chance 1), observed on 821 valid
     queries.
   - Corrected reading: under BU0TW slot 1 shows lower effective support and higher weight concentration on the primary-category map.
     Together with the higher global-slot (slot 0) readout, this is compatible with a redistribution hypothesis.
   - Not shown: cause, information movement, or information preservation.
   - Withdrawn wording: "reads fewer (actual) object patches", "the global slot takes over", "the reading moved".

## Q2 corrections

6. **Column identity is not axis validity (Q2-VERSION).** The 12-01 AXIS_CHANGE_NOTE (stageFAX/official/AXIS_CHANGE_NOTE_20261201.md,
   53871d6d) confirmed only the NAME AND ORDER of the 24 official label columns. The closed definition
   (stageFAX/FLICKR_CONDITION_AXIS_DEFINITION_20261130.md) states that the four condition labels cover the slot-2 definition only
   partly, and that its evaluation mapping is a prospective SR amendment (v2.1 → proposed v2.2).
   - **This re-score is a separate version:** the "closed-label-group adapter v1", a post-hoc validation analysis. Its definition:
     - object = 13 labels → own slot 1;
     - condition = sky, clouds, sunset, night → own slot 2;
     - scene = indoor, sea, lake, river, water → own slot 4;
     - portrait and plant_life are excluded;
     - the provisional flag is off;
     - graded nDCG is computed over the three groups;
     - coverage is in Appendix C (object 432, condition 206, scene 225 of 500 queries).
   - **Left as they were:** the existing merged-scene tables and the pinned stageSR/sr_axes.py PROVISIONAL / sr_data.py groups are not
     changed retroactively.
   - **Withdrawn wording:** the report said 12-01 "moved the condition labels to slot 2"; that mapping is the prospective amendment.
     The report also called the unchanged flag a reason Flickr "was not read". Resolving column identity was not, by itself, evidence
     of semantic validity or grounding. Flickr does not need to stay excluded from interpretation, but it is read through this
     separately versioned adapter.
7. **Regrouping sensitivity, not a negative control (Q2-REGROUPING).** A whole-dictionary difference under the new grouping would arise
   from the flag and axis-key change alone, so it is not a strong negative control. The exact replay of the old grouping (6/6) stays as
   the runtime report. The numeric comparison (Appendix D), which I call regrouping sensitivity:
   - equal in 6/6, both arms: object A-layer AP and slot1/object B-layer AP (the object A dict differs only in the provisional flag);
   - different in 6/6: scene A-layer AP, scene coverage, graded nDCG.
8. **What improved on Flickr, precisely (Q2-OBJECT).**
   - Object: own-slot AP mean P +.0099196 (▲○▲), L +.0189598 (▲▲○); exact-codon precision up 6/6. The whole-DNA object AP moved
     differently: P −.0042692 (▼▼○), L +.0067349 (○▲▲).
   - Condition own AP: −.0015123 / −.0050976.
   - Scene own AP: +.0014746 / −.0068284; scene precision down 6/6 and U1 up 6/6.
   - Context:
     - Observed queries were 432 / 206 / 225 of 500.
     - Mean judged-pair exclusion was .249 / .841 / .792, so the condition and scene axes judge few gallery pairs.
     - Slot 2 reads the scene labels about as well as slot 4 does.
     - Graded nDCG intervals contained 0 in 17/18 cells; that is not evidence of equivalence.
9. **Appendix (Q2/Q1-APPENDIX).** Added in out_q1/ADDENDUM1_APPENDIX_TABLES_20261210.md:
   - A: Flickr A-layer AP per axis and seed;
   - B: own-slot lift and selectivity S;
   - C: coverage and judged exclusion;
   - D: regrouping sensitivity;
   - E: COCO router_probe for every local slot (eff_frac, slot mass, max ratio, mass ratio on the primary / other / foreground /
     largest-object maps), routes D and T, both endpoints.

## Records

- **Mirror.** The waiter `mirror_after_midnight.sh` (task bj93ovfz7) was cancelled at 23:26:21 KST before it changed anything. Its log
  ends with the cancellation line. The plan row was still worktree_mirror_20261210 and no mirror had been made.
- **Mirror helper.** The helper is now v3: the ADD name may carry an optional `_HHMMSS`. v2 is kept byte-identical as
  `mirror_main_bundles_20261209_v2_<sha8>.sh`; v1 is kept as before. The stageTW plan row points to the real current
  `worktree_mirror_YYYYMMDD_HHMMSS`. Mirror result: see MODI / reply.
- **Not opened:** the deployment-window what-if, new training or settings, the official or sealed test, and adoption. CURRENT-BU0 is
  unchanged.
