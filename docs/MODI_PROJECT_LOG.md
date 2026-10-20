# GroundedDNA — Modification Log (text path)

Living record of the **text-path modification line** (branch `text-diag-2026-09`, worktree
`/home/yschoi/gdna_textdiag`). It follows the same rules and layout as `docs/PROJECT_LOG.md`:
dated entries, newest first; a status marker at the top of each entry (🟢 active / 🟡 superseded or
analysis / 🔴 reverted or negative); tables over prose for numbers; each model change stated as
"base + one delta"; completed results only (no in-progress entries); never delete, mark
`[reverted YYYY-MM-DD]`.

**Scope and merge policy (agreed 2026-10-01).**
- This file is updated **only on this branch**. `docs/PROJECT_LOG.md` on `arch-exp-2026-09`/`main`
  is not edited from here.
- If a model from this line is adopted as the final model, its entries are **merged** into
  `main`'s `PROJECT_LOG.md` then; until then nothing here is a paper result.
- The anchor-confirmation chain (audit §709–§729: stage S/D/probes, N record, L/R/T) belongs to
  another line and is not driven from this branch. Its results are cited here only as context.
- Nothing in this line modifies the sealed inputs, the audited worktree, or a running campaign.
  Measurements use CPU unless a GPU job is explicitly requested; audited checkpoints are not loaded
  without their own admission.

---

## Current state (as of 2026-10-05)

- **Question of this line.** Does the text path make images that share an element in slot *m*
  receive the same slot-*m* codeword/codon, and if not, what change would make it so without
  growing the objective?
- **Answer so far (exploratory checkpoints, Gumbel ON):** caption-similar images share codewords
  4–14× more often than random pairs, but **equally in every slot** and **equally without any text
  supervision**. The claim "텍스트 경로가 유의미하게 관여" cannot be made for the current model.
- **Plan approved 2026-10-05** (entry below): weakest intervention first. Stage 0 CPU diagnostics →
  Stage 1 baseline + text-OFF at the approved recipe → Stage 2 dataset-specific axes and compact
  phrases → Stage 3 cross-image text target X replacing the `text_code_kl` target → conditional
  structural deltas → confirmation. The "text assigns membership" form (A′ family) is NOT approved
  for training; existing A′ checkpoints are only scored on CPU as a ceiling.
- **User decisions in force (2026-10-04):** element = axis nouns / relation words; slot specificity
  from text supervision, separation from the multiple codebooks; one compact phrase per axis (no
  label/detail split); text-OFF = codebook-mean routing in training; CIFAR-10 dropped.
- **Metric of record:** A3 cross-image slot consistency (own-slot lift vs other-slot lift vs
  text-OFF), `result/analysis/textdiag_2026-09-29/a2a3_slot_consistency.py`; A3 v2 to be written
  (Stage 0, D0).

---

## 2026-10-20 [15 cells, Flickr25K] Addendum Q: the condition axis on Flickr passes P1, P2, P3 and the permutation at N4 and N9; P4 misses only on sunset (and sky at N4)

**Status:** ✅ result (reported dataset). Pre-registration addendum Q (before any cell); cache `flickr25k_clip_tokens_s1_s2cond` (option B by user
decision); 15 cells `cmds_p_flickr/` (K64apG0 N4 / N9, K64apG0P N4, K64G0OFF N4 / N9 on the same cache; seeds 42–44), first cell gated (eval
columns, e004) before the other 14; all rc 0 (2026-10-20 22:24–22:37). Scoring `post_pd_p.sh flickr25k` (A3 on 500 held-out + 1,500 captioned
eval-DB rows): gstrat 27 / 27, permuted matrices 3 / 3, decoding 12 / 12, pin amend8 unchanged. `SUMMARY_P_FLICKR25K.md`. T = .10. n = 3, no test.

| reading (codon, deployed student codes) | N4 (seeds 42 / 43 / 44) | N9 |
|---|---|---|
| P1 P-A3 (S4 [CI], axes R > 0) | +.11 [.07, .16] 4; +.25 4; +.11 4 → **pass** | +.19 3; +.26 3; +.27 4 → **pass** |
| P2 Δ S_obj (primary) text − OFF | +.227 / +.436 / +.134 → **pass** | +.755 / +.615 / +.503 → **pass** |
| P3 condition R text / OFF | +.09 / +.27 / +.04 vs +.01 / −.10 / −.02 → **pass** | +.21 / +.33 / +.25 vs −.02 / −.05 / −.04 → **pass** |
| P4 slot-2 nMI text / OFF (seeds text > OFF) | sky .435 / .387 (2/3), clouds .424 / .328 (3/3), sunset .210 / .200 (1/3), night .163 / .102 (3/3) → **fail** | sky .516 / .360 (3/3), clouds .470 / .332 (3/3), sunset .234 / .233 (2/3), night .182 / .094 (3/3) → **fail** (sunset only) |
| P5 permutation (N4) | primary **FOLLOWS** (R[slot 4, primary] +.61 / +.52 / +.33 vs R[slot 1] −.31 / −.58 / −.78); condition **moves** (R[slot 1] +.23 / +.24 / −.00 vs R[slot 2] −.04 / −.18 / −.06) | — |
| val mAP@R text / OFF | .759 / .729; .765 / .734; .744 / .732 | .734 / .706; .744 / .714; .742 / .702 |
| unique text / OFF | .50–.55 / .44 | .59–.60 / .46–.48 |

Per-axis R (N4 / N9 means): primary +.21 / +.53, condition +.13 / +.27, activity +.16 / −.06 (N9 seeds −.22 / −.14 / +.16), scene +.13 / +.24. Matrix (N9
mean) slot 2 row −.52 **+.27** −.15 −.25. Decoding own slot text / OFF: condition .63 / .61 (N4), .65 / .61 (N9, 3/3), primary .52 / .50 (N9 3/3), activity
no advantage. Epoch curve (N9): mAP@R .749 → .740 (e004 → e009), S4 +.12 → +.24, condition R +.11 → +.27, slot cosine .91 → .83 (OFF .98 → .95). For
reference, the approved anchor recipe B0 at N4 had val mAP@R .748 ± .015 (2026-10-07); no K64apG0 secondary-axis Flickr cell exists.

**Reading.** Flickr repeats the NUS pattern at a smaller size: the condition slot is learned and moves with its caption, the primary-object P-TXT
holds at both lengths, retrieval stays above OFF (+.013..+.040). P4 fails on the registered all-labels rule because of sunset (≈ 25 sunset images
among the 500 held-out rows; text ≈ OFF) and, at N4, one sky seed; sky, clouds and night rise in slot 2 at N9 on 3 / 3. The activity axis is
negative on two N9 seeds, consistent with the 2026-10-20 activity diagnosis.

---

## 2026-10-20 [analysis, no training] Cross-axis noun overlap in the current captions, and what a noun-free activity / relation field would keep

**Status:** 🟡 analysis (user proposal 2026-10-20: the activity / relation field should state only the action or relation of the primary thing,
never the primary or other objects' nouns; other axes likewise should not name each other's nouns). Script `stagePD/diag7/caption_overlap_diag.py`
(`overlap_{nus,flickr,coco}.json`), train_all rows of the caches the cells train on (NUS / Flickr s2cond, COCO s2list) plus the v3 secondary field
that the v3 activity prompt refers to. Noun = the scorer's noun rule + head noun (list items for other_things). The noun-free field is SIMULATED by
deleting every dataset noun from the current phrases (a lower bound for a prompt that asks for it).

| field mentions a noun of … (share of images) | NUS | Flickr | COCO |
|---|---|---|---|
| activity → secondary / scene / primary | .50 / .31 / .12 | .49 / .25 / .16 | .50 / .17 / .20 (other things .53) |
| scene → activity / secondary / primary | .31 / .27 / .09 | .24 / .25 / .07 | .16 / .12 / .06 (other things .37) |
| primary → secondary / activity / scene | .21 / .13 / .09 | .21 / .17 / .07 | .21 / .21 / .06 (other things .23) |
| condition → any other field | .02–.05 | .02–.11 | — |
| primary phrases with holding / wearing / with / carrying / riding; with ≥ 2 nouns | .34; .61 | .42; .67 | .37; .69 |

**Noun-free activity (deletion simulation).** Distinct phrases 6,704 → 1,219 (NUS), 4,218 → 1,117 (Flickr), 6,979 → 1,452 (COCO); 74–83 % of the residuals
are a pose or a bare preposition ("stands beside", "on", "in", "beside", "standing near"; top-10 residuals = 36–48 % of rows); 6–7 % empty; effective
rank of the CLIP embeddings 323 → 183, 349 → 241, 336 → 225. Same-image CLIP cosine with the secondary phrase falls only a little (.78 → .74, .77 → .73,
.75 → .72) and rises with the condition phrase (.70 → .73 NUS), because bare prepositions are generic.

**Reading.** The overlap the user points to is real and concentrated in three places: the activity phrase names the other object (half of the
images; H-A3), the primary phrase carries an action or a held object (a third), and the scene phrase lists countable objects (a quarter; COCO
.37 with the list). Removing the nouns removes that overlap, but a relation without its object keeps little content: what survives in the
current phrases is mostly a pose or a preposition, the field's diversity falls by a third to a half, and bare prepositions sit close to every
other caption in CLIP space. The action part (verbs, AUC .83–.93) is what a noun-free field can carry; relations need a form that means something
without the object (verb-like relations: holding, riding, leaning, carrying) and scenery images need a rule for "no action" (pose / state words
such as upright, lying, flowing, moving) to avoid a few-state axis. Proposed rules for the unified prompt (plan §0.9): primary = one countable thing
+ appearance modifiers, no verbs or held objects; activity = verb phrase of the primary thing without nouns; scene = place + spread-out surfaces,
no countable objects; condition = sky / weather / time / light (already clean). Pilot gates should add a cross-axis noun-overlap ceiling and a
pose-only ceiling to the addendum-O gates.

---

## 2026-10-20 [analysis] 30-bit DNA baselines located (user request): they exist only under the official-test protocol; no record pairs with our validation numbers

**Status:** 🟡 analysis. Searched `main`, `arch-exp-2026-09`, the main tree, the Phase 4 baseline tree `/data/yschoi/gdna_p4baseline`
(branch phase4-baseline-selftransition, last 2026-09-09) and the anchor worktrees. 30-bit = 15-base DNA baseline records:
(1) `docs/baseline_p0_matrix_seeds42-43-44_author_fixed_30b.md` (Phase 4 strict matrix, 2026-09-09; `author_fixed_final`, validation_ratio 0, full
train, author horizon, official test, common DNA projection, 3 seeds; 105 / 108 cells, Bi-half NUS missing): NUS OH .8053, CroVCA .8002, CIMON .7980,
SDC .7692, MLS³RDUH .7590, CIBHash .7449, GreedyHash .6504, HHCH .3844. (2) `main:docs/newmodel_analysis/baseline_30b_3seed.json` (2026-08-13,
earlier 3-seed aggregate, official test): NUS OH .8011, CroVCA .7995, CIBHash .7977, CIMON .7923, MLS³RDUH .7586, SDC .7575, Bi-half .7532, GreedyHash
.6504, HHCH .3746 (CIBHash differs from (1) by .05 — different protocol version). (3) `docs/baseline_p0_matrix_seeds42_legacy_cache.md` (seed 42, E*
chosen on the validation split, refit, official test; diagnostic only, SHA drift): NUS CIBHash .799, CIMON .789, Bi-half .746 — the per-epoch
validation values are not stored and the run directories were moved. `docs/baseline_p0_stage2.md` / `baseline_val_select/` hold validation values
at 36 bits only. Our text-path models have validation numbers only. A 30-bit DNA comparison therefore needs one official-test evaluation of our
final checkpoints with the same DNA projection (plan §0.9 step 7 schedules it once, after the unified rebuild) — a user decision.

---

## 2026-10-20 [plan] Future task recorded: once the axis set is fixed, regenerate every caption field with ONE prompt version and rebuild the caches in one pass

User decision 2026-10-20. Written into the plan (`/home/yschoi/.claude/plans/hidden-tinkering-pine.md` §0.9): today's caches splice fields from
different prompt versions (S2 v3 global / primary / activity; v5d condition and scene for Flickr / NUS; v5p list for COCO) and the v3 activity
definition still refers to a secondary object that Flickr / NUS no longer have. Steps after the axes are final: one prompt version → 500-image pilot
with pre-registered gates (addendum O gates + cross-axis noun overlap) → full generation → caches with refitted leakage-free whitening and PC1–PC5 →
scorer tables in the same version → final cells (K64apG0, matched OFF reused after a bit-identity check, permutation; two lengths × 3 seeds) → on the
user's decision, one official-test evaluation against the 30-bit DNA baselines. Not started.

---

## 2026-10-20 [analysis, no training] Activity / relation axis: half of its captions carry no action (static "stands beside X"), the verbs that exist follow the primary object, and the phrase embedding is dominated by the other object it names

**Status:** 🟡 analysis (user request 2026-10-20). Script `stagePD/diag7/activity_axis_diag.py` (outputs `activity_{nus,flickr,coco}.json`), on the
S2 v3 `C_activity_or_relation` field that every slot-3 cache uses (prompt: "what the primary thing is doing, or how it relates to the secondary
thing, verb phrase of 2 to 6 words"), A3 validation rows (NUS 1,050 / Flickr 500 / COCO 1,000), the scorer's verb rule.

| measure | NUS | Flickr | COCO |
|---|---|---|---|
| rows with a relation preposition | .87 | .82 | .81 |
| first word "standing / stands" | .28 | .15 | .10 |
| rows with ≥ 1 verb element (scorer rule) | .47 | .51 | .61 |
| rows with no pair-defining element | .53 | .49 | .39 |
| activity phrase names the secondary object's head noun / the primary's | .35 / .04 | .38 / .05 | .40 / .06 |
| same-image CLIP cosine activity~secondary / ~primary / ~scene | .78 / .72 / .70 | .77 / .71 / .70 | .76 / .71 / .68 |
| NMI(activity element, primary head noun) | .45 | .49 | .43 |
| activity element predicted from the primary noun / from the overall top element | .16 / .04 | .15 / .05 | .18 / .05 |
| self-consistency (pilot 500, element Jaccard): activity / primary / secondary | .78 / .80 / .69 | .77 / .83 / .71 | .79 / .86 / .75 |
| image probe AUC (15 elements): activity / primary / scene | .93 / .96 / .94 | .83 / .96 / .90 | .93 / .97 / .94 |

Top phrases: NUS "stands beside the water", "moored beside the dock", "reflected in still water", "standing beside the rock"; Flickr "smiling at camera",
"resting on the surface"; COCO "sit beside the sink", "riding wave", "swinging racket to hit ball". Top elements: parked, resting, walking, floating,
"building" (a noun caught by the -ing rule), flying (NUS); holding, resting, walking (Flickr); holding, walking, riding, eating (COCO). The scorer's
stop list removes standing / sitting / lying / placed / positioned and the prepositions by design; participles such as moored, reflected,
mounted, arranged are not elements. Trained results for reference: NUS activity R +.20 / +.14 (N9 / N14; one seed < 0), its sharing lands in slot 1
as much as slot 3 (matrix slot 1 +.36, slot 3 +.20); COCO R −.03 / +.06.

**Hypotheses (not tested).** H-A1 *no action to describe*: NUS / Flickr are mostly scenery and objects; the VLM fills the field with a static
placement, so half of the images have no action element and add nothing to the axis. H-A2 *the verb follows the object*: where a verb exists it is
largely fixed by the primary category (car → parked, boat → moored / floating, bird → flying; NMI .43–.49), so the content is image-predictable
(AUC .83–.93) but not distinct from slot 1 — the same failure type as the COCO list axis (modality-general, not distinct). H-A3 *the relation
object dominates the text*: 81–87 % of phrases are relations and 35–40 % name the secondary object; in CLIP text space the activity phrase sits
closest to the secondary phrase, so the slot-3 anchor mostly encodes "the other object" — on NUS / Flickr an object no slot represents any more,
chosen by the VLM (the secondary-object problem re-enters through slot 3); relation words themselves are near chance inside frozen CLIP. H-A4
*measurement*: the verb rule sees only dynamic verbs, so static poses, participles and relations that slot 3 may encode are invisible to A3.
Ruled out as the main cause: VLM inconsistency (activity self-consistency .77–.79 ≥ secondary .69–.75). Discriminating checks (proposed): A3 of slot 3
with the activity phrase's nouns as elements (H-A3); A3 on the rows with a dynamic verb and with an extended rule (H-A1 / H-A4); a pilot of an
action-only prompt ("what the primary thing is doing; no other object; 'still' when nothing happens") with the O gates.

---

## 2026-10-20 [analysis, no training] NUS retrieval against other baselines: on the same validation split the condition-axis model is in the baselines' band (below at the registered lengths, level at epoch 4); no comparable official-test number exists for our model

**Status:** 🟡 analysis (user request 2026-10-20). Sources: `docs/baseline_val_select/{cibhash,cimon,mls3rduh}_nuswide.json` (validation-protocol
records: split ratio .1, seed 42, multi-label random, 1,050 queries / 9,450 database = our split; 36-bit raw codes, one seed, 60 epochs, the earlier
CLIP cache) and `docs/baseline_p0_matrix_seeds42-43-44_author_fixed_30b.md` (paper protocol: official test, 30 bits = 15 bases with the common DNA
projection, three seeds, author horizon). Our numbers: last-epoch validation mAP@R from `log.csv`.

| model (NUS-WIDE, validation split) | bits | seeds | val mAP@R |
|---|---|---|---|
| CIBHash (best epoch 4; .701 at epoch 59) | 36 raw | 1 | .713 |
| CIMON (best epoch 59) | 36 raw | 1 | .721 |
| MLS³RDUH (best epoch 59) | 36 raw | 1 | .724 |
| approved anchor recipe B0 (N4, 2026-10-07) | 30 DNA | 3 | .7255 ± .0034 |
| K64apG0 + secondary axis (N9 / N14) | 30 DNA | 3 | .712 / .708 |
| **K64apG0 + condition axis** (N9 / N14) | 30 DNA | 3 | **.706 / .701** (e004 of the same runs .720 / .716) |
| matched text-OFF (N9 / N14) | 30 DNA | 3 | .660 / .635 |

Official test, paper table (30 bits DNA, 3 seeds): OH .805, CroVCA .800, CIMON .798, SDC .769, MLS³RDUH .759, CIBHash .745, GreedyHash .650, HHCH
.384 (Bi-half missing). Our text-path models have no official-test evaluation (the protocol reserves the official test for final runs).

**Reading.** On the same split the condition-axis model sits .007–.023 below the three baselines' best validation values at the registered lengths
and level with them at epoch 4, with fewer bits and the DNA constraint (both in the baselines' favour; their validation numbers are single-seed).
The anchor recipe B0 is the highest. The strongest official-test baselines (OH, CroVCA) have no validation-protocol record, so the comparison that
matters for the paper needs either an official-test evaluation of our final checkpoints with the DNA projection (a protocol decision for the user)
or 30-bit validation-protocol runs of OH / CroVCA. No test was run.

---

## 2026-10-20 [analysis, no training] COCO axes proposal {primary object identity / object colour-texture / relation to surrounding objects / place-background}: two of the four are the strongest axes we have; the colour-texture and relation axes have the weakest evidence on COCO

**Status:** 🟡 analysis (user question 2026-10-20). No new computation; sources are earlier entries (S0 D9 probe ceilings 2026-10-09, axis
candidates 2026-10-19, relation-axis check 2026-10-19, the activity diagnosis above, addendum P COCO).

- **Primary object / place-background:** COCO primary R +.46, scene +.30 (addendum P), permutation FOLLOWS — keep.
- **Colour / texture of the object:** COCO had this axis in the V5b captions: probe ceiling R .066 (lowest of every axis and dataset; T .18) and
  trained codon R .067 (S0 D9); the caption colour of the primary object is the least image-predictable detail measured (balanced accuracy .08 /
  .12, 2026-10-19); COCO labels contain no colour or material word (no retrieval relevance; the 2026-10-09 decision dropped a colour axis for this
  reason); colour phrases cluster by colour in CLIP text space (desired for a colour axis, but most COCO objects have no distinctive colour and the
  words are generic — white, black). In cross-modal terms it is distinct but carries little image-predictable content in frozen CLIP for COCO.
  NUS (.45) / Flickr (.27) colour probes were high because their colour captions described sky and surfaces — now the condition / scene axes.
- **Relation to surrounding objects:** this is the current activity / relation axis; relation words are near chance inside frozen CLIP; relation
  phrases are dominated by the named other object (the activity analysis above, cosine with the secondary phrase .76); its predictability was the
  lowest of the 2026-10-19 candidates (.14–.25) — a relation axis would re-create the "which other object" problem.
- **Reading.** The proposal keeps COCO's two working axes and adds the two weakest. If tried, colour / texture should first pass the addendum-O gates
  in a 500-image pilot (self-consistency, probe AUC vs the list axis, distinctness from primary / scene); the relation axis needs a form without
  the other object (e.g. action-only) to test H-A3 above.

---

## 2026-10-20 [reference] Summary of the survey's cross-modal transfer section (Fan et al., "Inter-modal Interactions in Multimodal Learning: A Comprehensive Survey", ACM Computing Surveys 37(4), Article 111, 2025; `papers/ACM_Computing_Surveys.pdf`, §5, with §4.3, §6.2, §7)

**Status:** 📚 reference (user request 2026-10-20). Read in full; the methods below are summarised as the survey describes them (original papers not
re-read). Our mapping onto it is the 2026-10-20 "[analysis, literature]" entry.

- **Definition (§5.1).** Cross-modal transfer is a training protocol that moves knowledge from one modality to another so that the model infers
  with a single modality at test time; useful when compute is limited or a sensor is missing. Knowledge is passed through soft labels (logits)
  or feature maps of the other modality during training. The survey frames every multimodal paradigm by two interaction types: **cooperation**
  (inheriting useful complementary information) and **competition** (one modality's information interferes with or blocks the other's).
- **Protocols (Fig. 8).** (a) *Multimodal input transfer* — paired inputs in training: (a1) *unidirectional* (the teacher network is fixed;
  classic KD; "capable modality inheriting": Gupta et al. CVPR 2016 "Cross Modal Distillation for Supervision Transfer", MKE ICCV 2021, Zhao et
  al. CVPR 2020; "large model assisted transfer": TSFT ICCV 2023 regularises a vision model with a fixed text encoder, GPT4Image WWW 2025 feeds
  MLLM-generated descriptive texts to a frozen text encoder); (a2) *bidirectional* (the teacher is also updated — "teacher refinement":
  SUMMIT ICCV 2023, X-Trans2Cap CVPR 2022, C2KD CVPR 2024, Ahmed et al. ECCV 2022). (b) *Unimodal input transfer* — only one modality has data:
  (b1) *aligned transfer* through pre-trained aligned embeddings such as CLIP (text-only captioning: MAGIC, CapDec, DeCap ICLR 2023, MacCap AAAI
  2024; PromptStyler / DPStyler; ImageBind CVPR 2023 and LLM extensions); (b2) *unaligned transfer* without aligned pre-training (alternating
  unimodal adaptation MLA CVPR 2024; Multimodal Pathway CVPR 2024). Table 4 groups cooperation methods as capable modality / large-model assist /
  teacher refinement / aligned embeddings / alternative interaction.
- **Competition (§5.3).** Transfer can fail because of modality heterogeneity — *modality competition* or *modality-specific decisive features*.
  The Modality Focusing Hypothesis (Xue et al. ICLR 2023) uses a modality Venn diagram: *modality-general* decisive features determine whether
  transfer works; *modality-specific* decisive features cause competition. C2KD (Huo et al. CVPR 2024) traces it at the logit level to modality
  imbalance and soft-label misalignment; Liu et al. 2024 (frequency-decoupled KD) find that low-frequency components carry more modality-general
  information. Remedies = *selective inherit*: MMANet CVPR 2023 (margin-aware distillation + modality-aware regularisation for weak modalities),
  inherit low frequencies (Liu et al.), refine the teacher signal with an information bottleneck to keep the modality-general part (Jo et al. 2025).
- **Applications (§5.4).** Medical "incomplete multimodal learning" (missing modalities at inference; mmFormer, MMANet) and autonomous driving
  (LiDAR → camera BEV distillation: DistillBEV ICCV 2023, BEV-LGKD, UniDistill CVPR 2023, SimDistill AAAI 2024, U2MKD) — the general rule: transfer
  the modality-general information and suppress the modality-specific part.
- **Related sections.** §4.3 cross-modal matching competition: *modality preference* (text–text similarity exceeds text–image, captions dominate)
  and *semantic imbalance* (one modality much richer than the other); remedies decorrelation and disentanglement. §6.2 *modality gap narrowing*
  in CLIP space (Liang et al. NeurIPS 2022; CapDec noise injection, DeCap memory projection, C3 mean subtraction). §7 lessons: inter-modal
  interactions are poorly understood (no causal account of cooperation vs competition); **no task-agnostic metric quantifies cooperation /
  competition or links it to performance, notably for cross-modal transfer** (§7.2); unpaired data; MLLM language dominance and hallucination (§7.4).

**Recorded only (user 2026-10-20 "우선 기록만 해둬").** The levers listed in the "[analysis, literature]" entry are deferred, not scheduled:
consensus captions (keep caption elements stable across VLM samplings), selective inherit of the image-predictable part of the teacher plan /
anchors, gradient modulation between the visual contrastive and the text terms, teacher refinement, and reporting the transfer ratio (deployed /
teacher specificity) with the probe ceiling. The NUS retrieval-cost decision (−.006 / −.008 vs the secondary-axis model) waits for the baseline
comparison requested the same day.

---

## 2026-10-20 [9 cells, MS-COCO] Stage PD addendum P: with the **list of the other things** in slot 2, COCO P-TXT passes at both lengths for the first time, but the list axis itself is not slot-specific (P3 fails, its sharing splits between slot 2 and the scene slot; the label gain is spread over all slots)

**Status:** ✅ result (MS-COCO). Same procedure as the NUS entry: addendum P (before any cell); cache `mscoco_clip_tokens_s1_s2list` (slot 2 = v5p
C_other_things, slots 0 / 1 / 3 / 4 = v3; PC1–PC5 pass); `cmds_p_coco/` = the addenda K / L / N COCO K64apG0 commands with cache paths and tag
changed (N44, N39, K64apG0P N44; seeds 42–44); matched OFF = addendum L OFF N44 (text-OFF on s2list bit-identical to `td1_coco_S2cK64G0OFF_N44_s42`,
epochs 0–1; N39 against its e039 as in L). List-mode scorers checked on the 5-epoch smoke (1,000 / 1,000 rows with list elements, matrix diagonal
= A3 R). `post_pd_p.sh coco`: gstrat 129 / 129, permuted matrices 27 / 27, decoding 12 / 12, pin amend8 unchanged. `SUMMARY_P_COCO.md`. n = 3, no test.

| reading (codon, deployed student codes; T .18) | N44 (seeds 42 / 43 / 44) | N39 |
|---|---|---|
| P1 P-A3 (S4 [CI]; axes R > 0) | +.17 [.11, .21] 2; +.21 4; +.24 4 → **fail** (s42) | +.24 3; +.21 3; +.25 4 → **pass** |
| P2 P-TXT Δ S_obj (mean R of primary + list) | +.191 / +.286 / +.315 → **pass** (codeword +.22 / +.27 / +.37) | +.211 / +.190 / +.420 → **pass** |
| P3 list R text / OFF | −.10 / +.24 / +.10 vs −.02 / −.06 / −.03 → **fail** | −.11 / +.16 / +.28 vs −.06 / −.05 / −.07 → **fail** |
| P4 slot-2 nMI, mean over 80 categories, text / OFF | .261 / .267 / .263 vs .178 / .187 / .174 → **pass** | .253 / .266 / .259 vs .185 / .172 / .175 → **pass** |
| P5 permutation (N44) | primary **FOLLOWS** (R[slot 4, primary] +.57 / +.35 / +.82 vs R[slot 1, primary] −.29 / −.39 / −.30); list does **not** move (R[slot 1, list] −.02 / +.15 / +.05 vs R[slot 2, list] +.05 / +.02 / −.19) | — |
| val mAP@R text / OFF / old S2c | .621 / .515 / .625; .602 / .520 / .606; .622 / .517 / .608 | .628 / .523 / .616; .601 / .515 / .622; .616 / .518 / .622 |
| unique code ratio text / OFF | .41–.42 / .21–.22 | .41–.43 / .20–.21 |

Per-axis R (means N44 / N39): primary +.46 / +.46, list +.08 / +.11, activity −.03 / +.06, scene +.32 / +.30. Matrix (codon, N44 mean): slot 1
+.46 −.20 +.08 −.30; slot 2 −.13 **+.08** −.00 +.02; slot 3 ≈ 0 on every axis; slot 4 −.33 **+.17** −.05 **+.32** — the list sharing lands in the scene
slot as much as in slot 2 (as the 2026-10-19 GT-second-object analysis showed). Label nMI per local slot (mean over 80 categories): text .29 / .26 /
.26 / .25 vs OFF .19 / .18 / .18 / .19 (slots 1–4) — the gain is spread over all slots, unlike NUS where sky / clouds / sunset rise only in slot 2
(sunset slot 2 .35–.37 vs .17–.23 elsewhere). Decoding (own slot text / OFF, 3/3 text > OFF on every axis): primary .63 / .54, list .49 / .45 (own-slot
advantage +.010 / +.016 vs −.005), activity .47 / .41, scene .58 / .46. Epoch curves (N44): mAP@R peaks at e019 (.629), S4 plateaus from e019
(+.21), list R peaks at e024–e029 (+.13) and is unstable after (−.005 at e034, +.08 at e044); slot cosine .94 → .70 (OFF ≥ .94). Retrieval vs the
secondary-axis model: N44 mean +.002, N39 mean −.005 (both inside ±.02 per seed); +.08..+.11 over OFF.

**Reading.** The list rule removed the "which object" choice and its content is visible (pilot GT recall .46, precision .91), so text now raises
object information in the deployed codes (P4 as registered) and COCO P-TXT meets the stability rule (both lengths, 3/3; before 2/3 at N44 and 1/3
at N39) — mostly through the primary-object R. But slot specificity needs content the other axes do not carry: on COCO the other objects are also
scene evidence ("kitchen with table") and object information is what every slot already holds, so the list sharing splits between slot 2 and the
scene slot and the label gain is spread over all slots. In cross-modal-transfer terms the list content is modality-general but not distinct
(pilot: shared elements with the scene .21–.29, with the primary .18), whereas the NUS condition axis is both. COCO claim scope stays primary
object + scene (P-A3 at N39, P-TXT at both lengths, permutation FOLLOWS); slot 2 is reported only. Activity remains weakest on both datasets.

---

## 2026-10-20 [analysis, literature] The text-path problems read as cross-modal transfer (Fan et al., "Inter-modal Interactions in Multimodal Learning: A Comprehensive Survey", ACM CSUR 37(4) 111, 2025)

**Status:** 🟡 analysis (user request 2026-10-20; source `papers/ACM_Computing_Surveys.pdf`, §5 cross-modal transfer, §4.3, §6.2, §7). No run.

**Placement.** Our model is the survey's *multimodal-input cross-modal transfer* (Fig. 8a): image + caption in training, image only at test. The
teacher side is *large-model assisted* (§5.2: a multimodal LLM writes descriptive text that a frozen text encoder embeds — the GPT4Image pattern:
Qwen3-VL captions → frozen CLIP text tower → per-slot adapters → caption-routed codes); the transfer is unidirectional KD into the image-only
path (the PD student imitates the caption-routed plan and anchors; text_code_kl / text_hash_ntxent at the code level), inside CLIP's aligned
space (the *aligned transfer* family, Fig. 9).

| survey mechanism | our evidence | status |
|---|---|---|
| Modality-general vs modality-specific decisive features (MFH, Xue et al. ICLR 2023; C2KD, Huo et al. CVPR 2024): only the general part transfers; the specific part competes | secondary object = the VLM's choice: teacher has it (codeword R +.20..+.36, slot-2 router mass 1.72), caption-free student ≈ 0; image-predictable axes keep 56–64 % (probe .74 / .54 vs .30); condition axis (self-consistency .82–.86, AUC .84–.87) transfers on NUS (R +.31..+.60, P1–P5 pass) | explains the secondary failure and the condition success; the general / specific split was measured before training (probe, self-consistency) |
| No transfer mechanism to the inference-time network | D4: caption-routed codes S .14–.24, deployed ≈ 0 (the deployed routing token saw no loss) | fixed by the student router (supervision transfer at an intermediate representation, Gupta et al. CVPR 2016) |
| Modality gap (Liang et al. NeurIPS 2022; gap narrowing CapDec / DeCap / C3, §6.2) | caption mean as deployment query: mAP −.021, unique −.154 (v184); raw image–caption cosine .25–.33 | handled by partial whitening + axis centring (C3-like mean removal) and by a student that learns image-side anchors instead of consuming text vectors |
| Modality competition (Huang et al. ICML 2022; OGM-GE, PMR, G-Blend, §3.3) | per-slot visual instance contrast = 54 % of the gradient, slots ≈ the whole image (slot cos .96 OFF); global-gate shortcut (logit 4.60 → 6.76); retrieval cost of text specificity −.006 / −.008 (NUS) | gate removed (G0); visual-vs-text balance never modulated |
| Semantic imbalance / language prior of the MLLM teacher (§4.3, §7.4) | short axis phrases vs rich images; default phrases ("bright daylight" with the sky visible, sky named in .46–.47 of sky-labelled images before the revision); banned tone word kept (16 / 500); axis captions mutually similar (cos .58–.62) | prompt revision fixed the first; the rest is open |
| Shared space lacks the information (aligned transfer assumes it) | relation words at chance inside frozen CLIP; activity axis weakest (R +.14..+.20, one seed < 0) | open; encoder-level |

**Open levers suggested by the survey (none run).** (1) *Selective inherit* (MMANet; frequency-decoupled KD, Liu et al. 2024; IB refinement of the
teacher signal, Jo et al. 2025): distill only the image-predictable part of the teacher plan / anchors (e.g. weight the plan-KL per image by
teacher–student agreement, or regress the anchors on image features first). (2) Data-level selection of modality-general content: keep only
caption elements stable across VLM samplings (consensus captions; the pilot's self-consistency is the measure). (3) Gradient modulation between
the visual contrastive and the text terms (OGM-GE / PMR style) for the retrieval cost. (4) Teacher refinement (bidirectional KD, C2KD / SUMMIT): let
the caption-routed plan move toward student-reachable plans — risks diluting the text effect. (5) Report the transfer ratio (deployed / teacher
specificity) next to the probe ceiling as the cross-modal transfer quantification the survey (§7.2) says is missing.

---

## 2026-10-20 [9 cells, NUS-WIDE] Stage PD addendum P: with the sky / weather / time / light **condition** axis in slot 2, K64apG0 passes every pre-registered reading at both lengths — the condition slot carries sky / clouds / sunset above text-OFF for the first time, and moves with the caption under the axis permutation

**Status:** ✅ result (NUS-WIDE; COCO list axis pending). Pre-registration `stagePD/PREREGISTRATION.md` addendum P (before any cell). Cache
`nuswide_clip_tokens_s1_s2cond` (slot 2 = v5d condition, slot 4 = v5d scene, slots 0 / 1 / 3 = v3). Cells `cmds_p/` = the addenda L / M / N NUS
K64apG0 commands with only the cache paths and tag changed: K64apG0 N9 and N14, K64apG0P N9 (`--text_slot_permutation 1,2,3,0`), seeds 42–44;
matched text-OFF = the addenda L / M OFF cells (text-OFF on s2cond bit-identical to `td1_nus_S2cK64G0OFF_N9_s42`, epochs 0–1), re-scored with the
new axis. Scoring `post_pd_p.sh nus` (counts: gstrat 45 / 45, permuted matrices 6 / 6, decoding 12 / 12; source pin amend8 unchanged); scorer
changes checked first (`pc_p.sh`: default modes reproduce the stored L / N gstrat, matrix and decoding outputs exactly, label nMI within 1e-4 of
diag5; the condition modes read C_condition). Reducer `summarize_pd_p.py` → `SUMMARY_P_NUS.md`. n = 3, no test.

| reading (codon level, deployed student codes) | N9 (seeds 42 / 43 / 44) | N14 |
|---|---|---|
| P1 P-A3: S4 [CI], axes with R > 0 | +.49 [.43, .57] 4; +.47 [.42, .55] 4; +.43 [.37, .50] 3 → **pass** | +.40 3; +.42 4; +.41 4 → **pass** |
| P2 P-TXT: Δ S_obj (primary R) text − OFF, T .15 | +.84 / +.82 / +.56 → **pass** (codeword +.47 / +.83 / +.69) | +.57 / +.40 / +.56 → **pass** |
| P3 condition R text / OFF | +.39 / +.31 / +.60 vs +.02 / −.01 / −.00 → **pass** | +.51 / +.51 / +.46 vs −.09 / −.01 / −.08 → **pass** |
| P4 label nMI of the slot-2 codon text / OFF (3/3 each) | sky .305 / .222, clouds .290 / .215, sunset .366 / .201 → **pass** | sky .303 / .202, clouds .274 / .194, sunset .348 / .219 → **pass** |
| P5 permutation (N9) | R[slot 4, primary] +.64 / +.90 / +.80 vs R[slot 1, primary] −.84 / −.83 / −.88 → **FOLLOWS**; R[slot 1, condition] +.47 / +.67 / +.64 vs R[slot 2, condition] −.14 / −.26 / −.21 → **moves** | — |
| val mAP@R text / OFF / old S2c (secondary axis) | .706 / .662 / .709; .709 / .665 / .714; .703 / .652 / .714 | .701 / .632 / .708; .706 / .638 / .709; .696 / .635 / .708 |
| unique code ratio text / OFF | .525 / .357; .539 / .356; .539 / .351 | .555 / .328; .546 / .319; .543 / .315 |

Per-axis R (N9 / N14 means): primary +.72 / +.59, condition +.43 / +.49, activity +.20 / +.14 (s44 N9 −.10, s42 N14 −.01), scene +.52 / +.41. Slot × axis
matrix (codon, mean; rows slots 1–4, columns primary / condition / activity / scene): N9 slot 1 +.72 −.24 +.36 −.16, slot 2 −.64 **+.43** −.72 −.45,
slot 3 −.08 −.20 +.20 −.03, slot 4 −.25 −.07 −.04 **+.52**; OFF all within ±.16. Codon → word decoding (concept mAP, own slot text / OFF, 3/3 text >
OFF on every axis at both lengths): condition .712 / .641 (N9), .723 / .638 (N14), own-slot advantage +.066 / +.072 vs −.006; primary .467 / .410,
scene .484 / .417, activity .427 / .417. Epoch curves (N14 means): mAP@R .716 → .712 → .701 (e004 → e009 → e014), codon S4 +.38 → +.41 → +.41,
R(condition) +.41 → +.51 → +.49; slot-token cosine .66 → .59 (OFF .97 → .96). Codebook-mean sibling (no student) stays near zero (S4 −.18 to +.07).

**Reading.** On NUS-WIDE the replacement does what the 2026-10-19 analysis predicted: a slot-2 axis that the image determines is learned by the
caption-free student — the condition R (+.31 to +.60) is at the scene axis's level, whereas the old secondary-object axis was ≈ 0 in deployment —
and slot 2 now carries the label concepts sky / clouds / sunset above text-OFF on 3 / 3 seeds at both lengths (before: at the OFF level in every
slot). The axis permutation moves both the primary-object role and the condition role with the caption, so the slot roles come from the text. The
primary-object P-TXT margin is larger than with the secondary axis (N9 +.56..+.84 vs +.38..+.53 before); part of this is that slot 2 no longer
holds object information (R[slot 2, primary] −.64), which lowers the other-slot lift in the primary-axis ratio. Costs: val mAP@R −.003 to −.013 per
seed vs the secondary-axis model (N9 mean −.006, N14 −.008, at the plan's −.008 user-judgement boundary); still +.04 / +.07 over OFF. The activity
axis stays the weakest (its sharing sits in slot 1 as much as in slot 3).

---

## 2026-10-20 [captions, no training] Slot-2 axis pilots (addendum O + amendment O-1): the sky / weather / time / light **condition** axis passes all five gates on NUS-WIDE after one prompt revision; Flickr25K passes four, and G3 fails only through the pre-registered scene rule; for COCO a **list of the other things** beats the single secondary object

**Status:** 🟡 captions only (user decision 2026-10-20: Flickr25K / NUS-WIDE slot 2 = condition axis; per-dataset axes; COCO axis open). Pre-registration
`stagePD/PREREGISTRATION.md` addendum O (before generation) and amendment O-1 (before the revision). Tool `tools/qwen3_s2_axes.py` (+ v5c / v5o / v5d /
v5p, `--sample_seed`), prompts `stageS2/prompt_s2_v5{c,o,d,p}.txt`, evaluation `stagePD/diag6/pilot_slot2_eval.py` (outputs `eval_*.json` round 0,
`eval1_*.json` round 1). 500 pilot training images per dataset (seed 20261009), Qwen3-VL-8B greedy + one sampled rerun; baselines = the S2 v3 captions of the
same images (greedy file + a sampled rerun). Labels evaluation-only. n = 500, no test.

**Round 0 (v5c: condition replaces the secondary object; scene without sky / weather / time / light).** Flickr G2 fail (top phrase "indoor artificial
light" .306), G3 fail; NUS G2 fail ("bright daylight" .356), G3 fail; G1 / G4 / G5 pass. G3 failed because the scene rule chose option A (v5c scene
condition-regex hits .062 / .052 > .05, mostly the tone word "dark"), and against the v3 scene the condition shares an element on .134 / .140 > .10.
The condition said "bright daylight" while the sky was visible: sky-labelled images named the sky in .46 / .47.

**Round 1 (v5d: describe the sky whenever any is visible; light source only without sky; no mist / brightness words in the scene).**

| field (n = 500) | top phrase | distinct elements | eff. rank | self-consistency (Jaccard) | image AUC |
|---|---|---|---|---|---|
| Flickr v3 secondary / v3 scene | .014 / .010 | 409 / 294 | 284 / 243 | .710 / .686 | .767 / .816 |
| Flickr condition r0 → r1 | .306 → .112 | 38 → 102 | 34 → 83 | .917 → .815 | .866 → .842 |
| Flickr v5d scene | .014 | 302 | 248 | .668 | .800 |
| NUS v3 secondary / v3 scene | .022 / .010 | 305 / 221 | 257 / 218 | .688 / .690 | .769 / .889 |
| NUS condition r0 → r1 | .356 → .170 | 68 → 85 | 53 → 66 | .854 → .864 | .866 → .873 |
| NUS v5d scene | .022 | 233 | 227 | .648 | .868 |

Gates round 1: **NUS all pass** (G1 0 failures, 4 words; G2 .170 / 85; scene option **B** — head kept .552, Jaccard .648 ≥ .640, regex hits .038; G3
cosine .667 ≤ .740, shared .050 ≤ .10; G4 .864 vs .688; G5 .873 vs .769). **Flickr** G1 / G2 (.112 / 102) / G4 (.815 vs .710) / G5 (.842 vs .767) pass, **G3
fails**: option A by regex hits .052 > .05 (26 of 500 scene phrases: "dark" 16 — the VLM kept the banned tone word —, "sky" 8 of which "skyline" 2,
"lights" 1); against the v3 scene the shared-element share is .192. Under option B the condition would pass G3 (cosine .684, shared .082).
Label coverage / precision of the round-1 condition field (any v3 local field): Flickr sky .88 / .87 (.28 / .94), clouds .79 / .64 (.23 / .78), sunset
.63 / .97 (.18 / 1.00), night .73 / .58 (.50 / .47); NUS sky .94 / .67 (.27 / .82), clouds .60 / .60 (.17 / .83), sunset .91 / .53 (.25 / .55). Top
round-1 phrases: Flickr "indoor lamp light" 56, "daylight in shade" 34, "overcast sky" 32; NUS "clear sky in daytime" 85, "overcast sky" 68, "partly
cloudy sky" 33. The v5d scene keeps the v3 scene's head noun on .50 / .55 (same-image cosine .86) and is slightly less self-consistent (−.02 / −.04).

**COCO (no gate).** v5c condition: top .362, 31 elements, eff. rank 20 (few states, as predicted; COCO labels carry none of it). v5o people: "no people"
.518, eff. rank 17. List of the other things (v5o → v5p without surfaces): recall of the non-primary GT categories .391 → **.456** (v3 secondary .168),
precision .938 → .914 (.956), Jaccard .796 → .790 (.746), AUC .859 → .838 (.795), elements shared with the scene .466 → .206 (v5p scene) / .290 (v3
scene), with the primary .168 → .182.

**Reading.** The condition axis is what the 2026-10-19 analysis predicted: determined by the image (self-consistency .82–.86 vs .69–.71 for the secondary
object; AUC .84–.87 vs .77), and it names the label concepts sky / clouds / sunset / night 2–5× more often than any current caption. Its weak points are
the expected ones — few states (eff. rank 66–83 vs 220–280) and precision .53–.67 on NUS sky / clouds / sunset (NUS tags are incomplete). The
remaining Flickr failure is the pre-registered scene rule, decided by tone words the VLM kept despite the ban; whether Flickr uses the v5d scene
(option B) is a user decision. For COCO the list rule removes the "which object" choice: 2.7× the GT recall of the single secondary object at
similar precision, with modestly higher self-consistency and AUC.

**Follow-up (same day, preparation only).** Full v5d generation done (NUS 10,500 / Flickr 6,500 rows; 14 / 2 rows left with a parse problem →
has_text false). NUS caption file = v3 global / primary / activity + v5d condition + v5d scene (option B) (`diag6/merge_slot2_captions.py`); cache
`nuswide_clip_tokens_s1_s2cond` built with `build_s2cap_cache.py --fields …C_condition…` (positive controls PC1–PC5 pass; has_text 10,485; slots
0 / 1 / 3 equal the s2cap cache up to float16 encoder noise, min cosine 1.000000). Smokes (seed 42): text-OFF on the new cache is bit-identical
to `td1_nus_S2cK64G0OFF_N9_s42` (epochs 0–1, 17 / 17 train columns), so the matched-OFF cells of addenda L / M are reused; text-ON 5-epoch smoke
fills the eval columns and writes `epoch_ckpt/e004` (one seed, epoch 4: val mAP@R .7207 vs .7121 for the old K64apG0, unique .512 vs .479 —
a smoke, not a result). Cell commands `stagePD/cmds_p/` (K64apG0 N9 / N14, axis-permutation N9; 3 seeds) wait for the user's go and addendum P.

---

## 2026-10-19 [analysis, no training] Is a "sky / weather / time / lighting" axis the background axis we removed before? History check

**Status:** 🟡 analysis (user question 2026-10-19). Sources: PROJECT_LOG 2026-08-10 (6 → 5 slots) and its slot-health / caption-dimensionality
entries; MODI 2026-10-09 (Stage S2-0) and 2026-10-10 (Stage S2); new: effective rank of the S2 caption axes (training rows, centred CLIP text
features).

- **What was removed.** 2026-08-10 dropped the sixth slot, `scene_type` (V4 captions), to reach 30 bits: deleting it improved held-out label
  decoding on 4/4 datasets and retrieval on COCO (+.0081) and CIFAR (+.0058) but cost Flickr −.0139 and NUS −.0025 (the datasets whose labels
  are scene/stuff). Recorded weaknesses of that slot: the lowest caption dimensionality (eff. rank 58.5 of 512), starvation on CIFAR (45 % of
  images with zero routed patches; codon then copied from the global codeword at gate .99), and a label-decoding metric later shown invalid on
  single-label data.
- **What came back.** S2-0 (2026-10-09) put the old scene captions — lighting/time words in 52–66 % of rows — into slot 4: scene specificity
  passed on Flickr only, NUS retrieval −.012. S2 (2026-10-10) redefined slot 4 as the place type (time/weather allowed only as a modifier) and
  that axis now works (deployed R +.30, permutation FOLLOWS, decoding above OFF). The current S2 scene axis is still the lowest-dimensional
  (eff. rank 77 / 71 / 91 vs 107–167 for the other axes on COCO / NUS / Flickr), so low dimensionality alone is not fatal.
- **Reading.** The proposed axis is not the removed one, but it is the condition half of what the old scene captions mixed in, and three recorded
  failure causes apply to it: very few distinct states (lower dimensionality than the scene axis), many "not applicable" images (indoor, COCO) —
  the starved-slot pattern — and competition with the restored scene slot for the same background patches (the S2-0 pattern of an axis
  overlapping its neighbour). In its favour: the background slot's removal cost retrieval exactly on Flickr and NUS, whose labels carry these
  concepts. A pilot would need explicit gates for state count / dimensionality, not-applicable share, caption overlap with the scene axis, and
  (after training) slot-2 vs slot-4 routing overlap. The safest alternative is the 2026-10-09 decision: conditions as modifiers in the scene
  phrase, slot 2 kept and excluded from the claim.

---

## 2026-10-19 [analysis, no training] A "relation of the main object to its surroundings" axis instead of the secondary object: it would duplicate the existing activity/relation axis and is the least image-predictable content measured

**Status:** 🟡 analysis (user question 2026-10-19). From the existing S2 activity/relation captions (no new captions): 82 % (COCO) / 85 % (NUS)
already contain a relation word (next to / beside 2,194 / 3,103, on 1,923 / 1,352, with, in, at, holding, above, riding …); the related
surrounding object equals the secondary-object head noun in 40 % / 41 % of them and the scene head in 10 % / 16 %. Image predictability (logistic
probe from frozen-CLIP global features, chance-normalised): relation type .23 / .17, related object .25 / .19, relation + object .18 / .14 — below
the secondary object (.30 / .18) and far below the primary object (.74 / .59) and scene (.54 / .45). Earlier evidence agrees: relation foils are at
chance in frozen CLIP (2026-09-15), and the activity/relation axis is the weakest transferred axis (deployed decoding diagonal barely above the
other slots; permutation R +.13 / +.25). Reading: the proposed axis is mostly what slot 3 already encodes, and the part it would add (which
surrounding object) carries the same choice ambiguity that sank the secondary axis. A constrained variant ("what the main object stands on or is
in" — support surface) is determinate but overlaps the scene/material content of slot 4. Descriptive, no test.

---

## 2026-10-19 [analysis, no training] Dataset label taxonomy and a replacement concept for the secondary-object axis: "sky / weather / time of day / lighting" is frequent in the NUS-WIDE and Flickr25K labels, highly image-predictable, almost never mentioned by the current captions and not carried by any code slot beyond the text-free level; COCO's labels are objects only

**Status:** 🟡 analysis (user request 2026-10-19). Script `stagePD/diag5/label_concepts.py` (labels from `setting1/train.txt`, used for analysis
only, never as a training input). Taxonomy (assigned by hand): OBJECT, PERSON_ATTR, STUFF, PLACE, TIME_LIGHT, PHOTO.

| dataset | label types (share of training images with ≥ 1 label of the type) |
|---|---|
| MS-COCO (80) | OBJECT 1.00 (person .55, chair .11, car .10, dining table .10, cup .08 …) |
| NUS-WIDE (21) | STUFF .80 (sky .54, clouds .41, water .34, grass .15, plants .13, rocks .10, snow .08, tree .08), PLACE .51 (lake, ocean, buildings, beach, mountain, road), OBJECT .32 (animal, window, flowers, vehicle), PERSON .12, PHOTO .11 (reflection), TIME_LIGHT .11 (sunset) |
| Flickr25K (24) | PLACE .74 (structures, indoor, sea, lake, river), STUFF .52 (plant_life, sky, tree, clouds, water), PERSON_ATTR .41 (people, female, male, baby), OBJECT .34, TIME_LIGHT .18 (night, sunset), PHOTO .15 (portrait) |

**Caption coverage** (images carrying the label whose S2 caption of each axis names the concept; P / S / A / Sc; none = no axis): NUS sky .00 /
.01 / .03 / .24, none .74; clouds none .85; sunset none .63; Flickr sky none .72, clouds .74, sunset .83, night .47, portrait .91, female / male
.55 / .57; water, snow, grass are named mostly by the scene caption (.53–.70). Across all five caption fields, sky / time / weather / light words
appear in 2–6 % of COCO, 9–24 % of NUS and 4–17 % of Flickr images. Image predictability (logistic probe AUC from frozen-CLIP global features):
sky .91 / .96, clouds .89 / .96, sunset .96 / .92, night .93 (NUS / Flickr).

**Code carriage** (K64apG0 vs matched OFF, held-out rows; normalised mutual information of label and slot codon minus its shuffled-label value;
slots global / 1 primary / 2 secondary / 3 activity / 4 scene): NUS OBJECT .53 / .50 / .37 / .39 / .35 (OFF .54 / .37 / .36 / .36 / .39); STUFF
.29 / .28 / .27 / .29 / .32 (OFF .29 / .28 / .27 / .27 / .27) — the scene slot carries water (.50 vs OFF ≤ .41), snow (.40 vs .30), beach
(.46 vs .31); sky .23–.27, clouds .20–.25, sunset .16–.24 stay at the OFF level in every slot; the secondary slot adds nothing over OFF. COCO
OBJECT .34 / .31 / .28 / .30 / .26 (OFF .35 / .20 / .20 / .20 / .21); person is carried by the primary slot (.46).

**Reading.** A concept that is (i) visible and fixed by the image rather than chosen, (ii) frequent in the retrieval labels, (iii) predictable
from the image, (iv) absent from the current captions and (v) not carried by any slot exists for NUS and Flickr: the sky / weather / time-of-day /
lighting state of the image. Second tier: person attributes (Flickr female / male uncovered .55 / .57; overlaps the primary axis), photographic
framing (portrait, reflection; narrow). Ground materials (water, snow, grass) are already the scene slot's content. COCO's labels contain no such
concept, so the axis would not serve COCO retrieval. Using the label taxonomy to choose an axis is a design input; the caption prompt must stay
generic (no label words) for the unsupervised claim.

---

## 2026-10-19 [analysis, no training] Replacement candidates for the secondary-object axis and a prediction for an "image-determined second object" caption rule: no candidate is as image-predictable as the primary object or the scene; the GT second-largest object is only slightly more predictable than the VLM's secondary choice and is currently absorbed by the scene slot

**Status:** 🟡 analysis (user request 2026-10-19). Scripts `stagePD/diag4/` (`axis_candidates.py`, `gt_second_targets.py`, `gt_pair_lift.py`,
`run_diag4.sh`); COCO labels used for evaluation only. Premise (2026-10-17): the caption-free student keeps what the image predicts.

**Image-predictability** (multinomial logistic probe from frozen-CLIP features; 9,000 / 9,450 training rows → 1,000 / 1,050 held-out rows;
chance-normalised balanced accuracy, 0 = chance, 1 = perfect; top-30 classes + other):

| axis | COCO global / patch-mean | NUS global / patch-mean | NMI with primary / scene caption (COCO) |
|---|---|---|---|
| caption primary object (reference; student keeps 56–64 %) | .735 / .632 | .594 / .502 | — |
| caption scene (reference; 57 %) | .541 / .589 | .448 / .413 | — |
| caption activity | .338 / .240 | .261 / .210 | .25 / .23 |
| caption secondary object (student keeps ≈ 0 %) | .298 / .223 | .182 / .175 | .20 / .22 |
| object named inside the activity phrase | .295 | .148 | — |
| caption colour of the primary object | .079 / .122 | .233 / .174 | .12 / .10 |
| GT second-largest object category (none 22 %) | .319 / .352 | — | .25 / .30 |
| GT person count (0 / 1 / 2 / 3+) | .631 / .585 | — | .22 / .10 |
| GT number of categories (1 / 2 / 3 / 4+) | .464 / .409 | — | .11 / .09 |
| GT primary-object count (1 / 2 / 3–5 / 6+) | .380 / .322 | — | .07 / .05 |
| GT primary-object size (<5 / 5–20 / 20–50 / >50 %) | .355 / .335 | — | .05 / .07 |

**The current K64apG0 model and the GT second object** (COCO N44 finals): router mass on its mask (chance 1; slots 1–4) teacher 0.96 /
1.25 / 1.09 / 0.85, student 1.09 / 1.14 / 1.03 / 0.83 (for the VLM-named secondary object: teacher slot 2 1.72, student 1.22). Pairs sharing
the GT second object but not the GT primary (22,213 pairs): codon R per slot 1–4 −.44 / −.10 / +.14 / +.31; −.04 / +.03 / +.02 / −.01;
−.55 / +.21 / +.03 / +.20 (OFF: all within ±.14) — the sharing lands mostly in the scene slot.

**Reading.** (1) Of the explicit, image-determined details, only person count (.63) approaches the primary object's predictability; it is
COCO-specific and partly redundant with the primary axis (NMI .22). Counts, sizes and scene complexity are moderately predictable (.36–.46) and
non-redundant (NMI ≤ .11) but quantitative rather than semantic; colour and the activity's object are near the secondary axis's level. (2) A
"second-largest object" rule makes the referent determinate but its category is only slightly more predictable from frozen CLIP (.32–.35 vs
.22–.30); 22 % of COCO images have no second category (NUS more, scenery) so a fallback reintroduces choice; and the current codes already put
that object with the scene slot, so the new axis risks redundancy with the scene axis. Predicted effect of the rule change: teacher–student
agreement on slot 2 and the pair count rise, deployed secondary R rises from ≈ 0 to a modest level, still below the primary and scene axes.
Not verified; a 500-image VLM pilot (self-consistency, probe, caption cosine) would test the prerequisites before any training.

---

## 2026-10-17 [analysis, no training] Three diagnoses of the K64apG0 candidate: (1) the secondary-object axis is learned by the caption-routed teacher but is NOT carried to the deployed (caption-free) codes — the student cannot tell from the image which of the non-primary objects the caption named; (2) COCO's codon-level P-TXT misses because of that axis plus measurement noise of 1,000 validation rows (the primary-object axis alone passes 2/3 codon, 3/3 codeword); (3) the image-similarity → code-similarity relation is stable across seeds in aggregate and for the most similar pairs, moderately variable at the level of individual neighbours

**Status:** 🟡 analysis (user request 2026-10-17). Scripts: `stagePD/secondary_axis_diag.py`, `stagePD/diag2/build_s2_axis_targets.py` +
`stageS0/d7c_router_mass.py` (COCO labels evaluation-only), `stagePD/diag2/run_diag2.sh` (secondary axis re-scored on restricted pair sets),
`stagePD/seed_stability.py` (`diag3/`). Checkpoints: K64apG0 / K64G0OFF / K64ap finals, COCO N44 and NUS N9, seeds 42–44. Descriptive, n = 3, no test.

**(1) Secondary-object axis.**

| reading | COCO | NUS |
|---|---|---|
| caption kinds (training rows): DIFF / SAME head noun as primary / head inside the primary phrase | .87 / .09 / .04 | .86 / .10 / .03 |
| top secondary head nouns (validation) | fence, sign, woman, man, pole, person, child, car, chair, dog | tree, rock, boat, fence, pole, building, sign, flower, cloud, mountain |
| secondary heads that are frequent primary heads (top 30) | .26 | .42 |
| caption cosine: primary–secondary / secondary–activity / primary–scene | .70 / .76 / .63 | .73 / .78 / .66 |
| COCO: named category present in the ground truth, primary / secondary | .59 / .54 | — |
| secondary pairs that also share a primary element | .18 | .08 |
| **codeword R, caption-routed teacher vs deployed student (secondary)** | **+.36 / +.28 / +.20 → −.05 / −.17 / +.14** | **+.31 / +.36 / +.29 → −.03 / −.08 / +.16** |
| same, primary (transfer) | .93 → .52 (56 %) | .67 → .42 (64 %) |
| COCO router mass on the secondary object's mask (chance 1; slots 1–4), teacher vs student | 0.72 / **1.72** / 1.04 / 0.72 → 1.14 / **1.22** / 1.00 / 0.77 | — |
| COCO router mass on the primary object's mask, teacher vs student | **2.08** / 0.84 / 0.78 / 0.53 → **1.79** / 0.94 / 0.86 / 0.57 | — |
| secondary codon R, plain / axis-exclusive pairs / DIFF-only images (text; OFF in brackets) | −.02 −.07 +.27 / +.07 +.13 +.41 (OFF +.07 −.03 −.08) / +.03 −.09 +.26 | −.00 +.05 +.17 / +.13 +.27 +.33 (OFF −.04 +.08 +.03) / +.05 +.05 +.09 |

Reading: the captions name a secondary object that is visible about as often as the primary one, and the caption-routed teacher puts slot 2 on
it (mass 1.72, codeword R +.20…+.36 on every seed). The caption-free student keeps 56–64 % of the primary-object and scene specificity but
none of the secondary one, and its slot 2 barely prefers the secondary object (1.22 vs slot 1 1.14). The secondary object is the VLM's choice
among many background objects (fence, sign, pole, tree, rock); the image alone does not say which one was chosen, so the student cannot copy
that part of the teacher's routing. Removing pairs that also share other-axis elements uncovers a small text-dependent secondary signal (COCO
+.07…+.41 vs OFF ≈ 0; NUS +.13…+.33); removing SAME-category images does not help, so duplicates of the primary object are not the cause.

**(2) Why COCO's codon-level P-TXT misses (N44: +.156 / +.290 / +.261, T .18; N39: +.053 / +.014 / +.253).**

| COCO, text − matched OFF | primary | secondary | S_obj (mean) |
|---|---|---|---|
| N44 codon | +.371 / +.597 / +.153 | −.060 / −.018 / +.369 | +.156 / +.290 / +.261 |
| N44 codeword | +.501 / +.658 / +.276 | −.116 / −.109 / +.241 | +.192 / +.274 / +.259 |
| N39 codon | +.314 / +.086 / +.521 | −.208 / −.057 / −.015 | +.053 / +.014 / +.253 |

(a) The pre-registered COCO endpoint averages the primary and secondary axes; the secondary axis is near zero or negative on 2/3 seeds at N44 and
3/3 at N39 (finding 1), which alone takes seed 42 under T. NUS's endpoint is the primary axis only. (b) Measurement noise: the image-bootstrap 95 %
half-width of a per-axis codon R on 1,000 COCO validation rows is ±.14–.19 (text) and ±.09–.14 (OFF), so a single seed's ΔS_obj carries roughly
±.13; the seed spread (.156–.290) is within it. Illustration (not a test): with the observed mean .236 and seed SD .071, about half of all
3-seed sets would clear .18 on every seed; NUS's .45 (3× T) clears it essentially always. (c) The codon stage loses part of the codeword-level
effect (primary s42 +.50 → +.37; codewords per codon 1.21). (d) N39's last checkpoint dips on the secondary axis (e34 S_obj .18 / .22 / .31 →
e39 .10 / .07 / .24). The primary-object axis alone would pass 2/3 (codon) and 3/3 (codeword) at N44 — a post-hoc observation, not a verdict.

**(3) Seed stability of image-similarity → code-similarity** (deployed codes; 1,000 / 1,050 validation rows; H = share of equal bases of
the 15-base code; image similarity = frozen-CLIP global cosine, identical for all seeds).

| arm | H in CLIP top 0.5 % / 2–5 % / bottom 50 % (seed SD) | Spearman(H, CLIP) per seed | seed-to-seed Spearman of H, all pairs / top-2 % pairs | top-2 % pairs: P(same slot-1 codon in seed t ∣ same in s), base rate, κ | neighbours (≤ 3 bases) Jaccard |
|---|---|---|---|---|---|
| COCO K64apG0 | .74 (.016) / .40 (.009) / .23 (.004) | .23 / .24 / .22 | .36–.37 / .78–.79 | .76–.80, .33–.35, .63–.66 | .35–.37 |
| COCO K64ap (gate on) | .77 (.010) / .42 (.001) / .22 (.002) | .26 / .26 / .24 | .39–.41 / .80–.81 | .71–.77, .30–.35, .57–.64 | .40–.41 |
| COCO matched OFF | .62 (.013) / .40 (.005) / .31 (.003) | .06 / .08 / .11 | .39–.43 / .61–.67 | .65–.71, .27, .50–.56 | .40–.44 |
| NUS K64apG0 | .60 (.001) / .39 (.005) / .23 (.003) | .23 / .23 / .22 | .44–.45 / .70–.74 | .51–.56, .22–.23, .37–.41 | .24–.27 |
| NUS matched OFF | .55 (.014) / .35 (.006) / .24 (.003) | .15 / .14 / .12 | .29–.34 / .59–.66 | .56–.62, .17, .47–.50 | .32–.33 |

Reading: the relation "more similar images → more shared bases" is reproduced by every seed with an across-seed SD ≤ .016 at every similarity
level. For the most similar pairs the seeds agree well (rank correlation of code similarity .78–.79 COCO, .70–.74 NUS; a similar pair that
shares its slot-1 codon in one seed shares it in another with probability .76–.80 vs a base rate of .33 on COCO). Over all pairs the agreement is
moderate (.36–.45), because most pairs are dissimilar and their few shared bases are chance; individual neighbour sets overlap by a third
(Jaccard .25–.37). The text model's codes follow image similarity three times more closely than the OFF codes (.22–.24 vs .06–.11 on COCO) and
are more seed-consistent for similar pairs. The seed variation of the per-axis R (finding 2) is therefore not a seed-unstable similarity
structure; it comes from which element-sharing pairs of moderate similarity land on the same slot code.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum N: plan step 2 and the axis-permutation control both pass. (A) Codon → caption-word decoding of the deployed codes beats the matched text-OFF on the object axes on 3/3 seeds and puts each axis in its own slot (COCO N44, NUS N9 pre-registered; NUS N14, COCO N39 reported). (C) With the captions cyclically shifted over the slots, the slot-specific code MOVES with the caption on COCO and NUS (primary object to slot 4, scene to slot 3) — the slot's role is set by the text

**Status:** 🟢 A: pre-registered reading (a) on COCO N44 and NUS N9 (and on both reported lengths). 🟢 C: pre-registered reading FOLLOWS on COCO N44
and NUS N9 (scene secondary reading follows too). Pre-registration: addendum N (written before any endpoint decoding and before the permutation
cells; the decoder was tool-checked on a non-endpoint checkpoint, K64ap COCO N44 s42). New source (C only): `--text_slot_permutation`
(model + config), `tests/test_text_slot_permutation.py` (13), mutants M46–M51; full suite 1698 passed, 38 known failures, 0 new; mutants 51/51;
pin `stagePD/SOURCE_DIGESTS_amend8.txt`. Smoke PDNsmoke passed. 6 cells rc 0; post 39/39 matrix directories, 30/30 decodings, pin unchanged.

**A. Codon → word decoding** (`codon_word_decoding.py`: frequency dictionary P(word | slot-m codon) on 9,000 training rows, per-image AP of the
word ranking on 1,000 held-out rows; distinctive S2-axis vocabularies of 62 / 39 / 77 / 100 words on COCO). Object axes = COCO primary +
secondary, NUS primary.

| dataset, length | own-slot object decoding text / OFF / Δ (s42; s43; s44) | A1 (Δ ≥ .010) | own-slot advantage, text − OFF | A2 | reading |
|---|---|---|---|---|---|
| COCO N44 | .593/.504/+.089; .571/.499/+.073; .572/.492/+.081 | 3/3 | +.072 / +.062 / +.080 | pass | (a) |
| NUS N9 | .470/.447/+.022; .498/.446/+.052; .484/.454/+.031 | 3/3 | +.045 / +.071 / +.057 | pass | (a) |
| NUS N14 (reported) | Δ +.062 / +.048 / +.080 | 3/3 | +.063 / +.063 / +.092 | pass | (a) |
| COCO N39 (reported) | Δ +.069 / +.058 / +.088 | 3/3 | +.044 / +.044 / +.064 | pass | (a) |

COCO N44 decoding matrix (codon, seed means; rows slots 1–4; columns primary / secondary / activity / scene): text .673 .473 .475 .501 |
.567 .485 .445 .525 | .581 .473 .473 .535 | .526 .457 .424 .587; OFF ≈ .556 .45 .42 .467 in every row (no slot role); shuffled floor .14–.24. The text
model's slot 1 reads primary-object words better than any OFF slot (.673 vs .555); slot 4 reads scene words best (.587 vs OFF .468). The
secondary-object and activity diagonals barely rise (NUS secondary: text .519 vs OFF .525). Contrast with 2026-09-21 (Flickr, older recipe):
text .354 vs no-text .357.

**C. Axis-permutation control** (K64apG0P = K64apG0 + `--text_slot_permutation 1,2,3,0`: slot 1 ← secondary object, slot 2 ← activity,
slot 3 ← scene, slot 4 ← primary object; codon-level slot × axis R from `slot_axis_matrix.py`, diagonal = A3 R, checked).

| dataset | R[slot 4, primary] permuted | R[slot 1, primary] permuted | R[slot 1, primary] unpermuted | reading | scene R[slot 3] vs R[slot 4], permuted | mAP@R permuted / unpermuted |
|---|---|---|---|---|---|---|
| COCO N44 | +.480 / +.499 / +.546 | −.204 / −.331 / −.378 | +.420 / +.679 / +.176 | FOLLOWS | +.24 > −.15; +.47 > −.48; +.44 > −.22 | .6206 / .6129 |
| NUS N9 | +.480 / +.417 / +.451 | −.277 / −.093 / −.245 | +.515 / +.316 / +.459 | FOLLOWS | +.33 > −.18; +.21 > −.15; +.38 > −.25 | .7095 / .7121 |

Slot × axis matrices (codon R, seed means; rows slots 1–4; columns primary / secondary / activity / scene):
COCO permuted −.30 −.06 −.19 −.14 | −.03 +.03 **+.13** −.03 | −.28 −.01 −.01 **+.38** | **+.51** +.03 +.06 −.28;
COCO unpermuted **+.43** +.08 +.11 −.19 | −.16 +.06 −.14 −.08 | −.02 −.01 **+.13** −.07 | −.34 −.16 −.12 **+.30**;
NUS permuted −.21 +.01 −.14 −.12 | −.02 −.01 **+.25** −.03 | −.31 −.01 −.35 **+.30** | **+.45** +.01 +.17 −.19;
NUS unpermuted **+.43** +.05 +.16 −.13 | −.12 +.07 −.17 −.12 | −.15 −.13 **+.13** −.11 | −.23 −.00 −.16 **+.31**.
The activity axis follows too (slot 3 → slot 2: COCO +.13 → +.13, NUS +.13 → +.25); the secondary-object axis stays weak in every slot. Decoding of
the permuted finals: the best slot for primary-object words is slot 4 and for scene words slot 3 on 6/6 seeds; primary words read from slot 4 at
.668–.683 (COCO) vs slot 1 .558–.569. Epoch curve (COCO permuted, seed means): R[slot 4, primary] +.17 (e4) → +.42 (e19) → +.51 (e44), R[slot 1,
primary] −.06 → −.30; NUS +.39 (e4) → +.45 (e9).

**Reading.** Together with addenda L/M this completes the plan's claim ladder on NUS and most of it on COCO: (1) the deployed codes are
slot-specific (P-A3); (2) the object-axis specificity is absent without text (P-TXT: NUS 3/3 at two lengths; COCO 2/3 codon / 3/3 codeword at
N44); (3) WHICH slot carries an axis is decided by which caption the slot receives (permutation: FOLLOWS on both datasets, effect sizes as large as
the unpermuted ones, retrieval unchanged); (4) a person can read the axis element off the slot's codon better than off a text-free model's code
(step 2). The effect is carried by the primary-object and scene axes (and activity under permutation); the secondary-object axis carries little
in any slot. Methodology grounding: `stagePD/REFERENCES_validation_protocol.md` (lift/PMI, MIG/SAP/DCI, control tasks, label-randomisation,
probing, Codebook Features, privileged information); no precedent was found for retraining with the supervision-to-slot assignment permuted.
Descriptive, n = 3, no test; one cyclic permutation of 23.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum M: NUS N14 — K64apG0 passes P-TXT against its matched text-OFF on 3/3 seeds again (codon +.350 / +.367 / +.519, T .15); with N9 (addendum L) the NUS stability rule holds at both lengths

**Status:** 🟢 pre-registered (addendum M): P-TXT(NUS N14) 3/3 at codon and codeword level; NUS stability (N9 and N14) met. 6 cells rc 0 (pdm_q0-5,
19:51–20:1x); no smoke (both paths ran at N9 in addendum L; only the length changed); post rc 0, pin amend7 unchanged.

**Cells.** NUS N14 = the addendum-L N9 commands with `--stop_after_epoch 14 --sinkhorn_schedule_horizon 15`: K64apG0 (S2c + K64 + PD1m + anchor
term + G0) and K64G0OFF (S2c + K64 + G0 + `--disable_text_supervision`), seeds 42–44, checkpoints e4/e9/e14.

| NUS | level | K64apG0 S_obj | OFF S_obj | Δ per seed | ≥ T (.15) | ΔS4 per seed |
|---|---|---|---|---|---|---|
| N14 | codon | .489 | .077 | +.350 / +.367 / +.519 | 3/3 | +.324 / +.311 / +.174 |
| N14 | codeword | .479 | .047 | +.386 / +.286 / +.625 | 3/3 | +.321 / +.199 / +.194 |
| N9 (addendum L) | codon | .430 | −.020 | +.444 / +.526 / +.381 | 3/3 | +.208 / +.287 / +.152 |

P-A3 (N14, codon): S4 .331 / .321 / .197, CI excludes 0 on 3/3, axes with R > 0: 4, 4, 2. OFF N14: S4 ≤ .023, CI excludes 0 on 0/3.
Student − codebook-mean on the same network: +.55 / +.70 / +1.13. Per-axis codon R (N14): primary .489, secondary .104, activity .148,
scene .391 (OFF .077 / −.049 / .012 / .014). Retrieval: K64apG0 .709 (.7082 / .7090 / .7084) vs OFF .635 (+.074); unique .521 vs .321; slot
cosine .597 vs .957. Epoch curve (K64apG0 student): e4 mAP .716 / S_obj +.36, e9 .716 / +.48, e14 .709 / +.49; codebook-mean routing on the same
network falls to S_obj −.30 at e14; OFF S_obj ≤ +.08 at every checkpoint.

**Reading.** On NUS-WIDE the interpretability-centred candidate meets the plan's step-1 text-attribution rule at both pre-registered lengths:
the deployed codes are slot-specific (P-A3), the object-axis specificity exceeds a matched model trained without text by ≥ T on every seed
at both lengths, and the text-free model has no slot structure (slot cosine .96). COCO remains the open dataset (N44 codon 2/3, N39 1/3;
addendum L). Still not run: codon → word decoding against the OFF (plan step 2) and the axis-permutation control. Descriptive, n = 3, no test.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum L: K64apG0 against its MATCHED text-OFF. NUS N9: P-TXT passes on 3/3 seeds at codon and codeword level (Δ object R +.38 … +.53, T .15). COCO N44: the effect is present on every seed but the codon-level rule misses on one seed (+.156 / +.290 / +.261, T .18; codeword 3/3). COCO N39: 1/3 — the stability length fails, driven by the secondary-object axis at the last checkpoint. Without text the deployed codes carry no slot-specific structure (S4 ≈ 0, slot cosine .94–.96)

**Status:** 🟢 NUS P-TXT (pre-registered, 3/3). 🟡 COCO N44 P-TXT (codon 2/3 — fails the 3/3 rule by .024 on seed 42; codeword 3/3). 🔴 COCO N39 stability
(P-TXT 1/3; student − codebook-mean 1/3 ≥ .18). Pre-registration: addendum L (written before the cells). Smoke: Flickr N4 K64G0OFF (text_hash term 0 on
every epoch, gate off, K = 64). 12 cells, all rc 0; post 93/93 directories (count check), pin amend7 unchanged.

**Cells.** COCO N44 K64G0OFF = S2c + K64 + `--disable_global_gate --disable_text_supervision` (matched OFF of K64apG0 N44); NUS N9 K64apG0
(S2c + K64 + PD1m + anchor term + G0) and NUS N9 K64G0OFF; COCO N39 K64apG0. All with 5-epoch checkpoints, seeds 42–44.

**P-TXT (deployed codes; S_obj = COCO primary + secondary object R, NUS primary object R):**

| dataset, length | level | K64apG0 S_obj | OFF S_obj | Δ per seed | ≥ T | ΔS4 per seed |
|---|---|---|---|---|---|---|
| COCO N44 | codon | .243 | .008 | +.156 / +.290 / +.261 | 2/3 (T .18) | +.248 / +.240 / +.188 |
| COCO N44 | codeword | .248 | .006 | +.192 / +.274 / +.259 | 3/3 | +.266 / +.245 / +.210 |
| NUS N9 | codon | .430 | −.020 | +.444 / +.526 / +.381 | 3/3 (T .15) | +.208 / +.287 / +.152 |
| NUS N9 | codeword | .424 | −.088 | +.331 / +.671 / +.533 | 3/3 | +.183 / +.196 / +.153 |
| COCO N39 (OFF = N44 run at e39) | codon | .138 | .031 | +.053 / +.014 / +.253 | 1/3 | +.166 / +.171 / +.236 |
| COCO N39 | codeword | .130 | .030 | +.064 / −.064 / +.300 | 1/3 | +.177 / +.157 / +.248 |

Per-axis codon R, text − OFF per seed (not the pre-registered endpoint, reported to locate the effect): COCO N44 primary +.37 / +.60 / +.15,
secondary −.06 / −.02 / +.37, activity +.29 / +.11 / +.03, scene +.39 / +.28 / +.21; COCO N39 primary +.31 / +.09 / +.52, secondary −.21 / −.06 / −.02,
scene +.16 / +.39 / +.24; NUS N9 primary +.44 / +.53 / +.38, scene +.46 / +.07 / +.30. Inside the N44 run at e19 (the run's own schedule): S_obj Δ
+.36 / +.23 / +.26 and secondary +.22 / +.16 / +.07; the N39 run's S_obj falls from e34 (.18 / .22 / .31) to its last checkpoint e39 (.10 / .07 / .24),
with the secondary axis turning negative (−.18 / −.09 / −.07).

**P-A3 and within-network.** K64apG0: S4 > 0 with CI excluding 0 on 3/3 at every length and dataset; axes with R > 0: COCO N44 3, 3, 4; COCO N39 3, 3, 3;
NUS N9 2, 4, 4 (codon). OFF: CI excludes 0 on 0/3 (COCO) and 1/3 (NUS). Student − codebook-mean on the same network: COCO N44 +.41 / +.26 / +.28,
COCO N39 −.08 / +.12 / +.20, NUS N9 +.95 / +.87 / +.74.

**Retrieval, diversity, slot structure (epoch N):**

| dataset | arm | mAP@R | unique | slot cos | label lift slot 1 | unique codeword tuples | codewords per codon |
|---|---|---|---|---|---|---|---|
| COCO | K64ap N44 (reference) | .636 | .398 | .715 | 2.47 | .704 | 1.62 |
| COCO | K64apG0 N44 | .613 | .414 | .697 | 1.89 | .713 | 1.21 |
| COCO | K64G0OFF N44 | .517 | .218 | .944 | 1.26 | .450 | 1.12 |
| COCO | K64apG0 N39 | .620 | .413 | .708 | 1.96 | .699 | 1.22 |
| NUS | K64apG0 N9 | .712 | .515 | .633 | 1.61 | .784 | 1.46 |
| NUS | K64G0OFF N9 | .660 | .355 | .956 | 1.37 | .655 | 1.23 |

Text − OFF retrieval: COCO N44 +.109 / +.086 / +.092, COCO N39 +.094 / +.107 / +.104, NUS N9 +.046 / +.049 / +.062. The matched OFF falls below the
Stage-1 OFF of the old recipe (COCO .517 vs .582): without the text path, removing the global codeword also removes most retrieval.

**Epoch curves (seed means).** COCO K64apG0 N44 (student): mAP@R peaks at e19 (.629) and ends at .613; codon S_obj +.25 at e19, +.24 at e44; slot
cosine .93 → .70. COCO OFF: S_obj ≈ 0 at every checkpoint, slot cosine ≥ .94 throughout, mAP@R falls from .575 (e4) to .517. NUS K64apG0 N9: e4 mAP .722 /
S_obj +.47, e9 .712 / +.43. Within-run epochs carry each run's epsilon schedule; an earlier best epoch is a candidate only after a run at that N.

**Reading.** (1) Against a matched model trained without any text, the interpretability-centred candidate's deployed codes are slot-specific
and the text-OFF model's are not: S4 ≈ 0 and slots nearly identical (cosine .94–.96) without text, S4 .21–.26 and cosine .63–.71 with text.
(2) The pre-registered object-axis P-TXT passes on NUS (3/3, ≈ 3× T) and narrowly misses on COCO N44 at the codon level (one seed .024 below
T; codeword 3/3). (3) The COCO weakness sits in the secondary-object axis, whose R swings sign across seeds and checkpoints, and in the last
checkpoint of the N39 run; the primary-object and scene axes carry the effect on every COCO seed and length except one primary value (+.09).
(4) Retrieval is also text-dependent here (+.05 to +.11 over OFF). Descriptive, n = 3, no test. The claim "text supervision creates the
slot-specific codes" is supported on NUS by the pre-registered rule; on COCO it is supported in direction and mean but not by the 3/3 rule
at either length.

---

## 2026-10-16 [decision + analysis, no training] K64apG0 adopted as the interpretability-centred candidate; check against the plan's claim ladder ("text supervision creates interpretability")

**Status:** 🟢 decision (user, 2026-10-16: "G0를 채택해서 '해석성'을 중심으로 한 모델로 밀고 가야하는 것이 맞는 것 같아"). Candidate = K64apG0 =
S2c + `--codebook_size 64` + PD1m student (`--free_router anchors --lambda_plan_distill 1.0 --plan_distill_target postmask`) +
`--lambda_anchor_distill 1.0` + `--disable_global_gate`. Retrieval cost accepted (−.023 vs K64ap, inside the plan's user zone −.008…−.03).

**The goal being checked** (plan `hidden-tinkering-pine.md`, Context + §4): with axis-wise text supervision (a) slot m's code carries axis m's
element, (b) images sharing an axis-m element get the same slot-m codeword/codon (slot-specific), (c) BECAUSE of the text. Claim ladder: step 1 —
the DEPLOYED codes pass P-A3, P-DELTA, P-TXT (vs text-OFF, T COCO .18 / NUS .15, 3/3 seeds) and the visual-neighbour / axis-permutation
controls; step 2 — codon → word decoding where the text model beats the OFF model (past record .354 vs .357). Scope: object and scene axes,
COCO and NUS primary; stability at N and N+5.

**Measured (COCO N44, epoch 44, deployed codes, S2-axis stratified scorer; per seed 42/43/44).** New in this entry: the Stage-1 COCO
text-OFF runs (N39, K128, gate on, `--disable_text_supervision`) scored with the same scorer (`stagePD/offref/`, 95 s each, CPU).

| check | K64apG0 | reading |
|---|---|---|
| P-A3, codon level | S4 .233 / .242 / .208, CI excludes 0 on 3/3; axes with R > 0: 3, 3, 4 of 4 | pass |
| P-A3, codeword level | S4 .260 / .247 / .231; axes R > 0: 3, 3, 4 | pass |
| per axis (codon R, mean) | primary .425, secondary .061 (> 0 on 1/3), activity .127, scene .299 | secondary-object axis weak |
| deployed, caption-free (F6) | student routing at deployment | yes |
| student − codebook-mean routing, same checkpoint (S_obj) | codon +.41 / +.26 / +.28; codeword +.43 / +.21 / +.31 | ≥ .18 on 3/3 (K64ap: +.22 / +.14 / +.36) |
| vs K64 (no student, gate on), S_obj | codon +.04 / +.16 / +.31; codeword +.28 / +.27 / +.66 | codon 1/3 ≥ .18; codeword 3/3 |
| vs text-OFF (Stage-1 recipe, NOT matched), S_obj | codon +.20 / +.34 / +.22 (OFF .005 / −.040 / .001); codeword +.24 / +.26 / +.23 | ≥ .18 on 3/3 — provisional, recipe differs |
| text attribution of the student (addendum D, K128 gate-on base) | caption-taught − text-free student +.22 … +.32, 3/3 (COCO N44, NUS N9) | not re-measured on G0 |
| codon = function of codeword | H(codon ∣ codeword) = 0; codon and codeword S agree (.243 vs .248) | codon-level claim = codeword-level claim |
| retrieval | .613 (K64ap .636, K64 .621, OFF .582) | accepted cost |
| health | dead 0, unique .414 | pass |

**Not yet measured (needed by the plan before the claim):** (1) a MATCHED text-OFF (K64 + G0 + N44 + `--disable_text_supervision`) for P-TXT;
(2) the axis-permutation control (slot m supervised by axis π(m)); (3) NUS (primary dataset) and the N39 stability length on COCO;
(4) step 2, codon → word decoding against the matched OFF; optionally (5) a text-free student on the G0 network (addendum-D control).

**Reading.** The direction is right on everything measured: the deployed codes are slot-specific on the object and scene axes, the
caption-taught routing adds ≥ .18 object specificity on 3/3 seeds over text-free routing of the same network, the gap to the available
text-OFF model is ≥ .18 on 3/3, and G0 makes the codon a direct name for the codeword. The claim is not yet established by the plan's
own rules: the OFF comparison is recipe-mismatched, the permutation control and NUS are missing, and step 2 has not been run. The
secondary-object axis and the slot-1 label lift (2.47 → 1.89 vs K64ap) are the weak points. Descriptive, n = 3, no test.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum K (COCO N44, on K64ap): removing the global codeword from the local codons (G0) makes each codon a function of its codeword and cuts per-sample collisions (1.62 → 1.21 codewords per codon) but costs .023 retrieval; per-position classifiers (PS) do nothing; the tree codon head makes collisions worse with the gate on (2.16) and does not coordinate the codewords even with the gate off (TRG0 ≈ G0 on collisions, larger object-axis loss)

**Status:** 🟡 G0 and TRG0: pre-registered reading (b) (collision falls, retrieval < K64ap − .008: trade-off, user decision). 🔴 PS and TR: reading (c) (TR worse than the comparator). No arm is adopted; K64ap stays the best configuration.

**Changes (each K64ap + delta; COCO N44, seeds 42–44, 5-epoch checkpoints; PREREGISTRATION addendum K).** G0 = `--disable_global_gate`; PS =
`--codon_head_structure per_position`; TR = `--codon_head_structure tree`; TRG0 = TR + G0. New source (pin `stagePD/SOURCE_DIGESTS_amend7.txt`):
`CodonHead` structures per_position / tree (positions 1–2 own classifiers, or 4 / 16 classifiers selected by the earlier bases with a
straight-through term; all copies of the shared classifier, so step 0 = the legacy head; exact 64-codon joint used by `codon_joint`),
refusals for incompatible heads and codeword-level codon losses. Tests `tests/test_codon_head_structure.py` (24); full suite 1685 passed,
38 known failures, 0 new; mutants 45/45 (first battery 44/45: M37 survived because the test did not isolate the position-1
straight-through path; the test was strengthened and the suite + battery re-run, suite7b). Gate (S1v Flickr s42) byte-identical; smoke
passed (prefix classifiers diverged from the shared copy, gate disabled). Post defect: raising the scoring split from 6 to 12 parts left the
loop glob `dpart_0*`, so parts 10–11 (36 of 216 directories) never ran and the reducer failed on missing values; fixed (`dpart_*` + a
count check "scored gstrat N of N"), re-run fills only the missing outputs (216/216).

Evidence fixed before the cells (no training): the learnable gate rises in every K64ap seed (logit 4.60 → 6.76), pushed by
`text_hash_ntxent` and `dna`, against `codon_joint`; `cibhash_ntxent` gives exactly 0 gradient (it acts before the codon stage). The
codeword-only codon map has balanced (1.98–2.00 bits) and nearly independent (MI .02–.05 bits) positions.

**Retrieval and code diversity (epoch 44, student routing, the run's own mid-eval; mean, paired Δ vs K64ap per seed):**

| arm | mAP@R | ΔmAP@R | unique | Δunique | dead | best mAP epoch |
|---|---|---|---|---|---|---|
| K64 (no student) | .6208 | — | .365 | — | .014 | e29 |
| K64ap | .6361 | — | .398 | — | 0 | e29 (.641) |
| G0 | .6129 | −.023 (−.009/−.033/−.027) | .414 | +.016 (3/3) | 0 | e19 (.629) |
| PS | .6354 | −.001 (+.006/−.004/−.004) | .374 | −.024 (0/3) | .001 | e19 (.636) |
| TR | .6403 | +.004 (+.009/−.002/+.006) | .320 | −.078 (0/3) | 0 | e34 (.640) |
| TRG0 | .6135 | −.023 (−.022/−.030/−.016) | .424 | +.026 (3/3) | 0 | e29 (.618) |

**Codon collision** (`codon_map_readout.py`, 1,000 mid-eval validation rows, local slots, seed means):

| arm | codeword-only distinct codons (per codebook) | codons used per sample | codons per used codeword | codewords per used codon | H(codon ∣ codeword) | share = codeword-only decode | unique codeword tuples | unique codon codes |
|---|---|---|---|---|---|---|---|---|
| S2c (K 128) | 64 / 63 / 63.7 / 63.7 / 62 | 60.9 | — | 2.29 | .427 | .862 | .827 | .741 |
| K64ap | 59 / 56 / 52.3 / 51.3 / 50 | 57.1 | 1.46 | 1.62 | .500 | .833 | .704 | .663 |
| G0 | 57.3 / 55.3 / 51.7 / 53.7 / 51.3 | 52.9 | 1.00 | 1.21 | .000 | 1.000 | .713 | .688 |
| PS | 58.7 / 55 / 52.3 / 54 / 52 | 59.4 | 1.60 | 1.72 | .585 | .808 | .706 | .649 |
| TR | 52.3 / 53.3 / 49.3 / 51.3 / 47.3 | 58.2 | 1.97 | 2.16 | .863 | .754 | .698 | .583 |
| TRG0 | 54.3 / 55 / 49 / 52.3 / 48 | 51.0 | 1.00 | 1.26 | .000 | 1.000 | .710 | .688 |

Codon stability (codeword-only, local; distinct codons at e4 → e44; share of codewords whose codon changed in the last 5 epochs):
K64ap 36.9 → 52.4 (.23); G0 39.6 → 53.0 (.19); PS 37.9 → 53.3 (.20); TR 36.7 → 50.3 (.24); TRG0 36.7 → 51.1 (.19). Late training still
re-assigns about a fifth of the codewords' codons every 5 epochs in every arm (the EMA codewords drift).

**Interpretability and slot structure (epoch 44, student routing; mean [per seed]; Δ vs K64ap):**

| arm | codon S_obj | Δ | codeword S_obj | Δ | codon R primary / secondary / scene | label lift slot 1 | D7c slot 1 | slot cos | overlap | slots per patch |
|---|---|---|---|---|---|---|---|---|---|---|
| K64ap | .313 [.38/.29/.27] | — | .135 | — | .589 / .036 / .266 | 2.47 | 1.80 | .715 | .346 | 2.41 |
| G0 | .243 [.20/.31/.22] | −.070 (1/3 up) | .248 | +.113 (3/3 up) | .425 / .061 / .299 | 1.89 | 1.80 | .697 | .339 | 2.36 |
| PS | .224 | −.088 (0/3) | .172 | +.037 | .415 / .034 / .255 | 2.35 | 1.62 | .734 | .351 | 2.43 |
| TR | .258 | −.055 (1/3) | .157 | +.022 | .415 / .100 / .152 | 2.45 | 1.59 | .761 | .389 | 2.56 |
| TRG0 | .092 [.07/.14/.06] | −.221 (0/3) | .099 | −.036 | .466 / −.282 / .358 | 1.98 | 1.79 | .697 | .345 | 2.40 |

Codon S_obj restricted to pairs whose GLOBAL codewords differ: K64ap .53/.40/.43, G0 .19/.41/.30, TRG0 .10/.24/.16 — K64ap's codon-level
specificity is not a copy of a shared global codeword (it is higher on global-different pairs), and removing the global addition lowers
it on those pairs too. Under G0 the codon is a function of the codeword, and the codeword-level specificity rises (+.113, 3/3).

**Reading.**
1. G0 does what it was built to do at the code level: H(codon ∣ codeword) = 0, per-sample collisions 1.62 → 1.21 (the codeword-only
   value), unique +.016 (3/3), codeword-level object specificity +.113 (3/3), slots slightly more distinct (cos −.018). It costs retrieval
   (−.023, 3/3; the curve peaks at e19 and falls afterwards, K64ap peaks at e29 and holds), codon-level S_obj (−.07, mostly one seed) and
   the slot-1 label lift (2.47 → 1.89). The global content added to every local codon carries retrieval information that the 3 bases of
   the global slot alone do not replace; codon collisions are not what limits retrieval here.
2. PS: positions were already balanced and independent; separate classifiers change nothing in the collision (1.72) and lower codon
   specificity and unique codes slightly.
3. TR with the gate on is worse: base 0 now selects the classifiers of bases 1–2, so a shift of base 0 by the per-sample global codeword
   changes the whole codon — codons per codeword 1.46 → 1.97, codewords per codon 1.62 → 2.16, H(codeword ∣ codon) .56 → .86, unique −.078.
   The codes copy more image-level content, and retrieval rises slightly (+.004, 2/3).
4. TRG0 equals G0 on collisions (1.26 vs 1.21) and on retrieval, has +.010 more unique codes than G0 (3/3), and loses the secondary-object
   axis (R −.28 on 3/3). The tree did NOT learn the coordinated one-to-one split: codeword-only distinct codons stay at 48–55 (G0 51–57)
   and `codon_joint` barely moves (.334 vs .348). Likely reasons (not tested): the exact-joint uniformity can be met by spread-out
   per-sample joints, its weight (.03) is small next to `text_hash_ntxent` (.10), and the codewords keep drifting (≈ 20 % of codons
   re-assigned per 5 epochs late), so a fixed split goes stale.

**Consequence.** Keep K64ap. If clean codon semantics (codon = function of the codeword) matter more than .023 retrieval, G0 is the
option; a fixed partial gate (non-learnable, e.g. .3–.5) and a stronger coordination weight on TRG0 are the untested middle grounds.
Descriptive, n = 3 seeds, no test. Bundle `result/analysis/textdiag_stagePD_plan_distill_20261013/` (SUMMARY_K.md, RESULT_K.md, k/, cmds_k/,
REFERENCES_tree_head.md). References for the tree head: `stagePD/REFERENCES_tree_head.md` (no exact precedent found; hierarchical
softmax, NCI PAWA, GenRet / LMIndexer, QINCo, LOPQ, IMSAT are the closest pieces).

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda I/J (COCO N44). I: the online anchor + plan student on K64 (K64ap) keeps K64m's retrieval and object specificity and makes the deployed slots more distinct (slot cosine −.038, overlap −.079, 2.41 instead of 2.68 slots per patch). J: re-enabling the codeword→codon Sinkhorn bijection (λ .1) does NOT make the map one-to-one (the codeword-only decode merges more), raises unique codon codes by about .03 and costs .026–.032 retrieval

**Status:** 🟢 I (pre-registered reading (a): slot distinctness up at no cost; K64ap is the best student so far). 🔴 J (readings (c) retrieval falls > .008 and (d) codeword-only distinct codons < 62; dropped).

**Changes (base + one delta each; COCO N44, seeds 42–44, 5-epoch checkpoints; PREREGISTRATION addenda I/J, amendment IJ-1).**

| arm | = | delta |
|---|---|---|
| K64ap | K64m (S2c + `--codebook_size 64` + PD1m student) | `--lambda_anchor_distill 1.0`: mean(1 − cos(student anchor, caption anchor the router used, detached)) over caption rows; reaches only the student |
| K64b | K64 | `--lambda_codeword_codon_sinkhorn 0.1` (v106 term, eps .1, 30 iterations; 0 in every recipe since v106b) |
| K64mb | K64m | the same bijection term |

Source (I only): the model exposes `free_teacher_anchors`; new loss term, validator rule, log columns `loss_anchor_distill`, `free_anchor_cos`.
Tests `tests/test_free_router.py` (21)–(26) and new `tests/test_codeword_codon_bijection_k64.py` (pins the existing bijection in
this recipe); full suite 1661 passed, 38 failed = the known list, 0 new; mutants 34/34 killed in a sandbox copy; pin
`stagePD/SOURCE_DIGESTS_amend6.txt`, unchanged through the post. Gate (S1v Flickr s42) byte-identical. Smoke passed after one check
fix (amendment IJ-1: every log.csv column carries the factor Σ counted rows / dataset size = .995556; the per-batch identity
loss = 1 − cos held). Consistency checks: K64ap's network equals K64's per seed and K64mb's equals K64b's (the student receives no
other gradient; identical codeword-only codon counts and identical bijection loss per seed).

**Final checkpoint (epoch 44) vs the single-delta comparator** (mean of seeds; seeds up; the run's own routing):

| arm | vs | ΔmAP@R | Δunique | Δdead | ΔS_obj | ΔR_primary | Δslot cos | Δoverlap | Δslots per patch |
|---|---|---|---|---|---|---|---|---|---|
| K64ap | K64m | +.001 (1/3) | +.015 (3/3) | .000 | +.008 (1/3) | −.003 (1/3) | −.038 (0/3 up) | −.079 (0/3 up) | −.268 (0/3 up) |
| K64b | K64 | −.032 (1/3) | +.033 (3/3) | +.015 (3/3) | −.074 (2/3) | −.199 (0/3) | −.113 (0/3) | −.053 (0/3) | −.205 (0/3) |
| K64mb | K64m | −.026 (0/3) | +.027 (3/3) | .000 | −.004 (1/3) | −.092 (1/3) | −.013 (1/3) | +.037 (3/3) | +.138 (3/3) |

Absolute (mean): K64m mAP@R .6355 / unique .383 / S_obj .304 / slot cos .753; K64ap .6361 / .398 / .313 / .715; K64 .6208 / .365 /
.072 / .707; K64b .5892 / .398 / −.002 / .595; K64mb .6099 / .410 / .300 / .740. P-HEALTH vs K64 passes 3/3 for all three arms.
K64ap anchor fidelity at the end of training: train cos .45 (log column, logger factor applies).

**Codon map** (`codon_map_readout.py`, final checkpoints, 1,000 mid-eval validation rows; local = slots 1–4; means of seeds):

| arm | K | distinct codons, codeword-only decode (per codebook) | codons used per sample | codons per used codeword | codewords per used codon | H(codon ∣ codeword) bits | share = codeword-only decode | unique codeword tuples | unique codon codes |
|---|---|---|---|---|---|---|---|---|---|
| S2c (K 128) | 128 | 64 / 63 / 63.7 / 63.7 / 62 | 60.9 | — | 2.29 | .427 | .862 | .827 | .741 |
| K64 | 64 | 59 / 56 / 52.3 / 51.3 / 50 | 54.8 | 1.45 | 1.61 | .818 | .755 | .702 | .650 |
| K64m | 64 | (same network) | 56.6 | 1.43 | 1.61 | .499 | .834 | .699 | .656 |
| K64ap | 64 | (same network) | 57.1 | — | 1.62 | .500 | .833 | .704 | .663 |
| K64b | 64 | 57 / 49.7 / 51.7 / 49.7 / 46 | 51.7 | 1.25 | 1.43 | .331 | .860 | .733 | .699 |
| K64mb | 64 | (same network as K64b) | 55.4 | 1.26 | 1.45 | .251 | .872 | .730 | .694 |

Reading of J: per sample the codon became more determined by the codeword (H .82 → .33, codons per codeword 1.45 → 1.25) and
slightly less merged (1.61 → 1.43 codewords per codon), which is where the +.03 unique comes from; but the codeword-only map, the
quantity the term optimises, merged MORE (minimum 46 of 64), fewer codons are used per sample (54.8 → 51.7), retrieval fell and
the base routing lost the primary-object signal (R_primary −.199). The bijection loss fell from ≈ 4.0 to .67 without producing a
one-to-one argmax map. Not tested, possible reasons: the codon head is one Linear(256 → 4) shared by the three positions on fixed
EMA codewords (low capacity for a 64-way permutation), and the term acts on the bare codeword while every sample's local codon
input carries + .999 × the global codeword.

**Epoch sensitivity** (seed means; checkpoints 4 … 44):
- K64ap student: retrieval best at e29 (.641; e44 .636), the same epoch as K64m; S_obj rises to e44 (.313) through a plateau
  e24–e39 (.22–.26); slot cosine falls monotonically .969 → .715 and slots per patch 3.98 → 2.41; unique rises to e44 (.398).
  Codebook-mean routing on the same network: retrieval best e29 (.629), S_obj near 0 at every epoch.
- K64b / K64mb (one network): retrieval best e34 (.602; base K64 best .629 at e29) — the bijection lowers retrieval at every
  checkpoint from e4 (.600 vs .617); K64mb's student S_obj is highest at e34 (.363), R_primary at e39 (.649).

**Consequence.** Keep the anchor term (K64ap = current best student: K64m's retrieval with more distinct slots). Drop the
bijection; codon collision at K = 64 is not fixed by a decoder-side permutation loss in this recipe. Open: K64ap on NUS (offline AP
was best there) and its stability (N39/N44); whether to attack the collision through the global gate or the codon head.
Descriptive, n = 3 seeds, no test. Bundle: `result/analysis/textdiag_stagePD_plan_distill_20261013/` (SUMMARY_IJ.md,
RESULT_IJ.md, ij/, cmds_ij/).

---

## 2026-10-15 [housekeeping, no results] Checkpoints of discarded settings deleted (203.6 GB freed; disk 99 % → 76 %)

**Status:** 🟡 record only. User order of 2026-10-15 ("더이상 사용하지 않고 폐기된 세팅의 체크포인트를 정리하여 디스크 확보").

- Script `result/analysis/textdiag_2026-10/disk/prune_discarded_20261015.py`; manifest of every deleted file
  `disk/prune_discarded_20261015_manifest.tsv` (936 files, 108 arms). Only `*.pth` and `epoch_ckpt/` weights were removed;
  `args.txt`, `log.csv`, sidecars and every analysis output stay, so all logged results remain citable.
- Deleted (settings that are dropped): S1d, S1v*, S20, S2n*, the K1d/K1t sharing arms and their G0 variants, K1dDV, K1dT1b,
  T1a/T1b/T2a/T2b, PD2, PD2s35/40, PDK, the Stage 3/3-C arms (TD, TDXM, TDXM5, S, SN2, BN2, XM0, MIX, PmemSS, Phead,
  PheadNoSS, A0/A1/G0/G1/TH0/L9/L19 and their `p`/N19 variants), B0_N19, OFF_N19, all gates and smokes.
- Kept (still used as bases or comparison arms): S2c, S2cPD1, S2cPD1m, S2cPD1mE, S2cK1d0, S2cK64, S2cK64m, the offline
  students S2cOS*, B0, OFF, the H2/B1 baselines (td3 COCO/NUS), S1b — 37 arms. The script refuses to delete if any run
  directory is unclassified (none were).
- Also removed the weights of the partial runs quarantined after the 2026-10-15 disk-full event
  (`gdna_textdiag/result/_failed_enospc_20261015/`, 2.6 MB of logs left).
- Free space after: 197 GB of 862 GB.

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda F/G/H (COCO N44; H also NUS N9). F: a short stage 2 collapses code diversity within 5 epochs. G: codebook size 64 raises retrieval by .020 (base) and .034 (with the student, the best so far) but LOWERS code diversity; the codeword→codon map still merges codewords (48–60 distinct codons of 64 per codebook). H: imitating the caption anchors restores slot distinctness (COCO slot cosine .65, below the base) at a small object-axis cost; anchors + plan (AP) balances both

**Status:** 🔴 F (pre-registered reading (b): unique falls ≥ .08 already after 5 stage-2 epochs; stage 2 dropped). 🟡 G (neither pre-registered reading fits: retrieval rises instead of falling, the codon collision does not go away). 🟢/🟡 H (reading (a) met by A on COCO and by AP on NUS; A loses .11 S_obj on NUS, reading (b) there).
- User decisions 2026-10-15 ("1. 시작"; "codeword를 64개로 변경해보는 실험"; "student가 각 이미지에 맞는 text embedding을 모방"). Rules: `stagePD/PREREGISTRATION.md` addenda F, G, H, written before their cells, and amendment G-1.
- No source change: pin `SOURCE_DIGESTS_amend5.txt`, unchanged after every post.
- Disk-full incident 11:50–11:55 KST (amendment G-1). K64 s42 was restored from its intact e044 slim checkpoint. Four G cells and three H students hung; they were killed by PID, their partial dirs quarantined, and they were re-run. The F post was re-run. A reducer defect that merged the two F arms (and the two G arms) under one key was fixed before reading.
- Identity check: all 45 pre-freeze F checkpoints equal the PD1m (addendum E) checkpoints of the same seed.
- Records: bundle `RESULT_FGH.md`, `SUMMARY_F.md`, `SUMMARY_G.md`, `SUMMARY_H.md`, `verdicts_fg_e044.json`, `codon_collision_g.json`, `f/ g/ h/`. Descriptive, n = 3, no test.

**Final checkpoint (epoch 44) vs the S2c N44 base (K = 128, codebook-mean routing):**

| arm | ΔS_obj per seed (mean) | ΔR primary | ΔmAP@R per seed (mean) | Δunique per seed | health |
|---|---|---|---|---|---|
| PD1m (addendum C, reference) | +.25/+.19/+.14 (+.195) | +.48 | +.020/+.021/+.023 (+.021) | +.002/+.004/+.037 | pass |
| F PD2s35 (freeze 35) | +.28/+.19/+.17 (+.213) | +.36 | +.027/+.030/+.029 (+.028) | −.084/−.084/−.068 | **fail** |
| F PD2s40 (freeze 40) | +.21/+.22/+.14 (+.189) | +.37 | +.032/+.031/+.029 (+.030) | −.074/−.082/−.064 | **fail** |
| F PD2s35 network, codebook-mean routing | +.05/+.00/+.01 (+.021) | −.04 | +.010/+.026/+.025 (+.020) | −.084/−.086/−.079 | fail |
| G K64 (codebook-mean routing) | +.13/+.04/−.24 (−.025) | +.05 | +.018/+.016/+.026 (+.020) | −.087/−.063/−.074 | fail (s42) |
| G K64m (K64 + PD1m) | +.35/+.20/+.07 (+.208) | +.46 | +.023/+.039/+.041 (+.034) | −.074/−.048/−.046 | pass |

**F: what stage 2 does after the freeze (means of 3 seeds).**
- PD2s35: unique .432 → .365 within 5 epochs (epoch 34 → 39) and .360 at 44. Slot cosine .75 → .86 → .87. R primary .58 → .48 → .49.
- PD2s40: unique .449 → .366 within 5 epochs; slot cosine .75 → .85.
- Retrieval gains .007–.009 over PD1m. The collapse is immediate, not cumulative. The network adapted under student routing scores +.020 even with codebook-mean routing, but loses the same diversity.

**G: codon collision and epochs.**

| per codebook (5 codebooks), final checkpoint | K = 128 (S2c) | K = 64 |
|---|---|---|
| distinct 3-base codons among the K codewords | 61–64 | 48–60 |
| unique DNA codes (validation) | .42–.45 | .35–.38 (K64m .38–.40) |

- With K = 64 the forced 2:1 merge is gone, but the learned codeword→codon map still merges 4–16 codewords per codebook. No loss forces a bijection (`lambda_codeword_codon_sinkhorn` is 0 in this recipe), so fewer codewords means fewer distinct codes.
- Retrieval improves anyway: the codes are coarser but better aligned with relevance.
- Epochs: retrieval peaks at epoch 29 in both K64 arms (K64 .629, K64m .641) and is .621/.635 at 44. K64m's S_obj peaks at 44 (.304).

**H: anchor imitation (offline on frozen S2c networks; A = anchors only, AP = anchors + plan; means of 3 seeds).**

| | COCO S_obj / R primary | COCO mAP@R / unique | COCO slot cos / overlap / kept slots | NUS S_obj | NUS slot cos / overlap / kept |
|---|---|---|---|---|---|
| S2c base | +.10 / +.14 | .601 / .439 | .70 / .34 / — | −.03 | .64 / .20 / — |
| caption teacher (caption-routed) | — | — | .59 / .22 / 1.85 | — | .59 / .15 / 1.55 |
| Poff (plan only) | +.30 / +.60 | .622 / .457 | .75 / .44 / 2.72 | +.45 | .71 / .32 / 2.13 |
| A (anchors only) | +.27 / +.58 | .626 / .472 | **.65 / .27 / 2.12** | +.34 | **.62 / .18 / 1.66** |
| AP (anchors + plan) | +.29 / +.58 | .623 / .464 | .72 / .35 / 2.44 | **+.47** | .68 / .26 / 1.94 |

- Student–teacher anchor 1 − cos fell from .996 to about .48–.53.
- Top-1 plan agreement is unchanged (.47 COCO, .52–.53 NUS).
- D7c slot-1 grounding: A 1.92, AP 1.88, Poff 1.90.

**Readings.**
1. F: stage 2 is dropped. Training under the student collapses the slots whatever its length (5 or 10 epochs), and the extra retrieval (+.007–.009) does not pay for −.08 unique.
2. G: the codon bottleneck is real, but it is the learned codeword→codon MAP that merges codewords, not the K/64 ratio. Shrinking K raises retrieval and lowers diversity.
   - K64m has the best retrieval of the line (+.034 over the base, +.013 over PD1m) with PD1m-level object specificity and passing health.
   - A codon-level fix (a bijection loss, or the user's 6-base idea) would target diversity, not retrieval.
3. H: the user's hypothesis holds for slot distinctness. Plan imitation leaves the student's slots MORE alike than the base's; anchor imitation makes them LESS alike (COCO .65 vs base .70; overlap and kept slots near the teacher's).
   - The cost is object specificity on NUS when the plan is dropped (A −.11).
   - AP keeps both: NUS +.47, the best of the line, and COCO within .01 of Poff, with slots less alike than Poff and more unique codes.

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum D: student router WITHOUT teaching (offline on the frozen S2c networks). The offline control reproduces the online PD1 (ΔS_obj +.007 COCO, +.002 NUS). An untrained student (U0) and a text-free trained student (U1) give no gain. The caption-taught student beats both by +.22 to +.32 on 3/3 seeds on both datasets. The gain needs the captions, not just a per-image anchor module. A caption LOSS through student routing (U2, no plan teaching) gets the same primary-object gain, with more unique codes and less retrieval

**Status:** 🟢 for text attribution of the PD effect (pre-registered reading "Poff − U0 ≥ T and Poff − U1 ≥ T → the caption teacher is needed" met on COCO N44 and NUS N9, after the validity check passed).
- User decision 2026-10-14 (plan accepted). Rules: `stagePD/PREREGISTRATION.md` addendum D, written before the runs.
- Script: `stagePD/offline_student.py` with the network frozen and the student only. Checks: every network tensor equals the base; the Poff loss equals the trainer's loss_plan_distill on the first batch; a slim base replay reproduces the logged eval row exactly.
- 24 students, all rc 0 by 00:29 KST; post rc 0 at 01:16. Pin `SOURCE_DIGESTS_amend5.txt`, unchanged.
- Records: bundle `SUMMARY_D.md`, `summary_pd_d.json`, `d/`, `offline_runs.txt`. Descriptive, n = 3, no test.

| COCO N44 (T .18), means of 3 seeds | ΔS_obj vs S2c (per seed) | ΔR primary | ΔmAP@R | Δunique | top-1 agreement with teacher | student slots kept | slot cos |
|---|---|---|---|---|---|---|---|
| PD1 online | +.199 (+.25/+.21/+.13) | +.48 | +.020 | +.002 | .46 | 2.87 | .78 |
| Poff (offline plan distillation) | +.206 (+.25/+.24/+.13) | +.47 | +.021 | +.018 | .47 | 2.72 | .75 |
| U0 untrained | −.017 (+.03/−.09/+.01) | −.07 | +.002 | +.028 | .25 | 2.87 | .74 |
| U1 text-free contrastive | −.039 (−.08/−.06/+.02) | −.04 | −.001 | −.049 | .24 | 3.64 | .92 |
| U2 caption loss via student routing | +.131 (+.17/+.13/+.09) | +.48 | +.013 | +.082 | .36 | 2.46 | .72 |

| NUS N9 (T .15) | ΔS_obj vs S2c (per seed) | ΔmAP@R | Δunique | top-1 | kept | slot cos |
|---|---|---|---|---|---|---|
| PD1 online | +.484 (+1.19/+.17/+.09) | −.001 | −.017 | .50 | 2.22 | .73 |
| Poff | +.485 (+1.12/+.26/+.08) | −.001 | −.008 | .53 | 2.13 | .71 |
| U0 | +.167 (+.71/+.03/−.24) | −.006 | +.027 | .25 | 2.10 | .66 |
| U1 | +.162 (+.85/−.21/−.16) | −.013 | −.011 | .25 | 2.48 | .80 |
| U2 | +.508 (+1.30/+.20/+.02) | −.011 | +.065 | .35 | 1.85 | .69 |

(The NUS base seed 42 is the known outlier, S_obj −.67; the U0/U1 means are carried by that seed. Their other seeds are near 0.)

| pre-registered comparison | COCO N44 | NUS N9 |
|---|---|---|
| Poff − PD1 (validity, \|Δ\| ≤ .10) | +.007 ✓ | +.002 ✓ |
| Poff − U0 | +.224 (+.22/+.33/+.12) | +.319 (+.40/+.23/+.33) |
| Poff − U1 | +.246 (+.33/+.30/+.10) | +.324 (+.26/+.47/+.24) |
| Poff − U2 | +.075 | −.023 |

**Readings.**
1. A per-image anchor module alone does nothing for deployed object specificity. Untrained or trained without captions, the student routes no better than the codebook mean. Its top-1 agreement with the caption plan is at chance (.24–.25), and the text-free contrastive student even collapses the slots (COCO cosine .92, 3.6 slots per patch).
2. The captions carry the effect. Teaching the student the caption-routed plan (Poff/PD1) and training it through a caption loss (U2) both give the primary-object gain (COCO ΔR primary +.47/+.48).
3. Plan teaching and a caption loss are not the same:
   - U2 learns a routing of its own (top-1 with the caption plan .35–.36).
   - It gives more distinct codes (unique +.07–.08 over the base) and sharper routing (1.9–2.5 slots).
   - It loses some secondary-axis specificity on COCO (S_obj +.13 vs +.21) and retrieval on NUS (−.011 vs −.001).
   - Plan teaching keeps retrieval highest.
4. For the paper's text-path claim this is the first controlled evidence that the text, not the extra module, makes the deployed codes element-specific. It holds on the COCO primary-object axis and the NUS primary axis; the NUS means lean on one seed.

**Seed variability (2026-10-15, user question; read-only, the same 500 validation images per dataset, post-mask plans; `seed_variability/`):**

| setting, routing | cross-seed top-1 slot agreement per patch (chance from slot shares ≈ .25) | kept-set Jaccard | slot-1 patch set Jaccard per image |
|---|---|---|---|
| COCO N44 (PD1m): caption / student / codebook mean | .39 / .38 / .27 | .48 / .60 / .47 | .31 / .31 / .18 |
| NUS N9 (PD1): caption / student / codebook mean | .35 / .31 / .25 | .39 / .45 / .33 | .24 / .21 / .16 |
| Flickr N4 (PD1): caption / student / codebook mean | .37 / .36 / .29 | .63 / .86 / .51 | .24 / .24 / .30 |

- Within a seed, caption vs student top-1 agreement is .46 on COCO, .49–.51 on NUS and .39–.40 on Flickr; caption vs codebook mean is .25–.28.
- Confident patches (one kept slot in both seeds) are 13 % of COCO caption-routed patches; they agree .62 across seeds.

Seed spread of the endpoints (SD over 3 seeds):

| setting, arm | S_obj | R primary | mAP@R |
|---|---|---|---|
| COCO N44 S2c | ±.06 | ±.22 | ±.007 |
| COCO N44 PD1 | ±.02 | ±.08 | ±.005 |
| NUS N9 S2c | ±.55 | ±.55 | ±.008 |
| NUS N9 PD1 | ±.08 | ±.08 | ±.004 |
| COCO N39 S2c | ±.17 | ±.40 | ±.003 |

- Per-run bootstrap intervals of R are about ±.10–.15.

Reading:
1. Which slot a given patch goes to is NOT reproducible across seeds even with identical captions and images: .35–.39 agreement against chance .25. Only the 13 % of confident patches agree well.
2. The deployed codebook-mean routing is near chance across seeds.
3. What is reproducible is the aggregate: the student's slot 1 lands on the named object in every seed (D7c 1.7–2.0), and the endpoint spread shrinks under the student (COCO S_obj SD .06 → .02, NUS .55 → .08). The base's large seed swings (NUS N9 s42) come from a slot assignment that differs per seed, not from measurement noise.

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum E: epoch sensitivity with 5-epoch checkpoints (PD1m at COCO N44, NUS N19, Flickr N19). Base retrieval is best at the FIRST checkpoint (epoch 4) on all three datasets and falls with training. The student raises retrieval at almost every checkpoint. On COCO its object specificity grows until about epoch 24 and then holds; on NUS it peaks at epoch 9; on Flickr it stays below the base until the last checkpoint. Slots are nearly identical in the first epochs under both routings and separate as the Sinkhorn epsilon anneals

**Status:** 🟡 descriptive (user order 2026-10-14: 5-epoch checkpoints and an epoch-sensitivity report for every experiment).
- Rules: `stagePD/PREREGISTRATION.md` addendum E, written before the cells. New flag `--epoch_checkpoint_every 5` writes slim checkpoints (56–61 MB, no frozen-CLIP storage) with a sidecar and args.txt. Tests in `tests/test_epoch_checkpoint.py`; mutants M21–M25 (25/25 killed); pin `SOURCE_DIGESTS_amend5.txt`, unchanged after post.
- Gate byte-identical. In the real smoke, the epoch-4 slim checkpoint equals the final checkpoint on every tensor.
- Cells 22:49–00:1x KST: 9, rc 0.
- Each checkpoint was scored with the student and with codebook-mean routing (the S2c network at that epoch, bit-identical). A codebook-mean replay reproduces S2c Flickr N4 s42's logged mAP@R exactly.
- The first post run failed on two analysis-script defects: the slot_structure name parse, and the offline_mideval guard on *_cb directories. Both were fixed, pre-tested on the smoke's epoch directory, and the missing scores refilled. No training was affected.
- Records: bundle `SUMMARY_E.md`, `summary_pd_e.json`, `e/`. Means of 3 seeds, descriptive, no test.

| COCO N44, epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 |
|---|---|---|---|---|---|---|---|---|---|
| mAP@R base / student | .620/.622 | .616/.629 | .617/.629 | .615/.629 | .620/.632 | .613/.631 | .612/.627 | .602/.624 | .601/.622 |
| S_obj base / student | +.09/+.12 | +.09/+.20 | +.14/+.26 | +.14/+.28 | +.11/+.31 | +.04/+.30 | +.08/+.31 | +.03/+.29 | +.10/+.29 |
| R primary base / student | +.13/+.18 | +.16/+.30 | +.16/+.44 | +.21/+.48 | +.10/+.52 | +.18/+.56 | +.11/+.58 | +.18/+.59 | +.14/+.62 |
| D7c slot 1 base / student | 1.04/1.08 | 1.11/1.17 | 1.09/1.31 | 1.10/1.50 | 1.11/1.64 | 1.11/1.80 | 1.11/1.90 | 1.16/1.97 | 1.16/1.95 |
| slot cosine base / student | .96/.99 | .90/.94 | .92/.91 | .91/.86 | .89/.81 | .81/.77 | .79/.75 | .72/.75 | .70/.75 |
| student slots kept per patch | 3.99 | 3.96 | 3.88 | 3.73 | 3.54 | 3.30 | 3.02 | 2.76 | 2.64 |
| unique base / student | .27/.26 | .29/.28 | .30/.30 | .33/.34 | .36/.37 | .39/.41 | .41/.43 | .43/.45 | .44/.45 |

| NUS N19, epoch | 4 | 9 | 14 | 19 |
|---|---|---|---|---|
| mAP@R base / student | .727/.723 | .709/.715 | .710/.716 | .700/.710 |
| S_obj base / student | +.26/+.40 | +.22/+.53 | +.10/+.44 | +.11/+.45 |
| R scene base / student | +.20/+.29 | +.12/+.30 | +.15/+.28 | +.20/+.29 |
| slot cosine base / student | .73/.67 | .70/.61 | .67/.61 | .64/.61 |
| student slots kept | 2.59 | 2.24 | 1.92 | 1.74 |

| Flickr N19, epoch | 4 | 9 | 14 | 19 |
|---|---|---|---|---|
| mAP@R base / student | .749/.759 | .742/.749 | .730/.739 | .722/.732 |
| S_obj base / student | +.36/+.29 | +.37/+.25 | +.35/+.29 | +.14/+.30 |
| slot cosine base / student | .85/.95 | .86/.92 | .79/.87 | .75/.83 |
| unique base / student | .45/.41 | .56/.52 | .64/.61 | .68/.65 |
| student slots kept | 3.99 | 3.94 | 3.48 | 2.90 |

**Readings.**
1. **Retrieval.**
   - Under the base routing the best checkpoint is epoch 4 on all three datasets (COCO .620 is matched again only at epoch 24; NUS .727 → .700; Flickr .749 → .722). The pre-decided N values sit after the base's retrieval peak.
   - The student is higher at every COCO checkpoint from epoch 9 (3/3 seeds) and every Flickr checkpoint, and at NUS from epoch 9. Its best is epoch 24 on COCO, epoch 4 on NUS and Flickr.
   - The retrieval decline is partly a property of the epsilon schedule: early checkpoints have high epsilon, nearly identical slots and globally similar codes.
2. **Interpretability.** Opposite to retrieval on the base, the student's object specificity needs training.
   - COCO: rises until about epoch 24 (S_obj .31) and holds to 44, while R primary and slot-1 grounding keep rising (.62, 1.95).
   - NUS: peaks at epoch 9 (.53) and holds at .44–.45. The base peaks at epoch 4 (.26) and falls to .10.
   - Flickr: the student is below the base until epoch 19, where the base collapses (.37 → .14). Flickr remains the weak case: the student still keeps 2.9 slots per patch at the end, and the slot cosine is .83.
3. **Slot similarity.**
   - Both routings start with nearly identical slots: COCO cosine .96–.99 at epoch 4, with the student keeping all 4 slots. They separate as epsilon anneals.
   - The student's slots are more alike than the base's early on COCO (to epoch 9) and throughout Flickr. They are less alike than the base's on NUS at every checkpoint, and on COCO epochs 14–34.
   - Student kept slots fall steadily with training on every dataset.
4. **Best epoch vs the pre-decided N.**
   - COCO: the student's retrieval–interpretability optimum is the plateau at epochs 24–44, so N44 is inside it.
   - NUS: the student's specificity peak is epoch 9 of an N19 schedule, and retrieval prefers shorter. N9 is the candidate, but an N9 schedule is not the same as epoch 9 of N19.
   - Flickr: no epoch gives the student both.
   - Per the addendum, a different N is adopted only after a run at that N.

---

## 2026-10-14 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum C: post-mask teacher target (PD1m). Same verdicts as PD1 (pooled and object-axis readings pass, primary 3/3 fails, retrieval up, health ok). The softness side effect shrinks only partly: student slots per patch fall from 2.87 to 2.64–2.67 (teacher 1.95; the declared target was ≤ 2.3), slot overlap from .48 to .42–.43, slot cosine from .78 to .75. Object specificity, top-1 agreement and retrieval are unchanged versus PD1

**Status:** 🟡 partial fix. The pre-registered reading "kept slots fall toward the teacher's (≤ 2.3) with S_obj and retrieval within the PD1 range" is met on overlap, cosine, S_obj and retrieval, but not on the kept-slot threshold.
- User decision 2026-10-14. Rules: `stagePD/PREREGISTRATION.md` addendum C, written before its cells.
- Change: PD1m = PD1 + `--plan_distill_target postmask`. The teacher target is the plan after the confidence-adaptive top-p mask; the student side stays pre-mask; the deployment mask is unchanged.
- Code checks: tests 18–20; mutants M18–M20 (20/20 killed); suite showed only the known failures; pin `SOURCE_DIGESTS_amend4.txt`, unchanged after post.
- Gate byte-identical. Real Flickr smoke: eval columns present, distillation > 0 in every epoch, student loads.
- Cells 21:30–22:1x KST: 6 (COCO N39 / N44 × seeds 42–44), rc 0.
- The PD1m networks are bit-identical to S2c at both lengths: all training columns are equal. At N44, S2c, PD1 and PD1m share one network, so PD1m − PD1 isolates the target. At N39, PD1's network differs by the random stream.
- All 18 runs were re-scored in `stagePD/c/`. Records: bundle `RESULT_C.md`, `SUMMARY_C.md`, `summary_pd_c.json`, `c/`. Descriptive, n = 3, no test.

| comparison | ΔS_obj per seed | mean | ΔR primary (mean) | ΔmAP@R per seed | Δunique |
|---|---|---|---|---|---|
| PD1m vs S2c, N39 (verdict) | +.386 / +.122 / +.302 | +.270 (primary fail; pooled, object-axis, robust, P-RET, health pass) | +1.04 / +.33 / +.42 (+.59) | +.018 / +.013 / +.019 | .000 / +.017 / +.004 |
| PD1m vs S2c, N44 (verdict) | +.253 / +.191 / +.142 | +.195 (same pattern) | +.66 / +.51 / +.28 (+.48) | +.020 / +.021 / +.023 | +.002 / +.004 / +.037 |
| PD1m − PD1, N44 (same network) | −.002 / −.019 / +.008 | −.004 | +.007 | +.001 / +.002 / +.000 | +.007 / +.007 / +.023 |
| PD1m − PD1, N39 (networks differ) | −.057 / −.051 / +.067 | −.014 | +.003 | +.002 / −.000 / +.013 | +.012 / +.014 / −.003 |

| mechanism, mean of 3 seeds | S2c | PD1 N39 / N44 | PD1m N39 / N44 |
|---|---|---|---|
| student slots kept per patch (teacher 1.94–1.95) | — | 2.87 / 2.87 | 2.67 / 2.64 |
| student top pre-mask value (teacher .62) | — | .44 / .44 | .47 / .48 |
| teacher–student kept-set Jaccard / top-1 | — | .55 / .46 | .55 / .46 |
| slot overlap | .34 | .49 / .48 | .43 / .42 |
| slot cosine | .70 | .79 / .78 | .75 / .75 |
| slot-code NMI | .67–.69 | .73 / .72 | .72 / .71 |
| D7c slot-1 mass on the object | 1.12–1.16 | 1.83 / 1.87 | 1.94 / 1.95 |
| COCO-category lift, slot 1 | 1.99–2.05 | 2.36 / 2.46 | 2.47 / 2.48 |

**Readings.**
1. The post-mask target moves the student the intended way, but only a quarter of the way: the extra-slot gap goes from .93 to .70. The student's choice of top slot does not improve (top-1 .46 both). It only concentrates a little more mass on its own choice.
2. The side effects shrink (overlap −.06, cosine −.04, NMI −.01) at no cost to object specificity or retrieval. Slot-1 grounding and the category lift rise slightly.
3. The remaining gap points at the student's limits rather than its target: one cross-attention read over image keys cannot reproduce the caption anchors' assignment for more than about half of the patches.
4. As a default, PD1m is no worse than PD1 on every endpoint, and better on the slot side effects.

---

## 2026-10-14 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda A/B: PD1 holds its N39 readings at COCO N44 and at both NUS lengths. The pre-declared secondary stability reading (pooled AND object-axis, with P-RET and P-HEALTH) passes at COCO N44, NUS N4 and NUS N9; at NUS N9 the mean leans on a base outlier seed. COCO retrieval rises again (+.020, 3/3). The primary 3/3 rule fails everywhere, as it did for K1d0. Flickr N4 (reported only) shows little change and fails health. PD1 + K1d0 (PDK) equals PD1 on the object axis (Δ −.010) with slightly better retrieval (+.006): the two levers act on the same deficit and do not add

**Status:** 🟡 PD1 passes the declared secondary stability reading at every required setting (COCO N39 from the screen, plus COCO N44, NUS N4 and NUS N9). It cannot reach the claim level, because the primary 3/3 fails at every setting; a primary claim needs a new pre-registration with more seeds. 🔴 for additivity of PD1 and K1d0.
- User decisions 2026-10-14: "PD1 안정성을 확인하자" and "PD1 + K1d0 를 결합하자".
- Rules: `stagePD/PREREGISTRATION.md` addenda A and B, written before their cells, and amendment 3 (before any arm cell). The first smoke stopped on a second closed list of routing modes in the trainer's caption-free-forward check. It was fixed with `_DEPLOYMENT_ROUTING_MODES`, test 17 and mutants 16–17 (17/17 killed), under pin `SOURCE_DIGESTS_amend3.txt`.
- Checks before the cells: the full suite showed only the 38 known failures (1,633 passed); the gate was byte-identical. The real 5-epoch Flickr smoke ran its epoch-4 mid-eval (mAP@R .760), had distillation and text_code_kl > 0 in every epoch, and its student loaded.
- Cells 13:54–14:5x KST: 15 (PD1 at COCO N44 / NUS N4 / NUS N9 / Flickr N4 × 3; PDK at COCO N39 × 3), all rc 0. Every arm has the 5 student tensors and its eval_* values.
- All 36 runs used were re-scored on this tree: 15 arms, 12 S2c bases, and the COCO N39 S2c / PD1 / K1d0 references.
- Best copies pruned (36 files, 11.9 GB; final checkpoints all present). The pin was unchanged after post.
- Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/` (`SUMMARY_B.md`, `summary_pd_b.json`, `RESULT_B.md`, `b/`). Descriptive, n = 3, no test.

**Addendum A — PD1 vs the S2c base at the same length (object axes: COCO/Flickr primary + secondary, NUS primary):**

| setting (T) | ΔS_obj per seed | mean | primary 3/3 | pooled | ΔR primary per seed (mean) | object-axis | global-differs 3/3 > 0 | ΔmAP@R per seed | health (Δunique) | secondary stability |
|---|---|---|---|---|---|---|---|---|---|---|
| COCO N39 (.18), screen | +.443 / +.173 / +.235 | +.284 | fail | pass | +1.00 / +.38 / +.39 (+.59) | pass | yes | +.016 / +.013 / +.006 | pass (−.01..+.01) | pass |
| COCO N44 (.18) | +.255 / +.209 / +.134 | +.199 | fail | pass | +.64 / +.50 / +.29 (+.48) | pass | yes | +.019 / +.019 / +.023 | pass (−.005..+.014) | **pass** |
| NUS N4 (.15) | +.152 / +.445 / +.050 | +.215 | fail | pass | same (primary only) | pass | yes | −.003 / +.002 / +.002 | pass (−.04..−.05) | **pass** |
| NUS N9 (.15) | +1.188 / +.168 / +.095 | +.484 | fail | pass | same | pass | yes | −.002 / +.007 / −.006 | pass (−.01..−.03) | **pass** (see note) |
| Flickr N4 (.10, reported) | +.025 / +.046 / +.072 | +.048 | fail | fail | −.15 / +.23 / +.25 (+.11) | fail | yes | −.002 / +.005 / +.008 | **fail** (−.07 / −.08 / −.11) | fail |

Note on NUS N9: base seed 42 is the outlier already seen in the K1d0 stability (S_obj −.67). Without that seed the Δ is +.17 / +.09 (mean .13 < .15). The PD1 values themselves are steady (.52 / .47 / .36) and sit above every base seed (−.67 / .31 / .26).

**Mechanism, means of 3 seeds (base → PD1):**

| setting | mAP@R | dead | train/deploy agreement | deployed codeword S | R scene (description) | D7c slot 1 | slot cos | slot-code NMI | student–teacher agreement (end) |
|---|---|---|---|---|---|---|---|---|---|
| COCO N44 | .601 → .622 | .033 → .000 | .44 → .60 | −.02 → +.16 | −.12 → +.22 | 1.16 → 1.87 | .70 → .78 | .69 → .72 | .52 |
| NUS N4 | .720 → .721 | .058 → .014 | .45 → .59 | −.07 → +.08 | +.13 → +.19 (per seed −.12/.17/.35 → .17/.22/.18) | — | .68 → .79 | .66 → .72 | .47 |
| NUS N9 | .713 → .712 | .079 → .009 | .43 → .60 | −.00 → +.15 | +.15 → +.29 | — | .64 → .73 | .64 → .71 | .53 |
| Flickr N4 | .759 → .762 | .235 → .214 | .57 → .70 | +.04 → +.13 | +.05 → +.14 | — | .74 → **.94** | .69 → .78 | .41 |

**Addendum B — PDK (PD1 + K1d0 flags), COCO N39:**

| comparison | ΔS_obj per seed | mean | ΔR primary per seed | ΔmAP@R per seed | Δunique |
|---|---|---|---|---|---|
| PDK vs S2c (verdict) | +.400 / +.096 / +.326 | +.274 (primary fail; pooled, object-axis, robust, P-RET and health pass) | +1.00 / +.34 / +.47 | +.019 / +.020 / +.014 | −.008 / −.009 / .000 |
| PDK − PD1 | −.043 / −.077 / +.091 | −.010 | −.005 / −.038 / +.075 | +.003 / +.007 / +.008 | +.003 / −.013 / −.006 |
| PDK − K1d0 | −.007 / −.094 / −.082 | −.061 | −.22 / −.07 / −.16 | +.011 / +.017 / +.028 | −.029 / −.005 / +.004 |

PDK means: mAP@R .629, agreement .635, deployed codeword S +.19, scene R +.28, D7c 1.71, slot cos .81.

**Readings.**
1. The student router's effect on the deployed object slot repeats across lengths and datasets. On NUS it is the first deployment-side lever with a positive mean at both lengths; K1d0 had −.03 at N4. On COCO it comes with higher retrieval at both lengths (+.012, +.020; 6/6 seeds up) and dead codes going to zero.
2. The pre-declared reading "PDK ≈ PD1 and ≈ K1d0 → the same deficit" fits: adding K1d0's caption loss on the student-routed forward does not raise the object axis (−.010) and only nudges retrieval (+.006). Both levers fix the same thing, a deployed slot 1 that does not point at the object.
3. PD1 also raises the scene-axis R on every setting (descriptive). This matters for NUS, whose labels live in the scene field (2026-10-13 dataset analysis).
4. Flickr N4 is the weak case. The student is trained for only 5 epochs (agreement .41), and the deployed slots become nearly identical (cos .94, unique −.09). The same short-training regime is where the NUS gains are smallest per seed. Short schedules may not give the student enough time; this is not tested.
5. Slot-token cosine and slot-code NMI rise wherever the student routes (.04–.20 / .03–.09). The slots share more information at deployment, the same side effect seen in the PD screen.

**Not done / candidates (user decision):** the shorter stage-2 PD2 variant (plan reported 2026-10-14: freeze at 35 or 30, COCO N39); a primary-claim re-registration of PD1 with more seeds; a longer student schedule for Flickr.

**Analysis addendum (2026-10-14, same day, from the scored outputs; descriptive, no new runs):**

| | primary-object pairs: own-slot / other-slot codon lift | COCO-category label lift per local slot (1 object, 2 object 2, 3 action, 4 scene; evaluation only) |
|---|---|---|
| COCO S2c N39 / N44 | 4.62 / 4.55 · 4.77 / 4.16 | 1.99 2.02 2.02 1.67 · 2.05 1.76 1.81 1.68 |
| COCO PD1 N39 / N44 | 8.39 / 4.73 · 8.38 / 4.52 | 2.36 1.91 1.91 1.89 · 2.46 1.85 1.86 1.82 |
| COCO K1d0 / PDK N39 | 8.14 / 3.92 · 8.48 / 4.74 | 2.35 1.73 1.78 1.62 · 2.39 1.92 1.98 1.95 |
| NUS S2c N4 / N9 | 5.23 / 4.24 · 4.31 / 4.16 | (NUS tags) 1.67 1.64 1.66 1.57 · 1.58 1.64 1.65 1.60 |
| NUS PD1 N4 / N9 | 7.27 / 4.73 · 7.80 / 4.97 | 1.68 1.70 1.64 1.63 · 1.66 1.66 1.67 1.63 |
| Flickr S2c / PD1 N4 | 4.67 / 2.91 · 5.27 / 2.98 | 1.57 1.51 1.58 1.44 · 1.58 1.54 1.58 1.54 |

| setting | student optimizer steps | student–teacher agreement | ΔR primary mean | slot cos (PD1) | Δunique | ΔmAP@R |
|---|---|---|---|---|---|---|
| Flickr N4 | 350 | .40 | +.11 | .94 | −.088 | +.004 |
| NUS N4 | 735 | .47 | +.22 | .79 | −.045 | +.001 |
| NUS N9 | 1,470 | .53 | +.48 | .73 | −.017 | −.001 |
| COCO N39 / N44 | 5,600 / 6,300 | .52 / .52 | +.59 / +.48 | .79 / .78 | .000 / +.002 | +.012 / +.020 |

- In the base, slot 1 is not special: same-object pairs share the slot-1 codon as often as they share any other slot's (COCO 4.6 vs 4.6). PD1 nearly doubles slot 1 alone (8.4), while the other slots rise a little (4.2–4.6 → 4.5–4.7, part of the higher slot similarity). On COCO, slot 1 also becomes the slot most aligned with the COCO categories (2.36–2.46 vs 1.8–1.9). On NUS the tag lifts do not change in any slot, including the scene slot (1.57–1.60 → 1.63).
- Effect size, student–teacher agreement and the health cost all follow the student's number of optimizer steps: the fewer the steps, the smaller the gain and the larger the code loss. This is confounded with dataset and not tested. Across the 36 scored runs, Spearman(train/deploy agreement, R primary) = .66 (descriptive; runs are not independent).
- Retrieval rises only where relevance is object-driven. COCO: person carries 76 % of relevance and the object slot improves. NUS relevance is 78 % scene/stuff-only pairs, and its tags do not move.
- Missing control: no run separates "the caption teacher" from "any image-conditioned anchor module". A student with the same queries trained without distillation (anchors not detached, learning from the downstream losses) would decide whether the gain needs the captions.

**Mask diagnostic (2026-10-14, user question "should the student learn the teacher's plan after the top-p mask?"; read-only, 500 validation rows per checkpoint, `mask_diag/` in the bundle):**

| PD1 COCO N39, seeds 42 / 43 / 44 | teacher (caption-routed) | student |
|---|---|---|
| slots kept per patch after the confidence-adaptive top-p mask | 1.93 / 1.95 / 1.95 | 2.84 / 2.91 / 2.86 |
| largest pre-mask row value | .62 / .62 / .62 | .44 / .43 / .44 |
| normalised row entropy, pre-mask (1 = uniform) | .64 / .65 / .65 | .87 / .88 / .88 |

- Teacher pre-mask mass that the mask drops: 12.8 %.
- Kept-set Jaccard between teacher and student: .54–.55.
- Student post-mask mass on the teacher's kept slots: .62–.63.
- Top-1 agreement: .46.
- KL(teacher post || student pre) = .70 vs the trained loss KL(teacher pre || student pre) = .39.
- PD2 is the same picture: teacher 2.3 vs student 3.0–3.1 slots.

The pre-registered design assumed that matching the pre-mask rows makes the post-mask rows match, because the same mask is applied to both. That does not hold. The student's rows are much flatter, so its adaptive threshold is higher and its mask keeps about one extra slot per patch. This is the softer deployed routing behind PD's higher slot overlap and slot cosine. A post-mask teacher target (student still predicted pre-mask) is the indicated change; it has not been tested.

**Finding (2026-10-14): PD1's network is the base network.**
- In every addendum-A run (COCO N44, NUS N4/N9, Flickr N4; 12 runs), all 16 training columns of log.csv equal the S2c base at every epoch.
- All 1,250 shared checkpoint tensors are equal: checked for COCO N44 s42 and NUS N9 s42.
- PD1 therefore adds only the 5 student tensors, which route at deployment. The student never feeds back into training: its anchors are detached, and the caption-routed forward does not use it. Every PD1 effect is a deployment-routing effect on an identical network.
- The first PD batch (COCO N39) diverged from epoch 5, because its skipped mid-evals shifted the random stream (amendment 2).
- Consequence: student variants can be trained and evaluated on any existing checkpoint with the network frozen; the "student without teaching" control needs no new full runs.

**Training-length sensitivity (same network, base routing vs student routing; mid-eval means of 3 seeds):**

| COCO N44, epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 |
|---|---|---|---|---|---|---|---|---|---|
| mAP@R base | .620 | .616 | .617 | .615 | .620 | .613 | .612 | .602 | .601 |
| mAP@R student | .623 | .628 | .627 | .627 | .631 | .629 | .625 | .623 | .622 |
| Δ (seeds up) | +.002 (2/3) | +.012 (3/3) | +.010 (3/3) | +.013 (3/3) | +.011 (3/3) | +.017 (3/3) | +.013 (3/3) | +.021 (3/3) | +.020 (3/3) |
| unique base / student | .272/.260 | .294/.280 | .303/.295 | .327/.316 | .359/.346 | .391/.383 | .413/.411 | .430/.435 | .439/.441 |
| dead base / student | .002/.002 | .002/.001 | .007/.002 | .009/.004 | .017/.003 | .027/.003 | .033/.002 | .032/.001 | .033/.000 |
| student–teacher agreement | .55 | .58 | .58 | .57 | .55 | .54 | .53 | .52 | .52 |

- NUS N9: Δ mAP@R −.005 at epoch 4 and −.001 at epoch 9; unique −.025 / −.016; dead .060 → .010.
- Epoch 4: NUS N4 +.001 (unique −.045); Flickr N4 +.004 (unique −.089).
- Student slots kept per patch after the mask vs the teacher's: Flickr N4 3.64 vs 2.79; NUS N4 2.51 vs 1.78; NUS N9 2.22 vs 1.58; COCO N39 / N44 2.87 vs 1.94–1.95.
- Deployed slot cosine, base → PD1: Flickr N4 .74 → .94; NUS N4 .68 → .79; NUS N9 .64 → .73; COCO N39 / N44 .70 → .78.
- Slot-code NMI, base → PD1: Flickr N4 .69 → .78; NUS N4 .66 → .72; NUS N9 .64 → .71; COCO N44 .69 → .72.
- Primary-object ΔR: NUS N4 +.22 → N9 +.48; COCO N39 +.59 → N44 +.48.

Readings (descriptive):
1. The retrieval gain on COCO appears from epoch 9 and grows late. The base's late decline (.620 → .601) is mostly avoided under student routing (.631 → .622). At epoch 4 no dataset gains.
2. The code-diversity cost (unique) is largest early and gone by epoch 34 on COCO. Dead codes stay near zero under student routing at every epoch.
3. The extra-slot gap (student keeps 0.6–0.9 more slots than the teacher) barely shrinks with training. It is a property of the pre-mask target, not of length.

---

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD: caption-free student router + transport-plan distillation (StableMoE two-stage / Learning by Cheating), COCO N39. Neither arm passes the primary 3/3 rule. Both pass the pooled and the pre-declared object-axis readings, and both are robust in the global-differs stratum. PD1, one stage with the student used only at deployment, does it with retrieval UP (+.012, 3/3) and healthy codes. PD2 freezes the student at epoch 20 and trains under it: retrieval is higher still (+.022), but unique codes fall .09 on 3/3 seeds, so P-HEALTH fails and the slot tokens grow alike (cos .91). The student imitates the caption plan on only about half the patches, yet the deployed main-object codes become object-specific at about the K1d0 level

**Status:** 🟡 screen. PD1 passes the pooled and object-axis readings with retrieval and health intact, and fails the primary 3/3 by .007 on one seed. 🔴 for stage 2 (PD2 fails P-HEALTH). User decision 2026-10-13: "두 단계 고정 라우터 + 수송 계획 증류 (StableMoE·LbC) 을 시도해보자" (survey shortlist B.1).
- Pre-registration `stagePD/PREREGISTRATION.md`, written before any cell. It has two amendments: one before the arm cells (the smoke-check import order and the row count), and one after the cells (where three retrieval numbers come from).
- Cells 21:25–22:29 KST: 6 (seeds 42–44), all rc 0. Two per GPU on GPUs 0–2 because of a slot-ordering bug in the chain; it is fixed for later runs.
- Code is uncommitted. Pins: `stagePD/SOURCE_DIGESTS.txt` (cells), and `SOURCE_DIGESTS_amend2.txt` after the extraction-guard fix.
- Tests: `tests/test_free_router.py`, 32 tests; sandboxed mutant battery 15/15 killed; full suite with no new failure (38 known failures).
- Gate: the S1v Flickr cell's log.csv is byte-identical to the original. Smoke passed after amendment 1.
- Every arm checkpoint holds the 5 student tensors. All 12 runs (6 arms, 3 S2c bases, 3 K1d0 references) were re-scored on this tree.
- Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/` (`SUMMARY.md`, `summary_pd.json`, `RESULT.md`). Descriptive, n = 3, no test.

**Change (base + one delta):**
- PD1 = S2c + `--free_router anchors --lambda_plan_distill 1.0`.
- PD2 = PD1 + `--free_router_freeze_epoch 20`.

The student has 4 learned queries. With one cross-attention read over the image's own routing keys (detached), they produce the 4 local anchors. The unchanged Sinkhorn router turns these anchors into a plan, with the same epsilon, the same unbalanced marginals and the same adaptive top-p.

While captions route, the loss is a per-patch KL from the caption-routed pre-mask plan (the teacher, detached) to the student's plan. Only the student receives this gradient.

The student replaces the codebook-mean anchors wherever captions do not route. That covers deployment in both arms, and in PD2 it also covers training from epoch 20 on (stage 1 = epochs 0–19, stage 2 = epochs 20–39).

**Pre-registered endpoints (vs the S2c base, T = .18):**

| arm | ΔS_obj per seed | mean | primary 3/3 | pooled | ΔR primary-object per seed | object-axis (mean ≥ .18, 3/3 > 0) | global-differs 3/3 > 0 | ΔmAP@R | health |
|---|---|---|---|---|---|---|---|---|---|
| PD1 | +.443 / +.173 / +.235 | +.284 | fail (s43 .173) | pass | +1.00 / +.38 / +.39 | pass | yes | +.012 pass (3/3 up) | pass (dead 0, Δunique −.01..+.01) |
| PD2 | +.421 / +.088 / +.193 | +.234 | fail | pass | +1.04 / +.19 / +.17 | pass | yes | +.022 pass | **fail** (Δunique −.096 / −.085 / −.092) |
| PD2 − PD1 (stage-2 effect) | −.022 / −.085 / −.042 | −.050 | — | — | +.04 / −.19 / −.23 | — | — | +.010 | Δunique −.09 |
| K1d0 (reference, addendum 2) | +.407 / +.190 / +.408 | +.335 | pass | pass | +1.22 / +.41 / +.62 | pass | yes | −.001 | pass |

**Per-seed values (deployed codes, validation rows):**

| arm | mAP@R | unique | R primary [95 % CI] | R primary, person words removed / only | train/deploy agreement | deployed codeword S | D7c slot-1 mass on the object | slot cos | slot overlap | slot-code NMI | 4-slot unique |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S2c base | .6116 / .6079 / .6135 | .446 / .437 / .443 | −.47 / +.26 / +.15 | −.95, −.01 / +.28, +.22 / +.32, −.17 | .44 | −.05 / +.01 / +.05 | 1.11 / 1.16 / 1.08 | .68–.72 | .33–.36 | .67–.68 | .72–.76 |
| K1d0 | .6196 / .6109 / .5990 | .467 / .433 / .440 | +.75 / +.67 / +.77 | +.77, +.69 / +.73, +.51 / +.77, +.74 | .55–.57 | +.14 / +.09 / +.10 | 1.78 / 1.84 / 1.89 | .74–.78 | .34–.37 | .70–.71 | .73–.76 |
| PD1 | .6277 / .6209 / .6197 | .435 / .440 / .450 | +.53 [.41, .64] / +.64 / +.54 | +.60, +.34 / +.71, +.44 / +.59, +.42 | .60–.61 | +.14 / +.15 / +.13 | 1.91 / 1.89 / 1.69 | .78–.79 | .48–.50 | .73 | .74–.78 |
| PD2 | .6315 / .6361 / .6316 | .350 / .352 / .351 | +.57 / +.46 / +.31 | +.55, +.57 / +.42, +.51 / +.20, +.49 | .78–.79 | +.12 / +.16 / +.12 | 1.76 / 1.73 / 1.66 | .90–.91 | .53–.55 | .77–.78 | .65–.69 |

Student–teacher argmax agreement on patch rows (training log; chance .25) goes from .34–.37 at epoch 0 to .52 at epoch 39 for PD1, and to .57 at epoch 19 for PD2. The distillation KL at the end of stage 1 is .33 for PD1 at epoch 39 (eps .1) and .02 for PD2 at epoch 19 (eps .53).

**Readings.**
1. The pre-registered branch closest to the result is "PD1 good, stage 2 hurts". A distilled caption-free router used only at deployment makes the deployed main-object codes object-specific: own-slot sharing rises for non-person objects too (person words removed: base −.95/+.28/+.32 vs PD1 +.60/+.71/+.59). It lifts the deployed codeword S and the slot-1 object grounding (D7c 1.1 → 1.7–1.9) to K1d0's level, and it also lifts retrieval on 3/3 seeds. With K1d0 retrieval was −.001; with PD1 it is +.012.
2. The primary 3/3 rule fails on PD1 seed 43 by .007. As with K1d0 at N44, the secondary object axis is what dilutes S_obj (seed 43 secondary R +.105 vs base +.138).
3. The student copies the caption plan's argmax on only about half the patches, and the student routing is softer (effective slots per patch 2.7 vs 2.3; overlap .48 vs .34). The gain therefore does not come from reproducing the caption plan exactly. A reading consistent with these numbers, not tested: plan distillation gives the deployed router image-conditioned anchors that point the object slot at the object (D7c), which the codebook-mean anchors never do.
4. Stage 2 (training under the frozen student) buys retrieval (+.010 over PD1) and train/deploy agreement (.79), but makes the slot tokens alike (cos .91, NMI .78) and costs .09 unique codes. This is the same direction as T2, where the contrastive term on deployment-routed forwards collapsed the slots. When every loss is computed on caption-free routing, the slots lose what keeps them apart.
5. The text path stays load-bearing in PD1: the deployed router is a distillation of caption grounding, and captions remain the loss targets.

**Not done / next candidates (user decision):**
- the stability protocol for PD1 (COCO N44, NUS N4/N9, Flickr N4);
- PD1 + K1d0 together (both deployment-side levers; one adds a caption loss on the caption-free forward, the other the routing);
- a shorter or later stage 2.

---

## 2026-10-13 [analysis, branch text-diag-2026-09 — no training] Dataset image and label characteristics (Flickr25k, NUS-WIDE, MS-COCO; CIFAR-10 for contrast): what each benchmark's retrieval relevance is made of, and what that means for the text path

**Status:** 🟡 analysis (user request 2026-10-13 "각 데이터셋 별로 이미지 특징과 레이블 특징을 분석해"). Two independent agents worked from the setting1 split files: one ran local statistics, one did a literature survey with its own recount, and their counts agree. I re-checked the deciding numbers myself: COCO column order, base rates, base rate without the top label, and the one-bit floor. Records are in `/home/yschoi/GroundedDNA/result/analysis/textdiag_dataset_characteristics_20261013/` (`local_stats/`, `web_stats/`, `pair_heads/`). Descriptive, no test.

**Facts about the files the code reads** (`dataset/<ds>/setting1/*.txt`, relevance = share ≥ 1 label):
- **COCO:** the 80 columns are the category names in alphabetical order, not category-id order (3,000 of 3,000 rows match alphabetical in my check, 0 match id order). Train 10,000 is disjoint from the DB of 107,218, which deviates from HashNet, where train is drawn from the DB.
- **Flickr:** the column order is non-alphabetical and known only empirically. The DB is 23,000 and includes 419 label-free images. There are 42 label-free queries, which always score AP 0, so the maximum mAP@R is .979.
- **NUS:** query and train are sampled per class. Sky is 56 % of the query set vs 38 % of the DB. Single-label images are 16 % of queries vs 46 % of the DB.

| | Flickr25k | NUS-WIDE-21 | MS-COCO | CIFAR-10 |
|---|---|---|---|---|
| source | 25k "most interesting" CC Flickr photos 2007–08, aesthetic bias (MIR 2008) | Flickr, keyword-folder crawl, 240-px thumbnails (92 % upscaled for CLIP) | Flickr, deliberately non-iconic multi-object scenes (ECCV 2014) | 32×32 tiny images |
| labels | 24 "potential" concepts, one annotator per topic (MIR 2010) | 21 most frequent of 81 | 80 thing categories (no stuff, no scene) | 10 classes |
| label occurrences: person / objects+animals / scene / stuff / time-light | 25 / 28 / 12 / 26 / 5 % | 13 / 21 / 11 / 52 / 2 % | 19 / 81 / 0 / 0 / 0 % | 0 / 100 % |
| labels per DB image | 3.71 | 2.09 (query 3.33) | 2.93 | 1 |
| chance relevance (random query–DB pair) | .54 | .36 | .35 | .10 |
| one-bit "dominant label" mAP@5000 (my check, 600 queries) | .68 (people) | .65 (sky) | .61 (person) | — |
| relevance left without the dominant label | .51 | .27 | .09 (person = 76 % of relevance) | — |
| relevant pairs that share only scene/stuff/time labels | 63 % | 78 % | 0 % | — |
| dark images (mean luminance < .25) | 12–15 % (night label tracks darkness) | 6–9 % | 3–5 % | 3 % |
| where label words sit in s2v3 captions | person → object fields; scene/stuff/time → scene and global | stuff/scene → scene field (33 % vs 8 % in objects) | object fields (32–46 %); scene field 3–7 % | — |

**Readings for this line.**
1. Retrieval relevance means different things in each dataset. On COCO it is mostly "both images contain a person". On NUS it is mostly "both show sky, clouds or water". Flickr is a mixture with a very high floor. Every mAP@R should be read next to these floors. Our cells' validation mAP@R is computed on a different split, so it is not directly comparable to the one-bit floors above.
2. The K1d0 dataset split fits this picture. COCO labels and caption object fields agree, and K1d0 moves the COCO object slot strongly, for non-person objects too (person-split check above). On NUS the main-object field names trees and rocks (tree 32 % and rock 6 % of object-axis pairs), and the labels live in the scene field. So the object-axis endpoint measures a weak axis there, and an object-slot effect could not raise NUS retrieval in any case. This is a hypothesis, not tested.
3. Lighting and time words are labels on Flickr (night, sunset) and NUS (sunset), and they are among the top Flickr user tags (MIR 2008). This matches the v7 pilot: banning light/time words lowered image specificity only on Flickr and NUS. It supports a Flickr/NUS prompt that allows visible light/time words as scene modifiers.
4. The new s2v3 captions name labels about half as often as the old v4/v5b captions. Literal hits: Flickr 18.8 vs 37.5 %, NUS 40 vs 61 %. The old captions over-generate "dark/light/sky": "dark" appears in 43 % of old Flickr captions vs 10.5 % of new ones. Seven Flickr labels are category words that no caption uses (plant_life, structures, transport, …).
5. NUS images are small thumbnails, labels are partly noisy (Izadinia et al. 2015), and CLIP zero-shot is weakest on NUS among VOC/COCO/NUS (TaI-DPT 2023). Of the three datasets, NUS has the lowest ceiling for any image-only axis signal.

---

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ addendum 3, K1d0 stability (COCO N44, NUS N4 and N9, Flickr N4; S2c base): NOT stable by the pre-registered rule. The primary 3/3 reading fails in every setting. The declared pooled reading passes at COCO N44 (mean +.26, 3/3 > 0, robust, retrieval +.014) and at Flickr N4 (mean +.17, reported only), and fails at NUS N4 (mean −.03). At NUS N9 it passes only on a base seed outlier, and retrieval there is in the user zone (−.009). The claim level (pass at both COCO and both NUS lengths) is not met. Descriptive: on COCO the main-object axis moves strongly at both lengths, while on NUS nothing moves.

**Status:** 🔴 for "K1d0 is a stable result" (pre-registered claim level). 🟡 for the COCO-only mechanism observation (post hoc, see below). Pre-registration `stageK1/PREREGISTRATION.md` addendum 3, written 18:0x KST before the cells; user decision 2026-10-13 "후보 1의 안정성 확인을 진행". Cells 18:29–19:45 KST: 12 (K1d0 = S2c + `--text_code_kl_path notext --text_code_kl_share 0`, seeds 42–44), all rc 0. Tree = the stageT12 pin; post job verified the digests unchanged after the batch (`source_digest_recheck_d.txt`). Scoring is the same as addenda 1–2 and covers arm and base with the same tools at the same length: A3 v2 S2 axes with stratified readings and the v3 reference, d4d6, D7c, slot structure, and labels for evaluation only. Best copies pruned (24 files, 7.9 GB). Records are in `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/` (`SUMMARY_D.md`, `summary_k1d.json`, `RESULT_D.md`). The title line of `SUMMARY_D.md` was inherited from the addendum-1 reducer and is wrong; its numbers are the addendum-3 cells. The pooled reading below was computed from `summary_k1d.json` because the reducer did not print it. Descriptive, n = 3, no test.

**Pre-registered endpoints (S_obj = mean codon R over the kept object axes; COCO/Flickr primary+secondary, NUS primary):**

| setting (T) | ΔS_obj per seed | mean | primary 3/3 ≥ T | pooled (mean ≥ T, ≥2/3 > 0) | global-differs sign 3/3 | ΔmAP@R (P-RET) | health |
|---|---|---|---|---|---|---|---|
| COCO N39 (.18), addendum 2 | +.41 / +.19 / +.41 | +.33 | pass | pass | yes | −.001 pass | pass |
| COCO N44 (.18) | +.054 / +.304 / +.429 | +.262 | fail | pass | yes | +.014 pass | pass |
| NUS N4 (.15) | −.207 / +.047 / +.075 | −.028 | fail | fail | no | −.006 pass | pass |
| NUS N9 (.15) | +.727 / +.022 / −.144 | +.202 | fail | pass (base s42 R −.67 outlier) | no | −.009 user zone | pass |
| Flickr N4 (.10, reported) | +.120 / +.310 / +.076 | +.169 | fail | pass | yes | −.003 pass | pass |

**Mechanism (arm − base, means of 3 seeds; per-seed signs in brackets):**

| setting | train/deploy agreement | deployed codeword S | codon S (4 axes) | dead codes | slot-token cos | unique | label lift slot 1 (eval only) |
|---|---|---|---|---|---|---|---|
| COCO N44 | +.115 (3/3) | +.083 (3/3) | +.134 (3/3) | −.027 (3/3) | +.047 (3/3) | +.001 | 2.05 → 2.54 (3/3) |
| NUS N4 | +.042 (3/3) | +.087 (2/3) | +.088 (2/3) | −.014 | +.047 (3/3) | +.008 | 1.67 → 1.68 |
| NUS N9 | +.065 (3/3) | −.051 (1/3) | +.026 | −.036 (3/3) | +.082 (3/3) | +.008 | 1.58 → 1.62 |
| Flickr N4 | +.044 (3/3) | +.091 (3/3) | +.051 (3/3) | −.001 | +.051 (3/3) | −.021 | 1.57 → 1.54 |

**Per-axis primary-object R with each run's own 95 % bootstrap interval (post hoc reading, not an endpoint):**

| setting | base R per seed | K1d0 R per seed | own-slot lift base → K1d0 | other-slot lift |
|---|---|---|---|---|
| COCO N39 | (addendum 2 base) | +.75 / +.67 / +.77 | → 8.0–8.3× | 3.7–4.1× |
| COCO N44 | −.01 / +.03 / +.39 | +.83 / +.77 / +.97 (all intervals > +.6) | 4.3–5.4× → 8.6–9.2× | 3.5–4.7× (unchanged) |
| NUS N4 | +.24 / +.18 / +.21 | +.03 / +.22 / +.29 | 4.9–5.6× → 4.6–5.9× | 4.1–4.4× |
| NUS N9 | −.67 / +.31 / +.26 | +.06 / +.33 / +.12 | 2.3–5.3× → 4.5–5.8× | 3.9–4.5× |
| Flickr N4 | +.66 / +.35 / +.39 | +.50 / +.61 / +.43 | 4.1–5.6× → 4.8–5.5× | 2.8–3.3× |

On Flickr the gain is in the secondary-object axis (R base −.06 / −.13 / +.12 → K1d0 +.33 / +.24 / +.23). On COCO the secondary axis stays noisy (N44 s42 −.65). It is what pulls COCO N44 seed 42 under T, even though that seed's primary axis moved from −.01 to +.83.

**Readings.**
1. The pre-registered stability rule fails. K1d0 is not called a result, and the secondary-axis noise on COCO is not argued away after the fact.
2. Every setting has higher train/deploy code agreement, 12/12 seeds. Applying the caption loss to the caption-free pass does pull the deployed codes toward the caption-routed ones. On COCO this turns into image-to-image object sharing in slot 1: own-slot lift roughly doubles at both lengths, other slots stay the same, and COCO category lift rises 3/3. On NUS the agreement rises without any slot-specific sharing.
3. Slot-token cosine rises by .05–.08 everywhere, so the deployed slots grow more alike. The S gain on COCO happens despite that, not because the slots separate.
4. Candidate reasons for the dataset split, not tested: (a) training length (COCO 39–44 epochs vs NUS 4–9); (b) NUS images and tags are scene- and stuff-heavy, so the main-object caption field has less to anchor (the dataset-characteristics analysis of 2026-10-13 addresses this); (c) NUS base seeds vary more than the per-run intervals (base N9 s42 −.67 with interval [−.83, −.50]), so three seeds cannot settle a .15 change there.

**Not done:** a NUS length that matches COCO's step count; any change of the endpoint to the primary axis alone (that would be a new pre-registration).

**Post hoc check, same day (CPU, not an endpoint): is the COCO gain only "people photos"?** Half of the COCO main-object evaluation pairs come from the word "man" (52 %; woman 12 %, person 6 %). NUS pairs are led by tree 32 %, person 17 %, rock 6 %; Flickr by person 32 %, man 21 %, woman 14 % (`person_split/pair_heads.json`). The unchanged A3 v2 S2 scorer was rerun with one change to the object-axis noun rule. In one mode person words never define a pair; in the other only person words do (`person_split/a3_person_split.py`). In identity mode the wrapper reproduces the recorded value exactly (N44 s43 R .7662, 21,496 pairs).

| COCO main-object R per seed (95 % interval) | base S2c | K1d0 | mean Δ |
|---|---|---|---|
| N39, person words removed (6,048 pairs) | −.95 / +.28 / +.32 | +.77 / +.73 / +.77 (all intervals > +.58) | +.87 |
| N39, person words only (15,950 pairs) | −.01 / +.22 / −.17 | +.69 / +.51 / +.74 | +.63 |
| N44, person words removed | −.11 / −.03 / +.47 | +.78 / +.84 / +.81 (all intervals > +.63) | +.70 |
| N44, person words only | +.13 / +.11 / +.27 | +.91 / +.61 / +1.13 | +.72 |

Without person words, own-slot lift is 18–22× under K1d0 against 8–10× for the other slots; the base gives 4–14× against 8–11×. The COCO gain therefore holds for non-person objects and within person pairs alike. It is not a people detector. Outputs are in `person_split/`.

---

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ addendum 2 (COCO N39, S2c/S2n bases): the K1′d control WITHOUT sharing (K1d0 — the existing own-caption `text_code_kl` simply applied to the caption-free forward) passes P-DELTA_obj 3/3 (+.41 / +.19 / +.41, mean +.33; robust in the global-differs reading; retrieval −.001; health intact) and is at least as strong as K1d with sharing (mean +.28) — the lever is the PATH, not the cross-image soft target. Dense keys+values (K1dDV), the whitened strong temperature (K1dT1b) and colour-stripped captions (S2nK1d) add nothing on top (means +.12 / +.16 / +.10). One length, one dataset: the stability protocol decides

**Status:** 🟡 screen pass for K1d0 (one cell; the K1d screen also passed one cell and then failed the follow-up — same caution). 🔴 for the cross-image-sharing reading of K1′ at COCO N39: sharing adds nothing over the path alone (pre-registered reading of addendum 2). Pre-registration `stageK1/PREREGISTRATION.md` addendum 2 (written before the cells; user decision 2026-10-13 "1~4를 바로 시작"). Cells 2026-10-13 16:32–17:2x KST: 12 (seeds 42–44; K1d0 = S2c + `--text_code_kl_path notext --text_code_kl_share 0`; K1dDV = S2c on dense keys and values (`--routing_key_source packed_dense --patch_value_source dense`) + K1d; K1dT1b = S2c + K1d + `--cibhash_dynamic_tau_alpha 0.9 --cibhash_dynamic_tau_space transformed`; S2nK1d = S2n + K1d), all rc 0, flags verified in args.txt; no new code (tree = the stageT12 pin, unchanged after the batch); scoring as the K1′ stages (A3 v2 S2 axes with stratified readings, v3 reference for every arm; d4d6; D7c; slot structure; label-based secondary endpoint, evaluation only); best copies pruned (7.9 GB). Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/` (`SUMMARY_C.md`, `summary_k1c.json`). Descriptive, n = 3, no test.

**Per-seed values (deployed codes, validation rows):**

| arm | mAP@R per seed | unique | S_obj codon per seed | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | slot-token cos | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|---|
| S2c base | 0.6116 / 0.6079 / 0.6135 | 0.446 / 0.437 / 0.443 | -0.135 / +0.201 / +0.030 | -0.099 / +0.261 / +0.058 | +0.033 / +0.103 / +0.007 | -0.046 / +0.014 / +0.051 | 0.445 / 0.439 / 0.444 | 0.679 / 0.685 / 0.722 | 1.69 / 2.11 / 2.17 |
| S2n base | 0.6086 / 0.6088 / 0.6118 | 0.442 / 0.450 / 0.449 | +0.021 / +0.018 / +0.370 | +0.056 / +0.041 / +0.424 | +0.048 / +0.061 / +0.060 | -0.024 / -0.031 / +0.054 | 0.417 / 0.426 / 0.400 | 0.720 / 0.704 / 0.676 | 1.97 / 2.15 / 2.18 |
| S2cK1d (ref) | 0.6120 / 0.6063 / 0.6137 | 0.459 / 0.444 / 0.440 | +0.377 / +0.233 / +0.318 | +0.471 / +0.291 / +0.443 | +0.153 / +0.213 / +0.249 | +0.069 / +0.093 / +0.158 | 0.556 / 0.537 / 0.543 | 0.728 / 0.736 / 0.764 | 2.41 / 2.19 / 2.49 |
| S2cK1d0 | 0.6196 / 0.6109 / 0.5990 | 0.467 / 0.433 / 0.440 | +0.271 / +0.391 / +0.438 | +0.378 / +0.479 / +0.518 | +0.254 / +0.200 / +0.204 | +0.142 / +0.090 / +0.103 | 0.562 / 0.569 / 0.553 | 0.737 / 0.775 / 0.764 | 2.43 / 2.30 / 2.32 |
| S2cK1dDV | 0.6034 / 0.6138 / 0.6171 | 0.494 / 0.488 / 0.514 | +0.200 / +0.112 / +0.155 | +0.265 / +0.128 / +0.207 | +0.165 / +0.173 / +0.189 | +0.075 / +0.035 / +0.006 | 0.617 / 0.623 / 0.627 | 0.841 / 0.852 / 0.838 | 2.00 / 2.17 / 2.22 |
| S2cK1dT1b | 0.6118 / 0.6169 / 0.6052 | 0.462 / 0.466 / 0.476 | +0.158 / +0.286 / +0.123 | +0.228 / +0.325 / +0.126 | +0.180 / +0.143 / +0.046 | +0.092 / +0.058 / +0.009 | 0.552 / 0.534 / 0.564 | 0.760 / 0.742 / 0.771 | 2.04 / 2.15 / 2.19 |
| S2nK1d | 0.6150 / 0.6196 / 0.6048 | 0.456 / 0.460 / 0.467 | +0.121 / +0.253 / +0.325 | +0.203 / +0.307 / +0.388 | +0.198 / +0.228 / +0.167 | +0.075 / +0.076 / +0.118 | 0.543 / 0.542 / 0.511 | 0.732 / 0.760 / 0.730 | 2.32 / 2.31 / 2.10 |

**Verdicts (pre-registered; T = .18):**

| arm vs base | ΔS_obj codon per seed | mean | P-DELTA (3/3 ≥ .18) | pooled (mean ≥ .18 & 2/3 > 0) | Δ, global differs | ΔmAP@R (P-RET) | P-HEALTH | Δunique |
|---|---|---|---|---|---|---|---|---|
| S2cK1d0 vs S2c base | +0.407 / +0.190 / +0.408 | +0.335 | **pass** | pass | +0.478 / +0.218 / +0.461 | -0.0012 (pass) | pass | +0.021 / -0.004 / -0.003 |
| S2cK1dDV vs S2c base | +0.335 / -0.089 / +0.125 | +0.124 | fail | fail | +0.365 / -0.133 / +0.149 | +0.0004 (pass) | pass | +0.048 / +0.052 / +0.071 |
| S2cK1dT1b vs S2c base | +0.293 / +0.084 / +0.093 | +0.157 | fail | fail | +0.328 / +0.064 / +0.068 | +0.0003 (pass) | pass | +0.016 / +0.030 / +0.033 |
| S2nK1d vs S2n base | +0.100 / +0.235 / -0.045 | +0.097 | fail | fail | +0.147 / +0.266 / -0.035 | +0.0034 (pass) | pass | +0.014 / +0.010 / +0.018 |
| S2cK1d (ref) vs S2c base | +0.512 / +0.032 / +0.288 | +0.277 | fail | pass | +0.571 / +0.030 / +0.385 | -0.0003 (pass) | pass | +0.013 / +0.007 / -0.003 |

**Mechanism.** (1) D7c slot-1 mass ratio on the named object (deployed, chance 1): K1d0 1.78 / 1.84 / 1.89 (the highest and most consistent of the line; K1d 1.82 / 1.81 / 1.61; S2c base 1.11 / 1.16 / 1.08), K1dDV 1.31 / 1.25 / 1.19, K1dT1b 1.38 / 1.18 / 1.26, S2nK1d 1.43 / 1.42 / 1.59. (2) K1d0 lifts the train/deploy agreement (.44 → .55–.57) and the deployed codeword S (+.14 / +.09 / +.10) as much as K1d; its `text_code_kl` value on the caption-free path is .80 vs .54 on the caption path of the base (the deployment-routed tokens start further from the caption's codewords). (3) Dense keys+values with the v3 captions raise unique codes (+.05–.07, dead 0) and agreement (.62) but make the slots more alike (cos .84) and dilute the object-slot gain; the whitened strong temperature keeps the gain's sign on 3/3 (+.29 / +.08 / +.09) without adding to it; colour stripping does not help on COCO.

**Reading.** At COCO N39 the effective change is not the cross-image soft target but WHERE the existing own-caption text→code term acts: applied to the deployment-routed slot tokens, the term that already existed in B1 makes the deployed object-slot codes element-specific, ground slot 1 on the named object (1.8×) and costs no retrieval. This is simpler than K1′ (no new target, one path flag) and fits the line's diagnosis (the gap was the caption-routed → deployment transfer; Stage S2 mechanism 1, S1v reading 3). The K1d follow-up showed that a one-cell 3/3 pass can fail at N44/NUS, so K1d0 needs the same stability protocol (COCO N44, NUS N4/N9, Flickr N4) before anything is called a result.

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage T1/T2: the text-similarity contrastive temperature (v42) strengthened (α .3 → .9; raw or whitened caption space) and the per-slot contrastive moved half onto the caption-free (deployment) forwards. No arm passes the primary rule or the declared pooled reading; the whitened-space strong temperature (T1b) gives a modest consistent lift (+.29 / −.06 / +.12, mean +.11); the deployment-path contrastive (T2) makes the four slot tokens nearly identical (cos .68–.72 → .90–.92) and removes dead codes without moving the object-slot codes. The soft-shared target on the deployment path (K1′d) stays the only lever that meets the pooled reading (mean +.28)

**Status:** 🔴 both routes fail the pre-registered rules on the S2c base at COCO N39 (`stageT12/PREREGISTRATION.md`, written before any cell; user decision 2026-10-13 "T1+T2 를 병행하고 결과를 보자"). 🟡 T1b as a weak, retrieval-free direction. The recipe already modulates the per-slot two-view contrastive temperature by raw caption cosine (τ_ij = .3·(1 + .3·cos); on the current captions τ spans .31–.39, max/min 1.1–1.25). Code (uncommitted; `stageT12/SOURCE_DIGESTS.txt` pins 174 files): `--cibhash_dynamic_tau_space {raw, transformed}`, `--cibhash_path {text, notext, both}` + `--cibhash_notext_weight` (the contrastive on two extra caption-free forwards of the two views, EMA write and revival skipped once each; the dynamic-τ caption features stay the caption path's; one term either way). `tests/test_cibhash_path.py` 16 pass; sandboxed mutants 7/7 killed; full suite 1,600 pass / 38 known failures / 0 new; gate `td1_flickr_Tgate_s42` (defaults) byte-identical to `td1_flickr_S1v_N4_s42`; smoke `td1_coco_Tsmoke_s42` flags and loss column verified. Cells 2026-10-13 14:50–15:40 KST: 12 (S2c base, COCO N39, seeds 42–44; T1a α .9 raw; T1b α .9 whitened; T2a `both .5` with the recipe τ; T2b `both .5` + α .9 whitened), all rc 0; scoring as the K1′ stages (A3 v2 S2 axes with the stratified readings, v3 reference; d4d6; D7c; slot structure; label-based secondary endpoint, evaluation only); best copies pruned (8.5 GB); digests unchanged. Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageT12_dynamic_tau_20261013/`. Descriptive, n = 3, no test.

**Per-seed values (deployed codes, validation rows; S_obj = mean codon R over primary + secondary; K1d = the K1′ screen's gate-ON K1′d cells as the comparison row):**

| arm | mAP@R per seed | unique | dead | S_obj codon per seed | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | slot-token cos | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.6116 / 0.6079 / 0.6135 | 0.446 / 0.437 / 0.443 | 0.041 / 0.042 / 0.031 | -0.135 / +0.201 / +0.030 | -0.099 / +0.261 / +0.058 | +0.033 / +0.103 / +0.007 | -0.046 / +0.014 / +0.051 | 0.445 / 0.439 / 0.444 | 0.679 / 0.685 / 0.722 | 1.69 / 2.11 / 2.17 |
| K1d (ref) | 0.6120 / 0.6063 / 0.6137 | 0.459 / 0.444 / 0.440 | 0.009 / 0.011 / 0.013 | +0.377 / +0.233 / +0.318 | +0.471 / +0.291 / +0.443 | +0.153 / +0.213 / +0.249 | +0.069 / +0.093 / +0.158 | 0.556 / 0.537 / 0.543 | 0.728 / 0.736 / 0.764 | 2.41 / 2.19 / 2.49 |
| T1a | 0.6160 / 0.6108 / 0.6031 | 0.426 / 0.452 / 0.454 | 0.066 / 0.067 / 0.067 | -0.002 / -0.111 / +0.104 | +0.016 / -0.107 / +0.148 | -0.018 / +0.005 / +0.049 | -0.032 / -0.028 / -0.028 | 0.318 / 0.317 / 0.324 | 0.675 / 0.660 / 0.656 | 1.98 / 1.91 / 2.10 |
| T1b | 0.6282 / 0.6108 / 0.6016 | 0.441 / 0.436 / 0.433 | 0.020 / 0.023 / 0.023 | +0.156 / +0.137 / +0.147 | +0.213 / +0.183 / +0.140 | +0.083 / +0.050 / +0.052 | +0.002 / +0.046 / -0.103 | 0.445 / 0.466 / 0.449 | 0.739 / 0.731 / 0.699 | 2.09 / 2.15 / 1.99 |
| T2a | 0.6131 / 0.6250 / 0.6036 | 0.422 / 0.402 / 0.423 | 0.006 / 0.005 / 0.011 | -0.053 / +0.182 / -0.039 | -0.027 / +0.164 / +0.003 | +0.092 / +0.074 / +0.047 | +0.079 / +0.022 / -0.072 | 0.519 / 0.532 / 0.484 | 0.908 / 0.902 / 0.895 | 1.86 / 2.18 / 1.52 |
| T2b | 0.6205 / 0.6252 / 0.6144 | 0.410 / 0.416 / 0.436 | 0.005 / 0.005 / 0.005 | +0.084 / +0.147 / +0.137 | +0.105 / +0.186 / +0.188 | +0.086 / +0.076 / +0.061 | -0.043 / -0.060 / +0.009 | 0.554 / 0.540 / 0.536 | 0.925 / 0.908 / 0.915 | 2.05 / 2.07 / 2.17 |

**Verdicts (pre-registered):**

| arm vs S2c base | ΔS_obj codon per seed | mean | P-DELTA (3/3 ≥ .18) | pooled secondary (mean ≥ .18 & 2/3 > 0) | Δ, global differs | ΔmAP@R (P-RET) | P-HEALTH |
|---|---|---|---|---|---|---|---|
| K1d (ref) | +0.512 / +0.032 / +0.288 | +0.277 | fail | pass | +0.571 / +0.030 / +0.385 | -0.0003 (pass) | pass |
| T1a | +0.133 / -0.312 / +0.074 | -0.035 | fail | fail | +0.115 / -0.368 / +0.091 | -0.0010 (pass) | pass |
| T1b | +0.291 / -0.065 / +0.117 | +0.115 | fail | fail | +0.312 / -0.079 / +0.083 | +0.0025 (pass) | pass |
| T2a | +0.082 / -0.019 / -0.070 | -0.002 | fail | fail | +0.072 / -0.097 / -0.055 | +0.0029 (pass) | pass |
| T2b | +0.219 / -0.054 / +0.107 | +0.091 | fail | fail | +0.205 / -0.075 / +0.130 | +0.0090 (pass) | pass |

**Mechanism.** (1) D7c slot-1 mass ratio on the named object (deployed, chance 1): T1a [1.07, 0.99, 1.04], T1b [0.95, 1.18, 1.22], T2a [1.08, 1.1, 0.86], T2b [1.14, 1.13, 1.03] vs the base 1.11 / 1.16 / 1.08 and K1d 1.82 / 1.81 / 1.61. (2) T1a (strong τ in RAW caption space) lowers the train/deploy codeword agreement from .44 to .32 and leaves S_obj at the base level: in raw space the modulation follows the common short-phrase component rather than the element. T1b (the same strength in the whitened space) keeps agreement at .45–.47, lifts S_obj on 2/3 seeds (+.29 / −.06 / +.12) and costs nothing in retrieval (+.0025); it is the one temperature setting with a positive mean, below the pooled bar. (3) T2 (half the contrastive on the deployment-routed forwards) raises the agreement to .48–.55 and removes dead codes (.03–.04 → .005) but collapses the local slot tokens towards each other (cos .68–.72 → .90–.92; unique −.02 to −.04): a two-view instance contrastive under the single codebook-mean anchor set pulls all four slots to the same image-level solution — the opposite of what the per-slot structure needs — so S_obj does not move (T2a mean −.00, T2b +.09 only through the T1b component). (4) K1′d on the same base and seeds: S_obj +.51 / +.03 / +.29 (mean +.28, pooled reading met, retrieval −.0003), slot cos .73–.76. The soft-shared TARGET on the deployment path moves the codes; softening the REPULSION (T1) or moving the instance contrastive to that path (T2) does not.

**Reading.** The temperature route as a device for the cross-image direction is answered on this base: strengthening it to the point where τ varies 2.5× within a batch changes little (and hurts if measured in raw space), and applying the instance contrastive to the deployment forwards destroys slot separation. The pre-registered table's third row applies ("the temperature route does not make deployed slot codes element-specific at this strength/path; K1′ remains the only positive lever"). T1b's whitened-space modulation is retrieval-free and could ride along with K1′d, but it is not a lever on its own. Not a paper result; nothing adopted.

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ follow-up (COCO N44, NUS N4/N9, Flickr N4; S2c base): the pre-registered stability rule is NOT met — no arm passes P-DELTA_obj on 3/3 seeds at a second length or on NUS; the direction is consistent (K1dG0 − G0 ≥ T on 9 of 12 seed–cells, positive 10/12, mean +.21; K1d − base positive 11/12) but the per-seed spread is as large as T. Retrieval: K1d (gate ON) costs nothing (COCO N44 +.020, NUS ±.002, Flickr −.003); the gate-OFF arms cost −.003 to −.015. Not a result; a seed extension with a pooled rule is the honest next step

**Status:** 🔴 for the claim-level bar of addendum 1 (pass at N39 AND N44 on COCO and on NUS at both lengths): fails. 🟡 as a consistent direction worth a pre-registered seed extension. Pre-registration `stageK1/PREREGISTRATION.md` addendum 1 (written before these cells). Cells 2026-10-13 00:59–02:3x KST: 36 (S2c base; arms G0 = `--disable_global_gate`, K1d = `--text_code_kl_share 0.5 --text_code_kl_share_tau 0.025 --text_code_kl_path notext`, K1dG0 = both; COCO N44, NUS N4 and N9, Flickr N4; seeds 42–44; the Stage S2 S2c cells as the gate-ON base), all rc 0; scoring as the screen (A3 v2 S2 axes + stratified readings, v3 reference, `stageK1/gstrat_b`; d4d6; D7c; slot structure; the label-based secondary endpoint); 72 best-checkpoint copies pruned (23.6 GB); source digests unchanged. Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/` (`SUMMARY_B.md`, `summary_k1b.json`). Descriptive, n = 3 per cell, no test.

**Per-seed values (deployed codes, validation rows; S_obj = mean codon R over the kept object axes — COCO/Flickr primary + secondary, NUS primary; label lift = slot-1 codon agreement lift on label-sharing pairs, evaluation only):**

| cell | arm | mAP@R per seed | S_obj codon per seed | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|
| coco_N44 | base | 0.6080 / 0.6000 / 0.5953 | +0.034 / +0.106 / +0.149 | +0.108 / +0.113 / +0.145 | +0.063 / +0.116 / +0.034 | -0.018 / -0.008 / -0.037 | 0.438 / 0.436 / 0.452 | 2.14 / 1.93 / 2.07 |
| coco_N44 | G0 | 0.5885 / 0.5949 / 0.5991 | +0.113 / -0.151 / -0.014 | +0.063 / -0.090 / -0.000 | +0.023 / +0.012 / +0.029 | -0.012 / -0.005 / +0.003 | 0.398 / 0.406 / 0.397 | 1.37 / 1.60 / 1.73 |
| coco_N44 | K1d | 0.6243 / 0.6265 / 0.6111 | +0.070 / +0.243 / +0.152 | +0.098 / +0.344 / +0.203 | +0.104 / +0.227 / +0.168 | +0.102 / +0.147 / +0.068 | 0.542 / 0.536 / 0.524 | 2.25 / 2.55 / 2.13 |
| coco_N44 | K1dG0 | 0.6017 / 0.5968 / 0.5739 | +0.393 / +0.287 / +0.140 | +0.409 / +0.297 / +0.199 | +0.157 / +0.166 / +0.064 | +0.143 / +0.151 / +0.018 | 0.539 / 0.521 / 0.527 | 1.78 / 1.83 / 2.09 |
| nus_N4 | base | 0.7314 / 0.7205 / 0.7091 | +0.237 / +0.175 / +0.213 | +0.221 / +0.069 / +0.246 | -0.094 / +0.149 / +0.027 | -0.080 / -0.051 / -0.072 | 0.447 / 0.448 / 0.443 | 1.72 / 1.71 / 1.57 |
| nus_N4 | G0 | 0.7165 / 0.7108 / 0.7104 | +0.137 / +0.113 / +0.077 | +0.136 / +0.102 / +0.060 | +0.010 / +0.095 / -0.019 | +0.017 / -0.015 / -0.049 | 0.440 / 0.452 / 0.443 | 1.68 / 1.59 / 1.67 |
| nus_N4 | K1d | 0.7160 / 0.7282 / 0.7212 | +0.141 / +0.242 / +0.112 | +0.179 / +0.230 / +0.100 | +0.142 / +0.112 / -0.017 | -0.068 / -0.010 / -0.060 | 0.489 / 0.477 / 0.489 | 1.61 / 1.64 / 1.68 |
| nus_N4 | K1dG0 | 0.7082 / 0.7208 / 0.7180 | +0.569 / +0.082 / +0.232 | +0.634 / +0.116 / +0.204 | +0.183 / +0.278 / +0.076 | +0.071 / +0.085 / -0.055 | 0.474 / 0.471 / 0.455 | 1.63 / 1.59 / 1.64 |
| nus_N9 | base | 0.7192 / 0.7038 / 0.7153 | -0.671 / +0.305 / +0.263 | -0.637 / +0.351 / +0.336 | -0.126 / +0.286 / +0.022 | -0.177 / +0.155 / +0.012 | 0.420 / 0.447 / 0.430 | 1.51 / 1.62 / 1.61 |
| nus_N9 | G0 | 0.6966 / 0.7021 / 0.7060 | -0.099 / -0.021 / -0.094 | -0.127 / -0.070 / -0.073 | +0.108 / +0.075 / +0.057 | +0.046 / +0.032 / -0.030 | 0.410 / 0.433 / 0.417 | 1.43 / 1.57 / 1.48 |
| nus_N9 | K1d | 0.7167 / 0.7161 / 0.7068 | +0.315 / +0.448 / +0.391 | +0.402 / +0.529 / +0.459 | +0.212 / +0.173 / +0.085 | +0.030 / -0.018 / -0.051 | 0.473 / 0.491 / 0.483 | 1.65 / 1.65 / 1.59 |
| nus_N9 | K1dG0 | 0.7120 / 0.7126 / 0.6882 | +0.341 / +0.061 / -0.100 | +0.393 / +0.143 / -0.118 | +0.184 / +0.069 / -0.027 | -0.013 / +0.169 / -0.067 | 0.433 / 0.467 / 0.465 | 1.55 / 1.72 / 1.47 |
| flickr25k_N4 | base | 0.7670 / 0.7620 / 0.7479 | +0.298 / +0.111 / +0.253 | +0.376 / +0.120 / +0.256 | +0.218 / +0.101 / +0.198 | +0.082 / +0.023 / +0.008 | 0.576 / 0.564 / 0.557 | 1.67 / 1.46 / 1.58 |
| flickr25k_N4 | G0 | 0.7482 / 0.7491 / 0.7345 | -0.153 / +0.099 / +0.177 | -0.166 / +0.083 / +0.163 | -0.010 / -0.066 / +0.122 | -0.024 / -0.024 / +0.019 | 0.537 / 0.509 / 0.521 | 1.60 / 1.54 / 1.41 |
| flickr25k_N4 | K1d | 0.7601 / 0.7646 / 0.7440 | +0.440 / +0.518 / +0.249 | +0.526 / +0.630 / +0.254 | +0.290 / +0.271 / +0.138 | +0.034 / +0.069 / +0.008 | 0.599 / 0.619 / 0.581 | 1.58 / 1.57 / 1.48 |
| flickr25k_N4 | K1dG0 | 0.7598 / 0.7522 / 0.7488 | +0.000 / +0.400 / +0.349 | +0.010 / +0.432 / +0.393 | +0.043 / +0.257 / +0.209 | +0.083 / +0.191 / +0.106 | 0.600 / 0.599 / 0.586 | 1.54 / 1.57 / 1.52 |

**Verdicts (pre-registered; 3/3 seeds ≥ T; K1d against the gate-ON base, K1dG0 against G0):**

| cell (T) | arm vs base | ΔS_obj codon per seed | P-DELTA_obj | Δ, global differs | ΔmAP@R (P-RET) | P-HEALTH |
|---|---|---|---|---|---|---|
| coco_N44 (0.18) | G0 vs base | +0.079 / -0.258 / -0.164 | fail | -0.044 / -0.203 / -0.145 | -0.0069 (pass) | pass |
| coco_N44 (0.18) | K1d vs base | +0.036 / +0.137 / +0.003 | fail | -0.010 / +0.231 / +0.058 | +0.0195 (pass) | pass |
| coco_N44 (0.18) | K1dG0 vs G0 | +0.280 / +0.438 / +0.155 | fail | +0.345 / +0.387 / +0.200 | -0.0034 (pass) | pass |
| nus_N4 (0.15) | G0 vs base | -0.100 / -0.062 / -0.137 | fail | -0.085 / +0.033 / -0.186 | -0.0078 (pass) | pass |
| nus_N4 (0.15) | K1d vs base | -0.096 / +0.068 / -0.102 | fail | -0.042 / +0.161 / -0.147 | +0.0015 (pass) | pass |
| nus_N4 (0.15) | K1dG0 vs G0 | +0.432 / -0.031 / +0.155 | fail | +0.498 / +0.014 / +0.144 | +0.0031 (pass) | pass |
| nus_N9 (0.15) | G0 vs base | +0.572 / -0.327 / -0.357 | fail | +0.510 / -0.421 / -0.408 | -0.0112 (user zone) | pass |
| nus_N9 (0.15) | K1d vs base | +0.985 / +0.142 / +0.128 | fail | +1.039 / +0.178 / +0.123 | +0.0004 (pass) | pass |
| nus_N9 (0.15) | K1dG0 vs G0 | +0.440 / +0.082 / -0.006 | fail | +0.519 / +0.214 / -0.045 | +0.0027 (pass) | pass |
| flickr25k_N4 (0.1) | G0 vs base | -0.451 / -0.013 / -0.076 | fail | -0.542 / -0.037 / -0.094 | -0.0151 (user zone) | pass |
| flickr25k_N4 (0.1) | K1d vs base | +0.142 / +0.407 / -0.004 | fail | +0.150 / +0.510 / -0.002 | -0.0027 (pass) | pass |
| flickr25k_N4 (0.1) | K1dG0 vs G0 | +0.154 / +0.302 / +0.172 | pass | +0.176 / +0.349 / +0.230 | +0.0096 (pass) | pass |

**Reading.** (1) The screen's passing configuration (S2c + K1dG0) does not repeat at the pre-registered bar: COCO N44 +.28 / +.44 / +.15 (one seed under .18), NUS N4 +.43 / −.03 / +.16, NUS N9 +.44 / +.08 / −.01; Flickr N4 passes (+.15 / +.30 / +.17, reported only). Pooled over the four follow-up cells, K1dG0 − G0 is ≥ T on 9/12 and positive on 10/12 seed–cells (mean +0.214); K1d − base is positive on 11/12 (mean +0.154) with NUS N9 at +.99 / +.14 / +.13 and Flickr at +.14 / +.41 / −.00. The per-seed spread (SD ≈ .15–.25 within a cell) is of the order of T, as first noted at Stage S1, so a 3/3-per-cell rule cannot be met by an effect of this size with three seeds; no pooled rule was pre-registered, so none is applied. (2) The gate: the gate-OFF advantage seen on COCO N39 is not general — on NUS N9 and Flickr N4 the gate-ON K1d has the higher absolute S_obj (NUS N9 .32 / .45 / .39 vs .34 / .06 / −.10; Flickr .44 / .52 / .25 vs .00 / .40 / .35) and K1dG0 is the more seed-erratic arm there. (3) Retrieval: K1d (gate ON) is free — COCO N44 +.020 (.6010 → .6206; S1b at N44 .6336), NUS +.002 / +.000, Flickr −.003 — while G0 costs −.007 to −.015 and K1dG0 −.003 to −.015 against the gate-ON base. (4) Mechanism holds everywhere: train/deploy agreement .42–.45 → .47–.54 under K1d on every cell; deployed codeword S positive on COCO N44 K1d (+.10 / +.15 / +.07) and K1dG0; the 4-axis codon S rises in 11/12 K1d cells. (5) Honest standing: K1′ on the deployment path is the only intervention of this line that moves the deployed object-slot codes in the pre-registered direction on every dataset; its size (≈ +.2–.3 codon S_obj against ≈ +.0–.2 for the base) is at the noise level of a three-seed cell. Options for the user: a pre-registered seed extension (seeds 45–47 on S2c {base, G0, K1d, K1dG0} at COCO N39/N44 and NUS N4/N9 with a pooled rule declared first), K1d on richer axis captions (the v5/v6 line), or closing the arm.

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ screen (COCO N39): the soft-shared text→code target applied to the caption-free (deployment) forward, with the global gate OFF, makes the deployed object-slot codes element-specific on the S2 caption base — P-DELTA_obj passes 3/3 (+.47 / +.58 / +.47 vs the gate-OFF base; +.55 / +.19 / +.38 vs the gate-ON base), retrieval within −.005, health intact, the gain survives the global-stratified reading; on the S1v base (old captions) no arm passes; the N44 / NUS follow-up decides whether this is a result

**Status:** 🟡 screen passed on one base at one length; the pre-registered stability rule (N44 and NUS) is running (addendum 1). Nothing adopted yet; the gate-OFF requirement is a structural change for the user. Pre-registration `stageK1/PREREGISTRATION.md` (written before any cell; addendum 1 before the follow-up). User decisions 2026-10-10/12: target = the full axis phrase with soft sharing; gate 2×2; COCO categories evaluation-only; bases S1v and S2c. Code (uncommitted; `stageK1/SOURCE_DIGESTS.txt` pins 173 files, the 4 edited sources differ from the S1v pin): `--text_code_kl_share` (target_i = .5 p_t(i) + .5 Σ_j w_ij p_t(j), w = softmax over the other caption-bearing batch rows of the whitened caption-feature cosine / τ₂ = .025 — the pre-check's ≈ 3 effective mates), `--text_code_kl_path notext` (the whole term on an extra caption-free forward of the same view, every cached step, train and val; the quantizer's EMA write and revival skipped once so the forward changes no codebook state; term count unchanged), `--disable_global_gate` (existing). `tests/test_text_code_kl_share.py` 30 pass; sandboxed mutants 11/11 killed; full suite 1,584 pass / 38 known failures / 0 new; gate `td1_flickr_K1gate_s42` (defaults) byte-identical to `td1_flickr_S1v_N4_s42`; smoke `td1_coco_K1smoke_s42` (1 epoch) flags and loss column verified. Cells 2026-10-12 21:48–00:4x KST: 30 (bases S1v = dense keys+values with the old V5b captions, S2c = the S1b model with the v3 axis captions; arms G0 = gate OFF, K1t = sharing on the caption path, K1tG0, K1d = sharing on the caption-free forward, K1dG0; seeds 42–44; COCO N39), all rc 0; scoring: A3 v2 with the stratified readings (`precheck/global_stratified.py`; V5b reference and plain axes for S1v, v3 reference and S2 axes for S2c), d4d6, D7c, slot structure, the label-based secondary endpoint (`stageK1/label_codon_agreement.py`, evaluation only); best-checkpoint copies pruned (20.3 GB); source digests unchanged. Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/`. Descriptive, n = 3, no test.

**Per-seed values (deployed codes, validation rows; S_obj = mean codon R over primary + secondary; label lift = codon agreement lift of slot 1 on COCO-category pairs):**

| base | arm | mAP@R per seed | unique | S_obj codon | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|---|
| S1v | base | 0.6280 / 0.6247 / 0.6358 | 0.425 / 0.428 / 0.429 | -0.008 / +0.039 / +0.024 | +0.028 / +0.065 / +0.029 | -0.010 / +0.030 / +0.046 | -0.024 / +0.080 / +0.022 | 0.585 / 0.593 / 0.596 | 1.99 / 2.09 / 2.32 |
| S1v | G0 | 0.6005 / 0.6068 / 0.6053 | 0.463 / 0.460 / 0.454 | -0.196 / -0.118 / -0.151 | -0.165 / -0.086 / -0.156 | -0.029 / -0.029 / +0.005 | -0.041 / -0.067 / -0.043 | 0.569 / 0.594 / 0.562 | 1.58 / 1.52 / 1.30 |
| S1v | K1t | 0.6271 / 0.6239 / 0.6320 | 0.434 / 0.454 / 0.446 | +0.071 / +0.079 / +0.047 | +0.095 / +0.116 / +0.053 | +0.018 / +0.076 / +0.025 | -0.036 / +0.013 / +0.044 | 0.623 / 0.616 / 0.601 | 2.23 / 2.12 / 2.19 |
| S1v | K1tG0 | 0.5989 / 0.5915 / 0.5953 | 0.476 / 0.482 / 0.475 | +0.061 / -0.008 / +0.070 | +0.077 / +0.008 / +0.063 | -0.005 / -0.016 / +0.032 | +0.011 / -0.032 / +0.069 | 0.594 / 0.599 / 0.595 | 1.62 / 1.61 / 1.70 |
| S1v | K1d | 0.6450 / 0.6316 / 0.6330 | 0.428 / 0.433 / 0.445 | +0.056 / +0.008 / +0.138 | +0.070 / -0.006 / +0.166 | +0.020 / +0.052 / +0.017 | +0.060 / -0.001 / -0.009 | 0.645 / 0.652 / 0.646 | 2.23 / 2.27 / 2.37 |
| S1v | K1dG0 | 0.5813 / 0.5879 / 0.5932 | 0.482 / 0.485 / 0.475 | +0.079 / +0.011 / -0.009 | +0.086 / +0.003 / +0.002 | +0.029 / -0.000 / +0.039 | +0.025 / -0.024 / +0.028 | 0.643 / 0.645 / 0.640 | 1.82 / 1.51 / 1.76 |
| S2c | base | 0.6116 / 0.6079 / 0.6135 | 0.446 / 0.437 / 0.443 | -0.135 / +0.201 / +0.030 | -0.099 / +0.261 / +0.058 | +0.033 / +0.103 / +0.007 | -0.046 / +0.014 / +0.051 | 0.445 / 0.439 / 0.444 | 1.69 / 2.11 / 2.17 |
| S2c | G0 | 0.6147 / 0.5948 / 0.6040 | 0.461 / 0.461 / 0.436 | -0.058 / -0.187 / -0.056 | -0.106 / -0.183 / -0.058 | -0.077 / -0.028 / +0.022 | -0.076 / -0.073 / -0.023 | 0.437 / 0.402 / 0.402 | 1.99 / 1.44 / 1.63 |
| S2c | K1t | 0.6184 / 0.6076 / 0.6032 | 0.445 / 0.434 / 0.429 | +0.162 / +0.174 / +0.292 | +0.161 / +0.209 / +0.353 | +0.114 / +0.124 / +0.109 | -0.037 / +0.021 / -0.056 | 0.497 / 0.492 / 0.460 | 1.94 / 2.08 / 2.25 |
| S2c | K1tG0 | 0.5950 / 0.5928 / 0.5802 | 0.441 / 0.429 / 0.453 | +0.004 / +0.229 / +0.052 | -0.002 / +0.194 / +0.111 | +0.066 / +0.013 / +0.051 | -0.001 / -0.017 / -0.009 | 0.440 / 0.465 / 0.457 | 1.42 / 1.71 / 1.59 |
| S2c | K1d | 0.6120 / 0.6063 / 0.6137 | 0.459 / 0.444 / 0.440 | +0.377 / +0.233 / +0.318 | +0.471 / +0.291 / +0.443 | +0.153 / +0.213 / +0.249 | +0.069 / +0.093 / +0.158 | 0.556 / 0.537 / 0.543 | 2.41 / 2.19 / 2.49 |
| S2c | K1dG0 | 0.5975 / 0.5994 / 0.6025 | 0.459 / 0.462 / 0.468 | +0.412 / +0.393 / +0.412 | +0.439 / +0.432 / +0.495 | +0.154 / +0.145 / +0.140 | +0.100 / +0.067 / +0.107 | 0.509 / 0.520 / 0.517 | 2.14 / 2.08 / 2.38 |

**Verdicts (pre-registered; T = .18, 3/3 seeds; K1t/K1d against the gate-ON base, K1tG0/K1dG0 against G0):**

| base | arm | ΔS_obj codon per seed | P-DELTA_obj | ΔS_obj, global differs | P-ROBUST (gate ON) | ΔmAP@R mean (P-RET) | P-HEALTH | Δlabel lift slot 1 |
|---|---|---|---|---|---|---|---|---|
| S1v | G0 vs base (gate ON) | -0.188 / -0.157 / -0.176 | fail | -0.193 / -0.151 / -0.185 | n/a | -0.0253 (user zone) | pass | -0.42 / -0.57 / -1.02 |
| S1v | K1t vs base (gate ON) | +0.079 / +0.040 / +0.023 | fail | +0.067 / +0.051 / +0.024 | True | -0.0018 (pass) | pass | +0.23 / +0.03 / -0.13 |
| S1v | K1tG0 vs G0 | +0.257 / +0.110 / +0.222 | fail | +0.242 / +0.094 / +0.219 | n/a | -0.0090 (user zone) | pass | +0.04 / +0.09 / +0.40 |
| S1v | K1d vs base (gate ON) | +0.064 / -0.031 / +0.113 | fail | +0.042 / -0.071 / +0.137 | False | +0.0070 (pass) | pass | +0.24 / +0.18 / +0.05 |
| S1v | K1dG0 vs G0 | +0.275 / +0.129 / +0.143 | fail | +0.251 / +0.089 / +0.158 | n/a | -0.0167 (user zone) | pass | +0.25 / -0.01 / +0.47 |
| S2c | G0 vs base (gate ON) | +0.077 / -0.388 / -0.086 | fail | -0.007 / -0.445 / -0.116 | n/a | -0.0065 (pass) | pass | +0.30 / -0.67 / -0.54 |
| S2c | K1t vs base (gate ON) | +0.297 / -0.028 / +0.262 | fail | +0.260 / -0.052 / +0.295 | False | -0.0012 (pass) | pass | +0.26 / -0.03 / +0.09 |
| S2c | K1tG0 vs G0 | +0.062 / +0.415 / +0.108 | fail | +0.105 / +0.377 / +0.169 | n/a | -0.0152 (user zone) | pass | -0.57 / +0.27 / -0.04 |
| S2c | K1d vs base (gate ON) | +0.512 / +0.032 / +0.288 | fail | +0.571 / +0.030 / +0.385 | True | -0.0003 (pass) | pass | +0.73 / +0.08 / +0.33 |
| S2c | K1dG0 vs G0 | +0.470 / +0.580 / +0.468 | pass | +0.545 / +0.616 / +0.553 | n/a | -0.0047 (pass) | pass | +0.15 / +0.65 / +0.75 |

**Mechanism.** (1) D7c slot-1 mass ratio on the named object (deployed, chance 1): S2c base 1.11 / 1.16 / 1.08 → K1d 1.82 / 1.81 / 1.61, K1dG0 1.55 / 1.59 / 1.84; S1v base .88 / 1.12 / 1.05 → K1d 1.37 / 1.45 / 1.58, K1dG0 1.39 / 1.65 / 1.43; G0 and K1t ≈ 1.0–1.3. The caption-free-path term is the first intervention in this line that makes the deployed router put more of slot 1 on the named object. (2) Train/deploy codeword agreement rises under K1d on both bases (S1v .59 → .65; S2c .44 → .54) and the deployed codeword S becomes positive on S2c (+.07 / +.09 / +.16 for K1d; +.10 / +.07 / +.11 for K1dG0, vs −.05 / +.01 / +.05 for the base) — the first positive deployed codeword S of this line. (3) The gate: on S2c, removing the gate alone lowers S_obj (G0 +.08 / −.39 / −.09 vs base −.14 / +.20 / +.03) and K1dG0 then lifts it to +.41 / +.39 / +.41 with the smallest seed spread of any cell; with the gate ON the K1d values are larger but seed-erratic (+.38 / +.23 / +.32 absolute; +.51 / +.03 / +.29 vs base). The gate-ON gains are not copies of a shared global code (the global-differs reading keeps them). (4) K1t (sharing on the caption path) moves S_obj by +.02–.08 only on either base: the cross-image pull transfers to deployment only when it is applied to the deployment-routed tokens. (5) On S1v the deployed S_obj stays ≈ 0 for every arm (K1d +.06 / −.03 / +.11): the dense slot values do not give the term something to pull on, the old long captions give a weaker element signal (pre-check 1: lower head-noun agreement), or both. (6) Costs: on S2c the gate-OFF cells lose −.005 to −.015 mAP@R against their gate-ON counterparts, and the S2c base itself sits .014 below S1b on COCO (Stage S2), so K1dG0-S2c is ≈ −.025 below the current model's COCO retrieval; unique codes +.01–.03, dead ≈ .01.

**Reading.** The pre-registered table's second row applies on the S2c base: the caption-routed codes were already axis-specific (Stage S2) and the deployed codes follow only when the text→code pull is applied to the deployment-routed slot tokens themselves (K1d); the gate OFF makes the effect stable across seeds. This is the first configuration in the line whose DEPLOYED object-slot codes meet the pre-registered specificity bar; it is not yet a result: the stability rule (COCO N44, NUS N4/N9) runs next (addendum 1), the gate-OFF structural change and the ≈ −.025 COCO retrieval cost are user decisions, and the label-based lift (slot 1: 1.7–2.2 → 2.1–2.5, evaluation only) is reported, not used. Correction to the S1v entry's outlook: dense slot values were expected to make K1′ bite; on COCO they did not, while the distinct axis captions did.

## 2026-10-10 [analysis, no training] K1′ pre-checks: (1) similar axis phrases do point to images sharing the axis element — 2–6× more often than visually similar images — but only if the soft sharing concentrates on a few nearest batch-mates; (2) the codon-level S of the current models is NOT a copy of a shared global code: it stays when pairs with the same or similar global codeword are removed (gate-OFF control unchanged), so the gate shapes codon S through training, not by copying at evaluation

**Status:** 🟢 analysis (both checks done; nothing trained). Approval: user 2026-10-10 ("내 질문에 대답하면서 '사전 확인'을 진행해줘"), after the user's K1′ decisions (target = the full axis phrase with soft sharing; global gate 2×2; COCO categories and NUS tags for evaluation only). Scripts and outputs: `result/analysis/textdiag_2026-10/precheck/`; bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_K1_prechecks_20261010/`. CPU only. Descriptive, no test.

**Pre-check 1 — phrase-neighbour agreement** (`phrase_neighbours.py`, `phrase_neighbours_sharp.py`). Held-out validation rows only (COCO 1,000 / NUS 1,050 / Flickr 500); phrase space = CLIP text after each caption set's own partial whitening (the space K1′ would use); caption sets old (V5b/V4, used by S1b/S1v), S2c, S2n. k = 10 nearest phrases per row and axis:

| COCO, primary object | same head noun | label Jaccard (evaluation only) |
|---|---|---|
| phrase neighbours, old / S2c / S2n | .35 / .50 / .54 | .347 / .389 / .405 |
| image neighbours (CLIP image feature) | .19 / .30 / .30 | .379 |
| random pairs | .02–.04 | .075 |

Across datasets, phrase neighbours share the axis head noun 2–6× more often than image neighbours (COCO secondary .16–.39 vs .05–.08, scene .25–.59 vs .12–.28; NUS primary .20–.52 vs .08–.18) and their label overlap is far above random and close to image neighbours (labels describe the whole image). S2 phrases give higher head-noun agreement (short phrases built around the noun); old phrases give equal or higher label overlap on NUS and Flickr.
Soft-sharing rule (label-free, set on training rows): one softmax over the batch with the own phrase keeping half the weight spreads the other half over 48–60 of 63 batch-mates (label Jaccard of the shared part .07–.10 vs .06–.09 uniform) — useless. Revised rule: weight .5 on the own phrase, .5 by a softmax over the 63 batch-mates with tau2 set to ~3 effective batch-mates (tau2 .018–.033). Shared part on validation rows: same head noun .25 (old) / .42 (S2n) vs .02–.04 uniform on the COCO primary axis (scene .19–.46 vs .02–.03); label Jaccard .27–.31 vs .07–.08 (COCO), .23–.32 vs .15 (NUS), .27–.35 vs .16 (Flickr). The revised rule is the one K1′ will use (to be fixed in its pre-registration).

**Pre-check 2 — global-stratified codon S** (`global_stratified.py`, a wrapper of the unchanged A3 v2 scorer; `run_global_stratified.sh`; `summarize_gstrat.py`). Deployed codes on the validation rows of 42 existing runs (COCO N39, NUS N4, Flickr N4: S1b, S1v, S2c, S2n × 3 seeds; Flickr B1 = `td1_flickr_H2` gate ON and G0 = `td3_G0` gate OFF as controls), the scoring arguments of each family's earlier scoring. Checks: the unstratified readings reproduce the recorded scores bit-identically (smoke on COCO S1b N39 s42, codeword and codon); positive control — slot 1's code replaced by (global codeword mod 64): its own-slot lift on the primary axis 2.5–6.5 with all pairs, .97–1.16 when pairs with the same global codeword are removed, .48–1.16 in the dissimilar half (the stratification removes copied coincidences).

| dataset | model | codon S: all pairs / global codeword differs / least-alike half of global codewords | object-axis S: same three | object pairs sharing the global codeword (all pairs) |
|---|---|---|---|---|
| COCO | S1b | +.023 / +.025 / +.033 | −.005 / +.004 / +.123 | .044 (.009) |
| COCO | S1v | +.022 / +.030 / +.044 | +.018 / +.041 / +.031 | .043 (.009) |
| COCO | S2c | +.048 / +.077 / +.092 | +.032 / +.073 / +.090 | .096 (.009) |
| COCO | S2n | +.056 / +.090 / +.221 | +.137 / +.174 / +.262 | .093 (.009) |
| NUS | S1b | +.058 / +.061 / +.155 | +.028 / +.037 / +.027 | .051 (.010) |
| NUS | S1v | +.040 / +.064 / +.161 | +.039 / +.061 / +.148 | .052 (.010) |
| NUS | S2c | +.027 / +.040 / +.217 | +.208 / +.179 / +.259 | .105 (.010) |
| NUS | S2n | +.074 / +.092 / +.040 | +.234 / +.253 / +.448 | .104 (.010) |
| Flickr | S1b | +.094 / +.108 / +.089 | +.210 / +.239 / +.266 | .054 (.017) |
| Flickr | S1v | −.008 / −.006 / −.019 | +.019 / +.019 / +.074 | .056 (.017) |
| Flickr | S2c | +.172 / +.208 / +.260 | +.221 / +.251 / +.309 | .088 (.017) |
| Flickr | S2n | +.127 / +.153 / +.227 | +.227 / +.273 / +.407 | .088 (.017) |
| Flickr | B1 (gate ON) | +.155 / +.172 / +.213 | +.293 / +.342 / +.374 | .053 (.016) |
| Flickr | G0 (gate OFF) | +.003 / +.005 / +.006 | +.020 / +.021 / +.070 | .053 (.016) |

Seed level: S with the same-global pairs removed ≥ S with all pairs in 33/42 runs, in the least-alike half in 31/42 (the drops are small).

**Reading.** (1) K1′'s premise holds: phrase similarity groups images by the axis element better than image similarity does, and the sharing must concentrate on ~3 nearest batch-mates to carry that signal. Old captions are usable for K1′ (label overlap equal or higher than S2 on NUS/Flickr). (2) The codon-level S is not produced at evaluation by the two images sharing the same or a similar global codeword (only 4–10 % of element pairs share it; S stays or rises without them, and the control shows such copies would be removed). The Stage 4-G reading "global information replicated into the local codons" is therefore not supported as a copy mechanism; but training without the gate still removes the codon S (Flickr B1 +.155 vs G0 +.003), so the gate acts through training (how codewords and codon heads are learned). Correction to the 2026-10-10 S2 discussion: the COCO S2n primary-axis split (codeword R −.24 vs codon R +.22) is not explained by global copying (its object S rises under stratification); its mechanism is unknown. (3) For K1′: the gate 2×2 stays informative (training effect); a gate-ON codon gain would not be a copy artefact, and the stratified reading is added as a robustness reading. (4) Under S2 captions, element pairs share the global codeword twice as often (.09–.11 vs .04–.06): the global slot became more element-aligned (S2 also rewrote the global caption).

## 2026-10-10 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S2: one prompt for four distinct axis captions (primary object / secondary object / action-relation / scene; countable things vs spread-out stuff; colour only as a modifier), trained as two arms (colour words kept / stripped). The deployed slots separate and the caption-routed codes become strongly axis-specific, but the deployed codes do not; the short phrases identify their own image less well (CLIP image→own-caption retrieval falls on most fields) and MS-COCO retrieval falls .014–.033; P-DELTA_obj fails everywhere and the pre-registered dataset-specific-prompt trigger fires

**Status:** 🔴 for the codon claim (P-DELTA_obj fails in both arms on every dataset and length) and for adoption on MS-COCO (P-RET user zone at N39, S2c past the stop line at N44) and NUS-WIDE N4 (user zone). 🟡 Flickr25K (retrieval +.004 to +.011; scene-slot specificity up at N4 in both arms). Per the pre-registration, a dataset failing P-RET or P-SCENE triggers a dataset-specific prompt (user decision 2026-10-09): MS-COCO and NUS-WIDE (and Flickr25K through P-SCENE at N9) → user decision; colour comparison split → user decision. Pre-registration `stageS2/PREREGISTRATION.md` (written before the first pilot; amendments 1–5 recorded before the cells they affect). User decisions (2026-10-09): one prompt for all three datasets first; axes primary object / secondary object / action-relation / place-scene; countable things on the object axes, spread-out stuff on the scene axis; secondary-object fallback = another object → a small or background object → another instance or part of the primary object, "none" forbidden; colour and material only as modifiers inside phrases; time and weather allowed inside the scene phrase; decision C = train both colour arms. Base S1b (Stage S1 cells). Model code unchanged (cache variants only). **Not committed** (permission check refused commit/push on 2026-10-09).

**Pilots** (Qwen3-VL-8B-Instruct, greedy, 500 train rows per dataset, `tools/qwen3_s2_axes.py`; gates in the pre-registration): v1 failed the head-noun, banned-word, distinctness and modifier gates. Amendment 1 fixed an instrument defect (the A3 noun rule drops ≤ 3-letter and -ing nouns); v2 failed only the amended head-noun gate (an instrument artefact; passes with the amendment-2 head rule), banned words on Flickr and the modifier gate. v3 (the second and last allowed revision): head nouns pass; Flickr banned words 1.35 %; image-specificity/axis identification below the old captions on Flickr (narrowly) and MS-COCO (.733 vs .797); the colour-modifier neighbour gate fails on all three (.76 / .80 / .93; definition-corrected .79 / .79 / 1.02) → referred to the user → decision C (amendment 3). The v4 prompt (no colour words) left colour/material modifiers on 14.1 / 8.5 / 8.8 % of phrases → amendment 4: the no-colour arm S2n = v3 with colour and material words removed by a deterministic rule (`stageS2/strip_colour.py`; pilot: heads unchanged 100 %, 0 colour words left).

**Full captions and caches.** v3 generation 2026-10-09 20:20–22:29 KST (Flickr 6,500 / NUS 10,500 / COCO 10,000 rows; tmux `s2_full_<ds>`). Caches `<S1 cache>_s2cap` (v3) and `<S1 cache>_s2capn` (stripped), each with a new leakage-free partial whitening fitted on its own opt-train local fields; text features re-encoded with the cache encoder (re-encode check cos > .9999); all positive controls pass. Amendment 5: the first full strip stopped at its own control (the single word "orange" — the fruit — flagged as a colour word left); a read-only check showed the head rule deleted colour-homograph nouns ("orange with textured peel" → "with peel", "grassy plain with water" → "with water", "worn on head" → "on head"); fix in the strip rule only (the last word of the head chunk is protected when it is a colour/texture word; the scoring rule unchanged); the fixed output differs from the first rule in 22 of 135,000 phrases, each a restoration; chain restarted (`s2_chain2`).

| full-file caption statistic (reported gates) | Flickr | NUS | COCO |
|---|---|---|---|
| median words per field (primary / secondary / action / scene) | 3 / 3 / 4 / 4 | 3 / 3 / 4 / 4 | 3 / 3 / 4 / 4 |
| within-image local↔local CLIP text cosine, new vs old (raw) | .700 vs .600 | .711 vs .617 | .690 vs .583 |
| same, after each run's own partial whitening (the space the model uses), S2c / S2n vs old | .124 / .124 vs .200 | .103 / .105 vs .178 | .117 / .121 vs .138 |
| axis identification, new vs old | .706 vs .703 | .733 vs .710 | .756 vs .782 |
| image excess = within-image minus cross-image axis-caption cosine (raw; LOWER = the four axis captions share less of their image, the design goal), new vs old | .064 vs .145 | .059 vs .140 | .069 vs .108 |
| CLIP image → own-caption R@1 among 1,000 images, old → S2c (global / primary / secondary / action / scene) | .93→.85 / .71→.51 / .33→.20 / .56→.21 / .23→.16 | .83→.75 / .56→.38 / .31→.13 / .51→.17 / .21→.17 | .76→.69 / .30→.35 / .32→.14 / .33→.21 / .16→.16 |
| head noun found (amendment-2 rule) | 99.3 % | 99.5 % | 99.9 % |
| banned words | 1.14 % | 0.40 % | 0.13 % |

**Cells.** Smokes (S2c / S2n, Flickr seed 42, N4) 2026-10-10 00:24–00:28 KST; 34 cells 00:28–01:50 KST in 12 queues (two per GPU, COCO first); all 36 rc 0; args verified (each arm's own cache, caption file and whitening; `siglip_cos`, Gumbel off, 5 slots). Scoring (post job rc 0 at 01:58): `stageS2/a3_v2_s2.py` (v3 captions as the reference for every arm incl. S1b; slot 4 = scene; head-noun rule) on all validation rows (Flickr 2,000 rows); d4d6; D7c on COCO; slot structure; colour-risk test; best-checkpoint copies of the 36 runs pruned (23.6 GB); source digests unchanged. The pre-registered secondary reading with the OLD captions as the reference was not part of the post job and was run afterwards (`stageS2/secondary_oldref.sh`, `summarize_oldref.py`). Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/`. Descriptive, n = 3, no test.

**Pre-registered endpoints (each arm against S1b; T COCO .18 / NUS .15 / Flickr .10 reported):**

| dataset, length | arm | mAP@R mean (Δ) | unique mean (S1b) | ΔS_obj codon per seed | Δscene R codon per seed | P-DELTA_obj | P-SCENE | P-RET | P-HEALTH |
|---|---|---|---|---|---|---|---|---|---|
| COCO, 39 | S2c | .6110 (−.014) | .442 (.379) | −.185 / +.113 / +.138 | +.105 / +.148 / −.155 | fail | fail | user zone | pass |
| COCO, 39 | S2n | .6097 (−.015) | .447 | −.029 / −.070 / +.478 | +.296 / +.110 / −.790 | fail | fail | user zone | pass |
| COCO, 44 | S2c | .6011 (−.033) | .439 (.374) | −.058 / −.019 / +.152 | +.125 / +.005 / −.425 | fail | fail | **stop** | pass |
| COCO, 44 | S2n | .6058 (−.028) | .454 | +.203 / −.006 / +.100 | −.518 / −.206 / −.110 | fail | fail | user zone | pass |
| NUS, 4 | S2c | .7203 (−.013) | .559 (.550) | +.262 / +.283 / +.067 | −.246 / +.008 / +.371 | fail | fail | user zone | pass |
| NUS, 4 | S2n | .7227 (−.010) | .548 | +.102 / +.480 / +.105 | +.094 / −.286 / +.128 | fail | fail | user zone | pass |
| NUS, 9 | S2c | .7128 (−.003) | .559 (.544) | −.705 / +.137 / +.882 | +.280 / −.101 / −.117 | fail | fail | pass | pass |
| NUS, 9 | S2n | .7169 (+.001) | .562 | +.145 / +.196 / +.637 | +.141 / −.338 / +.015 | fail | fail | pass | pass |
| Flickr, 4 | S2c | .7590 (+.008) | .562 (.533) | +.253 / −.166 / −.175 | +.287 / +.189 / +.134 | (reported) | **pass** | pass | pass |
| Flickr, 4 | S2n | .7593 (+.009) | .550 | +.093 / −.082 / −.080 | +.344 / +.072 / +.354 | (reported) | **pass** | pass | pass |
| Flickr, 9 | S2c | .7499 (+.011) | .651 (.634) | +.326 / +.533 / +.056 | +.218 / −.142 / −.059 | (reported) | fail | pass | pass |
| Flickr, 9 | S2n | .7427 (+.004) | .658 | +.472 / −.349 / −.058 | +.264 / +.221 / −.105 | (reported) | fail | pass | pass |

Closest misses: NUS N9 S2n (+.145 / +.196 / +.637, one seed .005 under T) and NUS N4 S2c (+.262 / +.283 / +.067). The per-seed values swing by up to ±.9 (NUS N9 S2c), the endpoint's noise exceeds T, as noted at S1.

**Colour comparison (S2c − S2n) and colour-risk test** (slot-1 codeword lift of "colour-only" pairs: same colour/material modifier, different head noun; "noun-only" pairs: same head noun, no shared modifier; pairs per dataset COCO 408 / 18,544, NUS 1,397 / 10,143, Flickr 3,368 / 45,794 on the validation rows):

| dataset, length | mean ΔmAP | colour-only lift S2c / S2n per seed | colour grouping called (3/3) | pre-registered reading |
|---|---|---|---|---|
| COCO, 39 | +.0013 | 1.02 / 1.18, .65 / 2.05, .87 / .93 | no | keep colour words |
| COCO, 44 | −.0048 | 1.26 / .75, 1.63 / 1.16, 1.12 / .66 | **yes** | S2n preferred |
| NUS, 4 | −.0023 | 2.86 / 2.09, 2.58 / 2.40, 2.13 / 1.68 | **yes** | S2n preferred |
| NUS, 9 | −.0041 | .95 / 1.21, 1.40 / 1.19, 1.49 / 1.57 | no | keep colour words |
| Flickr, 4 | −.0004 | 2.30 / 3.44, 2.94 / 2.69, 2.70 / 2.72 | no | keep colour words |
| Flickr, 9 | +.0071 | 2.89 / 2.30, 3.06 / 3.03, 2.44 / 2.56 | no | keep colour words |

Noun-only lifts are 1.7–8.7 in both arms; colour words change retrieval by at most ±.007 on average.

**Secondary reading — the OLD captions (V4 Flickr/NUS, V5b COCO; slot 4 = scene) as the A3 reference** (pre-registered; `stageS2/summary_oldref.json`):

| dataset, length | ΔS_obj codon S2c per seed | ΔS_obj codon S2n per seed | Δscene R S2c per seed | Δscene R S2n per seed | P-DELTA_obj S2c / S2n |
|---|---|---|---|---|---|
| COCO, 39 | −.341 / +.112 / +.230 | −.058 / −.027 / +.580 | −.042 / +.079 / −.102 | +.142 / +.043 / −.745 | fail / fail |
| COCO, 44 | −.068 / +.077 / +.215 | +.210 / +.115 / +.155 | +.185 / +.019 / −.515 | −.464 / −.191 / −.217 | fail / fail |
| NUS, 4 | +.311 / +.014 / +.088 | +.153 / +.257 / +.163 | −.187 / +.046 / +.252 | +.151 / −.264 / +.006 | fail / **pass** |
| NUS, 9 | −.652 / +.388 / +.627 | +.133 / +.438 / +.302 | +.339 / −.126 / −.078 | +.197 / −.358 / +.057 | fail / fail |
| Flickr, 4 | +.204 / −.199 / −.187 | +.028 / −.144 / −.078 | +.149 / +.262 / +.118 | +.005 / +.003 / +.345 | (reported) |
| Flickr, 9 | +.245 / +.288 / −.018 | +.346 / −.391 / −.072 | +.148 / −.374 / −.088 | +.144 / −.071 / +.064 | (reported) |

NUS-WIDE S2n is the one consistent object-axis signal of this stage: ΔS_obj is positive in all 12 seed × length × reading values and ≥ T in 8 of 12, but it clears T on 3/3 seeds only at N4 in the secondary reading, so by the pre-registered rule (both lengths) it fails. No test was run.

**Mechanism 1 — slot structure (deployed forward, validation rows; S1b = Stage S1 runs):**

| dataset, length | arm | n | slot-token cos | routing overlap | slot NMI | unique 4-slot tuples |
|---|---|---|---|---|---|---|
| coco N39 | S1b | 3 | 0.804±0.017 | 0.411±0.023 | 0.723±0.005 | 0.708±0.007 |
| coco N39 | S2c | 3 | 0.695±0.023 | 0.343±0.015 | 0.674±0.006 | 0.737±0.019 |
| coco N39 | S2n | 3 | 0.700±0.023 | 0.339±0.011 | 0.675±0.016 | 0.735±0.010 |
| coco N44 | S1b | 3 | 0.811±0.013 | 0.419±0.015 | 0.720±0.004 | 0.705±0.012 |
| coco N44 | S2c | 3 | 0.704±0.009 | 0.336±0.010 | 0.685±0.009 | 0.732±0.031 |
| coco N44 | S2n | 3 | 0.703±0.019 | 0.344±0.006 | 0.672±0.003 | 0.743±0.015 |
| nus N4 | S1b | 3 | 0.727±0.031 | 0.242±0.022 | 0.675±0.005 | 0.817±0.006 |
| nus N4 | S2c | 3 | 0.677±0.012 | 0.212±0.011 | 0.655±0.009 | 0.817±0.004 |
| nus N4 | S2n | 3 | 0.678±0.043 | 0.210±0.031 | 0.655±0.016 | 0.814±0.014 |
| nus N9 | S1b | 3 | 0.706±0.017 | 0.242±0.007 | 0.653±0.016 | 0.791±0.013 |
| nus N9 | S2c | 3 | 0.644±0.019 | 0.199±0.008 | 0.644±0.008 | 0.817±0.004 |
| nus N9 | S2n | 3 | 0.647±0.009 | 0.214±0.011 | 0.641±0.007 | 0.809±0.011 |
| flickr N4 | S1b | 3 | 0.799±0.027 | 0.393±0.018 | 0.717±0.015 | 0.800±0.014 |
| flickr N4 | S2c | 3 | 0.741±0.035 | 0.354±0.024 | 0.685±0.007 | 0.813±0.016 |
| flickr N4 | S2n | 3 | 0.753±0.051 | 0.373±0.024 | 0.702±0.021 | 0.796±0.029 |
| flickr N9 | S1b | 3 | 0.758±0.022 | 0.330±0.020 | 0.738±0.013 | 0.876±0.029 |
| flickr N9 | S2c | 3 | 0.763±0.015 | 0.330±0.024 | 0.728±0.015 | 0.893±0.010 |
| flickr N9 | S2n | 3 | 0.740±0.012 | 0.323±0.033 | 0.723±0.011 | 0.889±0.013 |

**Mechanism 2 — caption-routed vs deployed codes (d4d6, means over 3 seeds; codeword S over the four local axes; S1b scored with its own old captions, S2 with v3):**

| dataset, length | agreement S1b / S2c / S2n | caption-routed codeword S S1b / S2c / S2n | deployed codeword S S1b / S2c / S2n |
|---|---|---|---|
| coco N39 | 0.568 / 0.443 / 0.415 | +0.127 / +0.464 / +0.472 | -0.045 / +0.006 / -0.000 |
| coco N44 | 0.578 / 0.442 / 0.418 | +0.099 / +0.435 / +0.464 | -0.005 / -0.021 / -0.023 |
| nus N4 | 0.516 / 0.446 / 0.440 | +0.185 / +0.367 / +0.363 | +0.007 / -0.068 / -0.045 |
| nus N9 | 0.486 / 0.432 / 0.434 | +0.117 / +0.456 / +0.364 | -0.026 / -0.003 / -0.011 |
| flickr N4 | 0.604 / 0.566 / 0.565 | +0.108 / +0.332 / +0.302 | -0.010 / +0.038 / -0.045 |
| flickr N9 | 0.568 / 0.526 / 0.508 | +0.110 / +0.371 / +0.445 | +0.029 / +0.188 / +0.065 |

**Mechanism 3 — D7c (COCO, slot-1 mass ratio on the named object, deployed, chance 1):** N39 S1b 1.07 / 1.28 / 1.23, S2c 1.11 / 1.16 / 1.08, S2n 1.01 / .98 / 1.15; N44 S1b 1.21 / .99 / 1.11, S2c 1.01 / 1.22 / 1.25, S2n .87 / 1.05 / .92. No consistent change.

**Reading.** (1) Distinct axis captions do separate the slots of the deployed model (COCO slot-token cos .80 → .70, routing overlap .41 → .34, slot NMI .72 → .67–.69; NUS and Flickr N4 likewise) and make the caption-routed codes strongly axis-specific (codeword S COCO .13 → .46, NUS .12–.19 → .36–.46, Flickr .11 → .30–.45). The deployed codes stay at ≈ 0 and the train/deploy codeword agreement FALLS (COCO .57 → .42–.44, NUS .49–.52 → .43–.45): the more distinct the caption anchors, the larger the gap to the one codebook-mean anchor set used at deployment. Part of the caption-routed S is the caption input reflected through the routing (the same captions route and define the pairs; D4 showed swapped captions remove it), so only the deployed codes test the claim. (2) The compact phrases (median 3–4 words) identify their own image less well: CLIP image→own-caption retrieval among 1,000 images falls on the global caption (.76–.93 → .69–.85) and most local fields (secondary .31–.33 → .13–.20, action .33–.56 → .17–.21; NUS/Flickr primary .56/.71 → .38/.51; COCO primary .30 → .35 is the exception), and removing colour words lowers it a little further. The text-codon contrast that matches each image to its own caption among the batch becomes harder in every cell (`text_hash_ntxent` COCO 1.13 → 1.33, NUS 1.94–2.29 → 2.33–2.59, Flickr 2.24–2.84 → 2.48–3.05). The four axis phrases of one image are more alike in raw CLIP space (.69–.71 vs .58–.62, a common short-phrase component) but MORE distinct in the whitened space the model uses (.10–.12 vs .14–.20), so the distinctness goal was met where it matters for routing. With captions that carry less image-identifying detail, COCO retrieval falls .014–.033 — already −.018 at the first evaluation (epoch 4) and widening to −.03 by epoch 44 while S1b stays flat — and NUS N4 .010–.013, while Flickr gains .004–.011 (consistent with Flickr's scene-type labels and its scene-slot gain at N4). (3) Colour words: small effects (mean ΔmAP within ±.007); colour-driven grouping in slot 1 at COCO N44 and NUS N4 only; colour-only lifts (≈ .7–3.4) stay far below noun-only lifts (1.7–8.7). (4) By the pre-registered rule the P-RET / P-SCENE failures trigger dataset-specific prompts (COCO, NUS; Flickr through P-SCENE at N9); result (2) argues that any revision should restore image-identifying detail (longer phrases) rather than shorten further. [corrected 2026-10-10 02:5x KST: the first version of this entry read the 'image excess' gate as own-image specificity and wrote that the phrases carry half the image-specific content; the gate measures within- minus cross-image axis-caption similarity (lower = more axis-distinct). The image-specificity statement now rests on the CLIP image→own-caption retrieval measured afterwards (`stageS2/caption_specificity.json`).] (5) Together with S1v: text can separate the slots and steer the caption-routed codes; what fails is the transfer to the caption-free deployment routing, and the absence of a cross-image element term (R1). Nothing adopted; the base stays S1b.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S1v: dense slot VALUES as well as dense routing keys. The S1 side effects disappear (unique codes +.05–.11 over the base, the four slot codes less redundant than in the base, retrieval within −.008 on 5 of 6 dataset–lengths) and the caption-routed training codes become more caption-specific on NUS and Flickr, but the deployed object-slot codes are not more object-specific on any dataset — the pre-registered "slot tokens separate, P-DELTA fails" branch

**Status:** 🔴 for the codon claim: P-DELTA_obj fails at every dataset and length; pre-registered branch "mechanism holds, P-DELTA fails → the remaining cause is R1; K1 is not opened by this result alone" (user decision 2026-10-09: K1 = last resort). 🟡 Code-diversity side effect noted (unique codes and unique 4-slot tuples above the base everywhere), not adopted. Pre-registration `stageS1v/PREREGISTRATION.md` (written before any cell; approval: user 2026-10-09 "진행해보자" after the S1 result). Change: S1b (B1 on the S1 cache, `--routing_key_source packed_residual`) + `--routing_key_source packed_dense --patch_value_source dense` (keys = values = the ClearCLIP-style dense half of the packed cache; the global slot keeps the CLS-based global feature). Reference S1d (dense keys, residual values; Stage S1). Code: `--patch_value_source {residual, dense}` in `config.py`, `model_siglip2.py`, `train_siglip2.py` (default residual = the S1 model bit for bit); `tests/test_patch_value_source.py` 8 pass with the 23 S1 tests; sandboxed mutants 7/7 killed by the expected tests; full suite no new failure (1,554 pass, the 38 known pre-existing failures). Gates: G1 exact B1 command → `log.csv` byte-identical to `td1_flickr_H2_s42`; G2 S1b command → byte-identical to `td1_flickr_S1b_N4_s42`; G3 S1d command → byte-identical to `td1_flickr_S1d_N4_s42`. Source digests (172 files) unchanged after the batch and after the re-run. **Not committed** (the permission check refused commit/push on 2026-10-09; left for the user). Cells 2026-10-09 KST (per-cell logs): gates and smoke 19:48–19:55; NUS/Flickr 19:56–20:28; COCO N39 19:56–20:43; all rc 0. The three COCO N44 cells first ran 19:56–21:56 on GPUs 3–5 next to the S2 caption generation and were stopped by the 7,200 s cell limit (rc 124 in `cells.txt`; epochs reached 28/32/44; queue logs `s1v_qA3–5`). Their best-checkpoint copies were deleted (`killed_timeout_manifest.tsv`) and their `log.csv`/`args.txt` kept in the bundle's `killed_timeout/`; their per-cell stdout logs were overwritten by the re-run, which used the same file names. Re-run with the same command files, one cell per idle GPU, 10,800 s limit: 22:10–22:50 KST, rc 0. Scoring as S1: A3 v2 (Flickr 2,000 rows; NUS/COCO all validation rows), d4d6, D7c on COCO, slot-structure probe. Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009/`. Descriptive, n = 3, no test.

**Pre-registered endpoints** (as S1: S_obj = mean deployed codon R over COCO primary + secondary, NUS primary, Flickr primary + secondary reported only; pass = S_obj(S1v) − S_obj(S1b) ≥ T on 3/3 seeds at N and N+5, T COCO .18 / NUS .15):

| dataset, length | ΔS_obj codon per seed | ΔS_obj codeword per seed | mAP@R S1b → S1v (mean) | unique S1b → S1v (mean) | P-DELTA_obj | P-RET | P-HEALTH |
|---|---|---|---|---|---|---|---|
| COCO, 39 | −.059 / −.027 / +.157 | +.106 / +.188 / +.023 | .6249 → .6295 (+.005) | .379 → .427 | fail | pass | pass |
| COCO, 44 | −.100 / −.030 / +.021 | −.111 / +.068 / −.054 | .6336 → .6274 (−.006) | .374 → .436 | fail | pass | pass |
| NUS, 4 | +.180 / −.021 / −.126 | −.261 / −.255 / −.268 | .7329 → .7190 (−.014) | .550 → .659 | fail | user zone | pass |
| NUS, 9 | −.087 / −.090 / +.287 | −.302 / +.127 / +.083 | .7159 → .7122 (−.004) | .544 → .630 | fail | pass | pass |
| Flickr, 4 | −.071 / −.174 / −.327 | +.066 / −.029 / −.302 | .7508 → .7553 (+.005) | .533 → .610 | (reported) | pass | pass |
| Flickr, 9 | +.027 / −.240 / −.265 | +.090 / −.154 / −.232 | .7391 → .7393 (+.000) | .634 → .690 | (reported) | pass | pass |

As in S1, the COCO codeword-level gain at N39 (+.106 / +.188 / +.023) does not hold at N44.

**Mechanism 1 — slot structure (deployed forward, validation rows; S1b and S1d rows are the Stage S1 runs):**

| dataset, length | arm | n | slot-token cos | routing overlap | eff. slots per patch | eff. patches per slot | slot NMI | unique 4-slot tuples |
|---|---|---|---|---|---|---|---|---|
| coco N39 | S1b | 3 | 0.804±0.017 | 0.411±0.023 | 2.512±0.081 | 117.948±4.645 | 0.723±0.005 | 0.708±0.007 |
| coco N39 | S1d | 3 | 0.914±0.012 | 0.591±0.030 | 3.070±0.103 | 149.235±4.832 | 0.787±0.005 | 0.613±0.014 |
| coco N39 | S1v | 3 | 0.841±0.005 | 0.482±0.008 | 2.734±0.026 | 130.852±1.403 | 0.688±0.006 | 0.777±0.003 |
| coco N44 | S1b | 3 | 0.811±0.013 | 0.419±0.015 | 2.538±0.049 | 119.070±3.294 | 0.720±0.004 | 0.705±0.012 |
| coco N44 | S1d | 3 | 0.911±0.024 | 0.594±0.058 | 3.097±0.151 | 150.099±7.399 | 0.787±0.008 | 0.619±0.016 |
| coco N44 | S1v | 3 | 0.839±0.002 | 0.487±0.011 | 2.754±0.036 | 131.939±1.891 | 0.687±0.007 | 0.772±0.011 |
| nus N4 | S1b | 3 | 0.727±0.031 | 0.242±0.022 | 1.859±0.072 | 86.449±3.693 | 0.675±0.005 | 0.817±0.006 |
| nus N4 | S1d | 3 | 0.834±0.052 | 0.321±0.111 | 2.155±0.380 | 103.607±18.944 | 0.729±0.010 | 0.758±0.017 |
| nus N4 | S1v | 3 | 0.786±0.002 | 0.301±0.005 | 2.081±0.021 | 99.122±0.909 | 0.651±0.006 | 0.911±0.012 |
| nus N9 | S1b | 3 | 0.706±0.017 | 0.242±0.007 | 1.869±0.026 | 86.570±1.140 | 0.653±0.016 | 0.791±0.013 |
| nus N9 | S1d | 3 | 0.840±0.018 | 0.202±0.024 | 1.801±0.096 | 86.101±4.475 | 0.742±0.006 | 0.733±0.012 |
| nus N9 | S1v | 3 | 0.792±0.011 | 0.322±0.009 | 2.153±0.032 | 102.859±1.591 | 0.651±0.007 | 0.886±0.008 |
| flickr N4 | S1b | 3 | 0.799±0.027 | 0.393±0.018 | 2.442±0.061 | 114.471±3.521 | 0.717±0.015 | 0.800±0.014 |
| flickr N4 | S1d | 3 | 0.985±0.002 | 0.870±0.010 | 3.835±0.019 | 187.612±1.087 | 0.806±0.009 | 0.649±0.035 |
| flickr N4 | S1v | 3 | 0.849±0.004 | 0.478±0.008 | 2.713±0.023 | 130.005±1.209 | 0.720±0.002 | 0.867±0.003 |
| flickr N9 | S1b | 3 | 0.758±0.022 | 0.330±0.020 | 2.234±0.070 | 102.968±4.082 | 0.738±0.013 | 0.876±0.029 |
| flickr N9 | S1d | 3 | 0.963±0.025 | 0.757±0.097 | 3.533±0.283 | 172.680±13.619 | 0.820±0.010 | 0.779±0.019 |
| flickr N9 | S1v | 3 | 0.833±0.006 | 0.455±0.014 | 2.636±0.047 | 126.026±2.329 | 0.739±0.001 | 0.917±0.011 |

- Slot-token cosine: S1v lies between the base and S1d (COCO .84 vs .80 / .91; Flickr N4 .85 vs .80 / .985). The pre-registered mechanism (S1v below S1d on 3/3 seeds) holds in 5 of 6 dataset–lengths; NUS N4 misses on seed 44 (.789 vs .783). The slot tokens stay somewhat MORE alike than in the base.
- Slot NMI (how much one slot's code predicts another's): the lowest of the three arms on COCO and NUS (COCO .69 vs .72 / .79; NUS N4 .65 vs .68 / .73), level with the base on Flickr. Unique 4-slot tuples: the highest of the three everywhere (COCO .78 vs .71 / .61; NUS N4 .91 vs .82 / .76; Flickr N4 .87 vs .80 / .65). With dense values the four local codes are less redundant and more varied than in the base.

**Mechanism 2 — caption-routed vs deployed codes (d4d6, means over 3 seeds; codeword-level S over the four local axes):**

| dataset, length | train/deploy codeword agreement S1b / S1d / S1v | caption-routed codeword S S1b / S1d / S1v | deployed codeword S S1b / S1d / S1v |
|---|---|---|---|
| COCO, 39 | .568 / .798 / .592 | +.127 / +.005 / +.113 | −.045 / −.007 / +.026 |
| COCO, 44 | .578 / .798 / .600 | +.099 / +.068 / +.130 | −.005 / +.017 / +.024 |
| NUS, 4 | .516 / .664 / .520 | +.185 / +.066 / +.301 | +.007 / +.014 / −.021 |
| NUS, 9 | .486 / .718 / .534 | +.117 / +.040 / +.251 | −.026 / −.009 / −.039 |
| Flickr, 4 | .604 / .886 / .617 | +.108 / +.030 / +.183 | −.010 / −.022 / −.014 |
| Flickr, 9 | .568 / .812 / .583 | +.110 / +.014 / +.170 | +.029 / −.021 / +.043 |

Dense values leave the train/deploy agreement at the base level (.52–.62; dense keys alone gave .66–.89). The caption-routed training codes become MORE caption-specific than the base on NUS (+.12 / +.13) and Flickr (+.08 / +.06) and on COCO N44 (+.03), not on COCO N39 (−.01), while the deployed codes stay near zero (−.04 to +.04).

**Mechanism 3 — grounding of the trained router (D7c, COCO, slot-1 mass ratio on the named object, deployed, chance 1):** N39 S1b 1.07 / 1.28 / 1.23, S1d 1.45 / 1.16 / 1.29, S1v .88 / 1.12 / 1.05; N44 S1b 1.21 / .99 / 1.11, S1d 1.67 / .64 / .99, S1v 1.03 / 1.10 / .99. S1v's slot 1 is below the base on 5 of 6 seed–length pairs.

**Reading.** (1) Putting the slot values in the dense space removes the S1 side effects: the four local slot tokens no longer converge (cos .84 vs S1d .91), and the codes become more varied and less redundant than in the base (unique +.05–.11, unique 4-slot tuples +.04–.10, slot NMI down on COCO/NUS). Retrieval stays in the pass band except NUS N4 (−.014, user zone). (2) The object axes still do not become slot-specific in the deployed codes: codon P-DELTA fails everywhere, and the COCO codeword-level gain at N39 disappears at N44. Slot 1 is not more grounded on the named object. (3) New: with dense values the caption-ROUTED codes carry more of the caption's axis content (NUS, Flickr), while the deployed codes do not. The axis information is present in the dense slot values when the caption anchors steer the routing; the deployment routing (one codebook-mean anchor set for every image) does not recover it. The gap therefore sits at two points: the missing cross-image element term (R1; pre-registered branch → K1, the user's last resort) and the transfer from caption routing to deployment routing (image-conditioned anchors, Stage 3-C, were tested only with residual values; candidate, not run, needs approval). (4) S1v is not adopted; the base for later stages stays S1b.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S2-0: the EXISTING scene captions in slot 4 instead of the colour captions. The pre-registered swap verdict is NOT supported (scene specificity and retrieval pass on Flickr only); removing the colour slot does make the object slots more distinct on NUS and COCO; the NUS colour captions turn out to carry scene-element label words; the existing COCO scene captions give an anti-specific scene slot

**Status:** 🔴 for the pre-registered verdict "axis swap supported" (needs P-RET pass on Flickr AND NUS and P-SCENE on ≥ 2/3 datasets; got Flickr only). 🟡 as evidence for the full S2 prompt. Context: S2 re-review 2026-10-09 (user: no separate colour/material axis, colour/material only as modifiers inside other axes; time/weather allowed inside the scene phrase; run this pre-test in parallel with S1, ≤ 2 experiments per GPU). Pre-registration `stageS2r/PREREGISTRATION.md` (written before any cell). Change: S1b (B1 on the S1 cache, `packed_residual`) + slot-4 caption field C_color_texture → the existing C_scene_type (V4 Flickr/NUS, V5b COCO), via cache variants `<S1 cache>_scene4` (text_part columns 4/5 swapped, visual files hard-linked; positive controls pass). Whitening unchanged (it was already fitted on all five local fields including scene); model code unchanged. Cells 2026-10-09 06:27–07:2x KST: Flickr/NUS N4, COCO N39, seeds 42–44 (one-cell smoke first); base = the S1b cells at the same length. Scoring `stageS2r/a3_v2_scene.py` (the unchanged a3_v2 with slot 4 read as the scene axis, noun rule; positive control: slots 1–3 identical to a3_v2 on an S1b run). Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2r0_scene_slot_20261009/`. Descriptive, n = 3, no test.

| dataset | mAP@R S1b → S20 (mean; per seed) | scene R codon S1b / S20 per seed | ΔS_obj codon per seed | P-RET | P-SCENE | P-HEALTH |
|---|---|---|---|---|---|---|
| Flickr25K | .7508 → .7546 (+.004; −.006 / +.000 / +.017) | −.042/+.004, −.149/+.063, −.268/+.073 | −.080 / −.159 / −.063 | pass | pass | pass |
| NUS-WIDE | .7329 → .7208 (−.012; −.007 / −.017 / −.013) | +.068/−.026, +.128/+.045, +.104/−.042 | +.149 / +.030 / +.034 | user zone | fail | pass |
| MS-COCO | .6249 → .6207 (−.004; +.004 / −.015 / −.002) | −.044/−.388, −.031/−.209, +.077/−.388 | +.123 / +.025 / +.263 | pass | fail | pass |

Scene-axis codon lifts (own slot 4 vs mean of the other slots): COCO S1b 1.92/1.90/2.12 vs 2.01/1.96/1.96 → S20 1.29/1.60/1.37 vs 1.90/1.98/2.02 (the scene-trained slot 4 groups same-scene images LESS than the colour-trained one did); Flickr S1b 1.76/1.56/1.36 → S20 1.82/1.90/1.87 (others ≈ 1.8); NUS S1b 2.32/2.40/2.40 → S20 2.15/2.28/2.29 (others ≈ 2.2). On the object axes the OTHER-slot lifts fall on COCO (secondary 3.57/3.56/3.96 → 3.15/3.03/3.01), so the object slots stand out more once slot 4 stops carrying object colours.

Label words per caption field (training rows; label terms incl. simple synonyms): NUS colour 77 % of rows / 1.52 per caption vs scene 71 % / 1.23; Flickr colour 33 % / 0.47 vs scene 67 % / 0.80; COCO colour 39 % / 0.47 vs scene 15 % / 0.16. The existing scene fields carry lighting/time words in 52–66 % of rows (V5b additionally forbids object nouns in the scene field).

**Reading.** (1) The colour slot overlaps the object slots (its captions name the objects' colours); removing it makes the object axes more slot-specific on NUS and COCO (ΔS_obj positive 6/6) but not on Flickr. (2) On NUS the colour captions are in effect scene-element lists with colours ("soft blue sky with white cloud textures, lush green grass") and carry more label words than the scene captions, so swapping them out costs retrieval (−.012). Correction to the S2 re-review: colour WORDS are not labels, but the NUS colour CAPTIONS carry label nouns. (3) The existing scene captions describe lighting and atmosphere more than place and scene elements; on COCO they make an anti-specific slot. (4) For the full S2: drop the colour axis; the scene phrase must name the place and its concrete scene elements (sky, water, grass, snow, sand, rock, building) with colour as a modifier, and no lighting quality or mood; judge NUS retrieval separately.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S1: ClearCLIP-style dense routing keys (router cost only) do not make the slot codes object-specific on any dataset; the trained router's object grounding rises on only 3 of 6 COCO seed–length pairs, the four local slot tokens become more alike, unique codes fall .04–.14, retrieval holds

**Status:** 🔴 for the codon claim: pre-registered branch F-A′ (the trained router's deployed slot-1 grounding is not above the base on 3/3 seeds) → S1 closed. 🟡 Retrieval side effect noted (COCO +.016 at N39 over its re-run base), not adopted. Pre-registration `stageS1/PREREGISTRATION.md` (written before any cell). Code: `--routing_key_source {residual, packed_residual, packed_dense}` in `config.py`, `model_siglip2.py`, `train_siglip2.py`; default bit-identical (gate `td1_flickr_S1gateB1_s42`, the exact B1 command on the original cache: `log.csv` byte-identical to `td1_flickr_H2_s42`; `td1_flickr_S1gate_s42`, the Stage-3 B1 command: all 1,250 parameter tensors identical, `train_loss` differs by exactly 0.05 × the zero-gradient anchor term); `tests/test_routing_key_source.py` 23 pass; sandboxed mutants 15/15 killed by the expected tests; full suite no new failure (1,546 pass, the 38 known pre-existing failures); source digests of 172 files unchanged after the batch. **Not committed** (the session's permission check refused commit/push on 2026-10-09; left for the user). Caches `/home/yschoi/gdna_cache_dense/<ds>_clip_tokens_s1`: packed [residual | dense] patch tokens (2 × 768), freshly drawn augmented views, all positive controls pass. Cells 2026-10-09 05:17–07:19 KST (2026-10-08 20:17–22:19Z, tmux status files): 36 cells (3 datasets × base `S1b` = B1 on the new cache with `packed_residual` / arm `S1d` = `packed_dense` × lengths N and N+5 × seeds 42–44) plus the two gates; scoring A3 v2 (Flickr 2,000 rows; NUS/COCO all validation rows), d4d6, D7c on COCO, and the new slot-structure probe `stageS1/slot_structure.py`. Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009/`. Descriptive, n = 3, no test.

**Pre-registered endpoints** (S_obj = mean deployed codon R over the kept object axes: COCO primary + secondary, NUS primary, Flickr primary + secondary reported only; pass = S_obj(S1d) − S_obj(S1b) ≥ T on 3/3 seeds at N and N+5, T COCO .18 / NUS .15):

| dataset, length | ΔS_obj codon per seed | mAP@R S1b → S1d (mean) | Δunique per seed | P-DELTA_obj | P-RET | P-HEALTH |
|---|---|---|---|---|---|---|
| COCO, 39 | +.005 / −.072 / +.221 | .6249 → .6408 (+.016) | −.069 / −.088 / −.067 | fail | pass | fail (s43) |
| COCO, 44 | −.025 / .000 / +.063 | .6336 → .6376 (+.004) | −.091 / −.054 / −.084 | fail | pass | fail (s42, s44) |
| NUS, 4 | +.078 / −.027 / −.019 | .7329 → .7300 (−.003) | −.086 / −.062 / −.039 | fail | pass | fail (s42) |
| NUS, 9 | +.012 / +.122 / +.522 | .7159 → .7219 (+.006) | −.091 / −.084 / −.074 | fail | pass | fail (s42, s43) |
| Flickr, 4 | +.152 / −.150 / −.346 | .7508 → .7517 (+.001) | −.102 / −.112 / −.143 | (reported) | pass | fail |
| Flickr, 9 | +.062 / −.092 / −.196 | .7391 → .7337 (−.005) | −.127 / −.123 / −.101 | (reported) | pass | fail |

COCO codeword-level ΔS_obj: +.132 / +.154 / +.147 at N39 but −.133 / −.171 / +.047 at N44 (not stable). Dead codewords fall to ≈ 0 in every S1d cell.

**Mechanism 1 — grounding of the trained router (D7c, COCO, 306 images; slot-1 mass ratio on the named object, chance 1, deployed):** N39 S1b 1.07 / 1.28 / 1.23 vs S1d 1.45 / 1.16 / 1.29; N44 1.21 / .99 / 1.11 vs 1.67 / .64 / .99. Up on 3 of 6 seed–length pairs; in N44 s43 slot 1 moves off the object (.64; slot 1 − others −.61). The dense features alone pointed at the object at 8.3× chance (S0); after the trained visual adapter and the Sinkhorn router the slot-1 ratio stays at 1–1.7 and which slot covers the object varies with the seed.

**Mechanism 2 — the slots become more alike (deployed forward, validation rows):**

| dataset, length | arm | n | slot-token cos | routing overlap | eff. slots per patch | eff. patches per slot | slot NMI | unique 4-slot tuples |
|---|---|---|---|---|---|---|---|---|
| coco N39 | S1b | 3 | 0.804±0.017 | 0.411±0.023 | 2.512±0.081 | 117.948±4.645 | 0.723±0.005 | 0.708±0.007 |
| coco N39 | S1d | 3 | 0.914±0.012 | 0.591±0.030 | 3.070±0.103 | 149.235±4.832 | 0.787±0.005 | 0.613±0.014 |
| coco N44 | S1b | 3 | 0.810±0.013 | 0.419±0.015 | 2.538±0.049 | 119.070±3.294 | 0.720±0.004 | 0.705±0.012 |
| coco N44 | S1d | 3 | 0.911±0.024 | 0.594±0.058 | 3.097±0.151 | 150.099±7.399 | 0.787±0.008 | 0.619±0.016 |
| nus N4 | S1b | 3 | 0.727±0.031 | 0.242±0.022 | 1.859±0.072 | 86.449±3.693 | 0.675±0.005 | 0.817±0.006 |
| nus N4 | S1d | 3 | 0.834±0.052 | 0.321±0.111 | 2.155±0.380 | 103.607±18.944 | 0.729±0.010 | 0.758±0.017 |
| nus N9 | S1b | 3 | 0.706±0.017 | 0.242±0.007 | 1.869±0.026 | 86.570±1.140 | 0.653±0.016 | 0.791±0.013 |
| nus N9 | S1d | 3 | 0.840±0.018 | 0.202±0.024 | 1.801±0.096 | 86.101±4.475 | 0.742±0.006 | 0.733±0.012 |
| flickr N4 | S1b | 3 | 0.799±0.027 | 0.393±0.018 | 2.442±0.061 | 114.471±3.521 | 0.717±0.015 | 0.800±0.014 |
| flickr N4 | S1d | 3 | 0.985±0.002 | 0.870±0.010 | 3.835±0.019 | 187.612±1.087 | 0.806±0.009 | 0.649±0.035 |
| flickr N9 | S1b | 3 | 0.758±0.022 | 0.330±0.020 | 2.234±0.070 | 102.968±4.082 | 0.738±0.013 | 0.876±0.029 |
| flickr N9 | S1d | 3 | 0.963±0.025 | 0.757±0.097 | 3.533±0.283 | 172.680±13.619 | 0.820±0.010 | 0.779±0.019 |

On NUS N9 the slots share FEWER patches (overlap .24 → .20) yet their tokens are MORE alike (cos .71 → .84). Most likely reading: the slot VALUES are still the residual-stream patch tokens, which S0 showed carry image-wide rather than local content; with keys = values the router groups patches whose values differ, so slot tokens differ; with dense keys the grouping no longer follows value differences, each slot averages similar residual tokens, slot tokens converge to the image mean, slot codes overlap (NMI up) and unique codes fall. On Flickr the routing additionally collapses towards uniform (3.8 of 4 slots per patch; slot-token cos .985); cause unknown.

**Mechanism 3 — captions steer routing less:**

| dataset, length | arm | train/deploy codeword agreement | caption-routed codeword S | deployed codeword S |
|---|---|---|---|---|
| COCO, 39 | S1b / S1d | .568 / .798 | +.127 / +.005 | −.045 / −.007 |
| COCO, 44 | S1b / S1d | .578 / .798 | +.099 / +.068 | −.005 / +.017 |
| NUS, 4 | S1b / S1d | .516 / .664 | +.185 / +.066 | +.007 / +.014 |
| NUS, 9 | S1b / S1d | .486 / .718 | +.117 / +.040 | −.026 / −.009 |
| Flickr, 4 | S1b / S1d | .604 / .886 | +.108 / +.030 | −.010 / −.022 |
| Flickr, 9 | S1b / S1d | .568 / .812 | +.110 / +.014 | +.029 / −.021 |

Agreement rises because the caption anchors lose influence on the routing, not because the deployed path learned the caption's slot signal (the caption-routed S falls towards the deployed S).

**Retrieval.** On COCO every slot shares object-related codewords more (N39, primary-object pairs: own-slot lift 2.05 → 2.36, other-slot lift 1.94 → 2.02), which helps retrieval but is not slot-specific. The re-run base itself sits below the historical B1 on COCO (mean .6382 → .6249 with the new augmented views; Flickr +.002, NUS +.007), so against the historical B1 the dense-key arm is level (+.003). The base re-run also moves the per-seed S_obj a lot (Flickr s42 +.217 → +.013, NUS s42 +.087 → −.094): the endpoint's noise is of the order of T.

**Reading.** The defect S0 found (anti-grounded residual keys) is real, but replacing the keys alone cannot make slot-specific content: the pooled values are still image-wide residual tokens (cause R3 at the value level) and the objective still has no cross-image element term (R1). Candidate next levers (not run, need approval): dense VALUES as well as keys (targets mechanism 2; risk: retrieval, since only the global slot would then carry image-wide information) and K1.

## 2026-10-09 [analysis, no training] Stage S0 input-side diagnostics: the router's current patch keys point AWAY from the named object, ClearCLIP-style dense keys point at it (mass ratio .37 vs 8.33) — S1 passes its pre-registered gate; the four axis captions of one image are closer to each other than to the same axis of other images; probe headroom exists on the MS-COCO and NUS-WIDE object axes

**Status:** 🟢 S1 gate passed (4/4 conditions). Pre-registration `stageS0/PREREGISTRATION.md` (commit `92bb3d8`, 2026-10-08 19:12Z = 2026-10-09 04:12 KST, before any S0 computation); code `8814bd4`. Runs 2026-10-08 19:15–19:23Z, all rc 0 (tmux status files: `s0_d7` 74 s, `s0_d7c` 35 s, `s0_pooled` 339 s, `s0_d3_coco` 38 s, `s0_rest` 96 s; GPU 0 for the CLIP forwards, CPU for probes). Records: worktree `result/analysis/textdiag_2026-10/stageS0/` and main-tree bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS0_input_diagnostics_20261009/` (`SUMMARY.md`, `s0_summary.json`, per-test JSON, run logs). Bootstrap 95 % CI over images (1,000 resamples, seed 1234); descriptive, no test.

**Features (frozen CLIP ViT-B/16, the cache transform).** `current` = the residual-stream last-layer patch tokens the cache stores and the router uses today; `clear` = ClearCLIP-style last layer (out_proj(softmax(q qᵀ·d^-½) v) on ln_1(h_{L−1}), no residual, no FFN); `value` = MaskCLIP-style value path. All projected to the 512-d joint space.

**Positive controls.** PC1 recomputed patch tokens = cache (interactive check on 16 held-out MS-COCO images: mean cos 1.00000, max |Δ| .031; not saved as a file). PC2 recomputed global = cached `visual_global` on every train row (5,000 / 10,500 / 10,000 rows, mean and min cos 1.0, `gdna_cache_dense/*_pooled/meta.json`). PC3 oracle pointing hit .982. PC4 masks shuffled across images: current ratio .89, clear 1.27 (a mild centre bias of the dense features). PC5 the modified `d3_ceilings.py` reproduces the existing probe R exactly on all three datasets.

**D7 MS-COCO pointing game** (1,000 held-out rows; D7a = every annotated category, query "a photo of a {category}.", 1,979 pairs on 958 images; D7b = the image's own `C_primary_object` caption embedding as the query, target = categories named in it without a synonym table, 306 eligible images):

| test | feature | hit − chance | mass ratio (chance 1) | AUC (chance .5) |
|---|---|---|---|---|
| D7a | current | −.063 [−.073, −.052] | **.37** [.35, .39] | **.239** |
| D7a | clear | +.458 [.438, .478] | **8.33** [7.90, 8.72] | **.890** |
| D7a | value | +.348 [.328, .369] | 8.05 [7.62, 8.51] | .824 |
| D7a | oracle (PC3) | +.843 | 18.76 | 1.000 |
| D7b | current | −.047 [−.080, −.013] | .46 [.38, .53] | .213 |
| D7b | clear | +.509 [.459, .557] | 7.79 [6.85, 8.84] | .924 |

Pass rule (all four TRUE): clear − current D7a ratio +7.96 [7.52, 8.36], D7a hit excess +.521 [.498, .544], D7b ratio +7.34 [6.38, 8.39]; clear D7a ratio CI above 1. Post-hoc control (not pre-registered; added after PC4 showed the centre bias): within the same image, the query of category c against the mask of another category c′ — clear right 8.84 vs wrong .91, value 8.71 vs .69, current .37 vs .63. The dense features are category-specific, not just salient-object detectors; the current tokens score the named object's patches LOWER than the rest of the image.

**D7c the trained B1 MS-COCO router** (slot mass ratio on the D7b target; chance 1):

| seed | routing | slot 1 primary | slot 2 | slot 3 | slot 4 | slot 1 − mean(2–4) |
|---|---|---|---|---|---|---|
| 42 | caption-routed | 1.71 | .77 | .90 | .77 | +.90 [.72, 1.09] |
| 42 | deployed | 1.20 | .81 | 1.25 | .80 | +.25 [.12, .38] |
| 43 | caption-routed | 1.53 | .68 | .97 | .96 | +.66 [.50, .83] |
| 43 | deployed | 1.39 | .94 | .75 | .97 | +.50 [.41, .62] |
| 44 | caption-routed | 1.59 | .72 | 1.00 | .82 | +.74 [.58, .93] |
| 44 | deployed | 1.17 | .54 | .78 | 1.58 | +.20 [.11, .29] |

**D8 axis-caption distinctness** (cache `text_part[:, 1:5]`; whitening = each dataset's `text_whiten_optTrain_localOnly.npz`, the model's formula):

| dataset | space | within-image cross-axis cos | cross-image same-axis cos | axis identification (chance .25) |
|---|---|---|---|---|
| Flickr25K V4 | raw / whitened | .600 / .200 | .491 / .021 | .701 / .758 |
| NUS-WIDE V4 | raw / whitened | .617 / .178 | .512 / .023 | .717 / .781 |
| MS-COCO V5b | raw / whitened | .583 / .138 | .531 / .031 | .787 / .870 |

D2 (existing `d2/*.json`, k = 10) passes for the primary and secondary object axes only.

**D8e / D9 probe ceiling per axis and headroom over B1** (best probe R over the global, clear-mean and current-mean features; B1 = mean deployed codon R over 3 seeds):

| dataset (T) | axis | best probe R (feature) | B1 codon R | headroom | kept (probe R ≥ T) |
|---|---|---|---|---|---|
| MS-COCO (.18) | primary object | .212 (global) | .102 | +.110 | yes |
| MS-COCO (.18) | secondary object | .241 (global) | −.008 | +.249 | yes |
| MS-COCO (.18) | activity/relation | .268 (global) | .035 | +.233 | yes |
| MS-COCO (.18) | colour/texture | .066 (global) | .067 | −.001 | no |
| NUS-WIDE (.15) | primary object | .382 (global) | .115 | +.267 | yes |
| NUS-WIDE (.15) | secondary object | .024 (global) | .034 | −.010 | no |
| NUS-WIDE (.15) | activity/relation | .310 (global) | −.059 | +.369 | yes |
| NUS-WIDE (.15) | colour/texture | .450 (global) | .076 | +.373 | yes |
| Flickr25K (.10) | primary object | .307 (global) | .449 | −.142 | yes |
| Flickr25K (.10) | secondary object | .120 (clear-mean) | .137 | −.017 | yes |
| Flickr25K (.10) | activity/relation | −.035 (global) | .101 | −.136 | no |
| Flickr25K (.10) | colour/texture | .270 (current-mean) | −.066 | +.336 | yes |

(Flickr B1 scores use 2,000 rows = 500 validation + 1,500 eval-DB; the probe uses the 500 validation rows.)

**Reading.** (1) The router's current keys are anti-grounded: on CLIP's last layer the residual-stream patch tokens of the named object score lower than background (AUC .24), the known global-token behaviour of the last layer, so the router starts from keys that do not say where the object is (cause R3b confirmed at its root). Training-free dense keys from the same forward are strongly and category-specifically grounded (ratio 8.3, AUC .89). (2) The trained B1 router still learns some grounding through its adapter — slot 1 gets more mass on the named object than slots 2–4 (caption-routed +.66 to +.90, deployed +.20 to +.50) — but far below what the dense keys give for free. (3) The four axis captions of one image share more with each other (image identity) than with the same axis of other images, in raw and whitened space; the axis type is still identifiable (70–87 %), so the axis signal exists but is small next to the image signal (cause R3a confirmed). (4) Mean-pooled dense features do not raise the image-level probe ceiling; dense features help localisation, not image-level axis prediction, so S1 can only act through routing. (5) Headroom exists on MS-COCO (primary +.11, secondary +.25, activity +.23) and NUS-WIDE (primary +.27, activity +.37, colour +.37); on Flickr the B1 codon R already exceeds the probe on the object axes. Under the user's scope (object/scene axes; the 5-slot design has no scene axis, so this means the primary and secondary object slots), the claim axes are MS-COCO primary + secondary and NUS-WIDE primary; NUS-WIDE secondary falls out (probe R .024 < .15). (6) The planned GPU budget (~3 h) was not needed: S0 took about 8 minutes of wall time.

**Next.** S1 (dense keys for the router cost only) per plan v2.1. Implementation deviation from the plan's `--routing_key_cache_dir`: a compact cache of packed tokens [current | dense] per patch with freshly drawn augmented views (the existing augmented views cannot be reproduced exactly: batch size and worker count were not recorded), so keys and values come from the same augmented image; the base is re-run on the same cache (`packed_residual`), recorded in `stageS1/PREREGISTRATION.md`.

**Correction.** The Stage L entry below says the cells ran until "2026-10-09 17:00Z"; the last per-cell log (`td3_TDXM_N19_s44.log`) was written 2026-10-08 16:50:30Z, so the window is 2026-10-08 14:30Z – ≈16:50Z (the KST date was written next to a UTC clock).

## 2026-10-09 [design record, no results] Plan v2.1 after the critical re-review of plan v2: root causes R1–R5, candidate remedies K1–K7 with feasibility verdicts, user decisions (K1 deferred; claim scope = object/scene axes on MS-COCO/NUS-WIDE; S0 diagnostics approved)

Full text: `~/.claude/plans/hidden-tinkering-pine.md` §0 (v2.1) — copied into `docs/TEXT_PATH_PLAN_v2_2026-10-09.md` §8 below. Summary: v2's two causes (slots see the same patches; axis captions barely differ) are necessary but not the root; the root is **R1 — no cross-image term in the objective** (every text loss aligns a slot with the SAME image's caption; the EMA codebook clusters by visual similarity), confirmed by D4 (caption-routed S vanishes on caption swap). R2 instance NT-Xent makes every slot carry the whole image and cannot be deleted (4-A). R4 B1's codon S is global information copied through the gate and fades with length (4-G, L). R5 frozen-CLIP ceiling (S_probe .13/.29/.20).
Candidates: K1 element-level cross-image contrast (GroupViT-style noun targets; the only natural-form fix of R1; N2 failed because whole captions are unique per image) — **deferred by the user** (needs K3 first; words are OOD for CLIP without templates; relation words out of reach; target vocabulary equals the evaluation vocabulary → must be declared as the hypothesis itself). K2 dense routing keys (ClearCLIP/MaskCLIP/SCLIP; fixes R3b only; test grounding first). K3 distinct axis captions (Stage 2 option C; prerequisite for K1). K4 image-conditioned anchors (done; transport only). K5 feature-reconstruction substitute for the instance term (DINOSAUR; enabler only). K6 (CSN/ASEN) and K7 (NSVQ) excluded.
Decisions 2026-10-09: claim scope narrowed to object/scene axes with MS-COCO (T .18) then NUS-WIDE (.15) as primary; Flickr and the relation/colour axes reported only; S0 approved: D7 MS-COCO pointing game (instance masks vs the object-axis caption's category noun; model-free patch–text grounding with current vs ClearCLIP-style dense features, plus the B1 COCO model's routing mass on the mask), D8 axis-caption distinctness (local-local cosine, D2, S_probe with global and dense-mean features), D9 headroom. Pass rule for S1 fixed before running: dense grounding > current on 3/3 seeds and > chance.

## 2026-10-09 [design record, no results] Text-path modification plan v2: the input side (patch-to-slot grounding, axis-caption distinctness) is the only part no campaign has touched; primary dataset moves to MS-COCO (masks + headroom)

Full text: `docs/TEXT_PATH_PLAN_v2_2026-10-09.md` (user instruction 2026-10-08 #2: find an effective remedy, then rewrite the plan). Basis: Stages 3, 3-C, 4-G, 4-A, 4-D, L (loss side, routing-query side and training length all tested; none produced slot-specific deployed codes; B1's codon signal is largely global information copied through the gate and fades with training). Untested causes kept from the records: (A) slots see nearly the same patches (router cost on CLIP last-layer patch tokens, known to be poorly localized — ClearCLIP ECCV'24, MaskCLIP ECCV'22, SCLIP'24; strongest patch 2.3–4.1× the uniform share; each patch to ~3 of 5 slots); (B) the four axis captions of one image barely differ (local-local cosine .58–.62). Ceiling: S_probe .13/.29/.20, so Flickr has little headroom.
Stages: S0 diagnostics (D7 MS-COCO pointing game with instance masks, current vs dense CLIP features; D8 axis-caption distinctness of V4/V5b vs Stage 2 option-C pilot; D9 headroom), S1 dense-grounded routing keys (training-free ClearCLIP-style last layer, routing cost only), S2 distinct axis captions (option C), S3 image-conditioned anchors on the passing base (code from Stage 3-C), S4 conditional (decoder as the instance-term substitute; gate-off readout as a diagnostic). New endpoint: axis-exclusive S; new stability rule: pass at N and N+5. Kept: N, the gate, text_hash_ntxent / xmodal_commit, H2 recipe; excluded: offline graph X and constructed T. User decisions pending: COCO as primary, dense cache re-extraction on /home, resuming Stage 2 option C (axis names), the stability rule.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage L: training length. Every Stage 1–3 Flickr variation re-run to N = 19 (and B1 at N = 9): retrieval falls on every arm, the codebooks mature (dead → 0, unique +.05–.14), but slot specificity does not appear — no arm's deployed codon S at N = 19 reaches B1's at N = 4, and B1's own codon text effect shrinks from +.15–.19 to −.01/+.17/−.00

**Status:** 🔴 for the "too short to learn" hypothesis (user question 2026-10-08); 🟢 as a control (it closes a confound that applied to every earlier campaign). Pre-registration `stage3/PREREGISTRATION.md` (Stage L and Stage L extension). Cells 2026-10-08 14:30Z – 2026-10-09 17:00Z: B1 at N = 9 (L9) and 19 (L19), P-mem+SS at 19 (L19p), P-mem+SS with p_start 1 at 4 (PmemSSp1), and 12 arms × 3 seeds at N = 19 (tags `<original>_N19_s<seed>`), all with `--sinkhorn_schedule_horizon N+1` (length and Sinkhorn schedule change together, for every arm alike). 2,000-row A3 v2 on the final checkpoint; validation metrics at epochs 4/9/14/19 from `log.csv`. Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageL_train_length_20261008/` (`length_table.txt`, `cells.txt`, `eval_runs.txt`, per-cell logs). d4d6 does not apply to OFF/S/SN2/MIX (no caption-routed training forward) and returned rc 1 for those 12 runs, as at N = 4.

Mean ± SD over seeds 42/43/44 (validation, Flickr25K):

| arm | mAP@R N4 | N19 @e9 | N19 @e19 | unique N4 → N19 | dead N4 → N19 | deployed codon S N4 → N19 | deployed codeword S N4 → N19 |
|---|---|---|---|---|---|---|---|
| B0 | .748 | .727 | .719 | .540 → .649 | .182 → .005 | +.011 → −.021 | +.012 → −.048 |
| **B1 (H2)** | .748 | .727 | .709 | .558 → .646 | .157 → .013 | **+.155 → +.072** | +.019 → +.040 |
| OFF | .735 | .700 | .687 | .459 → .539 | .151 → .000 | −.011 → +.021 | +.002 → +.009 |
| TD | .739 | .731 | .728 | .515 → .591 | .083 → .019 | −.002 → +.037 | +.061 → +.027 |
| XM0 | .744 | .727 | .718 | .507 → .597 | .192 → .013 | +.041 → −.004 | −.025 → +.015 |
| TDXM | .754 | .725 | .714 | .542 → .589 | .084 → .009 | +.108 → +.033 | +.051 → +.042 |
| TDXM5 | .753 | .722 | .714 | .457 → .555 | .177 → .001 | −.068 → −.003 | −.018 → +.045 |
| S | .758 | .735 | .721 | .449 → .523 | .166 → .000 | +.071 → +.060 | +.029 → +.019 |
| SN2 | .756 | .736 | .722 | .463 → .523 | .154 → .000 | +.022 → +.071 | +.012 → +.030 |
| BN2 | .751 | .731 | .718 | .581 → .630 | .140 → .011 | +.055 → +.019 | +.021 → +.028 |
| P-mem+SS | .756 | .735 | .721 | .449 → .569 | .191 → .000 | +.078 → +.059 | +.070 → +.032 |
| P-head | .756 | .737 | .726 | .465 → .589 | .226 → .000 | +.100 → +.064 | +.079 → +.037 |
| P-head noSS | .753 | .736 | .716 | .528 → .670 | .208 → .001 | +.023 → +.036 | +.040 → +.076 |
| MIX | .755 | .736 | .720 | .455 → .545 | .179 → .000 | +.060 → +.035 | +.029 → +.033 |

B1 at N = 9 (L9): mAP@R .730/.739/.734, unique .63–.65, dead .02–.03, codon S +.004/+.124/+.181. P-mem+SS with full deployment-regime exposure at N = 4 (PmemSSp1): codon S +.015/+.061/+.098, codeword S +.043/+.025/+.026 (below P-mem+SS). P-mem deploy-only on the B1 N = 19 checkpoints: codon S +.007/+.148/+.061 → +.026/+.064/+.066. **B1 − OFF codon S per seed: N4 +.145/+.187/+.166 → N19 −.012/+.169/−.004.**

**Reading.** (1) Training length is not why the designs fail: with 4.75× the steps every codebook is healthy (dead ≈ 0) and unique codes rise on every arm, yet the slot-specific sharing that A3 measures does not grow on any arm; the largest N19 codeword S is +.076 (P-head noSS) and the largest codon S +.072 (B1), both below T = .10. (2) Longer training ERODES B1's codon effect (2 of 3 seeds lose it entirely) and costs .02–.05 mAP@R on every arm; only TD keeps retrieval (−.011). (3) Every arm's N = 19 codon S is close to OFF's (+.021), so whatever text adds at N = 4 is a transient of early training, consistent with the Stage 4-G finding that B1's codon S is largely global information copied into the local codons. (4) The two levers left untested by any campaign are on the input side: how distinct the four axis captions of one image are (local-local text cosine .58–.62; D2/D3 ceilings S_probe .13/.29/.20) and how separately the router hands patches to the slots. These go into the plan rewrite (user instruction 2026-10-08 #2). Descriptive, n = 3, no test.

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-D (plan 4d): `text_hash_ntxent` is not removable on either base (codon S and retrieval fall); `xmodal_commit` is removable on the P-mem+SS base by the pre-registered rule (codon S within T, retrieval −.005)

**Status:** 🟡 one removable term (on the P-mem+SS base only). Pre-registration `stage3/PREREGISTRATION.md` (Stage 4-D); cells 2026-10-08 13:27Z onward (Flickr25K, seeds 42/43/44); `td3_TH0_s42` hung in its DataLoader for 2.2 h with no error and was killed by PID at 15:35Z and re-run in a per-GPU queue (record: `textdiag_stage4d_text_term_reduction_20261008/td3_TH0_s42.failed1.log`); 2,000-row scoring; `summarize_3c.py TH0 TH0p XM0p`. Removable = codon S within T = .10 of the base on 3/3 seeds AND P-RET (mean ≥ base − .008) AND P-HEALTH.

| arm | base | delta | val mAP@R Δ (42/43/44) | unique Δ | dead | deployed codon S (base) | deployed codeword S (base) |
|---|---|---|---|---|---|---|---|
| TH0 | B1 | `--lambda_text_hash_ntxent 0` | −.010 / −.023 / −.021 | −.03 / −.04 / −.00 | .209/.219/.145 | −.068 / +.035 / +.159 (+.161/+.196/+.109) | −.018 / −.004 / +.070 |
| TH0p | P-mem+SS | same | −.013 / −.018 / −.029 | +.07 / +.04 / +.07 | .148/.167/.105 | −.043 / −.091 / +.044 (+.051/+.061/+.121) | −.022 / −.032 / +.022 |
| XM0p | P-mem+SS | `--lambda_xmodal_commit 0` | −.004 / −.007 / −.003 | +.01 / −.03 / −.03 | .152/.117/.200 | +.064 / +.011 / +.044 | +.058 / −.003 / +.050 |

**Verdicts.** TH0: not removable (codon S −.229/−.161/+.051; P-RET fails, mean −.018). TH0p: not removable (codon S −.095/−.152/−.077; P-RET fails, mean −.020). XM0p: removable by the rule (codon S +.013/−.050/−.077, all within T; mAP mean −.005; unique −.014; dead within bound), though its codeword S falls (−.042/−.049/−.014). On B1, `xmodal_commit` removal was already measured as XM0 (codon S −.08/−.08/−.19, Stage 3) and stays. So `text_hash_ntxent` (the codon heads' only text signal) is load-bearing for retrieval and codon S on both bases; `xmodal_commit` matters when the training router sees captions (B1) and not when it mostly sees memory anchors (P-mem+SS), consistent with its role of pulling caption-routed slot tokens toward the caption's codeword. Descriptive, n = 3, no test.

**Recording change (user order 2026-10-09).** From this stage on, every run directory of this line lives in `/home/yschoi/GroundedDNA/result/` and every stage has a bundle in `/home/yschoi/GroundedDNA/result/analysis/textdiag_stage*/` (cells.txt, eval_runs.txt, per-cell logs, PREREGISTRATION.md, summary, RESULT.md), built by `result/analysis/textdiag_2026-10/make_main_bundles.py`; 107 earlier run directories were moved there on 2026-10-09 (old → new paths in `result/analysis/textdiag_2026-10/RUN_DIR_MOVES.tsv`). New cells run through `stageL/run_queue_main.sh` (per-cell timeout, records written as the cell finishes).

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-A (plan 4a): removing the local slots' instance-contrastive term collapses the local codebooks (dead .47–.61, unique .13–.35) on both bases; the codon S becomes seed-erratic; 4a fails P-HEALTH on 9/9 cells

**Status:** 🔴 negative. Pre-registration `stage3/PREREGISTRATION.md` (Stage 4-A); code `92bed6e` (`--cibhash_ntxent_slot_norm {computed,all}`: sum / M so the global NT-Xent term keeps its 1/M share when the four local terms are dropped; test `tests/test_cibhash_slot_norm.py`, mutant caught; default bit-identical); cells 2026-10-08 13:05–13:13Z (Flickr25K, seeds 42/43/44); 2,000-row scoring; `summarize_3c.py A0 A0p A1`.

| arm | base | delta | val mAP@R Δ (42/43/44) | unique (base) | dead (base) | deployed codon S (base) | deployed codeword S (base) |
|---|---|---|---|---|---|---|---|
| A0 | B1 | `--cibhash_local_target none --cibhash_ntxent_slot_norm all` | **−.031 / −.011 / −.011** | .209/.207/.202 (.557/.554/.563) | **.508/.544/.606** (.155/.117/.200) | +.009 / +.179 / −.122 (+.161/+.196/+.109) | −.046 / +.021 / −.070 (+.083/−.005/−.021) |
| A0p | P-mem+SS | same | +.004 / +.014 / +.007 | .300/.181/.349 (.429/.454/.463) | .520/.472/.575 (.186/.159/.228) | +.171 / −.045 / −.105 (+.051/+.061/+.121) | +.090 / +.007 / −.048 (+.100/+.046/+.064) |
| A1 (control, legacy norm = global term ×5) | B1 | `--cibhash_local_target none` | −.002 / +.003 / +.020 | .212/.127/.269 | .477/.494/.588 | −.021 / +.140 / −.090 | −.005 / +.018 / −.066 |

**Verdicts.** P-HEALTH fails on every cell (dead 2.4–5× the base, unique −.11 to −.43). P-DELTA fails (no arm ≥ T on 3/3; the per-seed codon S swings from −.12 to +.18 because the lexical statistic becomes unstable when a codebook keeps 50–70 dead codewords). P-RET: A0 fails (s42 −.031 = terminal bound), A0p and A1 pass. The train-routed codeword S of A0 s42 (+.275) shows the slot tokens still separate axes before quantisation; the collapse is in the codebooks, which the local instance pressure was keeping alive.

**Reading.** The plan's cause 1 ("each slot asked to identify the image alone makes every slot carry the whole image") cannot be fixed by deleting the term: without instance pressure the local tokens of different images fall onto a few codewords. Stage 5 (a patch-feature reconstruction decoder as the replacement information-preserving term) is the pre-registered remedy and a user decision. Per the user's order the remaining structural lever is 4d (text-term reduction); `xmodal_commit` removal on B1 was already measured as XM0 (codon S −.08/−.08/−.19, Stage 3 entry), so 4d runs `--lambda_text_hash_ntxent 0` on both bases and `--lambda_xmodal_commit 0` on P-mem+SS. Descriptive, n = 3, no test.

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-G: removing (G0) or weakening (G1) the codon-stage global gate on B1 and on P-mem+SS. The deployed codon S FALLS on both bases: the global codeword mixed into every local codon is load-bearing for B1's codon S, not what washes a codeword-level signal out. Unique codes +.02–.09, dead codes down, retrieval within −.009

**Status:** 🔴 both arms fail P-DELTA on both bases; the "washing" reading of Stage 3-C is refuted. Pre-registration `stage3/PREREGISTRATION.md` (Stage 4-G); cells 2026-10-08 12:31–12:55Z (Flickr25K, seeds 42/43/44, GPUs 0–5; the first wave-2 launch failed before python with an empty command — my launcher-path error, relaunched as `td3_G1r_*`/`td3_G1pr_*`, result dirs `td3_G1_*`/`td3_G1p_*`); scored on 2,000 rows (`stage3/a3v2_2000`, `d4d6`); `summarize_3c.py G0 G0p G1 G1p`. Flags are the existing `--disable_global_gate` (v23b) and `--global_gate_init_logit -3.0` (Stage 9); no code change; B1 trains with the gate at sigmoid(4.595) ≈ .99.

| arm | base | val mAP@R Δ (42/43/44) | unique Δ | dead (base) | **deployed codon S** (base) | deployed codeword S (base) | train/deploy agreement |
|---|---|---|---|---|---|---|---|
| G0 `--disable_global_gate` | B1 | −.005 / −.008 / +.007 | +.03 / +.03 / +.04 | .148/.067/.177 (.155/.117/.200) | **−.015 / +.047 / −.022** (+.161/+.196/+.109) | −.054 / +.058 / +.021 (+.083/−.005/−.021) | .54–.61 |
| G0p | P-mem+SS | −.007 / −.004 / −.009 | +.09 / +.05 / +.05 | .106/.147/.192 (.186/.159/.228) | +.049 / +.004 / +.092 (+.051/+.061/+.121) | −.007 / +.084 / +.049 (+.100/+.046/+.064) | .81–.86 |
| G1 gate init −3.0 | B1 | −.006 / −.005 / +.014 | +.03 / +.04 / +.02 | .089/.177/.203 | +.065 / +.020 / +.075 | +.034 / −.006 / −.010 | .49–.62 |
| G1p | P-mem+SS | −.007 / −.001 / −.007 | +.08 / +.04 / +.05 | .150/.148/.181 | +.077 / −.027 / +.089 | +.056 / +.040 / +.022 | .81–.85 |

**Verdicts.** P-DELTA (codon, T .10, 3/3): all four fail; codon S − base = G0 −.176/−.149/−.131, G0p −.003/−.056/−.030, G1 −.096/−.176/−.033, G1p +.026/−.088/−.033. P-RET: passes (means −.002 / −.007 / +.001 / −.005; G0 s43 −.0083 is at the bound). P-HEALTH: passes everywhere (unique up on 12/12 cells, dead down on 10/12).

**Reading.** The global codeword added to each local codon (gate ≈ .99) is where a large part of B1's codon-level S comes from: pairs that share an axis-m word also share scene-level content, and a shared global codeword inside every local codon makes their slot-m codons coincide more often. Removing it does not release a hidden slot-specific signal; the codeword-level gain of P-mem+SS (+.10/+.05/+.06) stays at the codeword level with or without the gate. So the codon-level S that the paper's claim rests on is, in part, global information replicated into the local codons, and the codeword→codon stage is not the bottleneck that Stage 3-C suggested. Side effect confirmed from earlier records: the gate trades code diversity for retrieval (unique +.02–.09, dead −.01–.08, mAP −.002…−.007 mean). Next per the user's order (2026-10-08): 4a (remove the local slots' instance-contrastive term, with a new normalisation option so the global term keeps weight 1/M), then 4d. Descriptive, n = 3, no test.

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 3-C: image-conditioned routing anchors (caption-memory projection / predictor head, scheduled sampling, MIX control). Train/deploy codeword agreement rises to .83–.89 and the deployed CODEWORD-level S becomes consistently positive, but the CODON-level S does not exceed B1 on any arm and unique codes fall by ~.10; the image-conditioned family does not pass P-DELTA

**Status:** 🔴 negative on the claim endpoint (codon S), 🟡 informative on the mechanism endpoint (codeword S, agreement). Plan §Stage 3-C (approved 2026-10-08); pre-registration `stage3/PREREGISTRATION.md` (Stage 3-C section); code `dd8b5f9` (tests 37, mutants 5/5 caught, defaults bit-identical); cells 2026-10-08 10:54–11:03Z (Flickr25K, seeds 42/43/44, GPUs 0–5); scored on 2,000 rows (`stage3/a3v2_2000`, `d4d6`); `stage3/summarize_3c.py` prints the table. Base B1 = Stage-1 H2.

**Design (prior work → arm).** DeCap (ICLR 2023) projection-based decoding → **memory anchor**: Σ_j softmax(cos(v_img, t_j,m)/τ)·t_j,m over the 4,500 opt-train rows' raw per-axis caption features (τ .01; vector-match self-exclusion in training), passed through the SAME whitening + per-slot text adapter as real captions. Modality hallucination (Hoffman et al. 2016) / CoCoOp meta-net → **predictor head** (LN–Linear–GELU–Linear, residual on the image feature, zero-init; loss 1 − cos to the stop-grad cached caption feature, λ 1.0; detached before the router). Scheduled sampling (Bengio et al. 2015) → per-image swap of the caption routing query for the image-conditioned one with p 0 → 1 over epochs 0–4 (dedicated RNG); text losses always see the caption. MIX control: query = norm(α·norm(caption) + (1−α)·codebook mean), α 1 → 0; deployment = codebook mean. Offline feasibility (raw CLIP space, held-out 1,000 rows): centred cos(memory anchor, true anchor) .48/.32/.49/.44 per axis vs axis-mean .01.

| arm | training | val mAP@R Δ vs B1 (42/43/44) | unique (B1 .557/.554/.563) | dead (B1 .155/.117/.200) | **deployed codon S** (B1 +.161/+.196/+.109) | deployed codeword S (B1 +.083/−.005/−.021) | train/deploy codeword agreement (B1 .52–.69) | anchor fidelity (adapter cos) |
|---|---|---|---|---|---|---|---|---|
| **P-mem** (deploy-only, B1 weights, τ .01) | none | −.0007 / +.0011 / +.0033 | .555 / .545 / .582 | — | +.044 / +.123 / +.099 | +.015 / +.024 / +.048 | .68–.75 | .67 (τ .02 .65, τ .05 .43) |
| **P-mem+SS** | yes | **+.0064 / +.0054 / +.0117** | .429 / .454 / .463 (−.13/−.10/−.10) | .186 / .159 / .228 | +.051 / +.061 / +.121 | **+.100 / +.046 / +.064** (CI > 0 on 3/3) | **.83–.89** | .70 |
| **P-head** (+SS) | yes | +.0004 / +.0044 / +.0172 | .475 / .466 / .454 (−.08/−.09/−.11) | .209 / .241 / .227 | +.133 / +.009 / +.157 | +.111 / +.035 / +.090 | .82–.86 | .79 (pred loss .19) |
| P-head, no SS (control) | yes | −.0033 / +.0033 / +.0135 | .519 / .533 / .533 (−.04/−.02/−.03) | .184 / .223 / .217 | −.001 / −.044 / +.115 | +.040 / −.006 / +.087 | .67–.76 | .78 |
| MIX (control) | yes | +.0039 / +.0036 / +.0118 | .461 / .436 / .468 (−.10/−.12/−.10) | .170 / .209 / .156 | +.030 / +.074 / +.076 | +.038 / +.011 / +.038 | n/a (`d4d6` refuses routing_mode "mix") | — |

P-mem τ grid on the B1 weights (val mAP@R Δ): τ .02 −.0008/+.0015/+.0057, τ .05 −.0007/−.0037/+.0095; unique falls with τ (s42 .555/.551/.543). Memory softmax max-weight median .23 at τ .01 (not 1-NN), .03 at τ .02.

**Verdicts (pre-registered rules).**
- **P-DELTA (codon, T = .10, 3/3 seeds): fails on every arm.** Codon S − B1: P-mem −.117/−.073/−.009; P-mem+SS −.110/−.135/+.013; P-head −.028/−.187/+.048; P-head-noSS −.162/−.240/+.006; MIX −.131/−.122/−.032.
- **P-RET: passes on every trained arm** (means +.008 P-mem+SS, +.007 P-head, +.005 P-head-noSS, +.006 MIX); P-mem deploy-only is neutral.
- **P-HEALTH: fails on P-mem+SS, P-head and MIX** (unique −.10 to −.13 vs the −.08 bound; dead > B1 + .05 on 5/9 of their cells); P-head-noSS passes.
- Mechanism endpoint: the deployed **codeword** S is positive with CI > 0 on 3/3 seeds for P-mem+SS (first arm to do so) and on 2/3 for P-head; the caption-routed and deployed codes now agree on 83–89 % of codewords (B1 52–69 %, TDXM5 73–75 %).
- F7 (fidelity ≥ .30 but S unchanged): adapter-space fidelity .67–.79 on every arm while the codon S does not rise → **the image-conditioned family is closed for the codon-level claim.**

**Reading.** (1) Giving the deployment path a per-image query in the caption space does what it was built for — the deployed codewords now follow the caption-routed ones — and it costs nothing in retrieval (P-mem+SS even gains +.008). (2) But the slot-specific sharing that the lexical rule measures survives only at the codeword level (+.02 to +.11) and not at the codon level, which is the paper's endpoint. The codon of a local slot is formed from its own codeword plus the global codeword (plan cause 5), so a codeword-level gain can be washed out in the codon stage; this is now the most direct lever left (Stage 4 structural changes: codon-stage global mixing, local instance-contrastive 4a, global gate 4c). (3) Every arm that trains on image-conditioned queries loses ~.10 unique codes, as arm S did: the per-image query variation that the caption supplied was holding codes apart. (4) The B1 codon S of .11–.20 (Flickr only) remains the best deployed codon signal, and it depends on caption-anchor routing during training. Descriptive, n = 3, no test. Nothing under the anchor trees was touched; GPUs 0–5 idle again.

## 2026-10-08 [design record + pilot of the attribute step, no training] Stage 2 step 2 cannot be done by the 8B VLM as "concept abstraction": it copies phrases; replaced by a non-VLM exact dedupe + direct attribute grouping on phrase samples. Attribute sets per dataset below (NOT yet confirmed by the user; chains not relaunched)

**Branch** `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`. Tools: `tools/stage2_attributes_from_phrases.py` (46a9c5d, 5e01a76), runner `cache_eval/stage2_alt_run.sh`; outputs `cache_eval/stage2_alt/<ds>/` (`phrases_dedup.json`, `attributes_shuffle{0,1,2}.json`, `attributes.json`); tmux `stage2_alt2` (Flickr, NUS; 2026-10-08 00:54–01:00Z, GPU 1) and `stage2_alt3` (COCO; 01:02–01:05Z, GPU 1). Qwen3-VL-8B-Instruct, greedy decoding, text-only input.

### 1. Why step 2 (VLM concept list) was dropped
Step 1 (survey: free phrases per image, 1,000 + 500 images per dataset) is complete and unchanged. Step 2 as designed ("read the phrases and write the collection's concepts") was tried in four forms (cumulative list; two-level per-batch extraction + consolidation, batches of 80 then 25 images; v3 names-only lists with regex fallback, commit abb290e). In every form the text-only model **copied the input phrases** instead of abstracting them: 70–100 % of returned "concepts" were verbatim survey phrases, consolidation passed 444 → 403 strings through, long replies overflowed 4,096–6,144 tokens (NUS produced one 26 k-character line, COCO malformed JSON). The step added nothing a sort-and-dedupe does not, so step 2 is now **exact-match dedupe of the survey phrases (lower-cased, whitespace-normalised), no VLM**. This changes the approved 4-step flow at step 2 only; steps 1, 3 (attributes) and 4 (captions) and their prompt wordings are unchanged.

### 2. Step 3 as run: PROMPT_ATTRIBUTES on random phrase samples
Input = 300 phrases sampled uniformly from the deduplicated pool (seeds 0, 1, 2); the three groupings are then merged by PROMPT_ATTRIBUTES_MERGE when they differ (they always did). Two execution fixes, both to the OUTPUT-SIZE clause only, selection criteria unchanged: (i) "the concepts that belong to it" → "up to 8 of the listed concepts that belong to it" (with 300 phrases the model enumerated every phrase and looped past 3,072 tokens on all three datasets); (ii) a shuffle whose reply still overflows is retried with the first 150, then 100 phrases of the same permutation (needed once: COCO shuffle 1). Prompt sha256s and full texts are stored in `attributes.json`.

| dataset | survey images | phrase tokens | unique phrases | shuffle 0 | shuffle 1 | shuffle 2 | merged (final candidate) |
|---|---|---|---|---|---|---|---|
| flickr25k | 1477 | 17557 | 11992 | Lighting and Atmosphere / Composition and Framing / Subject and Focus / Color and Pattern | Lighting and Atmosphere / Composition and Framing / Subject and Action / Texture and Detail | Color Palette and Tone / Surface Texture and Material / Lighting and Shadow Direction / Composition and Framing | **Lighting and Atmosphere / Composition and Framing / Subject and Action / Texture and Detail** |
| nuswide | 1499 | 17789 | 9461 | Lighting Conditions / Color Palette / Surface Texture / Composition and Framing | Lighting Condition / Composition and Framing / Surface and Texture / Subject and Focus | Lighting and Atmosphere / Composition and Framing / Color and Texture / Subject and Activity | **Lighting and Atmosphere / Color Palette / Surface and Texture / Subject and Activity** |
| mscoco | 1479 | 17631 | 11188 | Lighting and Atmosphere / Color Palette and Dominant Hues / Surface Texture and Material / Object and Scene Composition | Color Dominance / Surface Texture and Material / Subject Type and Action / Environmental Context and Setting (150 phrases, retry) | Subject Focus / Color Palette / Surface Texture / Environmental Context | **Lighting and Mood / Color Dominance / Surface Texture and Material / Subject and Action** |

**Merged definitions**

- flickr25k:
  - *Lighting and Atmosphere* — Describes the quality, source, and mood of illumination, including natural or artificial light, ambient glow, and atmospheric effects.
  - *Composition and Framing* — Describes the spatial arrangement, perspective, and structural elements that define how the image is framed or oriented.
  - *Subject and Action* — Describes the primary subject or activity depicted, including human or animal figures and their behaviors.
  - *Texture and Detail* — Describes surface qualities, patterns, and fine visual elements that add tactile or intricate visual interest.
- nuswide:
  - *Lighting and Atmosphere* — Describes the overall illumination, time of day, weather, or atmospheric conditions present in the image.
  - *Color Palette* — Describes the dominant or notable color tones present in the image, including saturated hues or monochromatic schemes.
  - *Surface and Texture* — Describes the physical properties and visual feel of surfaces, such as wetness, roughness, or material type.
  - *Subject and Activity* — Describes the primary living or inanimate subjects and their actions or states within the image.
- mscoco:
  - *Lighting and Mood* — Describes the quality, source, and emotional tone of illumination in the scene.
  - *Color Dominance* — The primary color scheme or hue that defines the visual tone and contrast of the image.
  - *Surface Texture and Material* — Describes the tactile or visual quality of surfaces, including material composition and physical state.
  - *Subject and Action* — The primary living subject or object and its state of motion, behavior, or compositional role.

### 3. Observations (facts, not a verdict)
1. **The model groups by descriptive modality, not by content.** On all three datasets the attributes are lighting, colour, surface/texture and (in some shuffles) subject or composition. This happens although the sampled inputs are mostly object phrases (e.g. Flickr shuffle 0 saw "squirrel", "white dress", "biplane flying in sky", "yellow umbrella", …). The prompt's requirement "a kind of visual information that can be described for most images and whose description differs from image to image" is satisfied trivially by lighting/colour/texture (every photo has them), which plausibly drives this choice. Relation words appear nowhere; "Composition and Framing" (Flickr merged, NUS/COCO shuffles) is a camera-side attribute.
2. **The attribute set is sample-dependent.** A subject/object attribute appears in 2/3 Flickr shuffles, 2/3 NUS shuffles, 3/3 COCO shuffles; colour appears in 1/3 Flickr, 3/3 NUS, 3/3 COCO; composition in 3/3 Flickr, 3/3 NUS, 1/3 COCO. The merge call then decides which four survive. The merged sets of NUS and COCO agree (lighting / colour / surface / subject+action); Flickr differs (composition instead of colour).
3. The `agreement` field (membership Jaccard) in `attributes.json` is uninformative under the 8-example clause (different samples, 8 examples each) and is labelled so; `n_assigned` likewise.
4. Survey pools are dominated by background/sky/lighting phrases (top phrases: "dark background", "black and white", "blue sky", "cloudy sky"; NUS "blue sky" 174, "horizon line" 150; COCO "trees in background" 64). Reported for information only; no frequency was used to choose anything (user rule 2026-10-07).

### 4. Status
No caption was generated under these attributes; the dataset chains (`tools/stage2_run_dataset.sh`) remain stopped at the concepts step and were not rewired. Pending user decisions: (a) accept the structural change at step 2 (non-VLM dedupe), (b) accept the merged attribute sets as the VLM's decision, or spend one of the two allowed wording revisions of PROMPT_ATTRIBUTES, or something else. Rule ③ (attributes are never edited after generation) is respected: nothing above was hand-edited.

## 2026-10-07 [design record, no results] Stage 2 caption redesign: four VLM prompts fixed after a history review (PROJECT_LOG prompt issues V1–V9) and a literature review; user decisions (a) no relation-avoidance wording, (b) field length "about 5 to 10 words", no length A/B

**Status:** 🟢 approved design (user, 2026-10-07). Principle: the VLM decides concepts and axes; the
designer supplies only images, output format, the count (4 local attributes = slot count) and a rough
length. No labels, no tags, no caption statistics, no designer taxonomy. Image-based survey only
(label vocabulary rejected: it would narrow the unsupervised claim).

**History review (what the plan must not repeat; PROJECT_LOG lines in the 2026-10-07 review):** V5
NO-GO — universal/abstract axes collapse to image-independent phrases (L20068) and `scene_type` was the
redundant slot (L6246); V8 critique — relations/colours are arguments of objects (vlm file L1181);
frequency-selected concepts are the ones every image shares (A0 overlap 34–51); V7 hedging migrates
when "none" is banned (34–83 %) and the extractor catches only literal ""/"none"; the .83 cosine stop
rule was a SigLIP2 number (CLIP never reaches it); slot-name prefixes survive axis centring; V6b-style
duplicate captions are false negatives for `text_hash_ntxent`; tools import the prompt from the main
repo; whitening uses slots 1–5 (empty 5th slot = constant vector); positional key mapping fails
silently; A3's lexical rule assumes noun/noun/verb/colour kinds by slot position.

**Literature review (web, 2026-10-07; judge over three threads):** the four-step structure matches
ALBM (summarise freely generated concepts rather than asking for attributes), X-Cluster / IC|TC /
TnT-LLM (caption → propose → consolidate). Contradictions fixed: mini-batch concept updates instead
of one 12k-line pass (VisDiff, GoalEx, TnT-LLM, Order Effect); C_global 10–15 words (Long-CLIP
effective length ≈ 20 tokens); separate visual-check pass (ALBM q_vis; VLG-CBM/DN-CBM); phrase length
1–4 words and "fewer is fine" (LeHaCE: hallucination ∝ output length; POPE). Supported: image input,
"do not guess", generic/rare concept removal, 5–10-word fields (Long-CLIP; CLIP single words are OOD),
"never state absence" (NegBench), no attribute-name prefix, greedy without few-shot. Open (to be
measured): stability of a fixed K = 4 grouping, effect of "do not repeat", guessing induced by "nearest
visible thing", survey saturation at 1,000 images, whether frozen CLIP separates the found axes
(S_probe per attribute, after full generation).

**Prompts (final; the exact text lives in `tools/stage2_prompts.py` with sha256 recorded in every
output row):** ① SURVEY (image; 1,000 `opt_train_rows` per dataset; 1–4-word phrases, ≤ 12, fewer is
fine; JSON; do not guess). ②-a CONCEPTS (text; 50–100-image mini-batches updating a cumulative list;
drop non-visual / same-meaning / nearly-every-or-almost-none concepts). ②-b VISUAL CHECK (text; keep
only concepts visible without outside knowledge; CLIP-cosine > .9 pairs merged and reported).
③ ATTRIBUTES (text; exactly 4; "most images … differs from image to image"; minimal overlap;
"describable without naming what another attribute describes"; `note` if fewer than 4; three
concept-order shuffles, agreement reported, merge pass if they differ; no relation-avoidance sentence —
user decision (a)). ④ CAPTIONS (image; attribute fields first, C_global last; each field "about 5 to
10 words … keep it to what is actually in the image"; C_global 10–15 words; visible things only, never
state absence; no repetition; no attribute-name prefix; greedy) — user decision (b): no length A/B.

**Pilot (500 opt-train images per dataset, disjoint from evaluation rows) and gates:** parse or
unmatched-key ≤ 1 %; none-like/negation/hedge patterns ≤ 1 %; field starts with attribute name ≤ 1 %;
cross-attribute top-100 word overlap ≤ the V4 (COCO: V5b) value on the same rows; stop for a user
decision if the within-image mean cosine of the four fields (raw CLIP EOS space, slots 1–4) exceeds the
matched V4 value + .03 or any attribute's cross-image same-slot cosine ≥ .75. Reported only: length,
per-field-position none/hedge/duplicate rates, per-attribute duplicate rate (user decision if > 5 %),
type/token, unseen-noun rate (④ nouns not in ① phrases), survey saturation (new-phrase rate on 500
extra images), shuffle agreement (Jaccard). At most two wording revisions of ④; ③ is never edited.
S_probe per attribute after full generation, beside V4. Full generation starts automatically when the
gates pass (user instruction 2026-10-07); the four attributes are reported at that point and the user
may halt.

**Pipeline:** new tools in this worktree (prompt imported locally, outputs to `cache_eval/stage2/`
on /home, explicit attribute→legacy-key map with unmatched keys counted as failures and retried,
original fields kept under `codebook_texts_v10`, resume-safe, 2 shards per GPU) → pooled text
features → token features (donor = new pooled dir) → whitening fitted on slots 1–4 only (new option)
with `GDNA_NUM_SEMANTIC_PARTS=5` → cell C = B1 + new captions, Flickr first. A3 v2's per-slot lexical
kind is set from each attribute's definition before any caption is scored and validated with the
oracle-mix control; V4/V5b re-scored under the same rule.

---

## 2026-10-07 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 3 arm N1 (TD, text-dropout path consistency): fails P-DELTA at the codon level; the codon-level text effect of B1 depends on `xmodal_commit`; the consistency term at λ .05 halves dead codewords but does not transfer the caption-routed signal to the deployed codes

**Status:** 🔴 negative for N1 as configured; 🟡 diagnostics informative. Pre-registered in
`result/analysis/textdiag_2026-10/stage3/PREREGISTRATION.md`. Code `498cc4a` + `f0dd43e` (flags
`--lambda_path_consistency`, `--path_consistency_tau` (.5, on per-row standardised codebook
distances), `--text_dropout_p`; 28 tests; gate `td3_gate_H2_s42` bit-identical to `td1_flickr_H2_s42`).
Cells (Flickr25K, seeds 42/43/44, GPUs 1-5, 2026-10-07 05:28–05:58Z), scored on 2,000 rows (500 val +
1,500 eval-DB) with A3 v2 and `d4d6`; records `stage3/{a3v2_2000,d4d6,A3V2_2000_SUMMARY.md}`.
First smoke with τ .1 on raw squared distances collapsed the codebook (term 589, dead .76); fixed before any cell.

| arm | delta vs B1 (= Stage-1 H2, 10 terms) | mAP@R Δ (42/43/44) | dead | **codon S** (B1: +.161/+.196/+.109) | codeword S (B1: +.083/−.005/−.021) | caption-routed S |
|---|---|---|---|---|---|---|
| **TD** (N1) | `xmodal_commit` → `path_consistency` .05, p = 1 | −.015 / −.012 / +.000 | .07–.09 | **+.131 / −.091 / −.046** | +.065 / −.021 / +.139 | +.08 / +.09 / +.11 |
| XM0 | `xmodal_commit` 0 only | −.010 / −.010 / +.006 | .17–.21 | +.086 / +.115 / −.079 | −.054 / +.032 / −.051 | +.02 / +.04 / +.06 |
| TDXM | + `path_consistency` .05, `xmodal_commit` kept (11 terms, diagnostic) | −.009 / +.006 / +.021 | **.07–.09** | +.070 / +.141 / +.111 | +.128 / +.078 / −.053 | +.17 / +.16 / +.17 |

- **N1 verdict:** fails P-DELTA at the codon level (Δ vs B1 −.03 / −.29 / −.16) and is in the user-decision
  zone on P-RET (mean −.009). Codeword level mean +.06 vs B1 +.02, not ≥ T = .10 on 3/3 seeds.
- **Why:** removing `xmodal_commit` alone (XM0) lowers the codon S on 3/3 seeds (−.08 / −.08 / −.19) and
  the caption-routed S (.02–.06 vs B1 .12–.20): the codon-level text effect of B1 is carried by
  `xmodal_commit` (image slot token → caption's codeword). That term stays.
- **The consistency term itself** (TDXM): keeps retrieval (mean +.006), halves dead codewords (EMA sees
  deployment-routed tokens), raises the caption-routed S to .16–.17, but the deployed codon S is still
  ≤ B1 on 2/3 seeds and train/deploy codeword agreement is unchanged (.52–.69). At λ .05 the term is
  ≈ .5 % of the objective; it does not move the deployed path toward the teacher. F6 in its weak form.
- Descriptive, n = 3, no test. Nothing under the anchor trees or GPU 0 was touched (reservation agreement).

**λ escalation (TDXM form, λ .5; the single allowed escalation) — negative.** Cells `td3_TDXM5_s42-44`
(2026-10-07 06:13Z, code `4a2b240` at default flags for everything but the TD flags):

| arm | mAP@R Δ | dead | unique | train/deploy codeword agreement | deployed codon S | deployed codeword S | caption-routed S (500 rows) |
|---|---|---|---|---|---|---|---|
| TDXM5 | +.007 / +.005 / +.003 | .14–.21 | .42–.49 | **.73–.75** (B1 .56–.65; s44 primary slot .09) | **−.053 / −.028 / −.125** | +.027 / −.000 / −.081 | +.19 / +.08 / +.14 |

At λ .5 the consistency term does what it was built for — the deployed codewords now agree with the
caption-routed ones on ~74 % of images — yet the deployed codon S turns negative on 3/3 seeds and the
codeword S is ~0, while unique codes fall (.56 → .45). Matching the caption-routed assignment
distribution does not carry the slot-specific sharing across; it narrows the codebook instead. This is
F6 in its strong form. **The N1 family (TD / TDXM / TDXM5) is closed.**

**Arm N1′ S (`--train_routing_mode codebook_mean`; code `4a2b240`, gate `td3_gate2_H2_s42` bit-identical
to Stage-1 H2; cells `td3_S_s42-44`, 2026-10-07 06:19Z):** routing uses the codebook-mean anchors in
training too; the text path and every text loss stay on.

| arm | mAP@R Δ vs B1 | dead | unique | deployed codon S (B1: +.161/+.196/+.109) | deployed codeword S (B1: +.083/−.005/−.021) |
|---|---|---|---|---|---|
| S | **+.007 / +.003 / +.020** | .11–.22 | **.45** (B1 .56) | **+.050 / +.060 / +.103** (CI > 0 on 3/3) | +.063 / −.015 / +.040 |

- Retrieval improves on 3/3 seeds (mean +.010): caption-anchor routing during training was costing
  retrieval, not helping it. Unique codes fall by .11 (fails P-HEALTH's −.08 bound).
- The text losses alone, applied to deployment-routed tokens, leave a consistent codon-level S
  (+.05–.10, every CI > 0, S − OFF ≈ +.05–.10) — smaller than B1's (+.11–.20). So part of B1's
  codon effect needs the caption-anchor routing (the caption-routed tokens that `xmodal_commit` and
  the codon heads see), and part survives without it. Neither arm reaches T = .10 over the other.
- `d4d6` is not applicable to S (its "caption-routed" forward is codebook-mean by construction).
- **Verdict:** S fails P-DELTA (codon S below B1) and P-HEALTH (unique); it passes P-RET and P-TXT.
  Next: N2 (cross-modal contrastive on the deployment-routed slot token) on top of S and of B1.

**Arm N2 (`--lambda_text_preq_contrastive 0.05` replacing `text_code_kl`; the v174-α term, text_m ↔
pre-VQ slot token InfoNCE, in-batch; cells `td3_SN2_s42-44` on S and `td3_BN2_s42-44` on B1,
2026-10-07 06:27Z):**

| arm | mAP@R Δ vs B1 | dead | unique | deployed codon S | deployed codeword S |
|---|---|---|---|---|---|
| BN2 (B1 + N2) | +.000 / +.007 / −.000 | .12–.15 | **.58–.59** | +.041 / +.011 / +.112 (B1 +.161/+.196/+.109) | +.001 / −.028 / +.091 |
| SN2 (S + N2) | +.003 / +.009 / +.010 | .11–.19 | .44–.48 | +.020 / +.054 / −.007 (S +.050/+.060/+.103) | +.007 / +.030 / −.000 |

- No collapse this time (the v174-α CUB failure does not recur at λ .05 on Flickr); retrieval and
  codebook health are fine (BN2 even raises unique codes to .58).
- But the codon-level S **falls** relative to each base on 2/3 seeds (BN2 − B1: −.12 / −.19 / +.00;
  SN2 − S: −.03 / −.01 / −.11). Replacing `text_code_kl` with an in-batch cross-modal contrastive term
  removes part of the codon effect — `text_code_kl` (judged "removable" for mAP on 2026-09-20) is not
  removable for A3. Both arms fail P-DELTA.

**Stage-3 standing (2026-10-07 07:00Z).** Five arms (TD, TDXM, TDXM5, S, N2×2) all leave the deployed
codon S at or below B1's +.11–.20; the two that teach the deployment path most directly (S, TDXM5)
improve retrieval or agreement but not the slot signal. B1's codon effect depends on the caption-anchor
routing during training, on `xmodal_commit` and on `text_code_kl` together. The pre-registered
replication of "B1 vs OFF codon S" on NUS-WIDE and MS-COCO (own H2 cells) is the next step; Stage 2
(captions) waits for the user's caption-length decision.

**Pre-registered replication on NUS-WIDE and MS-COCO (cells `td3_{nus,coco}_H2_s42-44`, 2026-10-07
06:40Z; scored on all validation rows, 1,050 / 1,000; OFF and B0 from Stage 1; T = .15 / .18):**

| dataset | seed | mAP@R H2 / B0 / OFF | unique H2 (B0) | codon S H2 [CI] / B0 / OFF | H2 − OFF |
|---|---|---|---|---|---|
| NUS | 42 | .7256 / .7225 / .6950 | .548 (.533) | +.086 [+.02,+.15] / +.098 / −.013 | +.10 |
| NUS | 43 | .7217 / .7292 / .6985 | .548 (.512) | +.071 [−.00,+.14] / +.046 / −.018 | +.09 |
| NUS | 44 | .7302 / .7247 / .6874 | .554 (.521) | −.032 [−.10,+.03] / +.078 / +.018 | −.05 |
| COCO | 42 | .6375 / .6341 / .5825 | .385 (.403) | +.055 [+.00,+.11] / +.029 / −.008 | +.06 |
| COCO | 43 | .6439 / .6426 / .5765 | .383 (.392) | +.081 [+.03,+.13] / +.040 / −.025 | +.11 |
| COCO | 44 | .6331 / .6302 / .5855 | .392 (.385) | +.011 [−.05,+.06] / +.078 / +.030 | −.02 |

- **H2 as a recipe holds on all three datasets:** retrieval equal to B0 (NUS mean +.000, COCO +.003),
  dead codewords lower, unique codes equal or higher. **B1 = H2 is confirmed for NUS-WIDE and MS-COCO.**
- **The codon-level text effect does NOT replicate at T:** H2 − OFF is positive on 4/6 seed–dataset
  cells (+.06 to +.11) but negative on seed 44 of both datasets, and no cell reaches T (.15 / .18).
  The Flickr finding (+.145 to +.187 on 3/3 seeds at 2,000 rows) stays a Flickr-only observation; on
  NUS/COCO the deployed codes carry at most a small, seed-dependent text signal.
- Descriptive, n = 3 per dataset, no test. This closes Stage 3 on the V4/V5b captions: no arm beats
  B1, and B1's own effect is confirmed only on Flickr25K. Stage 2 (captions) is the next lever.


---

## 2026-10-07 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 1: baseline, text-OFF and two clean-ups at the approved recipe. Text keeps retrieval (OFF −.013 / −.032 / −.054) and gives a small codon-level slot signal (B0 − OFF > 0 on 9/9 seed–dataset cells) but nothing at the codeword level; the caption-input dependence of D4 is confirmed at the approved recipe; H1 bit-identical; H2 passes

**Status:** 🟡 exploratory, pre-registered (`result/analysis/textdiag_2026-10/stage1/PREREGISTRATION.md`).
Commands rebuilt from the approved ancS7 seed-42 `args.txt` by `build_cmd.py` (seal/authority keys
dropped, `--no_gumbel_softmax` explicit), launched directly on idle GPUs 0/1/3/4/5 (tmux `td1_q*`);
22 cells, all rc 0, 2026-10-06 21:20–22:16. Results `result/261006+*_td1_*`; scoring
`stage1/{a3v2,d4d6,d4_control_*.json,h1_bit_identity.json,A3V2_SUMMARY.md}`. Gate: the seed-42 Flickr
B0 cell reproduces the campaign run's last-epoch val mAP@R (.76419 vs .764194). Seeds 42/43/44,
`hash_target_mode siglip_cos`, 5 slots, N = 4/4/39. Descriptive, no test.

**Retrieval and codebook health** (last-epoch validation mAP@R; paired Δ = arm − B0, same seed):

| dataset | arm | mAP@R per seed | mean ± SD | paired Δ | dead | unique |
|---|---|---|---:|---|---:|---:|
| Flickr25K | B0 | .7642 / .7436 / .7360 | .7479 ± .0146 | — | .182 | .540 |
| Flickr25K | OFF | .7395 / .7323 / .7336 | .7351 ± .0038 | −.025 / −.011 / −.002 | .151 | .459 |
| Flickr25K | H1 (4 inert λ → 0, s42) | .7642 | — | +.0000 (bit-identical) | .158 | .529 |
| Flickr25K | H2 (no token pruning) | .7569 / .7474 / .7405 | .7483 ± .0083 | −.007 / +.004 / +.005 | .157 | .558 |
| NUS-WIDE | B0 | .7225 / .7292 / .7247 | .7255 ± .0034 | — | .020 | .522 |
| NUS-WIDE | OFF | .6950 / .6985 / .6874 | .6936 ± .0057 | −.028 / −.031 / −.037 | .000 | .486 |
| MS-COCO | B0 | .6341 / .6426 / .6302 | .6356 ± .0063 | — | .020 | .393 |
| MS-COCO | OFF | .5825 / .5765 / .5855 | .5815 ± .0046 | −.052 / −.066 / −.045 | .000 | .300 |

- **H1 passes** (`h1_bit_identity.json`): 1,250 parameter tensors `torch.equal` to B0 s42; every shared
  `log.csv` column identical; `train_loss` lower by exactly .05 × `train_loss_anchor` (.04918 = .04918).
  The 10-term recipe (`--lambda_anchor 0 --lambda_cibhash_kl 0 --lambda_codon_text_anchor 0 --lambda_recon 0`)
  is the base of every later cell.
- **H2 passes P-RET and P-HEALTH** (mean +.0003, no seed below −.008; dead .182 → .157; unique
  .540 → .558). **B1 = H2.**
- Text-OFF costs retrieval on every seed of every dataset (−.013 / −.032 / −.054) and lowers unique
  codes (.540 → .459, .522 → .486, .393 → .300): the text path is a retrieval contribution even before
  any interpretability claim.

**A3 v2 on the deployed codes** (lexical rule, all validation rows, S with per-seed CIs in
`A3V2_SUMMARY.md`; B0 − OFF paired by seed):

| dataset | level | S(B0) per seed | S(OFF) per seed | B0 − OFF |
|---|---|---|---|---|
| Flickr25K | codeword | +.06 / +.01 / −.02 | −.00 / −.02 / −.05 | +.06 / +.03 / +.03 |
| Flickr25K | codeword, H2 | +.09 / +.01 / −.06 | — | — |
| Flickr25K | **codon** | **+.13 / +.08 / +.01** | +.09 / +.07 / −.11 | +.04 / +.01 / +.12 |
| Flickr25K | codon, H2 | **+.14 / +.13 / +.12** (CI > 0 on 2/3) | — | vs OFF +.05 / +.06 / +.23 |
| NUS-WIDE | codeword | +.04 / −.01 / +.04 | +.03 / −.01 / −.01 | +.01 / −.00 / +.06 |
| NUS-WIDE | **codon** | **+.10 / +.05 / +.08** (CI > 0 on 2/3) | −.01 / −.02 / +.02 | +.11 / +.06 / +.06 |
| MS-COCO | codeword | −.06 / +.01 / +.02 | −.02 / −.01 / −.06 | −.03 / +.02 / +.08 |
| MS-COCO | **codon** | +.03 / +.04 / +.08 | −.01 / −.03 / +.03 | +.04 / +.07 / +.05 |

- Codeword level: every cell within its CI of 0; no slot-specific sharing in the deployed codewords,
  with or without text (as on the exploratory checkpoints).
- **Codon level: B0 − OFF is positive on 9 of 9 seed–dataset cells** (+.01 to +.12; Flickr H2 − OFF
  +.05 to +.23), the only consistent text-vs-no-text difference on A3 so far. It is small (≤ S_probe)
  and single cells are inside their CIs; n = 3 seeds per dataset, no test. Working hypothesis (not
  tested): the text supervision that reaches the deployed code sits in the **codon heads**
  (`text_hash_ntxent`, 28 % of the gradient, is the only text term on the codon path), not in the
  codeword assignment.
- Calibration at these row counts: the first mixing fraction whose CI excludes 0 is f = .5 on Flickr
  (S ≈ .47; f = .4 gives +.21 [−.03, +.39]), f = .3 on NUS (+.15 [+.02, +.25]), f = .4 on MS-COCO
  (+.18 [+.07, +.26]). **With 500 Flickr rows the smallest detectable S (≈ .2–.5) exceeds S_probe
  (.13)**: no realistic Flickr effect can pass P-DELTA until the evaluation sample is enlarged
  (plan: caption a fixed 1,500-image DB sample as evaluation labels). Thresholds T are therefore
  fixed per dataset as max(2 × SD_seed[S(OFF)], detectable S) = Flickr ≈ .21 (provisional until the
  larger sample), NUS .15, COCO .18.

**D4 at the approved recipe** (`stage1/d4d6`, `stage1/d4_control_*.json`; Flickr/NUS/COCO B0, Flickr
H2 and OFF, 3 seeds):

| cell | S caption-routed (own captions) | S caption-routed (ANOTHER image's captions) | S deployed | P(same codeword, train vs deploy) |
|---|---|---|---|---|
| Flickr B0 | +.15 / +.17 / +.08 (CI > 0 on 2/3) | −.01 / −.06 / −.04 | +.06 / +.01 / −.02 | .57–.70 |
| Flickr H2 | +.19 / +.20 / +.12 | — | +.09 / +.01 / −.06 | .56–.65 |
| NUS B0 | +.13 / +.16 / +.13 (3/3) | — | +.04 / −.01 / +.04 | .57–.61 |
| COCO B0 | +.18 / +.21 / +.16 (3/3) | — | −.06 / +.01 / +.02 | .54–.56 |
| Flickr OFF, routed with captions through its untrained adapter | +.02 / −.06 / −.00 | +.01 / −.03 / −.02 | −.00 / −.02 / −.05 | .91–.94 |

- Confirmed at the approved recipe: the caption-routed codes carry S ≈ S_probe; the deployed codes do
  not; **swapping in another image's captions removes the signal, and a model that never learned
  from text shows none when given captions.** The signal is carried by *this image's caption as an
  input* through the learned text adapter. Nothing in training ever applies a loss to the
  deployment-routed token (codebook-mean anchors), and 30–46 % of codewords differ between the two
  routings. Corrects the 2026-10-06 reading "the deployment lookup discards it" (see the correction
  note on that entry).
- D6 at the approved recipe: legacy pruning keeps .62–.66 of caption tokens, the adapted anchor has
  cosine .49–.70 to the EOS-pooled anchor, 15–25 % of codewords change; without pruning the
  caption-routed S rises on Flickr (+.22/+.19/+.11 vs +.15/+.17/+.08) and falls on NUS/COCO. H2 is
  adopted on P-RET/P-HEALTH, not on this.

**Addendum 2026-10-07 — Flickr re-scored on 2,000 rows** (500 validation + 1,500 evaluation-only
database images captioned with V4 on 2026-10-07, `cache_eval/`; 0 training overlap; reference text
cache `cache_eval/ref_text_flickr_v4_plus_evaldb`; `stage1/a3v2_2000/`, `A3V2_2000_SUMMARY.md`).
CI half-width falls from ±.13 to ±.04; the calibration now separates f = .3 from f = 0 (+.09), so
**T(Flickr) = .10** (max of 2 × SD_seed[S(OFF)] = .02 and the detectable step ≈ .09).

| arm | codeword S per seed | codon S per seed | codon, axis-exclusive | codon S − OFF (paired) |
|---|---|---|---|---|
| OFF | +.005 / +.010 / −.010 | +.016 / +.009 / −.057 | −.005 / +.028 / −.090 | — |
| B0 | **+.109** / −.022 / −.051 | +.096 / +.005 / −.067 | +.122 / −.004 / −.113 | +.08 / −.00 / −.01 |
| **H2 (= B1)** | +.083 / −.005 / −.021 | **+.161 / +.196 / +.109** (CI > 0 on 3/3) | **+.220 / +.250 / +.161** | **+.145 / +.187 / +.166** |

- OFF is a clean zero at 2,000 rows (every CI within ±.05 of 0).
- B0's codeword reading is seed-unstable and lives in the primary-object axis: R(primary) = +.41 /
  −.17 / −.82 by seed. The legacy token pruning (noise-keyed anchors) is the suspected cause; not tested.
- **H2 (EOS-pooled anchors) shows a consistent codon-level effect:** S .11–.20 on 3/3 seeds with CIs
  excluding 0, H2 − OFF ≥ .145 on every seed, driven by the primary-object axis (codon R +.40 / +.41
  / +.53) with secondary/activity positive and colour mixed. This is the first text-vs-no-text
  difference on A3 that clears T. It was **not pre-registered as a test** (Stage 1 listed B0 − OFF as
  "reported, not judged" and did not list H2 on A3), so it is recorded as a descriptive finding; B1
  = H2 is the base that every Stage 3 arm must now beat (P-DELTA), and the Stage 3 pre-registration
  will include "deployed codon S of B1 vs OFF" as a formal replication on NUS/COCO with their own
  H2 cells.
- Codeword-level S of H2 is small (+.02 mean): the slot-specific signal sits in the codon mapping,
  consistent with the codon-head hypothesis above.

**Consequences.** (1) B1 = H2 with the 10-term recipe. (2) Stage 3 as revised on 2026-10-07: teach
the deployment path inside the shared embedding space (TD / S, then cross-modal contrastive N2),
no offline structure; judge on the deployed codes' S and report the caption-routed S beside it.
(3) Evaluation-sample expansion is a precondition for Flickr (user decision: caption 1,500 DB images
as evaluation-only labels, ≈ 40 GPU-min). (4) The codon-level B0 > OFF pattern is the first candidate
for a text-caused effect and is re-measured on every later arm.

---

## 2026-10-06 [analysis, no training, CPU only] Stage 0 complete (D0/D2/D3/D4/D5/D6): the deployed codes carry no detectable slot-specific signal at 500–1,050 rows; the training-time text-routed codes do (S .14–.24 on 12/12 seed–dataset cells), and the deployment lookup discards it

**Status:** 🟡 diagnostic, exploratory checkpoints (Gumbel ON, own N; 2026-09-20/22 arms); V4/V5b
captions. Records: `result/analysis/textdiag_2026-10/` — `a3_v2.py` (instrument), `d0/a3v2/*.json` +
`d0/A3V2_SUMMARY.md` (60 runs), `d2/*.json` (5 caption sets), `d3/*.json` (3 datasets), `d4d6/*.json`
(12 runs), `d5/*.json` (9 runs); tmux `textdiag_d0/d3/d4d6/d5`, all rc 0. CPU only; nothing under the
anchor worktrees or any campaign touched. Descriptive, n = 3 seeds, no test run.

**D0 — the instrument (A3 v2).** Same reference captions and text cache for every arm; all validation
rows (Flickr 500, NUS 1,050, COCO 1,000); primary pair rule = lexical "shared element" (object axes:
noun-like word; colour axis: ≥ 2 colour/material words; relation axis: verb-like word; a word used by
> 20 % of rows does not define a pair); statistic R(m) = log(lift_own / lift_other), S = mean over the
four axes; image bootstrap (1,000) for CIs; codeword and codon level. **Calibration:** the slot-m code
of a fraction f of rows replaced by an oracle (k-means id of the row's axis-m caption):

| rows | f = .1 | .2 | .3 | .4 | .5 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| Flickr 500 | +.05 [−.11,+.17] | +.09 [−.06,+.25] | +.17 [−.05,+.31] | **+.33 [+.13,+.57]** | +.41 | +.94 |
| COCO 1,000 | +.05 | +.10 | +.10 [−.02,+.15] | **+.21 [+.10,+.28]** | +.38 | +.81 |
| NUS 1,050 | +.02 | +.04 | +.12 [+.00,+.22] | **+.23 [+.12,+.35]** | +.47 | +.89 |

A role carried by fewer than ≈ 40 % of images (Flickr) / ≈ 30 % (NUS, COCO) is invisible at these row
counts; f = 0 reproduces the plain reading; f = 1 is the positive control. The 09-29 Jaccard rule
(66–136 pairs on object axes) is retired: its D1 "+.5 lift" readings do not survive the new rule.

**D0 — readings, S (3-seed mean; seeds with CI excluding 0 / 3):**

| dataset | arm | codeword, lexical | codeword, caption-cosine (training relation) | **codon, lexical** |
|---|---|---:|---:|---:|
| Flickr | notext | +.00 (0) | −.02 (0) | **−.06** (2 negative) |
| Flickr | base | +.02 (1) | −.06 (0) | +.08 (1) |
| Flickr | anchors (p2anc) | +.05 (0) | +.02 (0) | **+.12 (2)** |
| Flickr | ac2 (A′) | +.06 (0) | +.13 (2) | +.06 (0) |
| Flickr | bc / bq / codsoft / k64 / p1b / p5prequ | +.06 / +.04 / +.02 / −.02 / +.01 / +.00 | +.02 / +.05 / −.03 / −.07 / +.03 / +.09 | +.12 / +.11 / +.09 / +.07 / +.12 / +.08 |
| NUS | notext | −.02 (0) | −.03 (0) | −.01 (0) |
| NUS | anchors | +.02 (0) | −.01 (0) | **+.11 (2)** |
| NUS | ac2 | **+.10 (2)** | +.14 (2) | +.10 (2) |
| COCO | notext | +.01 (0) | +.02 (0) | −.02 (0) |
| COCO | anchors | +.04 (1) | +.02 (0) | +.04 (1) |
| COCO | ac2 | −.00 (0) | −.01 (0) | −.00 (0) |

Reading: at the codeword level no arm is separable from zero on 3/3 seeds; the constructed form (ac2)
reaches +.10 only on NUS. At the **codon** level the anchors arm is +.11/+.12 on Flickr and NUS (2/3
seeds each) while the text-OFF arm is ≤ 0 — the first text-vs-no-text difference seen on A3, small and
to be re-measured at the approved recipe (Stage 1).

**D2 — decision-1 assumption on the approved captions** (opt rows; P(text k-NN pair shares an
axis element), k = 10; comparison sets random / other-axis neighbours / CLIP image neighbours):

| dataset (captions) | primary | secondary | relation | colour | verdict |
|---|---|---|---|---|---|
| Flickr (V4) | .66 (×2.5 other, ×1.6 image) | .62 (×3.2, ×2.6) | .25 (×3.0, ×2.1) | .92 (random .48) | object axes pass; relation low; colour uninformative |
| NUS (V4) | .83 (×2.2, ×1.5) | .79 (×2.6, ×2.1) | .32 | .96 (random .55) | same |
| COCO (V5b) | .93 (×1.9, ×1.4) | .80 (×2.6, ×1.9) | .43 | .99 (random .83) | same; V5b adjectives dominate ("upright", "matte") |
| COCO (V4) | .69 (×1.6, **×1.1**) | .40 (×1.6, ×1.1) | .17 | .86 | fails the image-neighbour margin |

Text neighbours do share object nouns; 35–38 % of rows have no verb-like word (extractor limit + captions);
colour words are shared by half of all random pairs. Text and image neighbourhoods overlap only
.05–.15, and axis neighbourhoods overlap .03–.08.

**D3 — ceilings (no model):** S_oracle (code = own text cluster) .97 / .94 / .83 (Flickr / NUS / COCO);
**S_probe (linear probe CLIP global → text cluster) .13 [−.03,.28] / .29 [.21,.37] / .20 [.14,.26]**;
probe top-1 to 128 clusters .14–.45. One visual k-means for all slots gives S = 0 by construction.
Any text-free deployed code is bounded by S_probe; the plan's T = max(2·SD, detectable S) will sit near it.

**D4 — training routing vs deployment routing** (same validation images; training-mode forward with the
captions, EMA and revival off, vs the deployment forward):

| dataset | arm | P(same codeword) 4 axes | plan column cos | S train-routed (3 seeds) | S deployed |
|---|---|---|---|---|---|
| Flickr | base | .60/.52/.61/.64 | .60–.68 | **+.23 +.22 +.19** (3/3 CI > 0) | −.08 +.03 +.12 |
| Flickr | anchors | .60/.65/.66/.67 | .52–.57 | +.14 +.20 +.14 (2/3) | +.06 +.06 +.03 (0/3) |
| NUS | anchors | .56–.59 | .41–.44 | +.18 +.16 +.15 (3/3) | +.03 +.08 −.06 |
| COCO | anchors | .53–.56 | .47–.49 | +.14 +.17 +.24 (3/3) | −.01 +.04 +.11 |

The caption-routed codes DO carry slot-specific sharing (11/12 cells with CI > 0, S ≈ S_probe); the
deployed codes do not. Only 52–67 % of codewords survive the switch to codebook-mean anchors; pre-quant
slot tokens of different slots have cosine .70–.84 in both modes.

**D5 — the X target on existing anchors checkpoints** (opt rows, caption-routed tokens, k = 10):
top-vote share .30–.53 (visual-graph control .66–.79); vote mode ≠ own codeword 47–77 % of rows; the
modes cover 84–128 of the used codewords (no narrowing: H_mode ≥ .94·H_usage); axis neighbourhoods
overlap .04–.05, text vs visual neighbours .08–.09; cosine argmax = Euclidean argmin on .84–.89.

**D6 — legacy pruning:** keep ratio .64 (COCO 1.0, i.e. mean over all tokens); adapted anchor cosine
pruned vs EOS-pooled .64–.72 (COCO .45; per-slot minima negative); codewords change on 21–32 % of rows;
S of the caption-routed codes without pruning ≥ with pruning on Flickr (+.25/+.20/+.19 vs +.23/+.22/+.19
base; anchors +.18/+.21/+.12 vs +.14/+.20/+.14), ≈ equal on NUS, lower on COCO (ratio 1.0 there).

> **Correction (2026-10-07).** The D4 reading "the deployment lookup discards it" is replaced by the
> caption-swap control (fork session 2026-10-06 on the exploratory checkpoints; recorded re-run on the
> Stage 1 cells, `stage1/d4_control_*.json`): the caption-routed S vanishes when another image's
> captions are routed (−.01/−.06/−.04) and is absent for a text-OFF model given captions
> (+.02/−.06/−.00). The caption-routed S comes from *this image's caption being present as an input*;
> the deployment-routed token is never trained. Stage 3 was revised accordingly (plan 2026-10-07).

**Consequences for the plan.**
1. Stage 1 must add **evaluation rows**: at 500 rows only a ≥ 40 % role is visible. Score on all
   validation rows and, for Flickr, caption a fixed 1,500-image database sample as evaluation labels
   (Stage 2 generation budget); otherwise P-A3 cannot distinguish S_probe-sized effects from 0.
2. The S arm (codebook-mean routing in training, text as supervision only) moves from "attribution
   control" to **co-primary with X**: D4 shows the loss of signal happens at the train/deploy routing
   switch, not in the losses.
3. H2 (EOS anchor instead of noise-keyed token mean) stays as a cheap Stage-1 delta (D6: it changes a
   quarter of the codewords for no stated reason).
4. The 2026-10-05 D1 reading (own − other +.5 on ac2) is superseded: under the fixed lexical rule it is
   +.06 [CI incl. 0] on Flickr, +.10 (2/3) on NUS, 0 on COCO.
5. Decision 1 holds for object axes on V4/V5b; the relation axis is weak (user decision point in
   Stage 2); the colour axis needs a different pair definition or a different axis.

---

## 2026-10-05 [analysis, no training, CPU only] D1: 45 never-scored exploratory checkpoints on the A1/A2/A3 instrument — the constructed-membership form (ac2) moves own−other lift by only ≈ +.5 (Flickr) / +1 to +1.7 (NUS) and not at all on MS-COCO

**Status:** 🟡 diagnostic, exploratory (Gumbel ON checkpoints of 2026-09-22; own N; not the approved
recipe). Records: `result/analysis/textdiag_2026-10/d1/` (`runs.txt`, `run_batch.sh`, `a2a3/*.json`
and logs for 45 runs), tmux `textdiag_d1b` (rc 0, 1,629 s, end 2026-10-05 20:35). Instrument =
the unchanged 09-29 script (500 validation rows, own cache captions); CIFAR-10 excluded.

**own − other lift** (own-slot lift minus the mean lift of the other three slots on the same pairs,
averaged over the four axes; Jaccard ≥ .25 rule / caption-cosine top-2 % rule; 3-seed mean, per-seed
signs in brackets). The 09-29 arms are repeated for comparison.

| dataset | arm | A2 codeword→own-axis | own − other (Jaccard) | own − other (cosine) |
|---|---|---:|---:|---:|
| Flickr25K | base (09-29) | .307 | −.42 (−/−/−) | −.10 (−/+/−) |
| Flickr25K | anchors (09-29) | .370 | +.34 (−/+/+) | +.15 (+/+/+) |
| Flickr25K | notext (09-29) | .252 | +.68 (+/+/−) | −.03 (−/+/+) |
| Flickr25K | **ac2** (A′) | .32 | +.62 (+/+/+) | **+.56 (+/+/+)** |
| Flickr25K | ancsoft | .38 | +.65 | +.13 |
| Flickr25K | bc / bq / codsoft | .33 / .28 / .27 | +.35 / +.54 / −.04 | +.16 / +.12 / −.01 |
| Flickr25K | k64 / p1b / p5prequ | .29 / .30 / .45 | −.04 / −.03 / +.63 | +.01 / +.19 / +.17 |
| NUS-WIDE | anchors (09-29) | .444 | +.00 (+/−/−) | +.04 (−/+/+) |
| NUS-WIDE | notext | .24 | +.10 (+/−/+) | −.21 (−/−/−) |
| NUS-WIDE | **ac2** | .36 | **+1.74 (+/+/+)** | **+.77 (+/+/+)** |
| NUS-WIDE | k64 | .37 | +.33 | +.16 |
| MS-COCO | anchors (09-29) | .418 | +.85 (−/+/+) | +.19 (−/+/+) |
| MS-COCO | notext | .24 | −.06 | +.02 |
| MS-COCO | **ac2** | .26 | −.32 (+/−/−) | **−.26 (−/−/−)** |
| MS-COCO | k64 | .38 | +.29 | −.03 |

**Reading.**
1. The constructed form (text clusters assign EMA membership) is the only arm with own − other
   positive on 3/3 seeds under both rules on Flickr25K and NUS-WIDE. The size is small: ≈ +.5 on
   lifts of 7–10 (Flickr), +.8 to +1.7 on NUS. On MS-COCO it is negative on 3/3 seeds, matching the
   stage-8 verdict that A′ fails there.
2. `bq` lowers every lift (own 3.3–4.8): the queue target crowded the codebook (dead .49) rather
   than organising it. `codsoft` and `k64` are at zero. `p5prequ` raises A2 (.45) but halves the
   lifts.
3. This is the ceiling the plan's Stage 0 asked for: with text assigning membership directly, the
   architecture can hold a slot-specific signal, but a weak one. Whether +.5 is above the noise of
   the instrument is exactly what A3 v2 (D0: bootstrap intervals, lexical pair rule, all validation
   rows) must decide; the plan's stop condition ("ac2 does not move A3 AND S_probe is at noise") is
   not triggered on Flickr/NUS and is open on MS-COCO pending D3.

Descriptive, n = 3 seeds, no test run. Nothing under `arch-exp-2026-09`, the anchor worktrees or any
running campaign was touched; no GPU.

---

## 2026-10-05 [design record, no results] Approved modification plan: weakest intervention first; codebooks read as prototype banks; loss-term review (14 nominal weights, 10 real terms)

**Status:** 🟢 active plan, approved by the user on 2026-10-05. No measurement in this entry. Sources
read: `model_siglip2.py`, `loss_siglip2.py`, `config.py`, the three approved ancS7 seed-42
`args.txt`/`log.csv` (read only; no checkpoint loaded), `docs/PROJECT_LOG.md`, CTRL-O (arXiv
2503.21747) and ALBM (arXiv 2503.20301) as fetched. Ten read-only agents (explore → design → refute);
deciding lines re-read directly.

**Hypothesis under test.** Axis-wise text supervision makes (a) slot *m*'s code carry axis *m*'s
element, (b) images sharing an axis-*m* element share the slot-*m* codeword/codon **in slot *m***,
and (c) this is caused by the text.

**Causes confirmed in code.**

| # | fact | where |
|---|---|---|
| 1 | per-slot instance NT-Xent (λ 1.0–1.5, all 5 slots) asks every slot to identify the image alone | `loss_siglip2.py:1555-1596` |
| 2 | the three text terms compare slot *m* only with the SAME image's caption *m*; caption similarity enters only as a per-pair temperature | `loss_siglip2.py:1578-1584`, `:3254-3267` |
| 3 | codebooks are EMA buffers updated by nearest-codeword assignment of visual tokens; text never updates them | `model_siglip2.py:1180-1192` |
| 4 | routing uses per-image caption anchors in training and one constant codebook-mean anchor at deployment | `model_siglip2.py:3807-3813` |
| 5 | a local codon reads `q_local + σ(4.595)·sg(q_global)` (gate ≈ .99) | `model_siglip2.py:5262-5266` |
| 6 | legacy token pruning has a constant importance (code comment), so the training anchor is the mean of an arbitrary ≈ 77 % subset of caption tokens, not the EOS-pooled vector | `model_siglip2.py:3906-3926`; approved `log.csv` keep ratio .769 |

**Codebook view (user question).** Prototype bank, not VQ-VAE latent and not Slot-Attention slot:
the contrastive loss acts on the pre-quantisation token, the code receives only commitment and EMA,
each codebook is an online k-means of its slot's tokens, and `--router_type slot` collapsed
(commit `ced8546`: dead .688). Consequence: meaning = membership, so text must influence membership.

**Verdicts on the user's ideas.**

| idea | verdict | reason |
|---|---|---|
| ALBM dataset-specific axes + Description → Summary → Supplement | adopt, adapted to unlabeled data | fixes the missing repeatable per-axis phrase; one field per axis |
| CTRL-O decoder conditioning | conditional (Stage 5) | CTRL-O's own ablation: binding hits 8.1 (init) → 10.1 (+decoder) → 56.3 (+contrastive) → 61.3; literal `[slot ; caption]` input lets the decoder read the element from a caption absent at deployment |
| ALBM visual attribute prompt learning | rejected as a first phase | published loss needs class labels; needs online CLIP or a 12-layer cache; learned text-free attention queries failed four times here (v7, v79d, v107a_attn, v146) |

**Stage 3 mechanism (X).** Replace the target of `text_code_kl` (term count unchanged): the
codeword distribution currently held by the image's axis-*m* text neighbours (top-10 by per-axis-
centred EOS caption cosine, opt-train rows), neighbours' stored slot tokens re-assigned against the
current codebook, usage-corrected, Euclidean-distance logits, view 1, local slots, λ .05. Controls:
X-perm (axes permuted), X-vis (per-slot visual neighbours), S (codebook-mean routing in training).
Earlier soft text targets failed at other levels (`bc` inert, `bq` dead .492, `codsoft` −.022 mAP).

**Pre-registered rules (to be frozen per stage in `PREREGISTRATION.md`).** R(m) = log(own-slot lift /
other-slot lift), S = mean over axes; P-A3 (S > 0 on 3/3 seeds, ≥ 3/4 axes), P-DELTA (vs own base),
P-TXT (vs `--disable_text_supervision`), P-RET (mean val mAP@R ≥ base − .008; −.008 to −.03 is the
user's call), P-HEALTH. Primary pair rule is lexical (held-out rows), not the training relation.

**Loss-term review.** `train_loss` equals Σ λ·term within 4e-8 on all three runs.

| class | terms | handling |
|---|---|---|
| unnecessary (zero gradient) | `anchor` .05, `cibhash_kl` .001, `codon_text_anchor` .1, `recon` 1.0; the codebook half of `vq` (description only) | set to 0 without training; confirm by `scripts/audit_loss_gradients.py` and a bit-identity pair in Stage 1 |
| overlapping, removal candidates | `quant` ↔ entropy half of `dna`; base-balance half of `dna` ↔ `codon_joint`; visual half of `xmodal_commit` ↔ `text_code_kl` | one single-delta cell each after Stage 1 (`--lambda_quant 0`, then `--eta_base_balance 0`); text pair in Stage 3/4 |
| keep | `cibhash_ntxent`, `text_hash_ntxent`, `xmodal_commit`, `codon_joint`, `wasserstein`, `vq` commitment (.0625), `dna` entropy, `bu`, `text_code_kl` (target replaced) | `bu` removal was already rejected at Gumbel OFF (09-15, 1 seed: .7636 → .7540, dead +.069) |

**Corrections to earlier records.**
- The 09-29 entry's "two generations of the same image agree on 12–24 % of content words" compares
  V4 with V5b (two different prompts, greedy decoding), not two generations of one prompt.
- "Per-slot NT-Xent is 82 % of the objective" (PL 09-22) is 54.4 % contrastive + 28.1 %
  `text_hash_ntxent` from the 2026-08-12 gradient audit (`docs/loss_function_summary.md`).
- The 10-01 next step "two-level captions (label + detail)" is `[reverted 2026-10-04]` (user: no
  label/detail split).
- Tool traps found: every caption tool imports the prompt from `/home/yschoi/GroundedDNA`;
  `tools/qwen3_v5b_flickr25k_trainset.py` now emits `_PROMPT_V8`, which has a 500-image sample and no
  training record.

**Next:** Stage 0 (CPU): D1 scoring of 45 never-scored exploratory checkpoints started 2026-10-05.

---

## 2026-10-01 [design record, no results] Literature survey for the two levers: repeatable per-axis caption tokens and structural blocks on slot redundancy; encoder replacement declined

**Status:** 🟡 design + literature record. No measurement in this entry.

**Encoder replacement — declined.** Binding failure (attribute↔object) is common to all dual
encoders: *The Limits of Binding in Dual Encoders* (arXiv 2608.15971) finds 18 text encoders at
25–35 % of their theoretical ceiling and locates the cause in the contrastive incentive and code
structure; *Auto-Comp* (arXiv 2602.02043) reports the same failure class across 25+ CLIP/SigLIP/
hard-negative/generative models. Our own records agree: SigLIP2 text ≈ CLIP text after whitening
(47.1 vs 47.3 %, 2026-07-20), SigLIP2 vision −0.114 mAP on the same recipe, FG-CLIP text worse
(40.3 %), FG-CLIP vision collapsed (2026-06-21), a text-only swap is impossible because routing
needs one shared image–text space, and a full swap re-runs the experiments section (4 caches,
4 seals, ours ×4, baselines ×12). A CPU pre-check (SigLIP2 vs CLIP on our own axis captions: same-
element pair cosine gap and axis separability) is the only step kept open.

**Lever 1 — repeatable per-axis tokens in the captions.** Related work: label-free concept
bottlenecks that build a *fixed concept vocabulary* and score images against it (LaBo, CVPR 2023;
Label-free CBM; *Explain via Any Concept*, ECCV 2024; attribute-formed concept spaces, CVPR 2025);
structured JSON captions with predefined semantic fields that improve consistency over free prose
(OS-W2S; VLM-Run caption&tag); caption filtering/soft targets for noisy text (BLIP CapFilt; ALBEF);
multi-sample self-consistency as a hallucination filter (arXiv 2509.23236; MRFD). Design implied:
per axis `label` (1–3 words from a controlled, lemmatised vocabulary; repeats across images) +
`detail` (10–15-word grounding sentence, V4 style); confidence from label agreement across two
generations, replacing the entropy-only confidence in `text_code_kl`.

**Lever 2 — structural block on slot redundancy.** Related work: Slot Attention's softmax over
slots makes slots *compete* for each input element (NeurIPS 2020); grounded slot dictionaries bind
object types to canonical slots (ICLR 2024); CTRL-O conditions slots on language queries (CVPR
2025); expert-choice routing removes the MoE balancing loss by letting each expert pick its tokens
(arXiv 2202.09368); Semantic VQ / factor-quantised VAEs give each factor its own codebook block and
report that disentangled factors need c + s codes instead of c × s (PMLR v243; NeurIPS 2023
"Disentanglement via Latent Quantization"; arXiv 2409.14851); Concept Whitening aligns latent axes
with concepts through a whitening + rotation module (2020); additive/block-diagonal decoders give
identifiability of latent blocks (arXiv 2307.02598). Design implied, in the order fixed on
2026-09-20 (fewest added losses first): slot-choice routing (each slot selects its patches),
block-diagonal caption decoder (slot *m* reconstructs only axis *m*; replaces three text terms),
factor-wise codebooks with an independence penalty only if the structural options fail.

**Next step proposed (not started):** (1) CPU pre-check of the encoder question; (2) V9 two-level
caption pilot on 500 Flickr25K images with the A0 acceptance table (label repeat ≥ 60 %, two-
generation label agreement ≥ 80 %, leak ≤ 25 shared words, local↔local cosine .50–.60); (3) the A3
metric with a text-OFF control at the final anchor recipe (needs admission); (4) one pre-registered
Flickr25K 3-seed arm per lever, judged on A3 own−other lift and text-OFF gap before mAP@R.

---

## 2026-09-29 [analysis, no training, CPU only] Text-path diagnostics A0/A1/A2/A3: caption-similar images share codes 4–14× more often than random pairs, but equally in every slot and equally without any text supervision

**Status:** 🟡 diagnostic, exploratory. Records: `result/analysis/textdiag_2026-09-29/`
(`a0_caption_stats.{py,json}`, `a2a3_slot_consistency.py`, `a2a3/*.json` for 18 runs,
`A2A3_SUMMARY.md`), commit `56ba19b`. All forwards on CPU (`nice`), no GPU; nothing under
`arch-exp-2026-09`, the anchor worktree, the seals or the then-running stage-D campaign was touched.

> **Recipe label:** A1–A3 use the September exploratory anchor checkpoints (`use_gumbel_softmax=True`,
> own N: CIFAR-10/Flickr25K/NUS-WIDE N=4, MS-COCO N=39; `/data/yschoi/gdna_wt_mscoco/result`,
> `/data/yschoi/gdna_archexp_result`) and the Flickr25K `base` / `notext` runs. The audited ancS7
> checkpoints were not loaded. Same-recipe numbers for the approved model need a separate admission.

**A0 — the four approved caption files** (V4: CIFAR-10, Flickr25K, NUS-WIDE; V5b: MS-COCO).

| dataset | rows | local↔local CLIP text cosine | top-100 words shared, primary/secondary | color axis top-50 word coverage | object axes top-50 coverage | v4↔v5b word Jaccard (same images) |
|---|---:|---:|---:|---:|---:|---|
| CIFAR-10 | 6000 | .689 | 34 | .66 | .43–.45 | — |
| Flickr25K | 5000 | .600 | 51 | .56 | .26–.27 | primary .19, secondary .17, activity .12, color .23 |
| NUS-WIDE | 10500 | .617 | 50 | .61 | .27–.33 | — |
| MS-COCO | 10000 | .583 | 42 | .59 | .29–.39 | primary .23, secondary .20, activity .14, color .24 |

- 'none' 0 % everywhere; exact duplicate sentences ≤ 1.5 % (CIFAR) and ≤ 0.1 % elsewhere. The
  'none' problem is historical (V3, May 2026).
- Object and activity captions are image-specific (top-50 content words cover 24–39 % of tokens);
  two generations of the same image agree on 12–24 % of content words. No repeatable concept token
  per axis exists on the text side.

**A1 — the `text_code_kl` target on the validation rows** (τ_t .07, threshold .2; mean over the 4
local slots, 3 seeds). `text_code_kl` is the confidence-weighted KL of the visual codeword
distribution onto the same image's caption distribution designed on 2026-06-11 (v144a) and present
in the approved recipe at λ = 0.05.

| dataset / arm | mean confidence | share excluded (≤ .2) | text argmax = visual codeword | text top-1 mass |
|---|---:|---:|---:|---:|
| CIFAR-10 anchors | .526 | .006 | .093 | .351 |
| Flickr25K anchors | .314 | .139 | .098 | .181 |
| Flickr25K base | .414 | .014 | .152 | .260 |
| Flickr25K notext | .026 | 1.000 | .011 | .024 |
| MS-COCO anchors | .359 | .079 | .116 | .233 |
| NUS-WIDE anchors | .377 | .026 | .106 | .211 |

The target is active (6–14 % excluded, except CIFAR) but nearly flat (top-1 mass .18–.35 over
K = 64/128) and picks the image's actual codeword in 9–15 % of samples. `notext` is the sanity
control (100 % excluded).

**A2 — code→own-axis (chance .25) and geometry**, 500 rows, 3 seeds:

| dataset / arm | pre-quant slot token | codeword | eff-rank of z | cos(z, q) | codewords used / K |
|---|---:|---:|---:|---:|---|
| CIFAR-10 anchors | .273 ± .030 | .332 ± .051 | 16.1 | .694 | 42 / 64 |
| Flickr25K anchors | .273 ± .017 | .370 ± .014 | 46.7 | .661 | 81 / 128 |
| Flickr25K base | .267 ± .003 | .307 ± .007 | 32.8 | .708 | 77 / 128 |
| Flickr25K notext | .249 ± .004 | .252 ± .004 | 45.5 | .684 | 85 / 128 |
| MS-COCO anchors | .260 ± .010 | .418 ± .023 | 71.1 | .657 | 109 / 128 |
| NUS-WIDE anchors | .293 ± .011 | .444 ± .018 | 43.4 | .708 | 110 / 128 |

The pre-quantisation slot token is at chance on every arm; the within-image axis alignment the
text path produces lives in the codeword (.31–.44 with text, .25 without).

**A3 — cross-image slot consistency.** Pairs of the 500 rows whose axis-*m* captions share content
(word Jaccard ≥ .25; or top 2 % caption CLIP cosine); lift = P(same codeword | pair) / P(same
codeword | any pair), in the OWN slot and in the OTHER three slots on the same pairs (3-seed
mean; axes primary / secondary / activity / color; full tables with SDs in `A2A3_SUMMARY.md`).

| dataset / arm | rule | own-slot lift | other-slots lift (same pairs) | own − other |
|---|---|---|---|---|
| Flickr25K anchors | Jaccard ≥ .25 | 9.0 / 6.5 / 9.7 / 4.9 | 8.9 / 7.6 / 7.5 / 4.8 | +.1 / −1.1 / +2.2 / +.1 |
| Flickr25K base | Jaccard ≥ .25 | 7.8 / 5.7 / 8.2 / 4.7 | 7.3 / 7.4 / 8.8 / 4.5 | +.5 / −1.7 / −.6 / +.2 |
| Flickr25K **notext** | Jaccard ≥ .25 | 10.5 / 9.0 / 9.7 / 4.9 | 9.6 / 7.8 / 9.1 / 4.9 | +.9 / +1.2 / +.6 / −.0 |
| CIFAR-10 anchors | Jaccard ≥ .25 | 8.1 / 3.7 / 4.4 / 4.2 | 8.3 / 4.2 / 3.9 / 4.1 | −.2 / −.5 / +.5 / +.0 |
| NUS-WIDE anchors | Jaccard ≥ .25 | 14.6 / 5.6 / 9.9 / 4.8 | 11.6 / 6.4 / 12.4 / 4.6 | +3.0 / −.7 / −2.5 / +.2 |
| MS-COCO anchors | Jaccard ≥ .25 | 8.6 / 13.7 / 6.5 / 3.8 | 7.9 / 11.4 / 6.3 / 3.5 | +.7 / +2.3 / +.1 / +.3 |

The caption-cosine rule gives the same picture at lifts 2.5–7.9. Base-Hamming of the own-slot
codon drops by .4–1.2 of 3 bases for paired images on every arm, including `notext`.

**Reading.**
1. 🟢 "Similar caption → same code" holds: 4–14× on every dataset.
2. 🔴 It is **not slot-specific**: the other three slots move by the same factor (own − other
   within the seed SD, signs mixed). This is the image-level redundancy measured on 2026-09-20
   (2.97 of 4 slots per patch), seen now on the codes themselves.
3. 🔴 It is **not caption-dependent**: the model trained with no text has the same lifts. The
   consistency comes from the frozen CLIP features.
4. A1 shows why the designed lever is weak (flat target, ~10 % agreement); A0 shows the captions
   carry no repeatable per-axis token such a target could lock onto.

**Consequence.** With the current model, "the text path makes images with the same element share
the slot's code" cannot be stated. Any repair must first produce slot-specific, text-caused sharing
on this metric with a text-OFF control at the final recipe. Descriptive, n = 3 seeds, no test run.

---

## 2026-09-29 [design record, no results] What the text path can and cannot be credited with, from the existing evidence

**Status:** 🟡 record of the evidence review that opened this line (sources: PROJECT_LOG entries of
2026-09-20/21/22, the approved recipe `args.txt`, `loss_siglip2.py`).

| property asked for | evidence | credited to the text path? |
|---|---|---|
| a slot's codon reads out the axis's caption words (same codon ≈ similar element) | .354 vs chance .227 | no — identical with text OFF (.357); inherited from frozen CLIP (2026-09-21 necessity ablation) |
| §4.7 codon decoding beats the flat hash | +.10 to +.15 | mostly no — the text-OFF model still beats it by ≈ +.11; text adds decodability only on MS-COCO (F09 A2) |
| slots carry their own element (meaning accumulates across positions) | five codons ≈ flat hash; cross-slot decoding ≈ .36 everywhere | no — every slot carries image-level meaning (2026-09-21) |
| codewords are nameable by nearest captions | axis specificity .25 = chance | no (stage 10, negative) |
| within-image codeword → own-axis alignment | .3075 with text vs .2515 without; .370 with anchors | **yes**, modest; the one caption-dependent effect |
| reading the code through the model's own caption path | +.022 over the best caption-free reader (Flickr, 3 seeds) | **yes**, one dataset |

Structural reason (2026-09-20 design record): none of the twelve loss terms compares axis *m* with
axis *m′* of the same image or across images; a solution in which every slot carries the whole image
satisfies all alignment terms, and the model finds it. Ten mechanisms measured against the role
metric (routing windows, gates, anchors, readout centring, in-image cross-axis loss on pre-quant and
quantised tokens, concept codebook, codon-level axis target) moved their proximal target and not the
role; the only loss-free gain was the anchors. `text_code_kl` is removable (P4drop: −.004 mAP within
the seed SD, role unchanged).

---
