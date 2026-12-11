# Stage V6 — unified per-dataset axis captions (plan §0.9), pre-registration

## Addendum S (2026-10-21 23:3x KST, before any generation): axes_v6 prompts, 500-image pilot, gates G1–G6

**User decision 2026-10-21** (MODI decision entry "Final per-dataset axes approved for the unified (v6) caption rebuild"): one prompt
version for all datasets, with each dataset's own field set; no global caption (slot 0 gets a placeholder at cache time); the official test
is evaluated once, after the rebuild (decision (b)).

| slot | NUS-WIDE | Flickr25K | MS-COCO |
|---|---|---|---|
| 1 | primary (appearance modifiers only) | same | same |
| 2 | condition (sky / weather / time / light) | condition | other-things list |
| 3 | state / motion, noun-free | action / pose, noun-free | action, noun-free |
| 4 | scene: place + ground surfaces; no objects, no sky / weather / time / light, no brightness words | same | same |

Common rules: each field uses only its own kind of words; no noun repeated across fields; at most one colour word, in the primary field
only (material words allowed for the primary thing and for the ground in the scene); no mood / camera words; never "none".

**Generation.** `tools/qwen3_axes_v6.py` (new file, sha256 998c3938…; copied from `tools/qwen3_s2_axes.py`, which stays unchanged: image
rows, pilot draw, batching, the one sampled retry and the record format are the same). Qwen3-VL-8B-Instruct. Prompts (version id
`axes_v6`, one file per dataset because the field set differs):
`stageV6/prompt_v6_nus.txt` 03e3e20b…, `prompt_v6_flickr.txt` 63eb27ff…, `prompt_v6_coco.txt` f958742b…. Fields: C_primary_object,
C_condition (NUS, Flickr) or C_other_things (COCO), C_action, C_scene_type. Pilot: the same 500 train rows as every S2 pilot (`--split pilot
--pilot_n 500 --seed 20261009`), greedy and `--sample_seed 1` (T .7, top-p .9). References on the same images: the greedy v3 captions
(`captions_s2v3.jsonl` of the s2cap cache) and the v3 sampled rerun (`stagePD/diag6/pilot/*_s2v3_pilot_samp1`).

**Element rules** (fixed now): primary, scene, v3 secondary = the scorer's noun rule (`a3_v2_s2.elements_s2(.., "noun")`); condition and
action (and the v3 activity, for the same comparison) = `a3_v2.content()` minus colour words and "-ly" words (the addendum-O condition
rule); other_things = head noun of each comma item (addendum O). Cross-field overlap uses the noun rule on every field (other_things: its
head nouns).

**Script** `stageV6/pilot_v6_eval.py` (CPU; sha256 eeeb045a…; imports the addendum-O helpers from `stagePD/diag6/pilot_slot2_eval.py`
fac38294…). Positive control done before this addendum: the v5d (Flickr, NUS) and v5p (COCO) pilot files relabelled to the v6 field names
reproduce the stored `eval1_{flickr,coco}.json` values exactly for the slot-2 field, the scene and the three v3 references (top-phrase share,
distinct elements, Jaccard, exact agreement, effective rank, AUC: 10 of 10 identical), and the mixed-version captions FAIL G3 (Flickr
activity~scene .302, primary~activity .138; NUS .418 / .108) — the gate can fail.

**Gates** (each dataset; "local fields" = the four v6 fields):
- G1: rows with any problem after the retry ≤ .01; median length inside the field's range (primary 1–4 words, condition 2–6, action 1–4,
  scene 2–6 words, other_things 1–4 items) — every field.
- G2: top-phrase share ≤ .30 and ≥ 20 distinct elements — every field.
- G3: share of images on which two fields share a noun element ≤ .10 — every one of the 6 field pairs.
- G4: slot-2 field greedy-vs-sampled element Jaccard ≥ v3 secondary's + .10.
- G5: slot-2 field mean 5-fold CV AUC from cached `visual_global` ≥ v3 secondary's.
- G6: share of action phrases that are pose-only (every word in {stand, sit, seated, lie, pose, rest and their forms} or a short modifier
  list such as still / upright / flat / together, at least one pose word) ≤ .50.

**Reported checks** (no gate; any failure is shown to the user next to the gates): R1 Jaccard of primary / action / scene ≥ the v3 same
field − .05; R2 AUC of the same ≥ v3 − .02; R3 rows with more than one colour word ≤ .05 and rows with a colour word outside the primary
≤ .05; R4 rows with a banned word ≤ .02; R5 action phrases with a preposition ≤ .10. Also reported: COCO primary plural share, top heads,
condition label coverage / precision (Flickr, NUS; evaluation-only), COCO other-things recall of the non-primary GT categories
(evaluation-only).

**Decision.** All six gates pass on a dataset → report to the user for the final confirmation (the user confirms before full generation).
A gate fails → report; one prompt revision per dataset is allowed (a new prompt file, same field set, re-registered here before its
generation), then the user decides. n = 500, no test.

**After confirmation (not run under this addendum):** full generation (train_all + Flickr evaluation-DB 1,500 rows), caches with a slot-0
placeholder and a refit of the leak-free whitening, scorer axis tables at the same version (default modes must reproduce stored values),
then a training addendum before any cell.

## Amendment S-1 (2026-10-21 23:5x KST, after the round-0 pilot, before the revision's generation): the one allowed prompt revision

**Round-0 result (rule applied as written; `eval_{nus,flickr,coco}.json`).** NUS-WIDE: G1–G6 all pass (pose-only .388; largest pair overlap
primary~scene .048). Flickr25K: G6 FAILS (pose-only .550: "standing upright" 98, "standing still" 84, "sitting still" 48; trees, towers, rock
formations and houses get pose words); G1–G5 pass. MS-COCO: G3 FAILS (primary~other_things .148: the list repeats the primary kind, repeats
kinds — 14 rows — and exceeds 4 items on 90 rows; other_things~scene .110), G4 FAILS (Jaccard .835 < v3 secondary .746 + .10), G6 FAILS (.514:
"standing upright" 140 incl. toilets, signs, refrigerators, benches); G1, G2, G5 pass. Reported checks: colour words outside the primary on
.24 / .22 / .15 of rows (scene "green", condition "blue sky"), "background" in condition / scene (Flickr .052 banned-word rows), primary AUC
below v3 by .004 / .057 / .024 (Flickr and COCO beyond the −.02 margin), Flickr scene AUC −.030.

**Revision r1** (`make_prompts_v6r1.py`, exact text replacements on the round-0 files, which stay unchanged): action clause — pose examples
removed; people / animals: name the activity, a pose only when nothing else; things that cannot act: a state, never standing / sitting; COCO
list — at most 4 nouns, each kind once, never the primary kind again, no colour; condition — no colour word, light only for a plain / dark
backdrop; scene — no colour word, no "background", do not repeat other fields, "plain backdrop" when no place is visible. Prompts:
`prompt_v6r1_nus.txt` 97f908b8…, `prompt_v6r1_flickr.txt` 4009e2fe…, `prompt_v6r1_coco.txt` 327c7a9e…. Version id `axes_v6r1`
(`tools/qwen3_axes_v6.py --revision r1`; the default reproduces round 0).

**NUS-WIDE is regenerated with r1 too**, although it passed: the shared clauses (condition, scene, the action rules for people and objects)
changed, and the plan requires one prompt version for all datasets. Its round-0 files stay as the fallback and are reported next to r1.

Same 500 images, greedy + `--sample_seed 1`; same v3 references, element rules, script (`pilot_v6_eval.py --tag axes_v6r1`) and gates
G1–G6 and reported checks, unchanged. This is the last revision: any gate failing after it goes to the user with both rounds reported; the
user confirms the axes before full generation in any case.

## Amendment S-2 (2026-10-22 00:3x KST, user decision, before its generation): MS-COCO person primaries by age group and sex; list clean-up (b)

**User decisions 2026-10-22** (after the r1 report): (1) for MS-COCO, a person as the primary thing is named by age group and sex plus one
appearance feature (user's examples: "adult man with yellow hair", "young girl in red clothes"); (2) the COCO list gets clean-up option (b).
This is a revision beyond the one allowed by S-1, made on the user's instruction; NUS-WIDE and Flickr25K stay at r1 (their axes are still
awaiting the user's confirmation).

**Prompt r2** (`make_prompts_v6r2.py`, one exact replacement in the primary clause of `prompt_v6r1_coco.txt`, which stays unchanged):
`prompt_v6r2_coco.txt` 3b4bcea2…; primary 1–5 words; person → one of baby, boy, girl, young man, young woman, man, woman, elderly man,
elderly woman + exactly one appearance feature (hair or one piece of clothing); "person" + one feature when age or sex cannot be seen;
"group of adults" / "group of children" for several equally prominent people. Version id `axes_v6r2` (`tools/qwen3_axes_v6.py --revision
r2`). Same 500 images, greedy + `--sample_seed 1`.

**List clean-up (b)** (`clean_coco_list.py`, deterministic, applied to both pilot files → tag `axes_v6r2b`): one item per kind (head noun),
drop a kind that is a noun element of the primary unless it is "person", keep the first 4; never empty. Check before use: applied to the r1
files it reproduces, on all 500 rows of both files, the option reported to the user as (b) (G3 .082, G4 .836; the scratch files were named
"c" internally).

**Measures.** Gates G1–G6 and reported checks as addendum S on `axes_v6r2b` (G1 length range unchanged; the raw `axes_v6r2` is scored too,
for reference). Extra checks (`s2_person_checks.py`; r1 reference values in brackets): X1 share of person primaries naming an age-sex noun
or a group phrase ≥ .80 [.385]; X2 COCO-GT precision of person primaries (evaluation-only) ≥ r1 − .02 [.994]; X3 primary element Jaccard
and AUC (registered noun rule) ≥ r1 − .02 [.904, .941]; also reported: "person" fallback share [.515], head-term AUC and greedy-vs-sampled
agreement [.958, .938]. Result goes to the user; no gate here starts full generation.

## Confirmation (2026-10-22 00:4x KST): NUS-WIDE and Flickr25K axes fixed at r1; full generation

User: "NUS/Flickr은 방금 그것으로 확정하자." The r1 prompts (`prompt_v6r1_nus.txt` 97f908b8…, `prompt_v6r1_flickr.txt` 4009e2fe…, version
`axes_v6r1`) are final for NUS-WIDE and Flickr25K. Full generation (`tools/qwen3_axes_v6.py --split full --revision r1`, all rows of the
Stage-S1 cache: NUS 10,500, Flickr 6,500 = train_all + the 1,500 evaluation-DB rows; 6 shards per dataset; output `stageV6/full/`). Rows still
failing after the retry are counted and reported before any cache is built. MS-COCO waits for the S-2 result.

## Addendum T (2026-10-22 01:2x KST, before any v6 training cell): the v6 base on NUS-WIDE and Flickr25K

**Purpose.** The v6 base (plan §0.9 step 6; user decision 2026-10-22: base first, then the per-slot fixed-statistic centering arm on top).
Recipe = the addendum P (NUS) / Q (Flickr) K64apG0 commands with only the caption cache swapped (`make_cmds_v6.py`: s2cond → `_v6` cache,
`captions_axes_v6r1.jsonl`, `text_whiten_v6_optTrain_localOnly.npz`); MLP text adapters (addendum R2 rule result), `--axis_center anchors`.

**Caches** (`build_v6_cache.py`; PC1–PC6 pass): `nuswide_clip_tokens_s1_v6` (has_text 10,492 / 10,500), `flickr25k_clip_tokens_s1_v6`
(6,497 / 6,500); text_part column 0 = zeros (no global caption), columns 1–4 = primary / condition / action / scene.

**Gates before the cells (done unless marked).** Z0: the NUS s2cond cache with column 0 zeroed reproduces `td1_nus_S2condK64apG0_smoke_s42`
on all 21 train columns of epochs 0–1 — PASS (the recipe reads no slot-0 text). Z1 positive control: column 1 zeroed changes 42 / 42 of those
values — PASS (the gate can fail). Scorer checks (`pc_scorers_v6.sh`): default gstrat / matrix / decoding reproduce the stored NUS P outputs,
and the v6 modes on relabelled inputs with the old action rule reproduce them exactly — 6 / 6 PASS. Pending: S1 the ON 5-epoch smoke
(eval columns at e004, epoch checkpoint, no "skipped due to error"); S2 text-OFF smokes on the v6 caches vs the old matched OFF runs
(NUS `td1_nus_S2cK64G0OFF_N9_s42`, Flickr `td1_flickr_S2condK64G0OFF_N9_s42`), epochs 0–1 train columns: bit-identical → the old OFF runs
(NUS N9 / N14, Flickr N4 / N9) are reused; otherwise matched OFF cells are run on the v6 caches before any reading.

**Cells.** NUS V6K64apG0 N9 / N14, Flickr V6K64apG0 N4 / N9, permutation V6K64apG0P (`--text_slot_permutation 1,2,3,0`) NUS N9 / Flickr N4;
seeds 42–44; 18 cells; epoch checkpoints every 5 epochs as in P / Q.

**Scoring** (`post_v6.sh`, as `post_pd_p.sh` with the v6 modes): gstrat `--axes v6c` per epoch checkpoint (student + codebook-mean
sibling; OFF re-scored against the v6 captions), slot structure, label–codon agreement, d4d6, matrix `--slot2 v6c` (finals and permuted
checkpoints), decoding `--slot2_field C_condition --slot3_field C_action`, label nMI; reference cache = the v6 cache. Element rules =
`a3_v2_v6c` (primary / scene noun rule + head noun; condition and action = content words minus colour and "-ly" words).

**Readings** (as addendum P, per length; T NUS .15, Flickr .10, unchanged): P1 P-A3 (codon S4 CI lower bound > 0 and ≥ 3 of 4 axes R > 0)
3/3; P2 P-TXT S_obj (primary) − OFF ≥ T 3/3; P3 R(condition) > 0 and > OFF 3/3; P4 slot-2 codon label nMI > OFF for every condition label
(NUS sky / clouds / sunset; Flickr + night) 3/3; P5 permutation: primary FOLLOWS (R[slot 4, primary] ≥ T and > R[slot 1, primary] 3/3).
Reported, no rule: R(action), R(scene) vs OFF; val mAP@R vs OFF and vs the old S2cond K64apG0 runs (mixed-version v3 + v5d captions)
paired by seed; decoding; epoch curves; slot cosine. n = 3, descriptive, no test; the official test is not read here (decision (b)).

## Addendum U (2026-10-22 02:5x KST, before any arm cell): per-slot fixed-statistic centering replaces the per-image axis centering

**User decision 2026-10-22:** after the v6 base, test replacing `--axis_center anchors` (each image's four local anchors minus their mean,
which forces their pairwise cosine to about −1/3 and puts −1/4 of the other three captions into every anchor) with per-slot fixed training
statistics, so that each slot's anchor depends on its own caption only (the user: the four captions should be processed like mini-batch
samples).

**Change (one, on the v6 base):** `--text_whiten_per_slot` with `<cache>/text_whiten_v6_perSlot_optTrain.npz` (one partial-whitening
(mu_m, W_m) per text_part column, fitted on that column of the opt-train rows with text; column 0 = identity placeholder;
`build_per_slot_whiten.py`; the same code on the pooled local columns reproduces the shared v6 whitening: mu equal, W within 3e-8) and
`--axis_center none`. Everything else as addendum T (`make_cmds_u.py` diffs: these three tokens and the tag).

**Code** (uncommitted): `config.py --text_whiten_per_slot` (default False); `model_siglip2.py`: per-slot npz loader (refuses a shared npz with
the flag, a per-slot npz without it, the flag without partial_whiten, a slot count ≠ 5), `_whiten_slots`, per-slot branches in the main text
path, the image-conditioned anchor path, the token-evidence path and the foil pooled path (the token-evidence and anchor paths are not reached by the recipe and not tested); every default branch byte-identical. Tests
`tests/test_text_whiten_per_slot.py` 10 pass, including: with per-slot whitening and `--axis_center none`, changing slot 2's caption changes
slot 2's routing anchor only; with `--axis_center anchors` it changes all four. Sandboxed mutants `mutants_w.py` 9 / 9 killed (W8 / W9 through
the designed guard / a shape error), worktree untouched. Full suite `run_suite11.sh` (pending at writing; must show 0 new failures).

**Gates before the cells:** G1 the unchanged v6 base command (NUS N9 s42, stop after epoch 1) reproduces `td1_nus_V6K64apG0_N9_s42` on every train
column of epochs 0–1; G2 the arm's 5-epoch smoke (eval at e004, epoch checkpoint, no skipped eval, args show `text_whiten_per_slot True`,
`axis_center none`).

**Cells:** V6K64apG0PS NUS N9 / N14, Flickr N4 / N9, seeds 42–44 (12). Base = the addendum-T V6K64apG0 runs (same seeds); OFF = the reused
matched OFF; scored exactly as addendum T (`post_u.sh`, gstrat v6c per epoch checkpoint, matrix, decoding, label nMI).

**Rule (per dataset, both lengths pooled, paired by seed; T NUS .15, Flickr .10):** (a) P1 and P2 (arm S_obj − OFF ≥ T) hold 3/3 at both
lengths; (b) mean Δ val mAP@R (arm − base) ≥ −.008; (c) mean Δ codon R ≥ −T/2 on each of the four axes. ADOPT the per-slot centering for the
v6 recipe if (a), (b) and (c) hold on both datasets; otherwise keep `--axis_center anchors`. Reported, no rule: slot-token cosine, unique codes,
slot × axis matrices, decoding, label nMI, epoch curves. n = 3, descriptive, no test; the official test is not read.

## Amendment S-3 (2026-10-22 03:1x KST, user decision, before its generation): MS-COCO slot 2 = one object, C1 vs C2

**Why.** Addendum P (COCO): the other-things list is not slot-specific (list R +.08 / +.11, its sharing as large in the scene slot +.17 as in
slot 2 +.08, it does not follow the permutation); on COCO the other objects are scene evidence. The r1 / r2 pilots also keep failing G3 on
list~scene (.100 / .138) and G4 (list Jaccard .79–.84 < .846). User: compare C1 and C2 together.

**Prompts** (`make_prompts_v6r3.py`; exact replacement of the slot-2 clause of `prompt_v6r2_coco.txt`, the r2 person rule for the primary kept):
r3a = C1 `C_other_object` (the largest other countable kind, one noun / 1–3 words, "person" for any other person, a part of the primary if
nothing else; `prompt_v6r3a_coco.txt` dbdb57a6…); r3b = C2 `C_used_object` (the object the primary holds / uses / rides / eats / plays with /
carries, clothing excluded; otherwise EXACTLY the C1 rule; `prompt_v6r3b_coco.txt` 03d86380…). Versions `axes_v6r3a`, `axes_v6r3b`
(`tools/qwen3_axes_v6.py --revision r3a|r3b`). Same 500 images, greedy + `--sample_seed 1`. No list clean-up (single object).

**Measures.** `pilot_v6_eval.py --slot2_field C_other_object|C_used_object` (slot-2 element = head noun, i.e. the list rule on one item; G1
length range 1–3 words; everything else as addendum S). Check first: the edited script with default arguments reproduces the stored
`eval_r2b_coco.json`. Gates G1–G6 as addendum S (G4 bar .846 = v3 secondary + .10). Extra (`s3_object_checks.py`, COCO GT evaluation-only):
slot-2 named-category precision; share of slot-2 objects that are COCO held / used / ridden categories; C1 vs C2 agreement on the same image;
for C2 the share of rows whose slot-2 object differs from C1 (where the interaction rule acted). Result goes to the user with both; the choice
between C1 and C2 is the user's (no automatic rule); n = 500, no test.

## Decision (2026-10-22, written 10:57 KST before the first generation shard started; the generation tmux logs record TMUX_RUN_START 10:57:28-10:59:23): MS-COCO C1 and C2 both trained; slot 2 chosen by P3

User: "둘 다 학습하고 P3을 고르자." Full generation of both S-3 prompts (`--split full --revision r3a|r3b`, the 10,000 rows of the COCO S1 cache,
6 shards each; output `stageV6/full/`), then one v6 cache per prompt (column 0 zeros; slot 2 = C_other_object / C_used_object) with its per-slot
whitening, then the training addendum (choice rule fixed before any cell). Rows still failing after the retry are counted before any cache.

## Addendum V (2026-10-22 11:1x KST, before any COCO v6 cell): MS-COCO C1 vs C2 training, slot 2 chosen by P3

**Arms** (`make_cmds_coco_v6.py`): the addendum-P COCO K64apG0 N44 commands with the adopted v6 recipe (addendum U: `--text_whiten_per_slot`,
`--axis_center none`; MLP text adapters) and the arm's cache: C1 `mscoco_clip_tokens_s1_v6c1` (slot 2 = C_other_object, captions
`axes_v6r3a`), C2 `mscoco_clip_tokens_s1_v6c2` (slot 2 = C_used_object, `axes_v6r3b`); slots 1 / 3 / 4 = primary (r2 person rule) / action /
scene of the same generation; column 0 zeros. Seeds 42–44, N44 only (6 cells). The second length (N39) and the permutation control are run
later for the chosen arm only.

**Caches:** `build_v6_cache.py --dataset mscoco --fields C_primary_object,<slot 2>,C_action,C_scene_type` (PC1–PC6) and
`build_per_slot_whiten.py` (pooled check reproduces the cache's shared whitening).

**Gates before the cells:** scorer check `pc_scorers_v6o.sh` (default s2l / list modes reproduce the stored COCO P outputs of
`td1_coco_S2listK64apG0_N44_s42` e044, and the v6o mode on relabelled inputs with the old action rule reproduces them exactly); G1 the COCO
text-OFF smoke on the C1 cache reproduces `td1_coco_S2cK64G0OFF_N44_s42` on every train column of epochs 0–1 (run tables keyed by
(dataset, arm, seed)) → the addendum-L OFF N44 runs are the matched OFF for both arms; G2 the C1 5-epoch ON smoke (eval at e004, epoch
checkpoint, no skipped eval, args `text_whiten_per_slot True`, `axis_center none`).

**Scoring** (`post_v6coco.sh c1|c2`, each arm and the OFF runs scored against that arm's own caption file and cache): gstrat `--axes v6o` per
epoch checkpoint, slot structure, label–codon agreement, d4d6_v6o, router mass, matrix `--slot2 v6o`, decoding `--slot2_field <slot 2>
--slot3_field C_action`, label nMI. Element rules as `a3_v2_v6o` (slot 2 = head noun).

**Readings per arm** (N44, T = .18 as for COCO since addendum L): P1 (codon S4 CI lower bound > 0, ≥ 3 of 4 axes R > 0) 3/3; P2 S_obj = mean R
of primary and slot 2, minus OFF ≥ T, 3/3; **P3 R(slot 2) > 0 and > OFF's R(slot 2), 3/3**; P4 slot-2 codon label nMI, mean over the 80
categories, > OFF 3/3.

**Choice rule** (`summarize_v6coco.py`): an arm is a candidate if P3 and P1 and P2 hold. One candidate → chosen. Two → the higher mean R(slot 2);
if the means differ by less than .02, the higher mean val mAP@R. None → reported to the user; COCO slot 2 then stays outside the claim (as in
addendum P) and the user decides. Reported, no rule: R per axis, val mAP@R vs OFF and vs the old S2list K64apG0 N44 (old recipe and captions,
descriptive), matrices, decoding, epoch curves, slot cosine, unique codes. n = 3, descriptive, no test; the official test is not read.

## Addendum W (2026-10-22 13:3x KST, before any cell): NUS-WIDE / Flickr25K on the FILLED v6 caches (no empty caption rows), adopted recipe

**User decision 2026-10-22:** find why rows were left without captions, leave none empty, then run NUS-WIDE and Flickr25K first.

**Cause and fill** (`tools/qwen3_axes_v6_fill.py`; the input full files are not modified): (1) the VLM wrote all four fields but dropped the final
closing brace, so json.loads failed on the first attempt and on the sampled retry (NUS 8 / 8 failing rows, Flickr 2 / 3, COCO C1 1 / 1) — repaired
from the stored raw output by appending the missing brace (method A); (2) an empty field (Flickr 1: a textureless blank image, `C_action` ""; COCO C2
45 rows "" / "none" in `C_used_object`) — 6 sampled retries with the same prompt (B), then the same prompt plus one sentence naming the field (C).
NUS: 8 by A; Flickr: 2 by A, 1 by C (im4953, a blank teal texture: "plain backdrop / dim light / still / plain backdrop"). The generator's own
parser now applies the same brace repair (`tools/qwen3_axes_v6.py close_braces`), so parsable rows are unchanged and these rows are not lost again.
Caches `nuswide_clip_tokens_s1_v6f` (has_text 10,500 / 10,500), `flickr25k_clip_tokens_s1_v6f` (6,500 / 6,500), PC1–PC6 pass; per-slot whitening
`text_whiten_v6f_perSlot_optTrain.npz` (pooled check reproduces the shared v6f whitening).

**Cells** (`make_cmds_v6f.py`): the adopted recipe V6fK64apG0PS (= addendum-U arm: per-slot whitening + `--axis_center none`) NUS N9 / N14, Flickr
N4 / N9, and the permutation control V6fK64apG0PSP (same recipe, `--text_slot_permutation 1,2,3,0`) NUS N9 / Flickr N4; seeds 42–44; 18 cells.
**Gates:** G1 text-OFF smokes on both v6f caches reproduce the matched OFF runs (NUS `td1_nus_S2cK64G0OFF_N9_s42`, Flickr
`td1_flickr_S2condK64G0OFF_N9_s42`) on every train column of epochs 0–1 → those OFF runs are reused; G2 NUS 5-epoch ON smoke (eval e004, epoch
checkpoint, no skipped eval, per-slot flags, v6f cache). Scoring `post_vf.sh` (as addendum T, reference = the v6f cache; OFF re-scored).

**Readings** (as addendum T; T NUS .15, Flickr .10): P1–P5 per length. Reported, no rule: comparison with the unfilled addendum-U arm runs (paired
by seed; 8 / 3 caption rows differ), val mAP@R vs OFF, matrices, decoding, label nMI, epoch curves. n = 3, descriptive, no test; the official test
is not read.

## Addendum X (2026-10-22 14:5x KST, before any cell): MS-COCO with the chosen C1 slot 2 on the filled cache — second length and permutation control

**After addendum V** (rule chose C1) and the fill (W): the one C1 row lost to a dropped brace is repaired (method A); cache `mscoco_clip_tokens_s1_v6c1f`
(has_text 10,000 / 10,000, PC1–PC6 pass) with per-slot whitening (pooled check). Cells (`make_cmds_c1f.py`, adopted recipe): V6c1fK64apG0PS N44 and N39
and the permutation control V6c1fK64apG0PSP N44 (`--text_slot_permutation 1,2,3,0`), seeds 42–44 (9). Gates: G1 COCO text-OFF smoke on v6c1f =
`td1_coco_S2cK64G0OFF_N44_s42` (epochs 0–1) → OFF N44 reused, N39 read against the OFF N44 run's e039 (as addenda L / P); G2 C1 5-epoch ON smoke.
Scoring `post_c1f.sh coco` (v6o modes, reference = v6c1f). **Readings** (T .18): P1; P2 S_obj = mean R of primary and slot 2 − OFF ≥ T; P3 R(slot 2) > 0
and > OFF; P4 slot-2 codon label nMI, mean over the 80 categories, > OFF; P5 primary FOLLOWS the permutation — each 3/3 per length. Reported: the
unfilled addendum-V C1 runs (N44, paired by seed), val mAP@R vs OFF, matrices, decoding, epoch curves. n = 3, descriptive, no test; official test
not read.

## Addendum Y (2026-10-22 17:xx KST, before any code change is tested and before any cell): D1 + D2 — on-policy student routing in training (Learning-by-Cheating stage 2 / DAgger) with the codebook EMA seeing the student-routed tokens

**Why.** On the filled v6 runs (addendum W) the deployment path still differs from training: the student reproduces the teacher's patch assignment on .44–.51
of the patches (`train_free_plan_agree`), its anchors have cos .44–.48 with the caption anchors, the same image gets the same codeword under caption
routing and under deployment routing on .56–.70 of slots (d4d6), and the slot tokens grow more alike at deployment (NUS .58 → .69, Flickr .72 → .87).
In the current recipe the student only imitates (LbC stage 1): the visual adapter, the codon heads and the EMA codebooks never see a forward routed by
the student, so deployment is a distribution they were not trained on (covariate shift; Ross et al. 2011 DAgger; Chen et al. 2019 Learning by Cheating
stage 2; Bengio et al. 2015 scheduled sampling).

**Change (one, on the adopted v6 recipe V6fK64apG0PS):** `--anchor_ss_source free_router --anchor_ss_p_start 0 --anchor_ss_p_end 0.5` (linear; horizon =
`--sinkhorn_schedule_horizon`, so p rises from 0 at epoch 0 to .5 at the last epoch). In training, on a Bernoulli(p) subset of rows drawn from the
dedicated scheduled-sampling generator (no global RNG use), the router is fed the student's anchors (detached) instead of the caption anchors; everything
downstream — slot tokens, codon heads, the instance (cibhash) and text losses against the image's own captions, and the EMA codebook update (D2: the EMA
already updates from every row of the forward, so it now sees student-routed tokens) — runs on that student-routed forward. The two augmented views
draw independent masks, so 2p(1 − p) of the image pairs contrast a caption-routed view with a student-routed one. Plan distillation (and its agreement
diagnostic) is computed on caption-routed rows only (on a student-routed row the forward's plan is the student's own); anchor distillation keeps its
caption-anchor target on every row. p = 0 and the default `--anchor_ss_source image` are byte-identical to the base. Differences from the failed PD2
(student frozen and routing every training row; unique −.09, slot cosine .91): p ≤ .5, the student keeps training, the caption-based losses still give
the "expert label" on student-routed rows (DAgger), and anchor distillation (which restored slot distinctness in addendum H) stays on.

**Code** (to be written after the COCO addendum-X scoring releases the amend11 pin): `config.py --anchor_ss_source {image,free_router}`;
`model_siglip2.py` swap inside the student block (training only, no-op without a student), `student_routed_mask` output, plan-agree on caption rows only;
`loss_siglip2.py` plan distillation excludes student-routed rows; `train_siglip2.py` validator (free_router source needs `--free_router anchors`,
`--anchor_source codebook_mean`, `--train_routing_mode text`, text supervision on, no MIX). Tests `tests/test_student_ss.py` must show: defaults and p = 0
byte-identical; p = 1 feeds the router the student anchors on every row and leaves plan distillation empty while anchor distillation still targets the
caption anchors; 0 < p < 1 swaps exactly the drawn rows and draws only from the dedicated generator; eval forwards never swap; the EMA consumes the
student-routed tokens (codebook buffers differ from the p = 0 forward); validator refusals. Sandboxed mutants, full suite with no new failure, pin amend12.

**Gates:** G1 the unchanged base command (NUS V6fK64apG0PS N9 s42, stop after epoch 1) reproduces `td1_nus_V6fK64apG0PS_N9_s42` on every train column of
epochs 0–1 (tables keyed by (dataset, arm, seed)); G2 the arm's 5-epoch NUS smoke (eval at e004, checkpoint, `anchor_ss_source free_router` in args,
`train_anchor_ss_p` rising from 0).

**Cells:** V6fK64apG0PSD (= base + the change) NUS N9 / N14, Flickr N4 / N9, seeds 42–44 (12); base = the addendum-W runs, OFF = reused. Scored as W.

**Rule (per dataset, both lengths pooled, paired by seed; T NUS .15, Flickr .10).** Mechanism endpoint: mean Δ train/deploy codeword agreement (d4d6,
mean over the four slots) > 0. Claim endpoint: mean Δ deployed codon S4 ≥ 0, and P1 + P2 + P3 still 3/3 at both lengths. Guards: mean Δ val mAP@R ≥ −.008;
mean Δ unique ≥ −.05; mean Δ deployed slot-token cosine ≤ +.05 (the PD2 failure mode); no axis R lower by more than T/2. ADOPT if every item holds on
both datasets; otherwise keep the base recipe. Reported: plan agreement and anchor cosine on caption-routed rows, the codebook-mean sibling, decoding,
label nMI, epoch curves. n = 3, descriptive, no test; the official test is not read.

## Addendum Z (2026-10-22 22:3x KST, after the code and its tests/mutants, before the full suite, the gates and any cell): D3 — selective plan distillation (C2KD-style on-the-fly selection; modality-general decisive features, MFH)

**Why.** Addendum Y closed the train/deploy gap by collapsing the training slots (KEEP). The router analysis of the same day (MODI 2026-10-22,
`stageRA/SUMMARY_RA.md`) located the deployment blur in the student router itself: with caption routing each patch reaches 1.5–2.3 of 4 slots and
the slots read distinct regions (COCO: slot 1 primary 1.86×, slot 2 other object 2.18×); the student's plans are soft, so after the top-p mask each
patch reaches 2.0–3.1 slots, slot overlap doubles, and slot 2 loses its object (2.18× → 1.33×), while the student agrees with the teacher's argmax on only
.44–.53 of the patches. The plan KL is taken over every patch, including assignments that depend on what the caption chose to name and cannot be
predicted from the image; a KL that must cover those assignments rewards a hedging (soft) student. C2KD (CVPR 2024) distils only the samples on which
teacher and student can agree; the modality-focusing hypothesis (ICLR 2023) says only modality-general decisive features transfer.

**Change (one, on the adopted v6 recipe V6fK64apG0PS):** `--plan_distill_select kl_lowest --plan_distill_keep 0.5`. Per caption row, among the patches
that already enter the plan KL (teacher mass > 0, caption present, not student-routed), only the ceil(0.5 · n) patches with the smallest detached
teacher–student KL enter the mean (stable order); the rest leave the plan loss. Teacher (post-mask caption plan), student (pre-mask), anchor
distillation and every other term are unchanged. keep = .5 because the student already matches the teacher on about half the patches; the value is
fixed here and not tuned. Default (`all`, 1.0) runs the unchanged code path.

**Code (written and tested before this addendum):** `config.py --plan_distill_select {all,kl_lowest} --plan_distill_keep`; `loss_siglip2.py`
selection inside the plan-distillation block + `plan_distill_kept_frac`; `train_siglip2.py` validator (kl_lowest needs `--free_router anchors`,
`--lambda_plan_distill > 0`, keep < 1; keep < 1 needs kl_lowest; keep in (0, 1]) and the log column (only with kl_lowest). `tests/test_plan_distill_select.py`
17 pass (default = no flag on every loss tensor; hand computation of the selected mean and the kept fraction; gradient only on selected patches; caption
and student-routed exclusions precede the selection; one-valid-patch rows; monotone in keep; refusals); sandboxed mutants `mutants_z.py` 11/11 killed
(the Z6 survivor of the first run exposed a fixture with no invalid entries — fixture extended, marker taken from the observed failure). Then: full suite
with no new failure and mutants 11/11 (suite13), pin amend13.

**Gates:** G1 the unchanged base command (NUS V6fK64apG0PS N9 s42, stop after epoch 1) reproduces `td1_nus_V6fK64apG0PS_N9_s42` on every train column of
epochs 0–1; G2 the arm's 5-epoch NUS smoke: `plan_distill_select kl_lowest` and keep 0.5 in args.txt, eval at e004, epoch checkpoint, no skipped
mid-eval, `train_plan_distill_kept_frac` in [.49, .52] on every epoch.

**Cells:** V6fK64apG0PSS (= base + the change) NUS N9 / N14, Flickr N4 / N9, seeds 42–44 (12); base = the addendum-W runs, OFF = reused. Scored as W/Y
(`post_vz.sh`, reducer `summarize_z.py` = `summarize_y.py` with the arm name).

**Rule (identical to addendum Y; per dataset, both lengths pooled, paired by seed; T NUS .15, Flickr .10).** Mechanism endpoint: mean Δ train/deploy
codeword agreement (d4d6, mean of the four slots) > 0. Claim endpoint: mean Δ deployed codon S4 ≥ 0, and P1 + P2 + P3 still 3/3 at both lengths.
Guards: mean Δ val mAP@R ≥ −.008; mean Δ unique ≥ −.05; mean Δ deployed slot-token cosine ≤ +.05; no axis R lower by more than T/2. ADOPT if every
item holds on both datasets; otherwise keep the base recipe. Reported, not ruled: plan agreement on all patches and the kept fraction (log.csv, last
epoch), anchor cosine, the router readings of `stageRA/router_probe.py` at deployment for the arm finals (slots per patch, slot overlap, slot-token cosine,
s42–44, N9) next to the base, decoding, label nMI. n = 3, descriptive, no test; the official test is not read.

## Addendum Z-C (2026-10-23, user decision "COCO 확인실험", written after the addendum-Z results and before any COCO D3 cell): confirmation of D3 on MS-COCO

**Why.** Addendum Z (NUS/Flickr) failed only its borrowed mechanism endpoint (train/deploy codeword agreement −.013/−.020) while every claim and
guard item moved the right way, and the arm differs from the base only in the five student tensors. MS-COCO was not used in addendum Z, so it is a
fresh test of the same change with endpoints fixed now. The mechanism endpoint is D3's own mechanism (student sharpness at deployment), measured
with the router tools of 2026-10-22/23.

**Change:** identical to addendum Z — base V6c1fK64apG0PS (addendum X runs) + `--plan_distill_select kl_lowest --plan_distill_keep 0.5`; arm
V6c1fK64apG0PSS. Source pinned by amend13 (unchanged since addendum Z; rechecked by the chain and by the post).

**Gates:** G1c the unchanged base command (COCO V6c1fK64apG0PS N44 s42, stop after epoch 1) reproduces `td1_coco_V6c1fK64apG0PS_N44_s42` on every
train column of epochs 0–1; G2c the arm's COCO 5-epoch smoke: flags in args.txt, eval at e004, epoch checkpoint, no skipped mid-eval,
`train_plan_distill_kept_frac` in [.49, .52] every epoch.

**Cells:** V6c1fK64apG0PSS N44 and N39, seeds 42–44 (6). Base = addendum-X runs; OFF = the reused S2cK64G0OFF_N44 (N39 read at its e039), as X.
Scored as X (`post_vzc.sh`), plus `stageRA/router_probe.py --modes T,D` and `stageRA/router_grounding.py --modes T,D` on the final checkpoints of
arm and base at both lengths (1,000 held-out rows with GT maps, frozen source snapshot `ra_20261022`).

**Rule (both lengths pooled, paired by seed, 6 pairs; T = .18).** CONFIRMED if all hold:
- mechanism: mean Δ deployed slots per patch (router_probe mode D `k_mean`) < 0;
- claim: mean Δ deployed codon S4 ≥ 0, and P1 + P2 + P3 still 3/3 at both lengths;
- guards: mean Δ val mAP@R ≥ −.008; mean Δ unique ≥ −.05; mean Δ deployed slot-token cosine ≤ +.05; no axis R lower by more than T/2.
Otherwise NOT CONFIRMED. Reported, not ruled: train/deploy codeword agreement (d4d6), deployed entry probability of the other-object patches into
slot 2 and of the primary patches into slot 1 (router_grounding mode D), slot overlap, plan agreement, kept fraction, P4/P5 readings, label nMI,
decoding. Adoption of D3 into the recipe stays a user decision after this result (addendum Z's verdict stands as recorded). n = 3, descriptive, no
test; the official test is not read.

## Addenda AA and AB (2026-10-25, user decision "(a)(b)를 동시에 병렬로 확인", written after the code, its tests and mutants and before the full suite, the gates and any cell): grounded routing — structural (AA) and loss (AB)

**Why.** The top-1 diagnosis (MODI 2026-10-23) found that the routing keys (CLIP last-layer residual patch tokens) point away from the
caption's object in CLIP's own space (within-image AUC .26), the trained adapters recover it only partly (.68; top-1 of the caption plan
.47 primary / .52 other object), while the ClearCLIP-style dense half of the same cache, compared with the raw caption embeddings, is grounded
out of the box (AUC .90 / .92; with the trained router's own Sinkhorn and mask, top-1 .71 / .80). The deployed student inherits this limit.

**Arms (each = the addendum-X base V6c1fK64apG0PS + one change; MS-COCO N44, seeds 42–44; 3 cells each, run in parallel):**
- **AA (structural)** `--routing_space clip_dense`: the router's cost is computed in frozen CLIP space — keys =
  visual_projection(post_layernorm(dense half)), caption anchors = the raw cached CLIP caption embeddings of the four local axes (no whitening,
  no adapter); the student reads the same keys and emits anchors in that space (plan and anchor distillation unchanged, now in that space);
  slot values, every loss input and the retrieval path are unchanged. The plan has no trainable input, so the Wasserstein term is constant.
- **AB (loss)** `--lambda_ground_distill 0.5`: KL(frozen-CLIP dense plan row || caption-routed plan row), per patch, both pre-mask, caption rows;
  the target is the same Sinkhorn router run without gradient on the AA keys and anchors. λ fixed by a rule set before this addendum: the
  value whose gradient on the visual + text adapters is about that of the instance term at the trained base (measured on the base N44 s42
  final checkpoint, 640 training rows: at λ = 1 the ratio ground / cibhash is 2.08 and ground / text terms 2.39 → λ = .5, ratio ≈ 1.04).

**Code:** `config.py --routing_space {adapted, clip_dense} --lambda_ground_distill`; `model_siglip2.py` `_clip_dense_keys`, AA wiring before the
student block, the AB target plan after the router call (output `ground_plan_premask`), student dimension = projection dim under AA, refusals;
`loss_siglip2.py` `loss_ground_distill`; `train_siglip2.py` `_validate_routing_space_args` + log column. `tests/test_routing_space.py` 23 pass;
sandboxed mutants `mutants_ab.py` 13/13 killed (first run 12/13: AB2 survived because no eval forward carried captions — fixture extended).
Real-data smoke (COCO, real CLIP head) ran both paths. Then: full suite with no new failure + mutants 13/13 (suite14), pin amend14, a new frozen
source snapshot for the router tools (ra_20261025).

**Gates:** G1 the unchanged base command (COCO V6c1fK64apG0PS N44 s42, stop after epoch 1) reproduces `td1_coco_V6c1fK64apG0PS_N44_s42` on every
train column of epochs 0–1; G2a the AA 5-epoch smoke (flag in args.txt, eval at e004, checkpoint, no skipped mid-eval); G2b the AB 5-epoch smoke
(same, plus `train_loss_ground_distill` present and > 0 at epoch 4).

**Readings (paired by seed with the base, N44 only; T = .18; scored as X, plus `stageRA/top1_diag.py`, `router_grounding.py`, `router_probe.py`
on the arm and base finals, 1,000 held-out GT rows).** Per arm, ADOPT-CANDIDATE (→ extension to N39, NUS and Flickr under a new addendum) if all
hold, otherwise not carried forward:
- mechanism: mean Δ deployed top-1 of the plan (top1_diag mode D, mean of primary → slot 1 and other object → slot 2) > 0;
- claim: mean Δ deployed codon S4 ≥ 0, and P1 + P2 + P3 3/3 (OFF = the reused S2cK64G0OFF_N44, as X);
- guards: mean Δ val mAP@R ≥ −.008; unique ≥ −.05; deployed slot-token cosine ≤ +.05; no axis R lower by more than T/2.
Reported, not ruled: caption-routed top-1 (mode T), deployed entry probabilities (primary → 1, other → 2, background → 4), slots per patch,
train/deploy codeword agreement, plan agreement, anchor cosine, the AB loss value per epoch, decoding, label nMI. The two arms are not compared
with each other by rule. n = 3, descriptive, no test; the official test is not read.

## Addendum AA2 (2026-10-26, user decision "선행 연구의 해결책(ClearCLIP식 dense 특징)을 적용해서 문제가 해결되는지 점검", written before any cell): frozen CLIP-space routing with a CLIP-scale epsilon

**Why.** The prior-work fix for CLIP's inverted last-layer patch tokens (ClearCLIP, MaskCLIP, SCLIP, GEM; MODI 2026-10-26) is to read the
attention-only dense tokens of the last layer; those works compare them with text at CLIP's own temperature (logit scale 100, ≈ .01). Addendum
AA applied the dense tokens but kept the router's ε = .1 (set for the adapted space): the frozen CLIP similarities spread only .32 ε, the plans
went flat (3.6 slots per patch, slot cosine .91). The ε sweep (`stageRA/eps_sweep.py`, base finals, 3 seeds) predicts that ε_final ≈ .015
restores the trained sharpness (1.95 slots per patch) with top-1 .69 / .81, and ε = .01 (CLIP's own temperature) gives 1.68 slots per patch.
In-process check on 64 real COCO rows (2026-10-26): both schedules give finite losses, gradients and plans at epochs 0 and 44 (slots per patch
at epoch 44: 2.00 / 1.73).

**Arms (each = the addendum-AA arm V6c1fK64apG0PSA + one change of the ε schedule, keeping its 10:1 init:final ratio and horizon 45; COCO N44,
seeds 42–44; 6 cells in parallel; no code change — source pin amend14 holds):**
- **AA2-015** (V6c1fK64apG0PSAe15): `--sinkhorn_epsilon_init 0.15 --sinkhorn_epsilon_final 0.015` (rule: match the trained base's sharpness);
- **AA2-010** (V6c1fK64apG0PSAe10): `--sinkhorn_epsilon_init 0.1 --sinkhorn_epsilon_final 0.01` (CLIP's own temperature).

**Gates:** pin amend14 unchanged; disk guard; the first cell of each arm must log epoch 0 with finite losses before the others are judged
(the code path is the AA path already gated by G2a; only the ε values differ).

**Readings and rule:** identical to addenda AA / AB (each arm vs the base V6c1fK64apG0PS N44, paired by seed; mechanism: mean Δ deployed top-1
of the plan > 0; claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3; guards: Δ mAP@R ≥ −.008, Δ unique ≥ −.05, Δ deployed slot-token
cosine ≤ +.05, no axis R lower than −T/2; ADOPT-CANDIDATE if all hold). Reported: the AA arm (ε = .1) alongside, caption-routed top-1, entries,
slots per patch, the within-image AUC of the deployed router space. n = 3, descriptive, no test; the official test is not read.

## Addendum LR1 (2026-10-26, user decision "LR 스케쥴(cosine)을 재조정해볼 필요가 있어", written before any cell): cosine LR horizon aligned to the stopping epoch

**Why.** The adopted v6 recipe trains with `--epoch 60 --lr_schedule_horizon 60` and stops at N (NUS / Flickr N9, COCO N44): at the last epoch
the cosine LR is still ≈ 95 % of its maximum on NUS / Flickr and ≈ 17 % on COCO, while the Sinkhorn ε anneal is aligned to N + 1. The spec
champions (2026-08) trained with `-e N+1`, i.e. the LR reached its floor at the stop (≈ 10 % / ≈ 0 % of the maximum). The horizon 60 came from
the main-line protocol decision "one LR prefix for every N candidate" (spec §7, F03); it was never compared with an aligned horizon on this
recipe.

**Arm (one change on the adopted recipe):** `--lr_schedule_horizon N+1` (NUS / Flickr 10, COCO 45); everything else identical (ε horizon
already N+1). Tags V6fK64apG0PSL (NUS, Flickr N9) and V6c1fK64apG0PSL (COCO N44), seeds 42–44 (9 cells). Base = the addendum-W / X runs
(horizon 60), OFF = reused, as W / X. No code change (pin amend14). Disk: each finished cell's best-checkpoint copy is deleted right after the
cell (standing approval for best copies), list recorded.

**Rule (per dataset, paired by seed; T NUS .15, Flickr .10, COCO .18).** ADOPT-CANDIDATE for the aligned horizon if on every dataset: mean Δ val
mAP@R ≥ −.008, mean Δ deployed codon S4 ≥ 0, P1 + P2 + P3 3/3, and guards Δ unique ≥ −.05, Δ deployed slot-token cosine ≤ +.05, no axis R lower
than −T/2. Otherwise keep horizon 60. Reported: Δ mAP@R per seed, dead codes, axis-exclusive R, the per-epoch readings at e004 / e009 (/ e044),
the realised LR at the last epoch. Adoption would still be a user decision at the final rebuild (it changes the protocol's LR rule). n = 3,
descriptive, no test; the official test is not read.

## Addendum LR2 (2026-10-27, user decision "LR 후속실험 시험해보자", written before any cell): intermediate cosine LR horizon on NUS / Flickr

**Why.** Addendum LR1 (horizon N+1) raised val mAP@R on all nine cells (pooled Δ +.006 NUS / +.008 Flickr / +.011 COCO) but lowered deployed
codon S4 (−.064 NUS / −.085 Flickr) and axis R (NUS action −.273, Flickr scene −.157) → KEEP horizon 60. With horizon 10 the LR at e009 is
3.4 % of the maximum, with horizon 60 it is 94.6 %. LR2 asks whether a middle value keeps part of the retrieval gain without the
interpretability cost. COCO is left out: its horizon-60 LR at e044 is already 17 %, and LR1 failed there only on one axis guard (scene −.122
vs −.09).

**Arm (one change on the adopted recipe):** `--lr_schedule_horizon 20` (= 2(N+1); LR at e009 = 5.8e-4, 58 % of the maximum); everything else
identical to `cmds_v6f/td1_{nus,flickr}_V6fK64apG0PS_N9_s4x.cmd` (ε horizon 10). Tag V6fK64apG0PSL2_N9, seeds 42–44, 6 cells (3 queues of
NUS + Flickr). Base = the addendum-W runs (horizon 60), OFF = reused, as LR1. Commands `cmds_lr2/` (make_cmds_lr2.py; each differs from its base
command only in the tag and the horizon). Scoring post_vlr2.sh (= post_vlr.sh), reducer summarize_lr2.py (replayed on the LR1 arm before any
cell: it reproduces SUMMARY_LR_{NUS,FLICKR25K}.md exactly). Source pin amend15 (amend14 + the args.txt sign repair, which no trainer path
reads). Disk: each finished cell's best copy is deleted (pruned_best_checkpoints_20261027_lr2.txt); disk guard 15 GB.

**Rule (= LR1, per dataset, paired by seed; T NUS .15, Flickr .10).** ADOPT-CANDIDATE for horizon 20 on NUS / Flickr if on both datasets: mean
Δ val mAP@R ≥ −.008, mean Δ deployed codon S4 ≥ 0, P1 + P2 + P3 3/3, Δ unique ≥ −.05, Δ deployed slot-token cosine ≤ +.05, no axis Δ R lower
than −T/2. Otherwise keep horizon 60. Reported: per-seed Δ, dead codes, axis-exclusive R, the realised LR at e009, and a three-horizon table
(60 / 20 / 10, 3-seed means; descriptive, the LR1 cells are not re-run). One horizon value only, no further search on this rule. Adoption
would be a user decision at the final rebuild. n = 3, descriptive, no test; the official test is not read.

## Addendum DV (2026-10-28, user decisions "DV 실험 검토" → "예외적으로 항을 하나 늘리자" + "AB 때처럼 two-view 대비 기울기 비율로 사전 등록에서 정해보자", written after the step-0 measurement and before any cell): dense slot values on the v6 recipe — DV, DV-TV, AA2-DV

**Why.** (1) AA2 grounded the deployed plan (named object → named slot .44 → .62) but the deployed codon S4 stayed at the base; the residual
stream puts the image summary into every patch token, most of all into background patches (MODI 2026-10-26), so even a grounded slot pools
image-level content. The ClearCLIP-style dense half of the packed cache carries the patch's own content. (2) Dense keys + values were run twice
before the student router existed (S1v on the old base; K1dDV on S2c): unique +.05–.11, slot-token cosine up (.84), grounding of slot 1 down —
read as the trainable routing being pulled by the two-view term toward common content (router analysis 2026-10-22: two-view r ≈ 0 with the GT
maps), which local values may strengthen. (3) The per-slot t↔v contrastive is the term that could push a trainable plan toward the caption's
region when the values are local; on residual values its plan gradient is not grounding-directed (step 0, MODI 2026-10-28: r −.009 / +.028).

**Arms (MS-COCO N44, seeds 42–44; tags V6c1f… as below; no source change — the tree must match pin amend15 before the first cell and through
the post):**
- **DV** (V6c1fK64apG0PSDV) = base V6c1fK64apG0PS + `--routing_key_source packed_dense --patch_value_source dense` (keys = values = the
  dense half through the visual adapter; the global slot keeps the cached CLS-based global feature). Comparator: the base.
- **AA2-DV** (V6c1fK64apG0PSAe15DV) = AA2-015 (V6c1fK64apG0PSAe15) + `--patch_value_source dense` (routing unchanged = frozen CLIP space,
  ε .15 → .015; slot values, codewords and every loss input from the dense half through the visual adapter). Comparator: AA2-015 (its
  existing 3 seeds); the base is reported alongside.
- **DV-TV** (V6c1fK64apG0PSDVTV) = DV + `--lambda_text_preq_contrastive λ_TV --text_preq_contrastive_skip_global` (τ .07 default) — ONE
  EXTRA term (user decision: exception to the fixed term count). Comparator: DV. Runs after the DV cells.

**λ_TV rule (fixed now, value measured later):** λ_TV = 1/R rounded to one significant figure, R = mean over 10 batches of ‖∂(1 · t↔v)/∂θ‖
divided by the mean of ‖∂(λ_cib · two-view)/∂θ‖, θ = every trainable parameter of `visual_adapter` and `text_adapter`, measured on the
**DV N44 s42 final** checkpoint (the arm's own base, as AB used its own), 640 opt_train rows (10 × 64, generator seed 1234), caption-routed
paired-view forward, codebook EMA frozen; tool `stageRA/tv_step0.py` sha256 e6c6a314… on snapshot `ra_20261028` (list sha256 6902eb1f…),
`--rows train`. Residual-base reference (step 0): R 3.53 → λ .3. Recorded with the value, before the DV-TV cells: the same tool with
`--rows held --targets coco_targets_v6c1f.npz` on DV s42–44 — the t↔v plan-gradient r with the GT maps on dense values (prediction behind
DV-TV: primary → slot 1 and other → slot 2 > 0; reported, not a gate, since the user decided to run DV-TV).

**Gates:** tree = amend15 (sha256 check) before and after; disk ≥ 20 GB before launch (prune best copies of finished runs first); one
5-epoch smoke per new path before its cells — DV, AA2-DV, DV-TV — checking args.txt flags (`siglip_cos`, Gumbel off, 5 parts, the arm's
flags), finite losses, a non-empty e004 eval with no "skipped due to error", and for DV-TV a `train_loss_text_preq_contrastive` column > 0;
every cell under `timeout`.

**Readings and rule (= addenda AA / AB / AA2; paired by seed with the arm's comparator; T COCO .18):** ADOPT-CANDIDATE if mechanism, claim
and every guard hold. Mechanism: DV and DV-TV — mean Δ deployed top-1 of the plan (primary → slot 1, other → slot 2) > 0; AA2-DV — mean Δ
deployed slot-token cosine < 0 (the slots read local content). Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3. Guards: Δ val mAP@R
≥ −.008, Δ unique ≥ −.05, Δ deployed slot-token cosine ≤ +.05 (DV, DV-TV), no axis Δ R lower than −T/2. Reported: per-seed values and Δ,
Object Entry Rate and Mask Hit Ratio, caption-routed top-1, slots per patch, Code-to-Word AP, Train-Deploy Agreement, dead codes,
axis-exclusive R, the t↔v r on DV, and Slot CLIPScore as a plausibility reading only (definition and code pinned before the first cell; not a
decision item until its COCO validation passes). Adoption stays a user decision. n = 3, descriptive, no test; the official test is not read.

**Amendment DV-1 (2026-10-28 ~00:50 KST, written after batch 1 (DV cells) started and before any DV result is scored or read).** The text above
said Slot CLIPScore would be pinned "before the first cell"; the cells were launched while it was being built (to use idle GPUs), so this is a
deviation: its definition, code (sha256) and validation rule are pinned in the next paragraph before any DV run is scored or read. It stays a
reported plausibility reading, never a decision item for this addendum. Scorer feasibility (measured before this amendment, 200 held-out COCO
rows, no model involved): SigLIP 2 base-patch16-224 patch tokens through its own attention-pooling head applied to each token alone
(MaskCLIP-style) are grounded against the v6 captions (within-image AUC primary .84, other object .88, background vs scene caption .72); the
raw patch tokens are inverted (.36 / .43), as CLIP's are.

**Slot CLIPScore — definition and validation rule (pinned 2026-10-28 ~01:00 KST, before any run is scored with it).** Code
`stageRA/slot_clipscore.py` sha256 a13677ddb8b2573c…, scorer cache `stageRA/out_scs/scorer_coco_v6c1f.npz` sha256 66b757705a828a7f… (1,000 held-out COCO rows
with GT maps; scorer validity: within-image AUC primary .82, other object .87, scene vs background .72). Per slot m, plan weights w (deployment
mode D; caption routing T reported): region = normalise(Σ_p w_p z_p) on SigLIP 2 dense patch embeddings; gap = cos(region, own-axis caption) −
mean cos(region, the image's other three axis captions); Slot CLIPScore = (mean gap − mean gap of the area-matched random region) / (mean gap of
the GT region − mean gap of the random region), on rows with 0.01 ≤ GT coverage ≤ .80 (object: primary map, other object: other map, scene:
1 − fg); action: mean(gap − random gap) only. Sanity readings reported with every score: random router, shuffled captions (matched − shuffled),
text-only baseline. **Validation (COCO; decides whether the reading may ever enter a rule, never this addendum's verdict):** the N44 finals
of base, AA, AB, AA2-015, AA2-010 and D3 (seeds 42–44; 18 runs, deployed grounding spread .42–.63). PASS if (i) the scorer validity AUCs above
are ≥ .70 (met), (ii) on every run the oracle − random gap has a 95 % CI above 0 for object and other object, and (iii) across the 18 runs the
Spearman ρ between Slot CLIPScore (D) and the Object Entry Rate of the same plans is ≥ .5 for object and for other object. Scene and action:
reported only. A failed validation is reported as such; the definition is not tuned afterwards.

**DV-TV λ record (2026-10-28 01:2x KST, after the DV cells, before any DV-TV cell; no DV result read beyond these gradient readings).** Rule as
fixed above, on `td1_coco_V6c1fK64apG0PSDV_N44_s42` final, 640 opt_train rows (`stageRA/out_tv/dv_N44_s42_train.json`, sha256 d694beeba2900e07…, sum check
0.0): R = 4.51 → **λ_TV = 0.2** (ratio at .2: 0.90; residual-base reference was .3). t↔v plan-gradient r with the GT maps on dense values
(held-out rows, DV s42 / s43 / s44): primary → slot 1 −.004 / +.005 / −.008 (CIs include 0); other → slot 2 +.078 / +.072 / +.051 (CIs > 0);
foreground → slot 4 +.016 / +.032 / +.021 (wrong sign for the background slot). The stated prediction (primary → 1 and other → 2 > 0) holds for
the other object only. For reference on the same DV runs: text_hash r +.12 / +.13, Wasserstein +.19 / +.17, two-view +.00 / +.01. DV-TV
runs as decided (λ_TV 0.2, rule unchanged).

## Addendum TV (2026-10-28 ~09:50 KST, user decision "DV가 만든 손실(슬롯 유사도 +.067, 사물·장면 축 하락)을 떼어 내고 t↔v만의 효과를 보자", written after the addendum-DV results and before any TV cell): the per-slot t↔v term on the residual-value base

**Why.** In addendum DV, DV-TV (DV + t↔v) raised the deployed codon S4 by +.11 over DV on the axes the t↔v gradient pointed at (other object
+.20, action +.19), with the plan almost unchanged (deployed top-1 +.009), and failed only the retrieval guard (−.014). Against the base it
carried DV's own losses (slot cos +.064, primary axis −.43, scene −.18). This arm removes the dense keys and values and keeps the t↔v term, so
the effect of t↔v alone is read against the base. Step 0 on this base (MODI 2026-10-28): the t↔v plan gradient is not grounding-directed
(r primary → 1 −.009, other → 2 +.028), so no plan movement is predicted; the predicted effect is on the slot tokens and codes.

**Arm (MS-COCO N44, seeds 42–44; no source change — the tree must match pin amend15 before the first cell and through the post):**
- **TV** (V6c1fK64apG0PSTV) = base V6c1fK64apG0PS (cmds_c1f N44 commands) + `--lambda_text_preq_contrastive 0.3 --text_preq_contrastive_skip_global`
  (τ .07 default) — the same ONE extra term as DV-TV (user decision of 2026-10-28 carries over). Comparator: the base (its existing 3 seeds,
  scores in v6c1f_coco/). DV-TV and DV are reported alongside.
- **λ = 0.3** by the addendum-DV rule (λ = 1/R to one significant figure, R = adapter-parameter gradient norm of 1 × t↔v over λ_cib × two-view,
  measured on the arm's own base: the **base N44 s42 final**, 640 opt_train rows, `stageRA/tv_step0.py` sha256 e6c6a314… on snapshot
  ra_20261028): `stageRA/out_tv/coco_N44_s42_train.json` sha256 f5dce838…, R 3.53 → .3 (ratio at .3: 1.06; s43 / s44 also .3).

**Gates:** tree = amend15 (sha256 check) before and after; snapshot ra_20261028 matches the tree; disk ≥ 20 GB after the expected writes; one
5-epoch smoke (s42) before the cells checking args.txt (`siglip_cos`, Gumbel off, 5 parts, free_router anchors, routing_key_source
packed_residual, patch_value_source residual, routing_space adapted, λ 0.3, skip_global True, τ .07), finite train losses, a
`train_loss_text_preq_contrastive` column > 0 at every epoch, a non-empty e004 eval with no "skipped due to error", an epoch-4 checkpoint;
every cell under `timeout`.

**Rule (= addendum DV, paired by seed with the base; T COCO .18).** ADOPT-CANDIDATE if mechanism, claim and every guard hold.
- Mechanism (chosen for this arm's own mechanism, the code level, since step 0 predicts no plan movement): mean Δ Code-to-Word AP (codon,
  own slot, mean of the four axes) > 0. Deployed top-1 is reported, not a gate. (For reference: in DV-TV vs DV, Δ Code-to-Word AP +.009 and
  Δ top-1 +.009 — that verdict is unchanged under either endpoint.)
- Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3.
- Guards: Δ val mAP@R ≥ −.008; Δ unique ≥ −.05; Δ deployed slot-token cosine ≤ +.05; no axis Δ R lower than −T/2 (−.09).
- Reported (not gates): per-seed values; Object Entry Rate, Mask Hit Ratio, caption-routed top-1, slots per patch, Train-Deploy Agreement,
  plan agreement, dead codes, axis-exclusive R; TV − DV-TV (the dense-value contribution with t↔v present) and the per-axis comparison of
  TV − base with DV-TV − DV (is the t↔v effect the same on residual and dense values); Slot CLIPScore (deployment; plausibility reading only);
  epoch sensitivity (val mAP@R, codon S4, slot-token cosine at e4 … e44, base and DV-TV alongside). Adoption stays a user decision. n = 3,
  descriptive, no test; the official test is not read.
- Scorers, cache, captions, router tools and snapshot = addendum DV (post_vdvtv.sh / router_dvtv.sh / summarize_dv.py copied with the arm
  name changed; the reducer `summarize_tv.py` is replayed on the DV-TV arm before any TV run is scored and must reproduce its DV-TV numbers).

## Addenda SN and TC (2026-10-28 ~21:20 KST, user decisions "B1 진행" and "3-1. 중심화 한 text embedding을 기준으로 바꿔보자", written after the Stage R2 probe and before any SN / TC cell): two single changes to the per-slot two-view term (cibhash), each against the base

**Why.** Stage R2 (MODI 2026-10-28, `stageR2/`) found that the per-slot two-view term is NOT satisfied through the component the four local
slots share: in the caption-routed tokens the slot-specific residual alone identifies the image in .96–.99 of 64-image blocks, other images sit
at cos ≈ 0 and the two views at ≈ .93. The term therefore never opposes slot similarity: the same image's other slots (cos .51–.71) are not
among its candidates. And its per-pair temperature τ_ij = .3·(1 + .3·cos(raw axis captions)) spans only 1.08–1.12× (max/min) because raw CLIP
caption cosines sit at .6–.8; after subtracting the per-slot caption mean the same formula spans 1.28–1.49× (COCO held-out rows, mean
multiplier 1.19–1.25 → 1.00; the positive stays at 1.30).

**Arms (MS-COCO N44, seeds 42–44; base = V6c1fK64apG0PS cmds_c1f commands; one flag each, no new term):**
- **NEG** (V6c1fK64apG0PSNEG) = base + `--cibhash_slot_negatives local`: for each local slot m, every row (image i, either view) gets the
  other three local slot tokens of image i in both views (6 candidates) appended to its NT-Xent candidates at the static temperature .3; the
  positive (image i, slot m, other view) and the 126 same-slot candidates are unchanged; the global slot's term is unchanged. Precedent:
  same-image region negatives in DetCon (ICCV 2021) / SlotCon (NeurIPS 2022). Prediction from R2: same-image other-slot negatives weigh ≈ 5–6×
  an ordinary negative at τ .3 → a direct push against slot similarity.
- **TC** (V6c1fK64apG0PSTC) = base + `--cibhash_dynamic_tau_space centered`: the per-pair temperature reads raw caption features minus the
  per-slot whitening mean μ_m (the same opt_train-fit `text_whiten_v6c1f_perSlot_optTrain.npz`; no whitening), α .3 unchanged, global slot
  still static. Precedent: the base's own dynamic τ (v42/v120e); centring = the anisotropy fix of the caption space (v113). Expected: caption-
  similar images (within one axis) are repelled less → slot-m codes of caption-similar images agree more.

**Code (uncommitted, tree pinned as amend16 = amend15 file list + `tests/test_cibhash_slot_negatives_centered_tau.py`):** config flags,
`_loss_cibhash_visual_per_codebook(slot_negatives=…)`, the `centered` branch of the dynamic-τ source, model output `text_part_centered`
(detached raw − μ_m; None without per-slot whitening), startup validator checks. Tests 19 (hand-computed NT-Xent with the extra columns,
static vs dynamic τ, gradient reaches the other slots, only the cibhash term changes, centred features handed to the τ, validator refusals);
sandboxed mutant battery 9/9 killed (`mutants_sntc.json`); full suite suite18 must show 0 new failures with pytest's own exit code checked
(suite17 was stopped after the same-image correction below; its runner ignored pytest's exit code — fixed and proven on a killed/ok fixture).
Correction before any cell: the first implementation appended the other slots of EVERY image (2B·3 columns, mostly cos ≈ 0, which would have
roughly quadrupled the softmax denominator); restricted to the same image as described to the user.

**Gates:** suite18 pass; pin amend16 before and after; snapshot ra_20261028b matches the tree; G1 = the unchanged base command (stop after
epoch 1) reproduces `td1_coco_V6c1fK64apG0PS_N44_s42` on every train column of epochs 0–1 (default flags are inert); one 5-epoch smoke per arm
(s42): args (`siglip_cos`, Gumbel off, 5 parts / codebooks, free_router anchors, packed_residual keys, residual values, adapted routing space,
visual-token cibhash λ 1.5, dynamic τ on, per-slot whitening, and the arm's flag with the other flag at its default), finite train losses,
epoch-0 `train_loss_cibhash_ntxent` larger than the base's (NEG) / different from it by > 1e-3 (TC), non-empty e004 eval, no skipped mid-eval,
epoch-4 checkpoint; disk ≥ 28 GB before the cells; every cell under `timeout`.

**Rule (= addendum TV rule, paired by seed with the base; T COCO .18; scorers / cache / captions / Slot CLIPScore as addendum TV; router tools
on snapshot ra_20261028b).** ADOPT-CANDIDATE if mechanism, claim and every guard hold.
- Mechanism, chosen for each arm's own mechanism:
  - NEG: mean Δ caption-routed (T-mode, the tokens the term acts on) slot-token cosine of the model output < 0 (router_probe T,
    `slot_token_cos_model_out`).
  - TC: mean Δ Code-to-Word AP (codon, own slot, 4-axis mean) > 0.
- Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3 (vs the matched text-OFF S2cK64G0OFF N44).
- Guards: Δ val mAP@R ≥ −.008; Δ unique ≥ −.05; Δ deployed slot-token cosine ≤ +.05; no axis Δ R lower than −T/2 (−.09).
- Reported (not gates): per-seed values; deployed top-1, entries, slots per patch, Train-Deploy Agreement, plan agreement, Code-to-Word AP per
  axis, axis-exclusive R, Slot CLIPScore; for NEG also the deployed (D-mode) slot-token cosine and the R2 probe readings on its finals
  (residual top-1, same-image other-slot cos); epoch sensitivity (val mAP@R, codon S4, slot-token cosine at e4 … e44, base alongside).
- The reducer `summarize_sntc.py` (from summarize_tv.py, router prefixes extended, mechanism `tcos` added) is replayed on the TV arm before any
  SN / TC run is scored and must reproduce summary_tv_coco.json. n = 3, descriptive, no test; the official test is not read. Adoption stays a
  user decision; the two arms are read separately (no combined arm unless the user asks).

## Addendum PDT (2026-10-28 ~23:10 KST, user decision "(1-1)을 SN/TC 다음에 실행" and plan v3 §00.5, written after the SN / TC results and before any PDT code or cell): the OT plan detached in slot pooling, so it learns from the Wasserstein term alone

**Why.** On the base the teacher plan P receives gradient from two places: the slot pooling z_m = Σ_n P(n,m) V_n / Σ_n P(n,m)
(`model_siglip2.py`, the `torch.bmm(local_routing_matrix.transpose(1, 2), visual_tokens)` branch — every downstream loss reaches P there:
cibhash, the three text terms, VQ) and the Wasserstein term Σ P·cost (λ .05 on COCO). Measured directions (Step 0 for t↔v, MODI 2026-10-28;
router analysis 2026-10-22): the Wasserstein plan gradient points at the COCO object maps (r +.12 / +.13), the cibhash and t↔v plan gradients
do not (r ≈ 0), and t↔v reached through the pooling made the deployed plans blurrier (+.22 slots per patch). Other readers of the plan are off on
the base (λ_routing_text 0, λ_slot_diversity 0, route_global_text / slot_sequential_residual / per-cb attention pool off) and plan distillation
already detaches the teacher. Hypothesis H5d (plan v3): the pooling-path gradient blurs the plan; with it removed, the plan is shaped by the
grounded Wasserstein signal only.

**Arm (MS-COCO N44, seeds 42–44; base = V6c1fK64apG0PS cmds_c1f commands; one flag, no new term):**
- **PDT** (V6c1fK64apG0PSPDT) = base + `--routing_plan_detach_pool`: the pooling (numerator and denominator) reads `local_routing_matrix.detach()`;
  the router output, the top-p mask, the Wasserstein term (`ot_cost` inside the router), plan distillation and every reported plan are unchanged.
  Validator refuses the flag with the pooling variants it does not cover (slot_sequential_residual, per-cb attention pool, route_global_text,
  non-Sinkhorn routers). Caveat recorded in advance: on the base keys = values (the visual adapter output), so the downstream losses still move
  the plan indirectly through V; the text adapter loses only its pooling-path gradient.

**Code / tests / gates:** flag default off and byte-identical (G1: the unchanged base command reproduces `td1_coco_V6c1fK64apG0PS_N44_s42`
epochs 0–1 on every train column); tests in `tests/` through the real parser / model / loss: default path unchanged; with the flag, the
gradient of a pooled-token loss w.r.t. the plan's inputs (caption anchors, routing keys through the router only) is zero while the Wasserstein
gradient is non-zero and equal to the default path's Wasserstein gradient; forward values identical with and without the flag; validator
refusals; sandboxed mutant battery; full suite with pytest's own exit code checked (0 new failures vs the known list); one 5-epoch smoke (args:
the flag True + the invariants; finite losses; e004 eval; epoch-4 checkpoint; no skipped mid-eval). Pin amend17 (= amend16 list + the new test
file); snapshot ra_20261028c for the router tools.

**Rule (= addendum TV rule, paired by seed with the base; T COCO .18).** ADOPT-CANDIDATE if mechanism, claim and every guard hold.
- Mechanism: mean Δ caption-routed top-1 (GT maps: primary → slot 1, other → slot 2; `top1_T` of stageRA/top1_diag) > 0.
- Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3 (vs the matched text-OFF S2cK64G0OFF N44).
- Guards: Δ val mAP@R ≥ −.008; Δ unique ≥ −.05; Δ deployed slot-token cosine ≤ +.05; no axis Δ R lower than −T/2 (−.09).
- Reported (not gates): deployed top-1, Object Entry Rate, slots per patch (caption-routed and deployed), Train-Deploy Agreement, plan agreement,
  Code-to-Word AP, exclusive S4, Slot CLIPScore, the Wasserstein loss by epoch, epoch sensitivity (e4 … e44, base alongside). n = 3,
  descriptive, no test; the official test is not read. Adoption stays a user decision.

## Addendum SOT (2026-10-29 ~03:55 KST, user decision "sparse OT 에 대해서 조사하고 우리 연구에 잘 들어맞도록 하는 과정을 1-3과 B1 뒤에 진행하자" and plan v3 §00.6 step 4, written after the PDT result, the literature check and the training-free what-if, before any SOT model code or cell): the entropic plan + confidence-adaptive top-p mask replaced by a quadratically regularised unbalanced OT plan

**Why.** The base sparsifies the entropic UOT plan with a confidence-adaptive top-p mask (.6–.95), a heuristic without a clear precedent. The
OT literature has a principled sparse plan: quadratic (L2) regularisation of the transport plan (Blondel, Seguy & Rolet, AISTATS 2018; plan
P = [f + g − C]₊ / γ with exact zeros and an adaptive number of slots per patch; stageSOT/LITERATURE.md). Our version keeps the base's KL-relaxed
marginals on both sides (λ_a = λ_b = 1), i.e. min ⟨P, C⟩ + (γ/2)‖P‖² + λ_a KL(P1‖a) + λ_b KL(Pᵀ1‖b) (the KL form is our own derivation; checked
against a direct primal solve). Hypothesis H7 (plan v3): the same sparsification done by the OT problem itself is at least as good as top-p, and
the deployed (caption-free) plans get sparser, which is the blur of problem 1.

**Training-free evidence (before this addendum).** stageSOT what-if on the 9 base finals: at γ = 40 the caption-routed (teacher) plans have the
same sparsity as top-p on COCO (1.96 vs 2.00 slots per patch) with codeword agreement .95–.97; deployed plans get sharper (COCO slot cosine
.74 → .68 at γ 40). Deployment-only scoring (stageRA/SUMMARY_CWM_SCORE_Q.md; retrieval columns still running when this was written): Q40 vs the
student D, S4 +.031 / −.013 / +.022 (COCO / NUS / Flickr), deployed slots per patch −.37 / +.25 / −.28. γ for this arm is fixed by the teacher-
sparsity match (40), not by those deployment scores.

**Arm (MS-COCO N44, seeds 42–44; base = V6c1fK64apG0PS cmds_c1f commands; one conceptual change):**
- **SOT** (V6c1fK64apG0PSSOT) = base + `--routing_sparse_ot_gamma_per_eps 400 --no_routing_adaptive_topp`. The Sinkhorn router still computes the
  entropic UOT plan (ε schedule unchanged, 1 → .1 over horizon 45); that plan stays the published `routing_matrix_premask` (the student side of
  plan distillation, unchanged). The plan used downstream (`routing_matrix`: slot pooling, the Wasserstein term `ot_cost` = Σ P·cost, the
  teacher side of plan distillation, every deployment forward) becomes the quadratic UOT plan on the same kernel cost and marginals with
  γ = 400 · ε(epoch): γ 400 → 40, the same annealing shape as ε (γ/N ≈ 2ε, the gap below which a second slot survives). The top-p mask is
  removed because the OT problem now does the sparsification; the two flags are one change and the validator refuses the sparse-OT flag while the top-p mask is on (corrected ~04:00 before any code: the first wording also refused `--no_routing_adaptive_topp` alone, but that flag predates this arm and older commands may use it).
- Solver (`models/sparse_ot.py`, from stageSOT/qot_fast.py): exact loop-free row solve (sorted segments + Lambert W), damped Newton in the 4 slot
  potentials with a parallel backtracking line search, 20 iterations, float64 inside, no host synchronisation; gradient by one Newton step from
  the optimum (= implicit differentiation). Checked: plan = direct primal solve (scipy) to 3e-8, = stageSOT/qot.py to 1e-15 for γ 0.5–400,
  duality gap 4e-16, gradient = finite differences to 2e-9, 8 iterations reach 1e-16 at γ ≥ 10 (supported range γ ≥ 0.5; validator: γ at
  ε_final ≥ 1). The student and grounding router calls (premask only) do not run the solver.
- Expected cost: one extra solve per routing call (teacher view 1 and 2, deployment); timed in the smoke and reported.

**Code / tests / gates.** Flag default None and byte-identical (G1: the unchanged base command reproduces `td1_coco_V6c1fK64apG0PS_N44_s42`
epochs 0–1 on every train column). Tests in `tests/` through the real parser / model / router: default path unchanged; with the flag the router's
`routing_matrix` equals the solver's plan on the kernel cost (exact zeros present), `routing_matrix_premask` equals the default entropic plan,
`ot_cost` = Σ P·cost with the sparse P, the Wasserstein gradient reaches the caption anchors and the routing keys and matches finite differences
on a small router problem; the model passes γ = 400 × the current ε on the teacher and deployment calls and no γ on the student / grounding
calls; validator refusals (top-p on, other masks — topk, topp, ambiguity, perplexity, codebook choice —, specificity / centered-consensus /
cls-verified visual masks, λ_b None, non-Sinkhorn routers, γ at ε_final < 1, null centroid, hard routing). Sandboxed mutant battery; full suite
with pytest's exit code checked (0 new failures vs the known list); one 5-epoch smoke (args: both flags + the invariants; finite losses; e004
eval; epoch-4 checkpoint; no skipped mid-eval; seconds per epoch vs the base). New pin (amend18 = amend17 list + the new module and test file);
new snapshot for the router tools.

**Rule (= addendum TV rule, paired by seed with the base; T COCO .18).** ADOPT-CANDIDATE if mechanism, claim and every guard hold.
- Mechanism: mean Δ deployed slots per patch (router_probe mode D `k_mean`: slots with non-zero mass per patch, post-mask plan) < 0.
- Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3 (vs the matched text-OFF S2cK64G0OFF N44).
- Guards: Δ val mAP@R ≥ −.008; Δ unique ≥ −.05; Δ deployed slot-token cosine ≤ +.05; no axis Δ R lower than −T/2 (−.09).
- Reported (not gates): caption-routed slots per patch (should stay near the base by the γ choice), deployed and caption-routed top-1, Object
  Entry Rate, Train-Deploy Agreement, plan agreement, Code-to-Word AP, exclusive S4, Slot CLIPScore, Wasserstein loss by epoch, seconds per
  epoch, epoch sensitivity (e4 … e44, base alongside). n = 3, descriptive, no test; the official test is not read. Adoption stays a user decision.
- Not run here (recorded so it is not chosen after the fact): γ_final 10 (the deployment what-if's best S4), NUS / Flickr.

## Addendum PDQ (2026-10-29 ~13:05 KST, plan v4 §000 step 1, user approval of plan v4; written before any job): Plan Detach finals with Deploy-time Sparse OT (no training)

**Why.** Plan Detach (addendum PDT) gave the largest retrieval gain on the v6 base (COCO val mAP@R +.023, 3/3) and Train-Deploy Agreement +.14,
but Mean Slot Specificity only +.007. Deploy-time Sparse OT (Stage SOT step 3b) raised Mean Slot Specificity on the base finals without
retraining (COCO +.063 at γ 10) with retrieval unchanged. Question: do the two add up — does the deployment-only plan change still raise slot
specificity on the Plan Detach finals, whose deployed plans are already sharper (−.25 slots per patch)?

**What.** The three Plan Detach finals (`td1_coco_V6c1fK64apG0PSPDT_N44_s42-44`, epoch_ckpt/e044), scored by the unchanged post scorers
(offline_mideval, global_stratified, slot_structure, codon_word_decoding) through `stageRA/cwm_score.py` in modes D (no patch), Q10 and Q40
(deployed plan replaced by the quadratic UOT plan, stageSOT/qot.py, the run's KL marginals, no top-p). Same scorer arguments as
`run_qot_score.sh` for COCO. One process per GPU (the two-per-GPU lesson of step 3b). No source change, no training, official test not read.

**Positive control.** D through the wrapper must equal the existing Plan Detach scores (stageV6/vpdt_coco: codon S4, slot cosine,
Code-to-Word AP; logged e044 eval mAP@R and unique) within 1e-6; every Q scorer log must show the patch fired.

**Reading rule (descriptive, fixed now).** Primary = Q10 (the base what-if's best value; Q40 reported alongside, not chosen after the fact).
Seed-paired Δ = Q10 − D on the Plan Detach finals. "Adds on top" if mean Δ Mean Slot Specificity > 0 with the same sign on ≥ 2 of 3 seeds,
Δ val mAP@R ≥ −.008, Δ unique ≥ −.05, Δ deployed slot cosine ≤ +.05, and no axis Δ R below −.09 (the addendum-TV guards). Reported: the
same Δ on the base finals (step 3b) next to it; Plan Detach + Q10 vs the v6 base D (the combined deployment); exclusive S4; Code-to-Word AP;
slots per patch; per-seed values. Not computed: Slot CLIPScore (its scorer loads the model from a frozen snapshot, which the wrapper's patch does
not reach). n = 3, descriptive, no test. A positive reading makes "Plan Detach training + Sparse OT at deployment" a candidate; adoption stays a
user decision.

## Addendum WG (2026-10-29 ~13:30 KST, plan v4 §000 step 2, written before any measurement): Wasserstein gradient share, base vs Sparse OT (no training)

**Why.** In the Sparse OT arm the Wasserstein loss value was ~12× smaller early and ~1.3× smaller at the end than in the base, and Sparse OT
lost region grounding (Object Top-1 −.06) while gaining Mean Slot Specificity. If its gain comes from a weaker Wasserstein pull rather than
from the plan's shape, lowering the Wasserstein weight alone would reproduce it at 1× training time.

**What.** `stageWG/wgrad.py` (same loading / two-view forward as scripts/audit_loss_gradients.py; set_current_epoch so ε and γ follow the
schedule; the first 64 training rows; CPU) on the base and Sparse OT epoch checkpoints e004 and e044, seeds 42–44 (12 measurements). Reading:
share = ‖∇(λ_w · W)‖ / ‖∇ total loss‖, over all trainable parameters and over the routing-input adapters (text_adapter + visual_adapter);
also the cosine between ∇(λ_w W) and the rest of the gradient.

**Rule (fixed now).** "Large difference" = the 3-seed mean adapter share in Sparse OT is ≤ 0.5 × the base's at BOTH e004 and e044. Then a
Lower Wasserstein Weight arm (base + a smaller `--lambda_wasserstein`, value set in its own addendum from the measured ratio, COCO N44 × 3) is
pre-registered next; otherwise no such arm. One batch per checkpoint: descriptive, no test.

## Common to addenda PDN and PDS (2026-10-29 ~16:30 KST, user decisions of 2026-10-29, written before any PDN / PDS command, gate or cell)

**User decisions.** (1) Run plan v4 §000 steps 3 and 4. (2) Axis-guard rule (b): an axis guard FAILS if at least 2 of the 3 seeds have a
seed-paired ΔR (arm − comparator, deployed codon R of that axis) below −T/2 (COCO −.09, NUS −.075). This replaces the mean-based axis guard
from these addenda on; the 3-seed mean ΔR per axis is still reported. The other guards stay on the 3-seed mean of the seed-paired Δ.
(3) Asked, not yet answered: the role of the anchor recipe's val retrieval (B0, 3-seed means NUS .7255, COCO .6356; MODI 2026-10-07
Stage 1). Default used here (option proposed to the user): **reported only** in these addenda (Δ val mAP@R vs the anchor recipe, per dataset),
and used as a condition when the final setting is chosen, before the one-time official test read. If the user decides otherwise, these addenda
are amended before any result of the PDN / PDS cells is read, and the amendment says so.

## Addendum PDN (2026-10-29 ~16:30 KST, plan v4 §000 step 3): Plan Detach on NUS-WIDE N9

**Why.** Plan Detach (addendum PDT) gave the largest retrieval gain on COCO (val mAP@R +.023, 3/3) and Train-Deploy Agreement +.14, and
failed only the scene-axis guard. It has run on COCO only; the v6 base is .024 below the anchor recipe on NUS val retrieval, and NUS is a
main dataset (10-09 decision). Question: does the retrieval and Agreement gain repeat on NUS, and what happens to the axes there?

**Arm (NUS-WIDE N9, seeds 42–44; base = V6fK64apG0PS cmds_v6f commands; one flag, no new term, no source change):**
**PDN** (tag `V6fK64apG0PSPDT_N9`) = base + `--routing_plan_detach_pool`. Comparator: base V6fK64apG0PS N9 (scores in stageV6/v6f_nus), paired
by seed. Matched text-OFF for P1–P3: S2cK64G0OFF N9 (as in addenda W / Z).

**Gates (shared chain with PDS):** suite21 (full pytest, exit code checked, 0 new failures vs the known list); pin amend19 (= amend18 list + the
new test file); G1N: the unchanged NUS base command (s42, stop after epoch 1) reproduces `td1_nus_V6fK64apG0PS_N9_s42` epochs 0–1 on every
train column; G2N: a PDN 5-epoch smoke (args: the flag True + siglip_cos, Gumbel off, 5 slots, λ_w .15; finite losses; e004 eval; epoch-4
checkpoint; no skipped mid-eval).

**Rule (paired by seed with the base; T NUS .15).** ADOPT-CANDIDATE if mechanism, claim and every guard hold.
- Mechanism: mean Δ Train-Deploy Agreement (d4d6 `p_same_codeword_train_vs_deploy`, mean of the four local slots, final epoch) > 0. Chosen
  because it was Plan Detach's largest plan-side effect on COCO (+.14) and NUS has no GT object maps (the COCO top-1 endpoint is not measurable).
- Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3 (vs the matched OFF).
- Guards: mean Δ val mAP@R ≥ −.008; mean Δ unique ≥ −.05; mean Δ deployed slot-token cosine ≤ +.05; axis rule (b) at −.075.
- Reported (not gates): Δ vs the anchor recipe (.7255); per-seed tables; train → deploy slot cosine; plan agreement; e004 readings.
- Stated expectation (not a gate): retrieval rises as on COCO.
n = 3, descriptive, no test.

## Addendum PDS (2026-10-29 ~16:30 KST, plan v4 §000 step 4): Plan Detach + Selective Plan Distillation on MS-COCO N44

**Why.** Plan Detach (PDT: retrieval +.023, Agreement +.14, deployed slots per patch −.25; failed scene −.23) and Selective Plan Distillation
(D3, addendum Z-C: retrieval +.009, S4 +.069, unique +.03, slots per patch −.46; failed action −.134) blocked on different axes and act on
different places (PDT: the pooling gradient in the training forward; D3: the student's distillation loss only). Addendum PDQ showed Sparse OT
adds on top at deployment, so by plan v4 step 4 the training combination is PDT + D3, with Deploy-time Sparse OT scored on top (reported).
Selection rule unchanged and axis-agnostic: patch-level teacher–student KL summed over the four slots, keep 0.5 fixed in addendum Z (no tuning).

**Arm (MS-COCO N44, seeds 42–44; base = V6c1fK64apG0PS cmds_c1f commands; no source change):** **PDS** (tag `V6c1fK64apG0PSPDTS_N44`) = base +
`--routing_plan_detach_pool --plan_distill_select kl_lowest --plan_distill_keep 0.5`. Comparator: base V6c1fK64apG0PS N44, paired by seed.
Matched OFF: S2cK64G0OFF N44.

**Code / tests / gates:** no model/loss/trainer change. New test `tests/test_plan_detach_with_selective_distill.py` (real parser, validators,
model forward and loss): both validators accept the combination; forward values unchanged by the detach with the student router present; the
selective loss, kept fraction and student-plan gradient unchanged by the detach (selected patches only); pooled loss no longer reaches the caption
anchors while the Wasserstein term does. Sandboxed mutant battery `mutants_pds.json` 4/4 killed before this addendum (the forward-equality test is
an equality guard no disabling mutant can break, by design). G1: the unchanged COCO base command reproduces `td1_coco_V6c1fK64apG0PS_N44_s42`
epochs 0–1; G2: a PDS 5-epoch smoke (args: both flags + invariants, `plan_distill_kept_frac` logged; finite; e004 eval; epoch-4 checkpoint).

**Rule (= addendum SOT rule with axis rule (b); paired by seed with the base; T COCO .18).** ADOPT-CANDIDATE if mechanism, claim and every guard hold.
- Mechanism: mean Δ deployed slots per patch (router_probe mode D `k_mean`) < 0 (plan v4: both parts lowered it).
- Claim: mean Δ deployed codon S4 ≥ 0 and P1 + P2 + P3 3/3.
- Guards: mean Δ val mAP@R ≥ −.008; mean Δ unique ≥ −.05; mean Δ deployed slot-token cosine ≤ +.05; axis rule (b) at −.09.
- Reported (not gates): PDS − PDT and PDS − D3 per reading (seed-paired, existing finals); (PDS − base) next to (PDT − base) + (D3 − base);
  Δ vs the anchor recipe (.6356); caption-routed and deployed top-1, entries, Train-Deploy Agreement, Code-to-Word AP, exclusive S4, Slot
  CLIPScore, R2 probe; epoch sensitivity. Deploy-time Sparse OT on the three PDS finals through `stageRA/cwm_score.py` (modes D, Q10, Q40,
  as addendum PDQ; D control must reproduce the PDS scores and logged e044 mAP@R; the PDQ reading is applied descriptively to PDS + Q10).
n = 3, descriptive, no test. A positive reading makes PDS (optionally + Q10 at deployment) the step-4 candidate; adoption is the user's decision.

## Addendum PDF (2026-10-29 ~17:05 KST, plan v4 §000 step 3 "Flickr는 보고만", user instruction "비어있는 GPU에서 계획에 따른 다음 작업을 병렬적으로"; written before any PDF command, gate or cell): Plan Detach on Flickr25K N9, reported

**Arm (Flickr25K N9, seeds 42–44; base = V6fK64apG0PS cmds_v6f commands; one flag, no source change; tree = pin amend19):** **PDF** (tag
`V6fK64apG0PSPDT_N9`, dataset flickr) = base + `--routing_plan_detach_pool`. Comparator: base V6fK64apG0PS N9 (stageV6/v6f_flickr25k), paired by
seed; matched OFF S2condK64G0OFF N9. Gates: G1F (the unchanged Flickr base command, s42, stop after epoch 1, reproduces
`td1_flickr_V6fK64apG0PS_N9_s42` epochs 0–1 on every train column) and G2F (PDF 5-epoch smoke: flag True + invariants, λ_w .15, finite, e004
eval, epoch-4 checkpoint), then 3 cells on free GPUs.

**Reading (reported, not an adoption gate; plan v4: Flickr is reported only).** The addendum-PDN items are computed the same way (T Flickr .10,
so the axis rule (b) threshold is −.05): mechanism Δ Train-Deploy Agreement > 0; claim Δ S4 ≥ 0 and P1–P3; guards on the mean for mAP@R /
unique / slot cosine, axis rule (b). Δ vs the anchor recipe (Flickr B0 .7479) reported. n = 3, descriptive, no test.

## Addendum PDNQ (2026-10-29 ~17:05 KST, plan v4 §000 step 1 applied to the step-3 checkpoints; same instruction; written before any job): Deploy-time Sparse OT on the NUS Plan Detach finals, reported

**What.** After the PDN scoring finishes, the three PDN finals (`td1_nus_V6fK64apG0PSPDT_N9_s42-44`, epoch_ckpt/e009) are scored through
`stageRA/cwm_score.py` in modes D, Q10, Q40 with the NUS arguments of `run_qot_score.sh` (reference v6f cache, captions_axes_v6r1, axes v6c,
slot-2 field C_condition); one process per GPU, free GPUs only. Positive control: wrapper D equals the PDN scores (stageV6/vpdn_nus) and the
logged e009 eval mAP@R within 1e-6; the patch must fire in every Q log.

**Reading (reported; the addendum-PDQ items applied descriptively, Q10 primary).** Seed-paired Δ Q10 − D on the PDN finals: mean ΔS4 > 0 on
≥ 2/3 seeds, Δ mAP@R ≥ −.008, Δ unique ≥ −.05, Δ slot cosine ≤ +.05, axis rule (b) at −.075; next to the same Δ on the NUS base finals (step 3b,
cwm_*_nus) and PDN + Q10 − base D. Answers whether the deployment-only option of plan v4 step 4 also holds on NUS. n = 3, descriptive, no test.

## Addendum RF-NF (2026-10-29 ~17:38 KST, user decision "NUS와 Flicker25k 에 대해서 refit을 시작하자"; written before any refit command): scratch full-train refit of the v6 base on NUS-WIDE and Flickr25K

**What.** The final text-path setting for NUS-WIDE and Flickr25K is the v6 base (V6fK64apG0PS, N9): Plan Detach was not carried forward on NUS
(addendum PDN) and is reported only on Flickr (addendum PDF). Following the P0 protocol used for the anchor model's test results, each is refit
from scratch on the full training split at the selected N: the cmds_v6f N9 commands with exactly three changes — `--val_split_ratio 0.0`,
`--selection_mode refit`, `+ --final_epoch_eval` — and `--eval` removed, so the trainer constructs no official-test dataset during training
(P0 stage-2 guard) and runs no final extraction. Seeds 42–44, tags `td1_{nus,flickr}_V6fK64apG0PSRF_N9_s{42,43,44}`. Caches, captions,
whitening (fit on opt-train rows), every loss weight and the invariants (siglip_cos, Gumbel off, 5 slots) are unchanged. Two cells per GPU
(user decision 2026-10-29), never on a GPU running the sparse-OT solver.

**Gates.** One 1-epoch refit smoke per dataset (s42): args show the three changes and no `--eval`; the log prints the P0 stage-2 isolation line
and no final-extraction line; finite losses; final weights saved. Then the 6 cells.

**Afterwards (not now).** The official test is read once, on the user's decision, through `stageT/dense_test_codes.py --mode encode` (validated
2026-10-29: tokens bit-identical to the v6 cache on training rows; val mAP@R and unique reproduced exactly on NUS and COCO base finals) and the
trainer's `evaluate_retrieval` (dataset mAP@R cut-off, base distance); reported as the 3-seed mean ± SD next to the Phase 4 baseline matrix and
the anchor model's full T. That reading gets its own addendum before it is run.

## Addendum RF-NF, encode step (2026-10-29 ~18:05 KST, after the 6 refit cells finished rc 0; written before encoding)

The refit finals (epoch_ckpt/e009 of `td1_{nus,flickr}_V6fK64apG0PSRF_N9_s42-44`; args verified: val_split 0.0, refit, final_epoch_eval, no
--eval; logs show the P0 stage-2 isolation line and no extraction line; no eval_* values; finite losses) are encoded on the official query and
database splits with `stageT/dense_test_codes.py --mode encode` (all three seeds of a dataset in one pass). This step writes codes only
(extract_{query,db}.npz per run) and computes NO metric. Scoring (`stageT/score_test_codes.py`, refuses without the explicit go flag) is the
one-time official-test read and runs only on the user's decision, under its own addendum.

## User decisions (2026-10-29 ~19:30 KST; written before any of the runs below)

1. **COCO final setting for now = PDS** (Plan Detach + Selective Plan Distillation, `V6c1fK64apG0PSPDTS`, N44). It is refit now (addendum RF-C).
   Exploration of other COCO settings continues; a later setting that passes **every** item of its own pre-registered rule (mechanism, claim,
   guards, axis rule (b) on all four axes, and the anchor-recipe retrieval guard of item 2) replaces PDS and is then refit and encoded the same
   way. The COCO official test is read once, only after that exploration settles and on the user's decision; the refit codes are written now
   but not scored.
2. **Anchor-recipe retrieval guard, option (나):** from now on every experiment's rule includes "3-seed mean val mAP@R ≥ anchor recipe B0 − .008"
   (B0 3-seed val mAP@R: Flickr .7479 → ≥ .7399; NUS .7255 → ≥ .7175; COCO .6356 → ≥ .6276), in addition to the base-relative guard
   (Δ ≥ −.008). It applies to addenda written after this point; verdicts already recorded are not re-judged (for reference: PDS .6297 would pass,
   PDN .7106 would fail).
3. **NUS-WIDE official test is read** for the refit v6 base (addendum TEST-NUS), although its val retrieval (.7022) is .023 below the anchor
   recipe. The Flickr25K refit codes exist but are not scored (no decision yet).

## Addendum RF-C (2026-10-29 ~19:30 KST, decision 1 above; written before any refit command): scratch full-train refit of PDS on MS-COCO

**What.** The `cmds_pds` N44 commands (`td1_coco_V6c1fK64apG0PSPDTS_N44_s42-44`) with exactly the three refit changes of addendum RF-NF —
`--val_split_ratio 0.0`, `--selection_mode refit`, `+ --final_epoch_eval` — and `--eval` removed (P0 stage-2 isolation; no official-test dataset
and no final extraction). Tags `td1_coco_V6c1fK64apG0PSPDTSRF_N44_s{42,43,44}`. Everything else unchanged (dense cache v6c1f, captions, whitening
fit on opt-train rows, all loss weights, `--routing_plan_detach_pool --plan_distill_select kl_lowest --plan_distill_keep 0.5`, siglip_cos, Gumbel
off, 5 slots, horizon 45). Source pin amend19 re-checked first (no source change since PDS).

**Gates.** One 1-epoch refit smoke (s42): args show the three changes, no `--eval`, and the PDS flags; the log prints the P0 stage-2 isolation
line and no final-extraction line; finite losses; final weights saved. Then the 3 cells, at most two per GPU, never on a GPU running the
sparse-OT solver. Afterwards the finals (epoch_ckpt/e044) are encoded on the official query/DB splits with `stageT/dense_test_codes.py --mode
encode` — codes only, no metric.

## Addendum TEST-NUS (2026-10-29 ~19:30 KST, decision 3 above; written before scoring): one-time official-test read, NUS-WIDE, refit v6 base

**What is read.** The codes of `td1_nus_V6fK64apG0PSRF_N9_s{42,43,44}` (epoch_ckpt/e009) written by the RF-NF encode step
(`stageT/codes_refit_nf/nus`; query 2,100, DB 193,734 — the same split sizes as the anchor model's full T; 15 bases, values 0–3; no unlabelled row),
scored once by `stageT/score_test_codes.py --i_have_the_users_go`, which calls the repo's `evaluation_siglip2.evaluation` with the DNA constraint
projection on (GC .40–.60, homopolymer ≤ 3), the dataset cut-off R = 5000 (`resolve_map_at_r`), base distance and codebook size from args.txt.
The scorer was validated on 2026-10-29 by reproducing an existing evaluation exactly (positive control).

**Reported.** Per seed and 3-seed mean ± SD: BIO mAP@R (the paper metric), raw (pre-projection) mAP@R, BIO mAP, unique code ratio on the DB,
projection failures. Next to (i) the anchor model's full T on NUS-WIDE (BIO mAP@R .8220 ± .0040, raw .8281 ± .0053, seeds 42–43 only;
`artifacts/anchor_confirmation/refit_v9/full_t_ancT9/t_cells_evidence.json` on the r6 branch; not audit-recomputed) and (ii) the Phase 4
30-bit baseline matrix (`docs/baseline_p0_matrix_seeds42-43-44_author_fixed_30b.json`; best NUS baseline OH .8053 ± .0019). Differences are
descriptive: n = 3 vs 2 seeds, no test.

**Rules.** Read once. No re-run, no re-encoding and no change to the NUS setting because of this result; whatever it is, it is the text-path
NUS test result. Expectation stated before reading: the val gap to the anchor recipe (−.023) is a risk signal that the test value may sit below
the anchor model, but val and test are not interchangeable.

## Addendum PDSQ-R (2026-10-29 ~19:40 KST, user decision 1 of this evening; written while `qot_pds2` is still running and before any of its numbers were read — no summary exists yet): is "PDS training + Deploy-time Sparse OT (γ 10)" a replacement for PDS as the COCO final?

**What.** The setting PDS + Q10 (the three PDS finals, deployed plan replaced by the quadratic UOT plan at γ 10; no retraining) is judged against
the v6 base D (seed-paired, the existing base finals) with the addendum-PDS rule, item for item, plus the new retrieval guard (나):
- Mechanism: mean Δ deployed slots per patch < 0.
- Claim: mean Δ deployed codon S4 ≥ 0, and P1 + P2 + P3 3/3 (caption-routed checks; a deployment-only patch does not change them, so PDS's
  values carry over).
- Guards: mean Δ val mAP@R ≥ −.008; mean Δ unique ≥ −.05; mean Δ deployed slot-token cosine ≤ +.05; axis rule (b) at −.09 on all four axes
  (an axis fails if ≥ 2 of 3 seed-paired ΔR are below −.09).
- Retrieval guard (나): 3-seed mean val mAP@R of PDS + Q10 ≥ .6276 (anchor recipe .6356 − .008).
Source: the "PDS + Q10 − base D" column and per-seed rows of `stageRA/SUMMARY_CWM_PDS.md` (summarize_cwm_pds.py, unchanged), per-seed R from
the same scorer outputs. n = 3, descriptive, no test.

**If every item holds,** PDS + Q10 replaces PDS as the COCO final setting (decision 1). The refit PDS models are kept; their official codes are then
re-encoded with the same deployment patch, which is a new encode path and gets its own positive control (unpatched codes bit-identical to the
plain encode; patched val codes reproduce the cwm_score Q10 val mAP@R) and a one-cell smoke before use. **If any item fails,** PDS stays.

## User decisions (2026-10-29 ~21:10 KST; written before the runs below)
"1번 복원을 해야 해. 2. Flicker test를 읽고, COCO test를 읽자. 3. plan에 따라서 다음 작업을 … 바로 착수하자. 비어있는 GPU가 없도록."
(1) the 16 unreadable COCO DB images are restored (hard-link folder + 16 files from the identical remote copy; MODI entry); (2) the Flickr25K and
MS-COCO official tests are read once each (addenda TEST-FLICKR, TEST-COCO); (3) the plan's next work starts now on free GPUs.

## Addendum TEST-FLICKR (2026-10-29 ~21:10 KST; written before scoring): one-time official-test read, Flickr25K, refit v6 base

Same as addendum TEST-NUS, for `td1_flickr_V6fK64apG0PSRF_N9_s{42,43,44}` (epoch_ckpt/e009; `stageT/codes_refit_nf/flickr`, query 2,000 / DB 23,000,
15 bases, values checked), scored once by `stageT/score_test_codes.py --i_have_the_users_go` (R = 5000, DNA projection GC .40–.60, homopolymer ≤ 3).
Reported per seed and as the 3-seed mean ± SD: BIO mAP@R (paper metric), raw mAP@R, BIO mAP, unique on the DB, projection failures; next to the
anchor model's full T on Flickr25K (BIO mAP@R .8434 ± .0066, raw .8486 ± .0039, seeds 42–44; t_cells_evidence.json, not audit-recomputed) and the
Phase 4 baseline matrix (best Flickr baseline OH .8366 ± .0057). The Flickr setting is the one recorded in addendum RF-NF (v6 base, no deployment
change); it is read as is, once, with no change afterwards. Expectation before reading: Flickr val retrieval equals the anchor recipe (.000).
Descriptive, no test.

## Addendum PDSTC (2026-10-29 ~21:55 KST, user decision 3 of ~21:10 "plan에 따라 다음 작업 … 바로 착수"; written before any PDSTC command): Centered-Caption Temperature on top of PDS, MS-COCO N44, reported

**Why (plan v4 §000, "과거 시도 재점검").** Centered-Caption Temperature (TC, addendum TC: dynamic cibhash temperature from per-slot centred captions)
raised Slot Specificity (+.044, other-object axis +.28) and retrieval (+.007) on the base but failed its mechanism (Code-to-Word AP −.003) and
the scene axis (−.20). The plan keeps one run of it on top of the step-4 setting "if there is spare capacity". It touches the cibhash
temperature only; PDS touches the pooling gradient and the student's distillation loss.

**Status of the reading.** The COCO final setting is PDS + Deploy-time Sparse OT (addendum PDSQ-R) and its official test is read now (user
decision 2). This arm is therefore **reported only**; it does not replace the COCO final.

**Arm (seeds 42–44; no source change; pin amend19):** **PDSTC** (tag `V6c1fK64apG0PSPDTSTC_N44`) = the `cmds_pds` N44 commands +
`--cibhash_dynamic_tau_space centered` (diff checked: tag + that flag). Validators accept the combination (checked on the real parser).
Gate: one 5-epoch smoke (args: PDS flags + centered tau + invariants; finite losses; kept fraction in (0,1); e004 eval present; epoch-4 checkpoint).

**Reading (descriptive; addendum-PDS items + guard (나), seed-paired).** (i) PDSTC − PDS: mechanism Δ Code-to-Word AP > 0 (TC's own endpoint);
Δ codon S4, Δ mAP@R, Δ unique, Δ slot cosine, axis ΔR with rule (b) at −.09. (ii) PDSTC − v6 base: the addendum-PDS rule (mechanism Δ slots per
patch < 0; claim S4 ≥ 0 + P1–P3; guards; axis rule (b)) + mean val mAP@R ≥ .6276. Deploy-time Sparse OT (Q10) on the PDSTC finals afterwards,
reported. n = 3, descriptive, no test.

## Addendum TEST-COCO (2026-10-29 ~22:05 KST, user decision 2 of ~21:10; written before the COCO encode and scoring): one-time official-test read, MS-COCO, PDS refit + Deploy-time Sparse OT

**Setting (addendum PDSQ-R).** The refit PDS models `td1_coco_V6c1fK64apG0PSPDTSRF_N44_s{42,43,44}` (epoch_ckpt/e044; entry RF-C) with the deployed
plan replaced by the quadratic UOT plan at γ 10 (`stageRA/cwm_score.py --mode Q10`, unchanged since the PDSQ-R scoring).

**Encode path and its controls (pre-registered in PDSQ-R).** Codes are written by `cwm_score.py --mode Q10 -- stageT/dense_test_codes.py --mode
encode` (all three runs in one pass) after the restored COCO DB folder (MODI entry). Controls, all required before the full encode:
(a) `cwm_score.py --mode Q10 -- dense_test_codes.py --mode pc` on the PDS s42 final (val split): the tool's val mAP@R equals the PDSQ-R Q10 scoring
(.62766) within 1e-3 and unique (.505) within 2e-3; PC1 token checks pass; the patch fired; (b) wrapper mode D on 512 query + 512 DB images of the
refit s42: query codes bit-identical to the plain encode already written (`stageT/codes_refit_coco`); (c) mode Q10 on the same images: the patch
fired and the codes differ from D on at least one image.

**What is read and reported.** Query 5,000 / DB 107,218 (all images readable after the restore); `stageT/score_test_codes.py --i_have_the_users_go`
once (R = 5000, DNA projection GC .40–.60, homopolymer ≤ 3, base distance, codebook 64). Per seed and 3-seed mean ± SD: BIO mAP@R (paper metric),
raw mAP@R, BIO mAP, unique on the DB, projection failures; next to the anchor model's full T on MS-COCO (BIO mAP@R .8205 ± .0066, raw .8262 ± .0047,
seeds 42–44; t_cells_evidence.json, not audit-recomputed) and the Phase 4 baseline matrix (best COCO baselines CroVCA .8146 ± .0159, SDC
.8114 ± .0031). Read once, no change afterwards. Expectation before reading: val retrieval .6293 vs the anchor recipe .6356 (−.006), a small risk
signal only. Descriptive, no test.
- TEST-COCO execution note (~22:20 KST, before any full encode): the Q10 smoke showed the sparse-OT solve at ~11 s per 64-image batch (~16 h for
  three runs on one GPU). The solver has batch-coupled stopping, so the batch size stays 64 (as validated); instead the three runs are encoded in
  parallel, one process per GPU (one sparse-OT process per GPU), each with the same per-batch computation as control (b). Nothing else changes.
- TEST-COCO control note (22:13 KST): control (a) is judged by its values only. `dense_test_codes.py --mode pc` exits 1 by design under the patch
  (it compares with the unpatched logged values), so `cwm_score.py` re-raises before printing its "[cwm] … patched N" line; the first runner
  (`run_test_coco2.sh`) required that line and stopped before encoding (rc 1, no codes written). Values: tool val mAP@R .6276594058740552 =
  the PDSQ-R Q10 scoring exactly (unpatched logged .62919), unique .505 = exactly; (b) mode-D query codes equal the plain encode on 512 rows;
  (c) Q10 codes differ from D on 125/512 query and 135/512 DB images, patch fired 16 times. `run_test_coco3.sh` = run_test_coco2.sh without that
  one line; nothing else changes.

## User decisions (2026-10-29 night / approved 2026-10-30 ~14:45 KST; plan v5 §0000)
"구조와 전략을 더 탐색해보고 세 데이터셋에서 모든 조건을 개선시키는 접근방식으로 나중에 결정하자" and "통일 구조에서 재탐색" (loss weights).
The three datasets get ONE structure, chosen later by val only. Note: the COCO test of PDS + Deploy-time Sparse OT (addendum TEST-COCO) had
already been scored automatically at 2026-10-30 03:35, before this decision could be applied; its values were not opened and are sealed by
sha256 (`stageT/SEALED_COCO_TEST_20261030.txt`) until the unified structure is fixed on val.

## Addendum UA (2026-10-30 ~14:55 KST, plan v5 stage A; written before any stage-A job): a uniform deployment screen on existing checkpoints (no training)

**Candidates.** Training t ∈ {v6 base, v6 base + Selective Plan Distillation (D3: COCO `V6c1fK64apG0PSS_N44`, NUS / Flickr `V6fK64apG0PSS_N9`)}
× deployment m ∈ {D (as trained), Q10, Q20, Q40 (Deploy-time Sparse OT, quadratic UOT plan at γ)}, the same (t, m) on all three datasets; the
comparator is each dataset's v6 base D (excluded as a candidate). Existing scores are reused (base D, Q10, Q40 = Stage SOT step 3b,
`stageRA/cwm_{D,Q10,Q40}_{coco,nus,flickr25k}`); new: base Q20 and D3 × {D, Q10, Q20, Q40}, through the unchanged scorers and `cwm_score.py`,
one sparse-OT process per GPU. D3 D is the positive control: it must reproduce D3's existing scores and its logged eval mAP@R.

**Rule (per dataset, seed-paired vs base D, 3 seeds; T/2 = .09 COCO, .075 NUS, .05 Flickr; anchor-recipe B0 = .6356 / .7255 / .7479).**
A (t, m) passes a dataset iff: (i) mean Δ codon S4 > 0 with ≥ 2/3 seeds > 0; (ii) mean Δ val mAP@R ≥ 0 ("improve"); (iii) mean Δ unique ≥ −.05
and mean Δ deployed slot cosine ≤ +.05; (iv) axis rule (b): for each of the four axes fewer than 2 of 3 seeds have ΔR < −T/2; (v) guard (나):
mean val mAP@R ≥ B0 − .008; (vi) P1 on 3/3 seeds (deployed codon S4 CI lower bound > 0 and ≥ 3 axes R > 0) and P2 (Δ object Slot Specificity vs
matched OFF ≥ T) on 3/3 seeds. A (t, m) is a **uniform candidate** iff it passes all three datasets; among candidates, the one with the largest
minimum (over datasets) mean Δ S4 is preferred. Reported (not gates): Code-to-Word AP, exclusive S4, slots per patch, per-axis R. If no (t, m)
passes everywhere, the report names the failing items per dataset; stage B and C are planned from that. n = 3, descriptive, no test.


**Note (2026-10-30 evening, integrity).** An external review agent reports that a sub-agent printed some metric lines of the sealed COCO test result (stageT/out/test_coco_refit_pds_q10.json) during a recursive search; values were not passed to this line. sha256 re-checked unchanged (4952b7c9…). The result remains excluded from every selection; it is reported as 'sealed, partly exposed to a review agent'.

## Addendum CB (2026-10-30 evening, before any command; user decision "두 갈래를 동시에 실험"): cause separation for the external review's structural claims — flags only, no source change, MS-COCO N44

**Question.** Which of three suspected bottlenecks limits slot-wise meaning in the deployed codes: (S) all slots compete for each patch's mass in
one joint UOT problem; (G) the routing keys are the adapted residual patches, not grounded dense features; (P) the deployed code path (student
routing) never receives the text→code supervision. Comparator: the v6 base finals (`V6c1fK64apG0PS_N44`, mode D scores in `stageRA/cwm_D_coco`),
seed-paired, seeds 42-44. G = the existing AA2 finals (`V6c1fK64apG0PSAe15_N44`, scores in `stageV6/vaa2_coco`), no new cells.

| arm | tag | change (single delta unless noted) |
|---|---|---|
| S | V6c1fK64apG0PSLA2 | `--sinkhorn_lambda_a 0.2` (was 1.0): patch-side marginal relaxed, τ_a = λ_a/(λ_a+ε) goes .17 → .67 over the ε schedule (base .50 → .91) |
| SN | V6c1fK64apG0PSLA2NP | S + `--routing_adaptive_topp` removed (two changes: no per-patch top-p mask, so slots may share a patch freely); `--plan_distill_target premask` (identical to postmask when no mask exists; the validator refuses the inert spelling — first smoke refused at 21:26 before training) |
| SG | V6c1fK64apG0PSAe15LA02 | AA2 (Ae15) + `--sinkhorn_lambda_a 0.02` (AA2's ε schedule is the base's ÷ 10, so τ_a follows S exactly) |
| P | V6c1fK64apG0PSKN | `--text_code_kl_path notext` (text_code_kl on the caption-free, student-routed forward of the same view; no EMA write) |

**Procedure.** pin amend19 unchanged; one real 5-epoch smoke (s42) per arm (args contain the delta, finite losses, e004 eval present, no skipped
mid-eval, epoch-4 checkpoint), then 12 cells, at most two per GPU. Scoring on the e044 finals with the unchanged scorers (global_stratified --axes v6o,
slot_structure, d7c_router_mass, codon_word_decoding); retrieval / unique from each run's own log.csv at epoch 44 (as for the base's logged values).

**Primary endpoint (per axis, codon level, deployed codes): own lift** — the lift of the axis's own slot on pairs sharing an axis-m element
(`lift_own` in global_stratified), on all pairs and on axis-exclusive pairs; per arm the mean relative change vs the base, Δ_rel = own_arm / own_base − 1.
An axis is **kept** if mean Δ_rel (all pairs) ≥ −.05, **raised** if > +.05.
**Arm reading "promising"** iff all four axes kept AND mean Δ codon S4 ≥ 0 AND mean Δ val mAP@R ≥ −.008 AND mean Δ unique ≥ −.05.
Reported with every arm (not gates): S4, axis R (all / exclusive), other-slot lift, slot cosine, deployed slots per patch, Object Entry (d7c),
Code-to-Word AP, Train-Deploy Agreement, dead codewords, and the post-bio-projection readings when the post-bio scorer is available.
**Decision map (pre-stated).** S or SN promising → joint patch competition is a bottleneck → build the axis-wise shared-evidence readout.
SG promising and better than both S and G on the axes → grounded keys + sharing together. P promising → train the deployed path directly
(image-only code path). None promising → the cause lies outside these three (captions / evaluator / CLIP features); a problem-based direction
is chosen from the own-lift pattern. n = 3, descriptive, no test; the official test is not used.

## Addendum PB (2026-10-30 evening, before any command): interpretability readings on the bio-projected DNA (branch A)

The paper's codes are the bio-projected 15-base sequences, but every interpretability scorer so far read the pre-projection bases
(`base_indices_per_codebook`). A wrapper (`stageRA/postbio_score.py`) runs the unchanged scorers with the model output's bases replaced by the
DP-projected sequence (the same `batch_project_to_valid` and GC / homopolymer settings as the evaluator), on the v6 base finals of all three
datasets and on every CB arm. Reported: fraction of local slot codons changed by the projection, codon S4 / per-axis own lift and R pre vs post.
Positive control: the wrapper in pass-through mode reproduces the existing pre-projection scores exactly. Descriptive; no gate.

**Note (2026-10-30 21:3x, addendum CB).** The first SN smoke was refused by the validator before any training step: without a routing mask `--plan_distill_target postmask` is inert and refused. SN therefore also sets `--plan_distill_target premask`, which is the same plan when no mask exists. No other arm changed; the three other smokes were unaffected.

## Addendum TEST-OFF (2026-10-30 evening, before any command; user decision "두 갈래를 동시에 실험", branch A item "공식 test에 matched OFF 추가")

**What.** Full-train refit (same transform as RF-NF / RF-C) of the matched text-OFF models that serve as the P2 comparators of the v6 base:
COCO `S2cK64G0OFF_N44`, NUS `S2cK64G0OFF_N9`, Flickr `S2condK64G0OFF_N9`, seeds 42-44 (`cmds_refit_off/`, tags `...OFFRF...`); one
1-epoch refit smoke per dataset (args, isolation line, no final-extraction line, finite losses, final weights); official query / DB codes
through the validated plain encode path (`stageT/dense_test_codes.py --mode encode`, no sparse OT); scoring once with
`stageT/score_test_codes.py` (BIO mAP@R, the same function and settings as TEST-NUS / TEST-FLICKR).
**Read now:** NUS-WIDE and Flickr25K (their v6 base test results were read on 10-29; the OFF result is the "text ON vs matched OFF on the
official test" comparison for the paper). **Encoded only, not scored:** MS-COCO — its ON result is sealed until the COCO final is fixed on
validation, and the matched OFF of that final may differ; the COCO OFF codes are scored together with the COCO final.
Reported: per-seed and mean ± SD BIO mAP@R of OFF, the ON − OFF difference per dataset (paired by seed), next to the 10-29 ON values. One
read; nothing is selected from it. n = 3, descriptive, no test.

## Addendum PB decision (user, 2026-10-30 ~22:00: "이 수정을 채택하자") — the global-first projection is our model's DNA

From now on the bio-projected DNA of every text-path model is produced by the global-first projection (`stageRA/slot_aware_projection.py`: the
evaluator's constraints and minimum edit count; among minimum-edit solutions, edits go to the global slot first). Verified before adoption by
`stageRA/verify_slot_aware_projection.py` on 4,050 deployed codes and 20,000 random 15-mers: always valid, per-row edit count equal to the DP,
global-slot edits ≥ the DP's, and brute-force optimal on every 1–2-edit row (9,489 rows). Consequences, fixed before any new number is read:
(a) post-projection interpretability readings use it (the current-DP readings stay reported next to them); (b) our val BIO mAP@R uses it;
(c) official test: the NUS / Flickr ON codes (encoded 2026-10-29) and the TEST-OFF codes are scored once more through
`stageT/score_test_codes_gf.py` (the unchanged scorer with the projection swapped); the 10-29 values under the old projection stay in the record
and are reported next to the new ones; the raw (pre-projection) mAP@R must reproduce the 10-29 values exactly (control). COCO stays sealed.
(d) The 30-bit baselines were projected with the old DP; a like-for-like table needs the same rule applied to their codes, which are not
located yet — open item, reported as such.

## Addendum BP-REPROJ (2026-10-30 ~22:45, before any re-projected baseline number; user: "baseline들도 동일한 규칙으로 다시 projection하는 것을 원칙으로 하자")

The 30-bit baseline matrix (`/data/yschoi/gdna_p4baseline/result_baseline/p0_matrix_seeds42-43-44_author_fixed_30b_reseal20260917`, 9 methods ×
Flickr25K / NUS-WIDE / MS-COCO × seeds 42-44; CIFAR-10 excluded as in the paper scope) keeps each cell's raw official query / DB codes
(`*_dnaeval/extract_{query,db}.npz`) and the old-DP result (`bio_projection.json`: map_at_R_pre / map_at_R_post). Re-scoring is read-only on
those directories (outputs in `stageRA/baseline_reproj/`), CPU, with the same functions as the original `scripts/apply_bio_projection.py`
(`get_base`, `map_at_r` with stable database-order ties, R from its CUTOFF table, `project_batch_memoized` for the old DP) and the global-first
projection (`stageRA/slot_aware_projection.py` r1, first 3 bases treated as the "global" positions for every method, i.e. the identical
rule). Controls per cell (must hold exactly, |Δ| < 1e-12): raw mAP@R = recorded map_at_R_pre and old-DP mAP@R = recorded map_at_R_post; a
cell failing a control is reported and excluded. Reported: per method × dataset the 3-seed mean ± SD under the old DP (control) and the
global-first rule, and the difference; our text-path test values under both rules next to them. One pass; nothing is selected from it.
n = 3, descriptive, no test.

## Addendum CB2 (2026-10-30 ~23:45, after the CB summary, before any command; user decision 2026-10-30: "갈래 B의 결과에 따라 … 수행하자")

**CB result that triggers this (pre-registered reading of addendum CB, COCO N44, 3 seeds):** S and SN not promising (relaxing the patch marginal
alone lowers S4 −.073 / −.131); G (AA2) not promising (S4 −.001, unique −.050); **SG promising** (own lift primary / other / action / scene
+21 / +8 / +27 / −4.6 %, S4 +.033, val mAP@R +.026, unique −.007) and **P promising** (+22 / +50 / +20 / +0.3 %, S4 +.032, mAP +.017, unique
−.030). Decision map: SG → grounded keys + sharing together; P → train the deployed path directly.

**Arms (flags only, no source change, pin amend19):** SG and P on NUS-WIDE / Flickr25K N9 (`cmds_cb_nf`: V6fK64apG0PSAe15LA02, V6fK64apG0PSKN;
AA2 on these datasets = both epsilons × .15, λ_a .02), and the combination SGP = SG + `--text_code_kl_path notext` on all three datasets
(COCO V6c1fK64apG0PSAe15LA02KN N44, NUS / Flickr V6fK64apG0PSAe15LA02KN N9); seeds 42-44; one real 5-epoch smoke per new (arm, dataset).
**Rule (per dataset, seed-paired vs that dataset's v6 base finals, deployed codes, codon level):** the addendum-CB "promising" rule unchanged
(all four axes own lift mean Δ_rel ≥ −.05 on all pairs; mean ΔS4 ≥ 0; mean Δ val mAP@R ≥ −.008; mean Δ unique ≥ −.05). **Uniform candidate** =
an arm promising on all three datasets; if several, the one with the largest minimum (over datasets) mean ΔS4 on the adopted global-first DNA
(BIOG). Reported, not gates: guard (나) (mean val mAP@R ≥ anchor recipe − .008: COCO .6276, NUS .7175, Flickr .7399), S4 raw / BIOG, axis R,
exclusive-pair own lift, slot cosine, Code-to-Word AP, Train-Deploy Agreement; COCO router readings. n = 3, descriptive, no test.

## Addendum PB-DEC (2026-10-31 ~01:05, before any BIOG decoding number beyond the control cell; prompted by the supervision review, within the adopted global-first decision)

Codon-only decoding (`stagePD/codon_word_decoding.py`: dictionary fitted on opt_train rows, evaluated on train_all − opt_train, one slot's codon
as the only input) has so far read the RAW bases. It is re-run on the adopted global-first DNA through `stageRA/postbio_score.py --mode BIOG`
(outputs `stageRA/postbio/decoding_BIOG/`, RAW files untouched). Control done first: PASS mode on COCO base s42 reproduces the existing RAW
decoding exactly (codon and codeword blocks); BIOG fired on all 10,000 rows. Runs: v6 base finals, matched OFF finals (validation runs) and the CB /
CB2 arms, three datasets, seeds 42-44 (45 runs). Reported: per-slot codon AP (BIOG vs RAW), ON − OFF, with the decoder's coverage fields;
descriptive, no gate, no selection rule changed.

## Addendum PB-NEAR (2026-10-31 ~01:20, before any number; within the adopted global-first decision, prompted by the supervision review)

Exact-codon lift is a relative, two-directional association; it does not give the absolute reliability of inferring a shared element from a
codon, nor any evidence for "close" codons. `stageRA/codon_distance_sharing.py` runs the unchanged `precheck/global_stratified.py` on the
global-first DNA (same projection as postbio BIOG) and, at the codon-level lexical reading, adds per slot m and base-Hamming distance d ∈ {0,1,2,3}
between the two images' slot-m codons: pair count n_d, pairs sharing an axis-m element s_d, P(share | d) = s_d / n_d, lift_d = P(share | d) / P(share),
and P(d | share) vs P(d); also within the stratum where the global codewords differ (the existing global-shortcut control). Runs: v6 base and
matched OFF finals, three datasets, seeds 42-44. Reading, fixed now: "close codons carry meaning" is supported for an axis only if, for ON on
3/3 seeds, P(share | d) decreases monotonically from d = 0 to d = 2 AND lift_1 > 1 AND ON − OFF lift_1 > 0 (mean); otherwise only exact-match
association is claimed for that axis. Descriptive, n = 3, no test.

## Addendum LAM (2026-10-31 ~01:30, plan v5 stage B; user decisions 10-29 "손실 가중치는 통일 구조 위에서 다시 탐색" and 10-31 "구조·수정·손실함수 설계 수정은 계속 진행"; written before any command)

**Base.** The v6 base of each dataset (stage A found no uniform deployment change, so deployment = as trained), global-first DNA for every
post-projection reading. **Grid (the only change per cell):** the three text terms together, λ_xmodal_commit = λ_text_code_kl = λ_text_hash_ntxent = v ∈
{.05, .10}, and λ_wasserstein = w ∈ {.05, .15}; everything else (λ_cibhash, λ_codon_joint, top-p, ε, N, captions) stays as each dataset's base.
Current settings are grid points: COCO (v .10, w .05), NUS and Flickr (v .05, w .15). New cells = the other three grid points per dataset × seeds
42-44 = 27 cells (tags `…LT05W05`, `…LT05W15`, `…LT10W05`, `…LT10W15`). One real 5-epoch smoke per dataset first.
**Rule per dataset (seed-paired vs that dataset's base finals):** promising iff all four axes keep their own-slot lift (mean Δ_rel ≥ −.05, all pairs),
mean ΔS4 on the global-first DNA ≥ 0, mean Δ val mAP@R ≥ −.008 and mean Δ unique ≥ −.05. **Uniform λ set:** a grid point (v, w) that is, on every
dataset, either that dataset's own base point or promising there; among several, the one with the largest minimum (over datasets) mean ΔS4 on the
global-first DNA (a base point counts 0); ties keep the base points. Reported, not gates: guard (나), raw S4, axis R, exclusive-pair own lift, codon-only
decoding AP on the global-first DNA (vs base), slot cosine, Train-Deploy Agreement. n = 3, descriptive, no test; official test not used.

**Note (2026-10-31 ~01:40, addendum LAM, before any LAM number; supervision review).** (1) Implementation restored to the written tie rule:
`summarize_lam.py` picked the lexicographically larger grid label when the largest minimum ΔS4 was tied; it now keeps the base points on a tie
(`pick_uniform`; checked on hypothetical candidate lists only). (2) The LAM "promising" screen mixes RAW own lift / val mAP@R / unique with S4 on
the global-first DNA; a survivor is a screen pass, and only survivors get the same-output global-first evaluation (retrieval, diversity,
codon-only decoding, near-codon). No automatic grid extension: if no grid point qualifies, each dataset keeps its base weights.

**Timestamp correction (2026-10-31, written at 01:30 by the system clock).** The "~HH:MM" labels in the headers of addenda PB-DEC (~01:05), PB-NEAR (~01:20)
and LAM (~01:30) and in the LAM note (~01:40) were my estimates, not clock readings. Measured times: PB-DEC was written in the same command that
started tmux `dec_biog` (start 00:59:05); PB-NEAR was written before tmux `near_dist` (start 01:01:16); LAM before `make_cmds_lam.py` (mtime 01:19:03)
and tmux `vlam_chain` (start 01:20:40); the LAM note with the tie-rule fix at 01:28 (`summarize_lam.py` mtime 01:28:00), before any LAM cell finished.
The order "pre-registration before the corresponding command" holds in every case.

## Addendum GATE (2026-10-31, written before any number; user: "구조와 수정, 손실함수 설계 수정 등은 계속해서 진행"; training-free gates for the two candidate directions)

G4a (global codon contribution): val mAP@R / unique of the v6 base finals on the global-first DNA with the global codon removed from the distance
(bases 0-2 set to a constant after projection), vs the full BIOG value (stageRA/postbio/mideval). Reading fixed now: the cb0-head direction (#4)
is pursued only if removing the global codon changes BIOG mAP@R by less than +/- .003 on at least 2 of 3 datasets (it carries ~no retrieval
information) OR an offline re-assignment of its codeword->codon map (G4b, separate script) raises BIOG mAP@R by >= .003 on at least 2 datasets.
G3 (loss location): codeword vs RAW codon vs BIOG codon, decoding AP and own lift, from existing outputs only. Descriptive.

G7 / G4b (offline codeword -> codon map; training-free; written before any number). For each v6 base final, per slot the 64 codewords get codons
from a fixed table instead of the codon head: CURRENT = argmax of the head's own decode_codeword (control: must reproduce the BIOG scores exactly);
REPAIR = a bijection closest in base-Hamming to CURRENT (Hungarian), i.e. only colliding codewords move; GEOM = REPAIR followed by pair swaps that
raise sum_{k<l} w_k w_l (cos_kl - mean cos) (3 - H(codon_k, codon_l)) (similar codewords on near codons; w = codebook usage). Tables applied to all
five slots (G7) and to the global slot only (G4b); the adopted global-first projection follows. Scored on validation: BIOG val mAP@R and unique
(offline_mideval), BIOG codon-only decoding, BIOG own lift / S4 (global_stratified). Readings fixed now: the mapping direction (#7) is worth a
full-training or deploy-time adoption step only if REPAIR or GEOM on all slots raises mean BIOG decoding AP by >= .005 on at least 2 of 3 datasets
while BIOG val mAP@R falls by no more than .003 (mean); G4b supports the cb0 direction (#4) if GEOM-global raises BIOG val mAP@R by >= .003 on at
least 2 datasets. Descriptive, n = 3, no test.

**Note on GATE (2026-10-31, before any G4a / G7 / G4b number; supervision review).** (1) The G7/G4b tables use no validation data: REPAIR uses only
the head's own codeword -> codon map; GEOM uses the trained codebook vectors and the quantizer's training-usage buffer `cluster_size`. (2) G4a (the
global codon removed from the distance) diagnoses the global codon's contribution in the current output; it does not estimate the causal cost of
the G0 training decision. (3) Merging can also help exact-match sharing, so the G7 reading uses decoding, absolute / near-codon sharing and BIOG
retrieval together, not S4 alone. (4) A context probe beating the slot probe would rank the reader direction for this week only; it can reflect
co-occurrence and does not prove a readout bottleneck.

G1 (context-reader gate; training-free; written before any number; G4/G7 readings already known: neither #4 nor #7 passed). On each v6 base final,
deployed (caption-free) forwards give the pre-quantisation slot tokens z0 (global) .. z4 for opt_train rows and held-out rows (train_all − opt_train,
the decoder's split). Per local axis m, a ridge regression (alpha 10, standardised inputs, fitted on opt_train rows only) maps a feature set to the
axis's multi-hot over the decoder's train-selected vocabulary; held-out AP is the decoder's per-image AP (queries with >= 1 positive). Feature sets:
OWN = z_m; OTHERS = the other three local tokens + z0; CONTEXT = all five; CODEWORD = slot m's quantised token. Reading fixed now: the uniform context
reader is pursued this week only if, for the action axis, AP(CONTEXT) − max(AP(OWN), AP(OTHERS)) >= .02 on at least 2 of 3 datasets (information that
needs the slot and its context together); a CONTEXT gain explained by OTHERS alone is read as co-occurrence, not a readout gap. Other axes reported.
Descriptive, n = 3, no test.

G5 (quantiser-partition gate; training-free; written before any number, after G1/G3/G7). Same 64 states per slot, three partitions of the deployed
pre-quantisation slot tokens, each fitted on opt_train rows only: P0 = the trained codeword index (current); P1 = k-means(64) on the standardised token
(an offline visual partition); P2 = k-means(64) on the token's ridge-predicted axis-word scores (ridge alpha 10 fitted on opt_train tokens and captions;
held-out rows assigned to the nearest centre in the same predicted space — image-only at inference). Each partition is scored with the decoder's own
procedure (dictionary over the 64 cells on opt_train rows, held-out AP, min_support). Reading fixed now: a semantics-aligned quantiser is a candidate
direction only if mean-over-axes AP(P2) − AP(P0) >= .03 on at least 2 of 3 datasets; if AP(P1) and AP(P2) are both within .01 of AP(P0), the token ->
codeword loss is read as the cost of 64 states, not of the partition. Retrieval of such partitions is not measured here (a stated limitation).
Descriptive, n = 3, no test.

G6 (retrieval gate for the G5 partition; training-free; written before any number). On each v6 base final, per local slot: StandardScaler + ridge
(alpha 10) + k-means(64) on predicted axis-word scores, all fitted on opt_train rows (as G5). Deploy-time re-quantisation: each image's local slot cell
comes from its own slot token through that fitted map (image-only); cells get codons by MAJ (the most frequent current codon of the cell's opt_train
members; merges allowed) or by BIJ (a bijection: Hungarian from MAJ, then pair swaps on the cell-centre cosine as in G7 GEOM); the global slot is
unchanged; the adopted global-first projection follows. Scored on validation with offline_mideval (BIOG val mAP@R, unique), codon_word_decoding
(BIOG codon AP) and global_stratified (S4, own lift). Reading fixed now: a semantics-aligned quantiser is a viable direction only if one variant keeps
mean BIOG val mAP@R within −.008 of CURRENT on all three datasets AND raises mean BIOG codon decoding AP by >= .02 on at least 2 of 3 datasets.
Descriptive, n = 3, no test.

**Wording correction (2026-10-31, supervision review of GATE; no rerun).** (1) G5 and G6 fit ridge regressions and k-means on opt_train rows: they are
supervised offline partition diagnostics without retraining the network, not "training-free" in the strict sense. (2) In G7 the REPAIR table is the
bijection with the minimum total base-Hamming distance to the head's own map (Hungarian); it does not guarantee that only colliding codewords move.
The small column-index term added to the cost is constant over all permutations and has no effect. (3) G1 used linear probes on pooled tokens and G7 a
cosine-based arrangement; their negative readings do not exclude a non-linear reader or a learned codon head.

## Addendum P15B (2026-10-31, before any number; supervision decision_after_lam_evaluation item A, within the adopted global-first decision)

P1-P5 of addenda W / X re-read on the global-first DNA with their own definitions and thresholds (summarize_c1f.py / summarize_v6f.py): P1 codon S4 CI
lower bound > 0 and >= 3 axes R > 0 (3/3 seeds); P2 codon S_obj (mean R over the object axes) minus the matched OFF >= T (COCO .18, NUS .15, Flickr
.10; 3/3); P3 R(slot-2 axis) > 0 and > OFF (3/3); P4 label nMI of the slot-2 codon above OFF (COCO mean over 80 categories; NUS sky / clouds / sunset;
Flickr sky / clouds / sunset / night; per label 3/3); P5 the axis-permutation arm's slot x axis matrix: R[slot 4, primary] >= T and > R[slot 1,
primary] on 3/3 (FOLLOWS) and the slot-2 axis moves to slot 1. Final lengths: COCO N44, NUS N9, Flickr N9 for P1-P4; P5 uses the permutation arms
that exist (COCO N44, NUS N9, Flickr N4 only — no new arm is trained; the Flickr P5 reading is at N4, not the final length). Inputs: P1-P3 from the
existing BIOG global_stratified outputs (base: stageRA/postbio/BIOG/<ds>; OFF: stageRA/postbio/near/gstrat); P4 / P5 via postbio_score.py --mode BIOG
around the unchanged label_code_nmi.py / slot_axis_matrix.py. RAW readings are shown next to the BIOG ones; a BIOG failure is reported as such.
Descriptive, n = 3, no test.

## Addendum COMP (2026-10-31, before any number; supervision decision_after_lam_evaluation item B): one held-out composition test, primary_object x scene_type, on existing codes

Scope check first: the decoder's fit rows are the cache's opt_train_rows.npy; the script recomputes the trainer's own split (val_split.carve_val_indices,
ratio .1, seed 42) and records whether the two row sets are identical. Only if identical may "unseen in the model's training captions" be stated;
otherwise only "unseen in the decoder's fit rows". Absence in captions is not absence in images or in CLIP pre-training.
Definitions (fixed now): vocabulary = the decoder's train-only distinctive vocabulary (codon_word_decoding.distinctive_vocab on opt_train captions;
df >= 20 per word); an image's elements on an axis = vocabulary words in its axis caption (multi_hot); train co-occurrence n(p, s) = number of opt_train
images with primary word p and scene word s. Held-out image classes: U = has >= 1 primary and >= 1 scene element and every (p, s) of its element pairs
has n(p, s) = 0; S = every pair has n(p, s) >= 5; mixed images excluded (count reported). Decoder: the unchanged dictionary rule (build_dictionary,
alpha 1, min_support 10, prior fallback) fitted per run on opt_train codons of the global-first DNA; input = that slot's codon only. Per image: r_p = 1
if any true primary word is in the top-5 of the primary slot's ranking; r_s likewise for the scene slot; joint = r_p * r_s (for U images every recovered
pair is unseen by construction). Element-matched comparison (main, controls element frequency): for each element e with >= 3 U images and >= 3 S images
containing it, the rate at which e itself is in the top-5 of its slot, U minus S, averaged over such elements, per axis. Support for a dataset reading:
>= 30 U images and >= 10 qualifying elements per axis, else "inconclusive" (no threshold lowered). ON = v6 base finals; OFF = matched OFF finals; same
images; per seed; image-level paired bootstrap (1000, seed 1234) for ON − OFF joint recovery on U images.
Reading fixed now (observational, validation reused many times): composition is supported on a dataset iff, for ON, the element-matched U − S rate is
>= −.05 on both axes (mean over seeds) AND ON − OFF joint recovery on U images is > 0 on 3/3 seeds. Reported: U / S / mixed counts, element frequency
profiles of U and S, per-axis AP on U and S. Descriptive, n = 3, no test.

**Wording correction (2026-10-31, supervision review of P15B; no rerun).** In addendum P15B "final lengths" means the final training checkpoints
(--stop_after_epoch 44 / 9 / 9; 0-indexed, i.e. 45 / 10 / 10 epochs; checked in log.csv), not a DNA length (all codes are 5 x 3 = 15 nt). The Flickr P5 reading comes from the N4 permutation arm only and is not
a permutation control for the final N9 checkpoint; no new arm is trained for it.

**Source pin amend20 (2026-10-31, pin file written 04:00:30 KST, after the full suite).** amend20 = amend19 list + tests/test_bio_projection_global_first.py (192 entries,
stageV6/SOURCE_DIGESTS_amend20.txt). It differs from amend19 only in the four evaluator files of the projection-policy patch (fixed version, applied
03:47:51) and the new test. Suite: 43 failed (the known pre-patch list, 0 new), 1875 passed, 55 skipped. Any later cell that uses the evaluator's
policy option runs under amend20; cells already scored stay under their own pins.

## Addendum LAMD (2026-10-31, written before any command of this addendum; user decision 2026-10-31: "공통 모델 = 아키텍처·학습 방법·손실 ON/OFF 통일; 손실 가중치·tau/p·레이어 수·Qwen prompt 등 하이퍼파라미터는 데이터셋별; 각 데이터셋별로 최고의 손실 가중치 조합을 찾는다"; retrieval floor = best 30-bit baseline + .01 on the official test)

**Context (already recorded, official test, global-first rule for every method).** v6 base vs the best baseline (OH): NUS +.0016, Flickr +.0059 — both
below the user's floor (+.01); MS-COCO unknown (our COCO test is sealed). Therefore the per-dataset selection is retrieval-first; interpretability may not fall.
**Arms (one change each vs that dataset's v6 base; seeds 42-44; everything else unchanged):** CBH λ_cibhash_ntxent x1.5 (COCO 2.25, NUS 2.25, Flickr 1.5);
CBL x2/3 (1.0, 1.0, 0.67); THH λ_text_hash_ntxent x2 (.2, .1, .1); TMH λ_xmodal_commit and λ_text_code_kl x2 (.2, .1, .1; text_hash unchanged).
4 x 3 datasets x 3 seeds = 36 cells, tags `…L{CBH,CBL,THH,TMH}`; one real 5-epoch smoke per dataset first; pin amend20; disk >= 20 GB free.
**Candidates per dataset:** base, the three LAM points (their numbers were already seen; this selection rule was written after seeing them — disclosed),
and the four LAMD arms. **Eligible** = the LAM screen unchanged (all four axes own-lift mean Δ_rel >= -.05; mean ΔS4 on the global-first DNA >= 0;
mean Δ val mAP@R (log) >= -.008; mean Δ unique >= -.05). **Selection:** every candidate (base included) is scored the same way for val mAP@R on the
global-first DNA (stageRA/postbio_score.py --mode BIOG around stagePD/offline_mideval.py, final checkpoint); among eligible ∪ {base} the highest mean
BIOG val mAP@R; the tie set = that candidate and every eligible candidate within .003 of it; within the tie set the largest mean ΔS4 (BIOG; base = 0).
**Reported, not gates:** the val gain the floor would need if the test margin transferred (NUS +.0084, Flickr +.0041; val/test shifts are not
transferable), codon-only decoding AP, slot cosine, Agreement, per-axis own lift. A second stage that combines single changes is not automatic.
n = 3, descriptive, no test; the official test is not read.

## Addendum G6b (2026-10-31, offline, no network retraining; written before any command): which part of G6 costs retrieval

G6 kept the deployed router fixed (requant.py wraps forward after routing: slot tokens unchanged), so routing cannot explain differences between
CURRENT and the re-quantised variants. G6b separates the partition from the re-quantisation / codon-inheritance procedure. Tool `stageRA/requant2.py`
(= requant.py + a feature-space option; requant.py untouched): partition space `word` (G6; control: the refit must reproduce the G6 MAJ and BIJ tables
exactly), `vis` (k-means on the standardised slot token, i.e. a visual partition close to the trained codebook), `hyb` (concatenation of the
standardised token and the standardised predicted word scores, each block divided by sqrt(its width): equal weight). Codon tables MAJ / BIJ as in G6.
v6 base finals, 3 datasets x seeds 42-44, global-first projection; scorers offline_mideval (val mAP@R), codon_word_decoding, global_stratified.
**Readings.** (a) vis+MAJ val mAP@R >= CURRENT - .008 on 3/3 → the re-quantisation procedure is benign and G6's loss is attributed to the word-score
partition; otherwise the procedure explains part of it. (b) hyb is a viable region iff, with MAJ or BIJ, Δ val mAP@R >= -.008 and Δ mean decoding AP
>= +.02 on >= 2 of 3 datasets; that would justify proposing a trained semantic-hybrid codebook (user decision), not start one. n = 3, descriptive, no test.

**Note to addendum G6b (2026-10-31 20:55:24 KST, before any G6b number was read; supervision review policy_amendment_lamd_g6b_20261031.txt).** Readings narrowed:
(1) every variant is a joint intervention (partition + codon assignment + global-first projection on frozen tokens); "vis" is a standardised-token
k-means, not the learned VQ, so a vis pass does not prove the procedure harmless or the word partition the sole cause, and a vis fail does not prove the
procedure is the cause — each result is reported as that combined intervention. (2) MAJ is the more direct partition comparison; BIJ also changes the
codon geometry per space. (3) hyb changes two things (adds the visual block and standardises the word block); a pass speaks only for this fixed design.
(4) "global unchanged" holds before the projection only. (5) Units: per dataset the mean over seeds 42-44; "3/3" in reading (a) = all three datasets;
the 2-of-3-datasets threshold in (b) is only a criterion for proposing a design, not adoption of a common final model nor evidence that weak axes are
protected. (6) No mixing-ratio grid or training starts automatically after G6b. LAMD: no arm sets a weight to 0 (no loss is switched off).

**Control deviation, addendum G6b (2026-10-31 21:22:12 KST, before any G6b vis / hyb number was read).** The written control ("refit must reproduce the G6 MAJ
and BIJ tables exactly", checked as tables AND k-means centres bit-identical) FAILED as written: centres differ by <= 3.4e-7 (6 threads) and <= 2.4e-7
even at G6's own 12 threads, while scaler and ridge are bit-identical (same slot tokens), iteration counts are equal and the MAJ / BIJ tables are 100 %
identical on every slot of all three datasets. Cause: run-to-run order of sklearn's multi-threaded k-means centre reduction (not a code difference).
Downstream check run instead (requant2 word fit, MAJ, offline_mideval, seed 42): val mAP@R and unique are identical to G6 on all three datasets
(|Δ| = 0.0). I treat the control as passed by tables + downstream identity and report the failed written form; vis / hyb fits are single runs of a
procedure that is reproducible only to ~1e-7 in its centres.

**Note to addendum LAMD (2026-10-31 21:24:49 KST, before any LAMD cell finished; supervision review_lamd_scoring_20261031.txt).** (1) Exact ΔS4 tie inside the
tie set: the base wins, else the first candidate in table order (already in summarize_lamd.py's header at 20:58, before any result). (2) Every required
raw input of the base and of every candidate, per seed (four axes' own lift, S4 on the global-first DNA, log val mAP@R, unique, BIOG val mAP@R), must be
present and finite; one missing / NaN / Inf value leaves that dataset INCOMPLETE with no choice (no candidate is dropped silently). Rules and thresholds
unchanged.

## Addendum G6c + HQT (2026-11-01 16:50:54 KST, before any command of this addendum; supervision directions_20261101.txt relaying the user's 11-01 instruction to analyse the three directions and order the next work: HQ / G6c main path, short NUS diagnosis in parallel, deploy-time hyb_MAJ not re-run)

**HQ metric (design r1.1, fixed here for G6c and HQ).** Local slots m = 1..4; global slot untouched. d_m(z, k) = ||u(z) - u(c_k)||^2 / D + alpha^2 ||w(z) - w(c_k)||^2 / V_m.
u = per-dimension standardisation with mean and population std over the slot's ACTIVE codewords; w = per-dimension standardisation (same rule) of
s(x)_v = cos(x, a_v); std floor max(std, .01 x median std, 1e-6); statistics recomputed from the current codewords at every assignment. Anchors a_v =
model._local_raw_to_anchor_tokens (per-slot whitening -> per-slot adapter, the caption pipeline) applied to the frozen CLIP ViT-B/16 text feature of
each vocabulary word encoded bare, exactly as caption phrases are encoded (no template), no gradient. Vocabulary = codon_word_decoding.distinctive_vocab
on opt_train captions (decoder's rule). alpha = 0 (HQ0) skips the word block. Active codewords: 0 -> error; 1 -> the slot falls back to euclidean
assignment (counted). Non-finite statistics or distances -> error.
**G6c (offline, v6 base finals, 3 datasets x seeds 42-44, frozen tokens = the quantizer's actual input captured by a hook).** Fit on opt_train rows only:
starting from the trained codewords, a fixed 10-iteration heuristic (assign under the metric with statistics from the current centres; centre = mean of
assigned tokens; an empty cell keeps its centre); final assignment with the last centres and their statistics. Deployment: a patched quantizer forward
assigns every local token with the same metric to the fitted centres and returns them as the quantized tokens, so the model's own codon heads produce
the codons; then the adopted global-first projection (postbio BIOG). Variants HQ (alpha 1) and HQ0 (alpha 0). Control: the same wrapper without the
quantizer patch (CURRENT) must reproduce the existing base BIOG val mAP@R exactly on seed 42 of each dataset.
**G6c gate (fixed):** pass iff on the same >= 2 of 3 datasets (per-dataset means over seeds 42-44): HQ Δ BIOG val mAP@R >= -.008, HQ Δ mean BIOG decoding
AP >= +.02, and HQ - HQ0 mean decoding AP >= +.01. Missing / non-finite inputs -> no reading. Reported, not gates: per-axis own lift, S4, unique, codewords
per codon (learned-head merging), fallback counts. Fail -> the HQ r1.1 path ends (no new loss, alpha grid, MAJ / BIJ or cutoff change).
**HQT (only if G6c passes; no further approval).** HQ and HQ0 implemented as flags (default off, bit-identical), 2 arms x 3 datasets x 3 seeds on each
dataset's v6 base recipe (COCO T10W15 kept separate); seed 42 of every dataset x arm first; seed 42 final BIOG val mAP@R < base - .03 -> seeds 43-44 of that
arm are not run (cost stop, reported as such). Judgement on the same global-first DNA, seed-paired vs the v6 base finals, separately from the RAW screen:
every axis own-lift mean relative change >= -.05, ΔS4 >= 0, Δ unique >= -.05, Δ val mAP@R >= -.008 (all on BIOG); mechanism (separate): mean decoding
AP >= +.02 and HQ - HQ0 >= +.01 on >= 2 datasets. Reported: per-axis decoding, exact / near-codon sharing, retrieval, validity, merging. A pass is not
final-model adoption. n = 3, descriptive, no test; the official test is not read.

**NUS retrieval diagnosis (2026-11-01 16:56 KST, before the supplementary evaluation; supervision directions_20261101.txt item 3; descriptive, no gate).**
Records first: B0 (approved anchor recipe, N4, K128) and the v6 base (K64) share the validation images (val rows of both caches are the same 1,050 images;
val_split_ratio .1, seed 42) and mid-eval rule; the trainer logs give RAW val mAP@R B0 N4 .7225 / .7292 / .7247, v6 e004 .7113 / .7214 / .7157, v6 e009
.7010 / .7056 / .7000. Supplement (only what is missing, once, existing checkpoints, no training): offline_mideval with the current code in PASS (RAW)
and BIOG modes on B0 N4, v6 e004 and v6 e009 (seeds 42-44; v6 e009 BIOG already exists), through the G6c --current wrapper to also record codewords per
codon. 15 jobs, estimated 30-40 min CPU. Output: one comparison table (bits, split, relevance, seeds, checkpoint, RAW / BIOG, projection, recipe changes),
the observed loss location, and at most one bottleneck or "not distinguishable". No N4 stop, gate restore or old arm is started from this.

**Collision decomposition (2026-11-01 17:03 KST, before any number; supervision collision_review_20261101.txt; descriptive, no gate).** On the
image-only validation DB (opt_train rows; COCO 9,000 / NUS 9,450 / Flickr 4,500; same split and dataset call as offline_mideval) count U_K (5-codeword
tuples), U_R (RAW 15-base DNA), U_B (global-first DNA, slot_aware_projection.batch_global_first, the function postbio BIOG uses);
N - U_B = (N - U_K) + (U_K - U_R) + (U_R - U_B). Per stage: U / N, pair_collision = sum n_c (n_c - 1) / (N (N - 1)), singleton image fraction, largest
bucket, collision rate among pairs sharing no dataset label (labels evaluation only; a no-label image is unrelated to everything). Per local slot: hard
codewords used, RAW codons used, codewords per codon. Control: U_B / N must equal the existing BIOG offline_mideval unique of the same checkpoint. Runs:
the 9 v6 base finals + COCO T10W15 x 3 now; G6c HQ / HQ0 fits afterwards as post-processing of completed outputs. Baseline comparison: no validation-DB
comparator exists for the 30-bit baselines (trained on the full training set, evaluated on the official database) -> not measured. Budget 90 min CPU.

**EMA codebook diagnosis (2026-11-01 17:19 KST, user request "codebook EMA 학습 방식이 적합하지 않을 수 있다는 것을 더 자세하게 분석"; before any number;
descriptive, no gate; no training).** Source facts: EMA decay .99 (batch 64), revival every 50 steps below .01 x max usage; the EMA is written only by
the caption-routed training forwards on augmented views (aug0 / aug1); the caption-free (student-routed) training forwards set _ema_skip_once
(train_siglip2.py:1881, :1905); deployment = student routing on the plain view. Tool stageRA/ema_diag.py on the 9 v6 base finals, opt_train rows,
quantizer EMA frozen, out["quantizer_input"] of three paths: Ta = train mode + captions + aug0 view (what the EMA was fitted to), Tp = train mode +
captions + plain view, D = eval, no captions, plain view (deployment). Per local slot: relative quantisation error ||z - c(z)||^2 / mean ||z - mean z||^2,
codeword agreement Ta-D and Tp-D, centre offset ||mean of a path's tokens assigned to k - c_k|| / within-cell RMS spread (usage-weighted).
Recentring (one step, euclidean assignment kept, local slots, empty cell keeps c_k), fitted on a random half A of opt_train (seed 0):
RC-Ta (centres = mean Ta tokens) and RC-D (centres = mean D tokens); global-first DNA val mAP@R with queries = the held-out val images and
DB = half B (non-transductive) and DB = half A (transductive), CURRENT on the same DBs; control: CURRENT with DB = all opt_train reproduces the
existing BIOG offline_mideval. Readings (descriptive): EMA tracks its own input if the Ta offset is small and RC-Ta ≈ CURRENT (|Δ| <= .003); a
train / deploy distribution mismatch is indicated if the D offset and error exceed Ta's and RC-D on half B beats CURRENT on half B on >= 2 datasets.

**Deviation, EMA codebook diagnosis (2026-11-01 17:41:58 KST, after the first run; disclosed).** The pre-registered "centre offset / within-cell RMS spread
(usage-weighted)" is undefined for cells holding a single token (spread 0): on the deployment path (some cells hold 0-1 tokens) it produced values
of 10^3-10^4, while the training-path values were finite. Replaced by: usage-weighted mean ||mean of the path's tokens in cell k - c_k|| divided by the
slot's pooled within-cell RMS spread (sqrt of sum ||z - cell mean||^2 / N), plus the count of cells with < 2 tokens. Only this column changes; the
retrieval and agreement readings are recomputed by the same code and must reproduce the first run exactly.

## Addendum RCD (2026-11-01 18:07:46 KST, before any RC-D full-evaluation number; supervision decision_ab_ema_rcd_20261101.txt, within the user-delegated supervision scope; this evaluation was chosen AFTER seeing the half-DB EMA-diagnosis results, disclosed)

**RC-D (fixed rule).** For each checkpoint: all opt_train images through the deployment path (eval, plain view, no captions; EMA writes and revival off);
each local-slot token assigned ONCE to the original codebook by euclidean distance; each local centre replaced ONCE by the mean of its tokens (an empty
cell keeps its centre). Global slot, encoder, router, codon heads, projection policy and every other weight fixed. The new centres are then fixed and
used for all queries and database images (euclidean argmin; the codon heads re-code the new centres), followed by the global-first projection. No
re-adaptation to queries or to any new database. Fitting on the opt_train database is training-data calibration (stated). Runs: the 9 v6 base finals
and COCO T10W15 x 3; each compared seed-paired with its own CURRENT (T10W15 + RC-D vs T10W15).
**Same-BIOG readings:** val mAP@R (per seed), validity (fraction valid, 15 nt), U / N and pair collision on the same DB (with U_K / U_R / U_B), codon-only
decoding AP with coverage and the prior / shuffled controls (dictionary fitted on each variant's own opt_train BIOG codes and captions, applied to the
held-out queries), per-axis own lift, S4, exact / near-codon sharing by base distance with absolute sharing rates (existing pair population); NUS
action, Flickr action and COCO scene shown separately. CURRENT outputs are reused where split / IDs / scorer / projection / source are identical;
COCO T10W15 CURRENT near-codon sharing is computed once (missing). **Guard (eligibility for later review only):** each axis own-lift seed-wise relative
change mean >= -.05, mean ΔS4 >= 0, Δ unique >= -.05, Δ val mAP@R >= -.008; a retrieval-recovery claim also needs Δ mAP > 0; a collision-improvement
claim needs both unique up and pair collision down. Passing does not waive decoding / near / composition failures; no final adoption, training,
grid, test access or HQT restart follows. Budget: one batch, about 2 h CPU wall clock.

## Addendum DW (2026-11-01 18:34:06 KST, before any code or number of this addendum; supervision review_dw_design_20261101.txt, within the user-delegated supervision scope; design r1 replaces design_ema_writer_20261101.txt's deferred-write order)

**Change (one flag, --ema_writer {caption (default), notext}).** Before each caption-routed training forward (view 1 = aug0, view 2 = aug1), a no-grad
caption-free prepass of the SAME view, same (train) mode and current parameters, with the quantizer's EMA write and revival counter skipped once
(_ema_skip_once), produces the local slots' quantizer-input tokens; they are handed one-shot to the quantizer, which at the teacher's ORIGINAL EMA
update point uses them, with their own nearest-codeword assignment (same distance mode and active mask, codebook before the update), as the
statistics input for local slots 1-4 only. Global slot 0 keeps the teacher's input and assignment. The teacher's read (indices, quantized tokens,
distances, losses), the order teacher-1 write -> teacher-1 text VQ -> teacher-2 read / write, decay .99, two writes per step and the revival schedule
are unchanged; revival of local slots draws from the same caption-free tokens. The one-shot is consumed by the first quantizer call (the image VQ;
the text VQ calls come later in the forward) and cleared on any exception. No new loss, no detach change (the student's route anchors stay detached),
no decay / schedule change. Validator refuses notext with TD / path consistency, caption-free loss paths (text_code_kl notext, cibhash notext / both),
concept_label_ema, share_codebook, quant_center_local, pq_slot_subspace, non-EMA codebook updates; runtime refuses it without cached features.
Commitment is a co-adaptation OPPORTUNITY (teacher tokens pulled to centres whose statistics come from caption-free tokens), not a demonstrated
reduction of the train / deploy gap.
**Parents / cells.** Working selection: COCO T10W15 (N44), NUS base (N9), Flickr base (N9); from scratch with the parent's initialisation, seed and
length; at most 9 cells: seed 42 x 3 datasets, then seeds 43-44 x 3 only through the gate below. No fine-tuning, no extra epochs.
**Seed-42 cost gate (fixed now).** All three datasets: final BIOG Δ val mAP@R >= -.008, Δ U/N >= -.05, every axis own-lift relative change >= -.05
(vs the same-seed parent); AND on the same >= 2 datasets: ΔS4 >= 0 and a real gain (Δ mAP > 0, or U/N up AND pair collision down). Otherwise the
remaining 6 cells are not run (cost stop; one seed is neither a general refutation nor an adoption). Comparison with RC-D is descriptive only.
**Final 3-seed judgement:** each axis seed-wise own-lift relative change mean >= -.05, mean ΔS4 >= 0, mean Δ U/N >= -.05, mean Δ mAP >= -.008, on all
three datasets for a common-method claim; retrieval recovery Δ mAP > 0; collision improvement = U/N up AND pair collision down; decoding, near-codon,
weak axes and composition reported, not waived. n <= 3, descriptive, no test.

## Addendum CTLW (2026-11-01 19:47 KST, before any command of this addendum; supervision directive_coco_working_controls_20261101.txt, within the user-delegated supervision scope)

**Purpose.** COCO's working recipe is T10W15; the existing matched OFF corresponds to the base weights. New system control: the existing validation OFF
commands stagePD/cmds_l/td1_coco_S2cK64G0OFF_N44_s{42,43,44}.cmd with ONLY the tag and lambda_wasserstein .05 -> .15 changed (OFF-W15); 3 cells, N44, from
scratch. ON = the existing T10W15 finals (not retrained). The OFF is a SYSTEM control: it removes the text supervision AND the caption-taught student
router (no free_router / plan or anchor distillation), uses axis_center anchors, the s2cap cache (same images; captions unused) and no per-slot whitening;
it is not "the same architecture minus text". No source change (DW stays default off; pin amend21).
**Readings (ON vs OFF-W15, seed-paired, same validation queries / DB, global-first DNA):** val mAP@R, validity / length, U_K / U_R / U_B, U/N, pair
collision, per-axis S4 / own lift, codon-only decoding AP with shuffled control and coverage, exact / near absolute sharing and lift. P1-P4 for T10W15
with the addendum P15B definitions and thresholds (P1 S4 CI lower bound > 0 and >= 3 axes R > 0; P2 S_obj (primary + other) − OFF-W15 >= .18; P3
R(slot 2) > 0 and > OFF-W15; P4 slot-2 codon label nMI mean over the 80 categories > OFF-W15; each 3 / 3 seeds). P5 not run (no permuted T10W15 arm).
Missing / non-finite -> INCOMPLETE. Descriptive, n = 3, no test. Budget ~2 h.

## Addendum RCP-R0 (2026-11-02 13:46:34 KST, before any code or number of this addendum; supervision review_rcp_design_20261102.txt "continue_validation", within the user-delegated supervision scope; design docs/research_supervision_20261031/design_rcp_20261102.txt as amended by that review)
- Question: in RC-D (one euclidean mean step of the local codewords on deployment tokens) membership came from the deployment tokens' own argmin
  to C0. RC-P keeps ONE thing different: membership = the caption-routed (Tp) index k_T0 = argmin(z_Tp, C0) of the same image and plain view; new
  centre c'_k = mean of the deployment (D) tokens with k_T0 = k; empty cell keeps C0[k]. This does not separate centre position from membership as
  independent causes (the means, Voronoi cells and codons all change together).
- Fixed parents (no other checkpoint): COCO V6c1fK64apG0PSLT10W15_N44 e044, NUS V6fK64apG0PS_N9 e009, Flickr V6fK64apG0PS_N9 e009, seeds 42/43/44.
- Paths: Tp = train mode, captions of opt_train rows, plain view, routing_mode "text" asserted; D = eval, no captions, plain view, deployment
  routing asserted; quantizer frozen (update_mode frozen_for_diag: no EMA, no revival); token = quantizer_input, no normalisation; asserted:
  vq_distance_mode euclidean, active mask all True, global gate disabled, codon_residual_gamma 0, codon_input_source quantized; the model's own Tp
  and D local codebook_indices must equal argmin(z, C0). Global slot and codon-head weights unchanged; codons are re-computed from the moved
  centres (a value change, not a lookup-only change); the codon table under C0 and C' comes from the head on the centre vectors.
- Split: opt_train halves A / B = ema_diag.py's (positions of opt_train, numpy default_rng(0) permutation). Fit on half A only. Half B captions are
  used only to build the fixed target k_T0(B) on C0; nothing from B enters the fit. Validation queries are caption-free; labels only as the existing
  relevance. R0 is a check on DB rows excluded from the calibration fit, not an independent generalisation test (the model trained on A and B).
- R0 gate (fixed now): per dataset, seed means over 42-44: on EACH of the 4 local slots, agreement of argmin(z_D(B), C') with k_T0(B) STRICTLY
  above agreement of argmin(z_D(B), C0) with k_T0(B); AND val mAP@R (global-first DNA, same validation queries, DB = half B, configured R with
  effective min(R, |B|) recorded, same tie rule) minus CURRENT >= -.008; on 3 / 3 datasets -> R0 PASS (a mechanism pre-check only). Any missing /
  non-finite input or missing seed -> INCOMPLETE / HOLD, never PASS. RC-D fitted on the same half A is reported next to it, no gate.
- Reported, no gate (no gate added after the results): half-B unique U/N and pair collision of the global-first codes; teacher support on A per
  slot (cells with 0 / 1 / <5 members); fraction of codewords whose codon changes; codewords per codon among used codewords on B.
- Controls (minimal): rcp.py selftest (synthetic: membership from the teacher labels not the self argmin; fixed target not re-assigned on C';
  empty cell keeps C0) with sandbox mutants that must fail; identity control on one parent per dataset (s42): centres = C0 must reproduce the
  CURRENT codes exactly, a swapped-centre negative must change them, and CURRENT with DB = all opt_train must equal the existing BIOG
  offline_mideval value. No R1, DW-P, training or test in this addendum; R1 is decided by the supervision after the R0 summary
  (SUMMARY_RCP_R0.md). Failure ends this fixed candidate at this cost, not the EMA or teacher-membership family.

## Addendum TERMINAL-COCO (written 2026-11-05 22:28 KST, before any terminal command; refit phase only)

Basis: decision_vg_completed_refit_only_20261105 (7dd0e36b). The plan's step 5a called for this addendum; none existed before this entry. The binding content is terminal_evaluation_plan_20261102.txt r1 (sha256 66ca72cbb4db5e49aa13282ae96dd07ae9b4c1afc7f91ba73ef08b2018f192e2) and storage amendment r2 (88a8fa283a1ede81e7894cb9091f4ca8d2d95dc70682ac782c92e4f2276d425e), by digest, not restated here. Pins: TERMINAL_PINS_20261102 46278cfc, TERMINAL_PINS_r2 30fe1fa8, SOURCE_DIGESTS_amend21 d8bd3b71.

Times: selection freeze resumed 2026-11-05 21:26 KST (decision_pcr_completed_selection_20261105). The plan's "planned start 11/5 morning" passed; this entry records the real start. Refit is released with a refit-only approval file holding one line and no official_access line.

Scope released now: two pinned smokes (ON and OFF, seed 42, stop_after_epoch 1, so epochs 0 and 1, two rows; the name "1-epoch" is historical), then 6 full cells (T10W15RF and S2cK64G0OFFW15RF, seeds 42 / 43 / 44, e044) only if both smokes pass. Same pinned commands, recipe, cache, caption, projection, epoch and seed. No retry without a report.

Not released: encode, the limit-64 check, score, R2, official images, codes or labels, stageT/out. The runner stops after refit. Official access stays a separate user decision and supervision line. No official result can select or change the recipe. Refit completion does not establish semantic decoding, composition or collision goals; validation semantic evidence does not carry over to refit weights, codebook or codes.

Monitoring: stageT/route_r2/monitor_refit.sh watches only this job's processes. Pause (SIGSTOP, reversible, nothing deleted) at /home free <= 4100 MiB, own route footprint >= 16000 MiB, /data free <= 22 GiB, or 3 h. Expected footprint for refit alone about 13.1 GiB; expected time about 75 min.

Completion is judged per cell, not by file count: rc 0 once, exact recipe, seed and e044, epochs 0-44 with 45 finite train rows, isolation line present, no extraction or final-eval line, no eval value, pins held, final files present (stageT/route_r2/SUMMARY_REFIT.md, metadata only, no official value).
