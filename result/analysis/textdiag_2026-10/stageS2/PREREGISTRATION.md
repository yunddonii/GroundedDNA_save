# Stage S2 pre-registration — distinct axis captions, one prompt for all datasets (plan v2.1 S2, 2026-10-09)

Written 2026-10-09 (KST) before any S2 caption was generated. Branch `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`.
Records: `result/analysis/textdiag_2026-10/stageS2/` and the main-tree bundle
`/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/`. Descriptive, n = 3 seeds, no test.

## User decisions (2026-10-09)
- No separate colour/material axis; colour, material and pattern appear only as modifiers inside other axes ("black balloon").
- Time of day and weather are allowed inside the scene phrase only.
- Four local axes, the SAME prompt for all three datasets first: primary object, secondary object, activity/relation,
  place and scene. A dataset-specific prompt is written only if a dataset does not behave as intended (gates below or
  the cell endpoints).
- Objects versus scene: countable things (objects, people, animals, single trees or rocks) go to the object axes; the place
  and spread-out surroundings (sky, water, grass, sand, snow, road, walls, floor) go to the scene axis.
- Secondary-object fallback, in this order: another distinct thing; else a small or background object; else another
  instance or a part of the primary thing. "none" is forbidden.
- Run in parallel with the dense-values experiment (S1v). K1 is the last resort and is not run now.

## Prompt and generation
`stageS2/prompt_s2_v1.txt` (sha256 recorded in every output row), `tools/qwen3_s2_axes.py`, Qwen3-VL-8B-Instruct, greedy;
a row that fails to parse, misses a field or says "none" is retried once with seeded sampling (recorded). Fields
C_global, C_primary_object, C_secondary_object, C_activity_or_relation, C_scene_type. Image rows = the Stage-S1 compact
cache rows of each dataset (train_all; on Flickr also the 1,500 evaluation-DB rows).

## Pilot (500 train rows per dataset, seed 20261009) — gates, all must hold per dataset
Computed by `stageS2/validate_pilot.py` against the SAME images' V4 (Flickr, NUS) / V5b (COCO) captions.
1. Format: parse failures ≤ 1 %; rows with an empty or "none" field ≤ 0.5 %.
2. Length: median local phrase length 2–8 words, and ≥ 90 % of local phrases within 1–10 words.
3. Head noun: ≥ 98 % of object and scene phrases contain a noun-like element (the A3 v2 noun rule).
4. Banned camera/mood words (list in the validator: lighting quality, mood, angle, focus, blur, composition) in ≤ 1 % of
   local phrases.
5. Stuff words (sky, water, grass, sand, snow, road, floor, field, sea, ocean, lake, beach, ...) in ≤ 5 % of secondary phrases.
6. Distinctness: mean within-image cross-axis cosine of the four local phrases (raw CLIP text features) lower than the
   same images' V4/V5b value; nearest-centroid axis identification not lower than V4/V5b.
7. Colour/material modifiers: among object and scene phrases that carry such a word (reported only if ≥ 30 phrases), the
   nearest neighbour within the same axis (partial whitening γ .25 fitted on the pilot's local phrases) shares the
   head noun at least 1.5 times as often as it shares the modifier word.
Reported without a gate: modifier rate per axis; time/weather words inside and outside the scene phrase; fallback type
of the secondary phrase (other thing / same noun as the primary / stuff); primary noun repeated in the scene phrase;
retry rate. A failing dataset: the prompt may be revised at most twice for all datasets together before any
dataset-specific prompt; each revision is recorded here before it is run.

## Full generation and checks before any training cell
All rows of the three caches; text features with the caches' CLIP text encoder settings; a NEW partial-whitening matrix
per dataset fitted on the opt-train rows' four local fields (leakage-free); cache variants `<S1 cache>_s2cap` (text_part
[global, primary, secondary, activity, scene], visual files hard-linked to the S1 caches). Before cells: D2
shared-element test and D3 probe ceiling on the new captions (S0 tools); an axis failing the probe rule is reported.

## Training cells (18) and endpoints
Base S1b (B1 recipe on the S1 cache, `packed_residual`; the Stage-S1 cells). Arm S2c = S1b with the new captions (cache
variant + its whitening + its caption file). Flickr/NUS N4 and N9, COCO N39 and N44, seeds 42–44, tags
`td1_<ds>_S2c_N<len>_s<seed>`. Scoring: A3 v2 with slot 4 = scene (`stageS2r/a3_v2_scene.py`), the NEW captions as the
reference for both arms (primary) and the old captions as a secondary reading; d4d6; D7c on COCO; slot structure.
- P-DELTA_obj: S_obj codon (primary + secondary object) S2c − S1b ≥ T (COCO .18, NUS .15) on 3/3 seeds at both lengths.
- P-SCENE: scene R codon (slot 4) S2c − S1b > 0 on 3/3 seeds, per dataset and length.
- P-RET: mean validation mAP@R(S2c) − S1b ≥ −.008 pass; −.008 to −.03 user decision; < −.03 the arm stops on that dataset.
- P-HEALTH: dead ≤ max(.30, S1b + .05) and unique ≥ S1b − .08 on every seed.
A dataset failing P-RET or P-SCENE is the trigger for a dataset-specific prompt (user decision 2026-10-09).

## Amendment 1 (2026-10-09, after pilot v1, recorded BEFORE pilot v2)
**Pilot v1 result** (`stageS2/pilot_<ds>.json`): gates 1 format, 2 length, 5 stuff-in-secondary pass on all three datasets;
gate 3 head noun fails (.935 / .940 / .943), gate 4 banned words fails on Flickr and NUS (2.45 % / 2.35 %; COCO .25 %),
gate 6 distinctness fails (raw within-image cosine .676 / .685 / .663 vs old .605 / .621 / .584), gate 7 modifier
neighbours fails (.87 / .87 / 1.02).
**Instrument findings** (post-hoc, `stageS2/pilot_diag_<ds>.json`): (a) the A3 v2 noun rule drops nouns of ≤ 3 letters and
nouns ending in -ing/-ed ("white dog", "green bus", "orange sun", "white buildings"); with a plain noun-phrase head rule
the head-noun share is .968 / .971 / .987. (b) Raw cosines of short phrases are higher for ANY pair (cross-image
cross-axis .60–.63 vs .46–.48 for the old sentences); the image-specific part (within-image minus cross-image cross-axis)
is .058 / .054 / .060 for the new captions vs .150 / .143 / .106 for the old ones. (c) With the plain head rule the
modifier test still fails (self-whitened .70 / .75 / .92): colour words are on ~60 % of object/scene phrases and pull
neighbours by colour. Banned-word hits are mostly "silhouetted", "silhouette", "blurred background".
**Changes for pilot v2 (one of the two allowed revisions, same prompt for all datasets):** prompt `stageS2/prompt_s2_v2.txt`
(plain noun phrase by default, a colour/material/pattern word only when it best tells the thing apart, "most phrases
contain no color word"; explicit banned list incl. silhouette, blurred, glowing, lit, illuminated, lighting, shadow;
every object/scene phrase must contain a concrete noun). Gates for v2: 1, 2, 4, 5 unchanged; gate 3 with the plain head
rule (≥ .98); gate 6 = image-specific part (raw within-image minus cross-image cross-axis cosine) lower than the old
captions' AND axis identification not lower than the old captions'; gate 7 with the plain head rule in the
self-whitened space, ratio ≥ 1.5 (reported only if ≥ 30 phrases carry a modifier).
**Scoring rule for the S2 cells (fixed now, before any cell):** A3 elements of the object and scene axes = the plain
head noun of the phrase plus the A3 noun-like words (so short nouns count); verb rule unchanged for the activity axis;
both arms scored with the same rule and the new captions as the reference.

## Amendment 2 (2026-10-09, after pilot v2, recorded BEFORE pilot v3; the second and last allowed prompt revision)
**Pilot v2 result** (`stageS2/pilot2_<ds>.json`, amendment-1 gates): Flickr fails 3b (.960), 4 (1.55 %), 7b (.68); NUS fails 3b
(.963), 7b (.69); COCO fails 6b (image-specific part .070 < .106 but axis identification .742 < .797) and 7b (.92). Modifier
words on 36–55 % of object/scene phrases, most often in the scene phrase (39–55 %); COCO's commonest modifier is "wooden".
**Instrument finding:** the plain head rule of amendment 1 still refused nouns that are in the A3 colour/material list or
end in -ing (building, railing, stone, glass, brick, light, watch); most of the remaining v2 head-noun failures are such
phrases ("large building", "wooden railing", "smooth stone"); the genuine failures are "X background" phrases.
**Changes for pilot v3:** prompt `stageS2/prompt_s2_v3.txt` = v2 with (a) at most ONE colour/material/pattern word in the
whole answer, only in the two object fields, none in the scene field; (b) "background" may not be used as a thing.
Gate 3b uses the corrected head rule: the rightmost word of the phrase before its first preposition, skipping A3 stop
words and pure colour adjectives (material nouns and -ing nouns count as heads); threshold .98 unchanged. All other
amendment-1 gates unchanged. If v3 still fails a gate on a dataset, the user's rule applies (dataset-specific prompt);
a failure on all datasets of the modifier gate goes back to the user as a design decision (colour words inside phrases
versus the measured pull of colour words in CLIP's text space).

## Pilot v3 result and referral (2026-10-09)
`stageS2/pilot3_<ds>.json` (amendment-2 gates): head noun passes everywhere (.992 / .992 / .999); format, length and stuff-in-
secondary pass; banned words fail on Flickr only (1.35 %); gate 6b fails on Flickr narrowly (axis identification .689 vs
.691; the image-specific part is .062 vs .150) and on COCO (axis identification .733 vs .797; image-specific part .071
vs .106); gate 7b fails on all three (.76 / .80 / .93). A post-hoc re-count with modifiers defined as the attribute
words in front of the head noun (`stageS2/pilot_modifier_gate_corrected.json`) gives modifier rates of 7–27 % per axis
and ratios .79 / .79 / 1.02 (pure colour words .76 / .83 / .97): among phrases that carry a colour word, the nearest
caption neighbour shares the colour about as often as, or more often than, the object noun.
**Referral (as fixed in amendment 2):** the modifier gate fails on every dataset, so the choice between keeping colour
words inside phrases (user design) and dropping them goes to the user. Meanwhile the FULL v3 generation runs (it is
needed under either answer: as the S2 caption set if colour words stay, or as the "with colour" arm of a with/without
colour comparison). No S2 training cell is launched before the user's answer. No dataset-specific prompt is written yet:
the COCO and Flickr shortfalls are caption-quality measures, and the user's rule ties dataset-specific prompts to
training behaviour.

## Amendment 3 (2026-10-09): user decision C — train BOTH caption sets and compare (recorded before any S2 cell)
**Arms.** S2c = S1b with the v3 captions (colour/material words allowed, rare); S2n = S1b with the v4 captions
(`stageS2/prompt_s2_v4.txt` = v3 with colour, material and pattern words forbidden in every field). Base S1b (Stage S1 cells).
**v4 pilot (500 train rows per dataset, same seed) — gates:** 1 format, 2 length, 3b head noun (amendment-2 rule), 4 banned
words, 5 stuff in secondary, 6b image-specific part / axis identification, all as for v3 (6b reported against both the
old captions and v3); gate 7 is replaced by compliance: colour/material modifier words (attribute words in front of the
head noun) on ≤ 2 % of object and scene phrases. A failing v4 pilot is reported; the arm still runs if only gates
already failed by v3 fail, so the two arms differ in the colour words only.
**Caches.** `<S1 cache>_s2cap` (v3) and `<S1 cache>_s2capn` (v4), each with its own leakage-free whitening fitted on its own
opt-train local fields and the same positive controls.
**Cells (36).** For each arm: Flickr/NUS N4 and N9, COCO N39 and N44, seeds 42–44; tags `td1_<ds>_S2c_N<len>_s<seed>` and
`td1_<ds>_S2n_N<len>_s<seed>`; per-cell timeouts as before; at most two experiments per GPU; a one-cell smoke per arm first.
**Scoring.** A3 v2 with slot 4 = scene and the amended noun rule (head noun plus A3 noun-like words), the v3 captions as
the reference for every arm (colour words never define a noun pair, so the reference serves both arms), the v4 captions
as a secondary reading; d4d6; D7c on COCO; slot structure.
**Endpoints per arm against S1b:** P-DELTA_obj, P-SCENE, P-RET, P-HEALTH as fixed above.
**Colour comparison (S2c against S2n, per dataset and length):** differences in mAP@R, S_obj, scene R and unique codes
(reported); and the colour-risk test fixed now: among validation image pairs whose v3 primary-object phrases share a
colour/material modifier but have different head nouns ("colour-only pairs"), the slot-1 codeword agreement lift over
all pairs; colour-driven grouping is called if this lift is higher in S2c than in S2n on 3/3 seeds; the same lift for
"noun-only pairs" (same head noun, no shared modifier) is reported beside it.
**Reading.** Colour words are kept in the S2 captions only if S2c is not worse than S2n on retrieval (mean mAP@R difference
≥ −.008) and colour-driven grouping is not called; otherwise S2n is preferred. The adoption decision goes to the user.

## Amendment 4 (2026-10-09, after the v4 pilot, recorded before any S2 cell): the no-colour arm = rule-stripped v3
**v4 pilot result** (`stageS2/pilot4_<ds>.json`): the no-colour instruction is not followed reliably — colour/material words
in front of the head noun remain on 14.1 % / 8.5 % / 8.8 % of object and scene phrases (gate 7n fails everywhere); the other
gates behave as for v3 (Flickr banned words 1.1 %, Flickr/COCO axis identification below the old captions).
**Change.** S2n uses the v3 captions with colour and material words removed by a deterministic rule
(`stageS2/strip_colour.py`), instead of a separately generated v4 set: the two arms then differ in the colour/material words
ONLY (same images, same phrasing otherwise), which is the contrast decision C asks for; the v4 full generation is not run.
Rule: delete every colour name and colour/texture adjective (the validator's colour and texture adjective lists), any
hyphenated word containing one, and any material word standing in front of the head noun; a material word that IS the
head noun stays ("glass of water"); orphaned "and"/commas are tidied. Positive controls before use: no listed word
remains; the head noun is unchanged on ≥ 99 % of phrases; the four fields stay non-empty. Everything else in amendment 3
(caches, cells, scoring with the v3 captions as the reference, endpoints, colour-risk test) is unchanged; the S2n cache is
`<S1 cache>_s2capn` with its own whitening.

## Amendment 5 (2026-10-09 23:4x KST, after the first full strip failed its positive control; recorded before any S2 cell)
**Event.** `run_s2_chain.sh` (tmux `s2_chain`) stopped at its first step: `strip_colour.py` on the full Flickr v3 file
reported `phrases_with_listed_word_left = 1` and `empty_after_strip_kept_original = 1` ("orange" as a secondary object), so
the chain exited rc 1 at 23:40:40 KST before any cache, smoke or cell. A read-only check of all three full files found the
same defect in more places: the head rule (`validate_pilot.head_noun`) returns no head when the noun itself is on the
colour/texture list, so nothing was protected and the strip DELETED the noun — COCO "orange with textured peel" → "with
peel" (8 phrases; plus 10 single-word "orange" phrases kept only by the empty-phrase fallback), NUS "grassy plain with water"
→ "with water" (6 "plain", 1 "dark" used as a noun), "worn on head" → "on head" (Flickr 2, NUS 1). The ≥ 99 % head check
passed because those phrases had no head under the scoring rule.
**Fix (strip rule only).** `strip_colour.protected_head`: the scoring head rule; when it finds no head, the LAST word of the
head chunk (cut exactly as the scoring rule cuts) is protected if it is a colour/texture word (a homograph used as the noun).
A colour word followed by a stop-list noun ("dark background", "black top") is not protected and is stripped as before. The
positive controls use the same protected head. The scoring rule (`validate_pilot.head_noun`, used by `a3_v2_s2.py` and
`colour_risk.py`) is NOT changed; every arm is still scored against the unstripped v3 captions.
**Check before relaunch (full files, outputs in the session scratchpad):** all three pass (`empty_after_strip_kept_original`
0, head unchanged 1.0, listed words left 0). Against the first rule the output differs in 22 of 135,000 phrases, each one
restoring the noun or verb: COCO 12 ("orange"), NUS 8 (6 "plain", "worn", "dark"), Flickr 2 ("worn"). The share of changed
phrases is 32.5 % / 26.1 % / 26.9 % (Flickr / NUS / COCO).
**Relaunch.** The chain is restarted unchanged as tmux `s2_chain2`; the waiting post job (`s2_post_cells`, which had produced
nothing) is stopped by PID and restarted as `s2_post_cells2`, waiting for `s2_chain2` instead of `s2_chain`. Cells,
endpoints and scoring are unchanged.

## Amendment 6 (2026-10-12 KST, the v5 rewrite; recorded BEFORE the v5 pilot runs)
**Why.** Stage S2 (v3) met the distinctness goal in the model's whitened space but lost image-identifying detail (CLIP
image→own-caption R@1 fell on most fields; COCO retrieval −.014 to −.033) — `stageS2/S2_REWRITE_PLAN.md`. User decisions
2026-10-12: colour/material words allowed as modifiers (never the head); axis fields 8–14 words; the pilot's image-specificity
gate requires ≥ the OLD captions' value; the pilot starts as soon as a GPU slot is free.
**Prompt v5** (`stageS2/prompt_s2_v5.txt`): axes, thing/stuff rule, secondary fallback, "none" ban, banned words unchanged;
axis fields 8–14 words around ONE head concept with instance details; global caption 12–20 words; one head concept per field;
scene = place + visible surroundings and their state. One prompt for all three datasets (user decision 2026-10-09).
**Pilot** (500 training rows per dataset, seed 20261009, greedy; `tools/qwen3_s2_axes_v5.py` = the v3 tool with "v5" and
max_new_tokens 512 — the pinned tool is not edited). Gates (`stageS2/validate_pilot_v5.py`, all must hold per dataset):
1 format (as before); 2 length: median of the axis fields 8–14 words and ≥ 95 % within 5–20; 3 head concept: the amendment-2
head rule finds a head on ≥ 98 % of object/scene phrases AND the head of each noun field is absent from the other local fields
on ≥ 95 % of rows; **4 image specificity (primary, new): CLIP image→own-caption R@1 among the pilot rows, per field (global,
primary, secondary, activity, scene), ≥ the old captions' R@1 on the same rows (global within −.02)**; 5 distinctness:
within-image local↔local cosine after a whitening fitted on the pilot's local phrases ≤ the old captions' value under the same
procedure; 6 banned words ≤ 1 %; 7 stuff in secondary ≤ 3 %. Reported, not gated: colour-modifier neighbour ratio (v3 gate
7b), colour words per field. At most two prompt revisions; a dataset still failing after two → a dataset-specific prompt
(user decision 2026-10-09). Full generation, caches (`<S1 cache>_s2cap5`), cells and endpoints follow the plan §4 and need
no new rule; the base for the cells is chosen after the K1′ screen.

## Amendment 7 (2026-10-12 23:4x KST, after the v5 pilot; recorded BEFORE the v6 pilot — the second and last allowed revision)
**v5 pilot result** (`stageS2/pilot5_<ds>.json`, 500 rows each): length passes (axis median 11 words, 100 % within 5–20; global 12–13).
**Image specificity (primary gate):** COCO passes on every field with large gains (R@1 primary .386 → .668, action .446 → .642,
global .852 → .910, scene .204 → .286); Flickr and NUS fail narrowly on the object fields (Flickr primary .790 → .780, secondary
.448 = .448; NUS primary .638 → .596, secondary .354 → .342, global .914 → .908) while gaining on action and scene. Banned words
1.7 / 2.4 / 4.0 % (lighting, blurred, glowing, hazy, framed, vibrant, tones, hues, focus). Stuff in secondary ≤ .2 %. Colour
words > 2 in a field on 13–17 % of fields. Gate 3 (head absent from every other field) .40–.46 and gate 5 (whitened within-image
cosine, whitening fitted on the pilot) .19–.22 vs old .10–.16 fail.
**Instrument notes (recorded now, before v6).** (a) Gate 3 as coded does not measure the prompt's rule: the activity field names
the primary thing by design (subject + verb + object; the primary head appears in it on 78–87 % of rows), and relational
mentions ("beside the dog") put it in the secondary/scene text on 32–41 %. The rule's own measure — two noun fields with the SAME
head — is violated on 12–15 % of rows. Gate 3b = "no two noun fields share a head on ≥ 95 % of rows" is added and used for the
amended pass; the original gate 3 stays reported. (b) Gate 5 fits a 512-d whitening on 2,000 pilot phrases; the old captions'
value under it (.10 COCO) disagrees with their full-cache value (.14), so the pilot reading is unreliable. The raw within-image
cosine is added as a report (v5 .57–.62 ≈ old .59–.63; v3 was .69–.71): the longer phrases are not less distinct than the old
captions in raw space. Gate 5 is decided at the FULL file with the leakage-free whitening fitted there (as `build_s2cap_cache.py`
does); at the pilot it is reported only.
**v6 prompt** (`stageS2/prompt_s2_v6.txt`): v5 plus (1) a general rule and an extended word list against light, focus, haze,
tones/hues, framing and mood (the v5 failures); (2) the secondary and scene fields must not mention the primary thing, the
activity field is the only place where the two things meet (targets gate 3b and the relational repeats); (3) "at most two colour
words per field; most fields need none or one". Length band and everything else unchanged. Pilot gates for v6: 1, 2, 3b, 4, 6, 7
must pass (pass_all_amended); 3 and 5 reported. A dataset failing after v6 → the dataset-specific prompt (user decision 2026-10-09).

## Amendment 8 (2026-10-13 00:3x KST, after the v6 pilot; instrument only, no prompt change)
**v6 pilot result** (`stageS2/pilot6_<ds>.json`): banned words fixed (0.9 / 0.3 / 0.5 %), colour words > 2 per field 9 / 6 / 10 %,
length passes (median 10), but image specificity REGRESSED against v5 (Flickr primary .780 → .726, NUS global .908 → .816, COCO
secondary .372 → .298; COCO primary still .626 vs old .386) and the head-sharing share rose (15–18 %). The v6 instruction "do not
mention the primary thing in the secondary and scene fields" removed detail; the extended ban list worked.
**Instrument note.** Of the rows where two noun fields share a head (v5 12–14 %, v6 15–18 %), nearly all are primary == secondary;
object ↔ scene sharing is 0–1.4 %. The secondary field may legitimately repeat the primary's head under the user's fallback rule
(2) (another instance / a part of the primary thing: "a second grass stalk"), so gate 3b's 5 % bound contradicted the fallback
rule. Gate 3c = "an object field and the scene field share a head on ≤ 5 % of rows" replaces 3b in the amended pass;
primary == secondary is reported. Under the amended gates: v5 fails only gate 4 on Flickr/NUS (object fields narrowly below the
old captions) and gate 6 on all three (1.7–4.0 %); COCO v5 passes gate 4 on every field. v6 passes gates 1–3c, 6, 7 everywhere
and fails gate 4 everywhere.
**Standing.** The two allowed prompt revisions (v5, v6) are used. Referred to the user: (A) one extra revision v7 = v5 text with
v6's ban sentence and word list only; (B) v5 for COCO, dataset-specific prompts for Flickr/NUS; (C) stop the rewrite.

## Amendment 9 (2026-10-13 18:0x KST, before the v7 pilot): the user allows one extra revision
User decision 2026-10-13 ("우선 S2 v7을 실험해보자"). v7 (`stageS2/prompt_s2_v7.txt`) = the v5 text plus v6's general ban sentence
and extended word list and the "at most two colour words per field; most fields none or one" sentence; WITHOUT v6's "do not mention
the primary thing in the secondary/scene fields" (which removed detail). Gates = amendment 8 (pass_all_amended: 1, 2, 3c, 4, 6, 7;
3 and 5 reported). Expected (recorded now): 6 passes (v6 showed the ban works), 4 passes on COCO (v5 did) and is uncertain on
Flickr/NUS (v5 missed by .01–.04 on the object fields). A dataset failing v7 → the dataset-specific prompt.

## v7 pilot result (2026-10-13 19:0x KST; recorded before any further step)
`stageS2/pilot7_<ds>.json`. Length (median 10), banned words (.8 / .35 / .5 %), object↔scene heads (≤ 1.6 %), stuff: pass on all three.
Image specificity (R@1 new vs old): COCO global .896 vs .852, primary .644 vs .386, action .602 vs .446, scene .282 vs .204 pass;
secondary .320 vs .356 FAILS (one field). Flickr: every field below the old except scene (.932/.956, .720/.790, .386/.448, .624/.684,
.318/.300). NUS: every field below the old except scene within .006 (.824/.914, .562/.638, .330/.354, .502/.578, .308/.314).
Reading: v7 differs from v5 only by the light/focus/tone ban sentence + list and the colour cap; v5 had Flickr primary .780 and NUS
global .908, v7 .720 and .824 — the ban itself removes words that identify Flickr/NUS images (lighting, sunsets, night, hazy
coasts), where such words are also label terms (Flickr "night", "sunset"). On COCO the ban costs little (secondary −.04 vs v5 .372)
and v7 keeps v5's large gains. All three allowed revisions (v5, v6, v7) are used. Standing (per amendments 6–9): a dataset failing →
the dataset-specific prompt; referred to the user: COCO = v5 (specificity pass, banned 1.7 % > 1 %) or v7 (banned pass,
secondary −.036); Flickr/NUS = a dataset-specific prompt that allows VISIBLE lighting/time words as scene modifiers (the user's
2026-10-09 rule already allows time/weather inside the scene phrase) while keeping the blur/focus/framing/mood ban; or stop.
