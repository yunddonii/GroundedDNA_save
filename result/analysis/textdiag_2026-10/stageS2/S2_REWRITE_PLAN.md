# S2 caption rewrite — plan (2026-10-12, for the user's review; no generation or training yet)

User decision 2026-10-12: rewrite the S2 axis captions, but plan first. This plan fixes what the rewrite must restore, what it
must keep, how a pilot proves both before full generation, and what stays open for the user.

## 1. What S2 (v3) taught (MODI 2026-10-10 "Stage S2", `stageS2/caption_specificity.json`, pre-check 1)
| wanted | v3 result | keep / fix |
|---|---|---|
| four axis captions of one image distinct from each other | met in the model's (whitened) space: within-image cosine .14–.20 → .10–.12; the deployed slots separated (COCO slot-token cos .80 → .70) | **keep** |
| caption identifies its own image | lost: CLIP image→own-caption R@1 fell on the global caption (.76–.93 → .69–.85) and most local fields (secondary .31–.33 → .13–.20, action .33–.56 → .17–.21); the own-caption contrast term got harder in every cell | **fix** |
| retrieval kept | COCO −.014 (N39) / −.028–.033 (N44), NUS N4 −.010–.013, Flickr +.004–.011 | fix via the point above |
| element-sharing neighbours | phrase neighbours share the axis element 2–6× more than image neighbours (both caption sets) | keep |
| colour words | small retrieval effect (±.007); colour-driven slot-1 grouping only at COCO N44 / NUS N4; S2n's object S near-pass on NUS | open (user) |
| scene axis | anti-specific on COCO (as the old scene captions); pass on Flickr N4 only | fix wording |
The two goals pull in opposite directions only through LENGTH: 3–4-word phrases are distinct but generic. The rewrite keeps
one concept per axis and makes each phrase SPECIFIC to its image.

## 2. The v5 prompt — one prompt for all three datasets first (user decision 2026-10-09; the trigger for dataset-specific
prompts fired for COCO and NUS, but the failure mode is shared, so one revision is tried before splitting)
Unchanged: axes primary object / secondary object / action-relation / place-scene; countable things on the object axes,
spread-out stuff on the scene axis; secondary-object fallback (another thing → small/background object → another instance
or part of the primary), "none" forbidden; time/weather allowed inside the scene phrase; banned camera/mood words; plus a
rewritten global caption.
Changed:
1. **Length and content per axis field: 8–14 words, exactly one head concept, plus the details that make THIS instance
   recognisable** — for objects: count, size, colour/material as a modifier, posture or state, a distinctive part, where it
   sits; for the action: subject + verb + object (with the instrument or manner); for the scene: the place type AND its
   concrete elements (sky, water, grass, snow, sand, rock, building, furniture) with their state. Example (COCO): "a large
   brown dog with a red collar lying on its side" / "a blue frisbee half-buried in the sand next to it" / "the dog resting
   after chasing the frisbee" / "a wide sandy beach with low dunes under a pale overcast sky".
2. **Distinctness kept by a one-concept rule, not by brevity:** the head concept of one field must not appear in another
   field; details may repeat only when they are about the same object part (the pilot gate measures this in the whitened space).
3. **Global caption:** one sentence of 12–20 words naming the main things, the action and the place (it feeds slot 0 and the
   own-caption contrast; v3 shortened it too).
4. **Colour/material:** allowed as modifiers (user: "black balloon"); never as the head concept; at most two per field.
   The rule-strip tool (`strip_colour.py`, amendment 5) stays available for a no-colour arm if the user wants one.
5. **Scene field:** "place type + its visible elements and their state"; no lighting quality, mood or camera words
   (v3 banned-word list kept); time/weather only as a modifier inside the phrase.

## 3. Pilot (500 training rows per dataset, seed 20261009, greedy) — gates, all pre-registered before the pilot runs
| gate | rule | why |
|---|---|---|
| length | median 8–14 words per axis field; ≥ 95 % within 5–20 | the fix |
| head concept | amendment-2 head rule finds a head on ≥ 98 % of object/scene phrases; the head of one field absent from the other fields on ≥ 95 % of rows | one concept per axis |
| **image specificity (new, primary)** | CLIP image→own-caption R@1 among the pilot rows, per field, **≥ the old captions' value** (V5b/V4 measured on the same rows); global field within .02 of the old | restores what v3 lost |
| distinctness | within-image local↔local cosine after a whitening fitted on the pilot ≤ the old captions' (.14–.20) | keeps the S2 gain |
| banned words | ≤ 1 % of fields | as v3 |
| stuff in secondary | ≤ 3 % | thing/stuff rule |
| colour-modifier neighbours | reported (v3 gate 7b), not a pass/fail gate | small effect in S2 |
Two prompt revisions at most (as before); a failing dataset after two revisions → the dataset-specific prompt the user
authorised. Pilot cost: ~10 min GPU per dataset (longer outputs → max_new_tokens 384).

## 4. After the pilot passes
1. Full generation (Flickr 6.5k / NUS 10.5k / COCO 10k; ~2.5–3 h per dataset on one GPU with the longer outputs — schedule
   after the K1′ cells free the GPUs) → caches `<S1 cache>_s2cap5` with their own leakage-free whitening and the S2 positive
   controls; full-file gates reported.
2. Training cells only after the K1′ result is read: base = whichever of S1b / S1v the K1′ screen favours (the rewrite
   should test the caption change on the base that will carry the claim); COCO N39 + N44, NUS N4 + N9, Flickr N4 + N9,
   3 seeds; endpoints P-DELTA_obj / P-SCENE / P-RET / P-HEALTH as in `stageS2/PREREGISTRATION.md`, scored against the v5
   captions (primary) and the old captions (secondary); image specificity and the own-caption term reported.
3. If K1′ passes on a base, a combined cell set (K1′ + v5 captions) follows as its own stage.

## 5. Open for the user
1. Colour words in v5: allowed as modifiers (recommended, your original wish) / stripped arm as well / stripped only.
2. Length band 8–14 words (recommended) or shorter 6–10.
3. Whether the pilot's image-specificity gate should require ≥ old (recommended) or only ≥ .8 × old.
4. Go for the pilot once the GPUs are free (it does not touch the K1′ cells; one GPU, ~30 min for all three datasets).
