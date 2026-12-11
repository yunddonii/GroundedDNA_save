# Action-word foil test, VB2D0 vs FZ (COCO seed 42, e044; 2026-11-30, user order item 2a) — v2 wording (supervision 1f, 2026-12-01; v1 kept)

This is a limited action-word PREFERENCE diagnostic, not a verified relation-foil accuracy: foils come from a fixed generation rule, a foil word missing from the 5 human captions is not proof that it is false, and some foils are ungrammatical ('sitting soccer'). A fixed sample is checked in RD_CASES (grammar / truth / both-true / unknown).

**Probe.** stageVF/vf_probe.py; output VF_20261130.json. No training.
- Data: 1000 SR validation queries; same images, captions, foils, frozen CLIP text encoder and tokenizer for both models.
- Foil: one action word replaced by the most frequent action-lexicon word (same -ing form) that none of the image's 5 human
  captions contains. Nouns and length are kept.
- Common swaps: standing->sitting 128, sitting->standing 100, walking->sitting 43.
- Not mentioned is not proof of false. Many foils are odd sentences ("sitting soccer").

**Controls passed.**
- FZ suffix CLS embedding = cached frozen CLIP image feature (cos >= .9999998).
- Re-encoded true C_action = cached slot-3 text feature (cos >= .9999998).

| level | subset | n | VB2D0 P(prefers true) | FZ | VB2D0 - FZ (95 % image bootstrap) |
|---|---|---|---|---|---|
| T1 CLIP image-text (feature level, suffix CLS -> frozen projection) vs human caption + foil | all | 849 | .655 | .664 | -.009 [-.037, .017] |
| T2 deployed action-slot token vs the model's own C_action caption token + foil | all | 751 | .803 | .824 | -.021 [-.057, .015] |
| T2 | **Qwen action word named by >= 2 human captions (primary, declared before the run)** | 267 | .861 | .798 | **+.064 [+.004, +.120]** |
| T2 | Qwen action word named by no human caption | 297 | .771 | .828 | -.057 [-.115, -.007] |

**Reading.**
- T1: a difference between VB2D0 and FZ at the CLIP level is NOT demonstrated (interval includes 0; both about .66).
- T2: over all 751 items the difference is -2.1 points (interval includes 0). The positive result (+6.4 points [+0.4, +12.0]) holds only in the subset where >= 2 human captions name the Qwen action word (267); where no caption names it (297) VB2D0 is lower (-5.7 points). The slot-level score compares each model's own text-adapter anchors, so it is not an effect of the vision suffix alone, and it is not a 15-nt DNA effect.
- Limits:
  - one seed;
  - the slot-level score mixes image-side and text-adapter changes (each model has its own adapters);
  - the interval of the primary subset barely excludes 0;
  - this is evidence at the slot-token level, not that the 15-nt DNA keeps the action.
