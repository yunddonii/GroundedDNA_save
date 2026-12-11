# D-3 / B0 specification draft (next package; nothing implemented or run yet)

## B0 — caption target quality reference (not an upper bound; not student performance)

**Source of the target.** Pinned to `gdna_textdiag/loss_siglip2.py`:

| what | where |
|---|---|
| `_loss_text_code_kl_per_codebook` | lines 1331–1440 |
| call site | lines 3881–3905 |
| own-text target branch | `text_code_kl_target own_text`; lines 1311–1330 return {} unless caption_centroid |

**CURRENT s42 COCO settings.** Run `…V6c1fK64apG0PSLT10W15_N44_s42…/epoch_ckpt/e044/args.txt`:
- `lambda_text_code_kl` 0.1, `text_code_kl_tau_t` 0.07, `text_code_kl_tau_v` 0.1
- `text_code_kl_conf_threshold` 0.2, `text_code_kl_skip_global` True
- `text_code_kl_share` 0.0, `text_code_kl_path` text
- `text_code_kl_target`: not in args.txt → the default `own_text`. To be confirmed against the parser default at implementation time.

**Target definition (as the loss uses it).** For local slot m = 1..4 (global skipped):
- p_t[b, k] = softmax_k( cos(text_part_tokens[b, m], C_m[k]) / 0.07 ) over ACTIVE codewords; inactive ones get a logit of −1e9.
- conf[b] = 1 − H(p_t[b]) / log K, set to 0 when conf ≤ 0.2.
- The KL is weighted by conf, and samples with conf 0 are dropped from the mean.

**B0 readout.**
- Target codeword = argmax_k p_t per local slot.
- conf and the share of rows with conf > 0.2 are always reported alongside.
- A zero-confidence target is NOT read as a supervision signal: rows with conf ≤ 0.2 are reported separately.

**Codon level.**
- The loss defines no separate text-codon target for `text_code_kl`.
- `text_hash_ntxent` (per_codebook, target instance, λ .1) does use a text-side code. Whether that defines a text codon readout must be checked in the source before B0 uses it. If it does not, the codon level is NA (no invented target).

**Inputs.**
- CURRENT s42 COCO e044 checkpoint: text adapter, codebook and active mask.
- The cached training captions of the SR cache (`text_part.f16.npy`, axes_v6r3a), with partial_whiten as recorded in the run.
- opt_train and validation rows only; the image path is not run.
- Questions to settle before implementing:
  - whether eval-mode text adapter forward is deterministic;
  - EMA / buffer invariance (no in-place updates).

**Scoring.**
- The fixed SR human ground truth (COCO O from instances / setting1 labels; A and L from human captions).
- Pair metrics E1 / U1 / precision / lift with supports, per local slot × axis.
- The caption text itself is never the ground truth.

**Status.**
- Recomputation (no existing artifact).
- Needs its own clearance: it runs model modules on cached text features.

## D-3 — relative parameter shift (observation; ≠ function change; ≠ Auto-RGN)

- **Inputs:** VB2 and VTB2 seed-42 final checkpoints × 3 datasets (exact paths and hashes to be fixed from the stageBB run records).
- **Reference:** pretrained CLIP ViT-B/16 revision 57c21647 from the local HF cache only (no download). FZ's suffix must equal it first.
- **Mapping:** local `clip_vision_suffix.*` / `clip_text_suffix.*` keys ↔ CLIP vision / text encoder layers 10 and 11 (mapping table to be generated and checked one-to-one).
- **Statistic:** per tensor ‖θ − θ0‖ / ‖θ0‖, computed in float64.
  - ‖θ0‖ = 0 → NA.
  - A non-finite value refuses the run.
  - A missing or extra key refuses the run.
  - Shape or dtype mismatch refuses the run.
  - Excluded keys are listed explicitly.
- **Runtime:** CPU only, read-only, no forward pass; timeout and memory caps to be fixed in the runner.

### D-3 inputs found from the run records (paths only; nothing opened or hashed yet)

`stageBB/out/{FZ,VB2,VTB2}/run/cells.txt`, each cell rc 0. Run directories under `/home/yschoi/GroundedDNA/result/261125+…`:

| arm | COCO (endpoint e044) | NUS (e009) | Flickr (e009) |
|---|---|---|---|
| FZ (reference check) | `…td1_coco_V6c1fK64apG0PSLT10W15FZ_N44_s42…/epoch_ckpt/e044` | `…td1_nus_V6fK64apG0PSFZ_N9_s42…/epoch_ckpt/e009` | `…td1_flickr_V6fK64apG0PSFZ_N9_s42…/epoch_ckpt/e009` |
| VB2 | `…VB2_N44_s42…/e044` | `…VB2_N9_s42…/e009` | `…VB2_N9_s42…/e009` |
| VTB2 | `…VTB2_N44_s42…/e044` | `…VTB2_N9_s42…/e009` | `…VTB2_N9_s42…/e009` |

- Endpoints e044 / e009 are the fixed endpoints accepted in the 18:42 audit.
- Hashes: the stageBB pin / runtime records come first; anything without a record is observed at run time and labelled so.
