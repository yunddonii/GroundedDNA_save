# ED0 pre-registration: does text_code_kl's cosine geometry pick a different codeword than the Euclidean quantizer? (2026-12-07; written before any ED0 output)

## 0. Order and scope
- User order (2026-12-07, item 5): "`text_code_kl` Euclid 진단을 진행해보자."
- Definition = supervision's ED0 (reply-file entry "supervision fc", 2026-12-06): fixed-bank training-route geometry; disposable model
  instance per batch with EMA write and dead-code revival suppressed; one image and one text cosine-vs-Euclidean mode mismatch per local
  slot; k/N counts with valid-caption, active-support and conf > threshold counts, and sum(conf x mismatch) / sum(conf); NA rules; no
  temperature fit; .05 / .20 are triage marks only; P and L are not independent replications.
- Training-free, CPU, no source change, validation rows never read (opt-train batches only). Not a model change; any training arm is a
  separate user decision.

## 1. Facts being tested (worktree loss_siglip2.py 1331-1440, 3870-3906; model_siglip2.py 1244-1290)
- text_code_kl (local slots 1-4, skip_global): p_v = softmax(cos(z_v, c_k) / tau_v), p_t = softmax(cos(z_t, c_k) / tau_t), inactive
  codewords masked; loss = mean over conf-pass rows of conf x KL(sg(p_t) || p_v), conf = 1 - H(p_t) / log K, zeroed at or below the
  threshold. z_v = semantic_visual_tokens, z_t = text_part_tokens, bank = outputs["codebooks"].
- The quantizer assigns by squared Euclidean distance on unnormalized vectors (vq_distance_mode euclidean in every BU0 args.txt).
  Local codeword norms differ (12-06: CV .18-.36, max/min 2.6-12.79), so the cosine mode can name another codeword.

## 2. States and inputs
- CURRENT-BU0 (LRM BU0 runs), seeds 42 / 43 / 44, P (COCO e044, NUS e009, Flickr e009) and L (e059): 18 checkpoints.
- Inputs: the 8 fixed opt-train batches x 64 of stageWD/batches (as QD), view 1 = cached aug0; caption routing (training mode).

## 3. Two routes per batch (fresh deepcopy of the pristine model and a fresh criterion each)
- **B (primary, supervision's fixed bank):** the trainer's per-epoch setters, then `quantizer.freeze_after_epoch = 0` (EMA write and
  revival suppressed), view-1 forward only, no_grad. Gate: every quantizer buffer equals the pristine one after the forward.
- **A (secondary, as trained):** the trainer step exactly as stageWD.run_batch (view 1, normal EMA, view 2, criterion), no_grad. The loss
  reads outputs["codebooks"], which aliases the live bank, so A's bank is the one after both views' EMA writes.
- Gates (per checkpoint; any failure = exit non-zero, no reading): (G1) batch 0 criterion total of route A equals
  stageWD.run_batch(keep_detail) total within 1e-6 abs (the 11-25 fidelity-checked trainer forward); (G2) my recomputation of
  loss_text_code_kl from route-A outputs equals the criterion's value within 1e-6 rel in every batch; (G3) route B leaves every
  quantizer buffer bit-identical; (G4) every reading finite or an intended NA.

## 4. Readings (per local slot m = 1..4, summed over the 8 batches; unit = image-slot observation)
- N rows, N valid caption (cached_has_text), active support size, conf-pass count (conf > threshold, as the loss).
- Image: k_img = #(argmax_active cos(z_v, c) != the quantizer's codeword index) over all rows and over conf-pass rows.
- Text: k_txt = #(argmax_active cos(z_t, c) != the text quantizer's codeword index (text_codebook_indices)) over valid-caption rows and
  over conf-pass rows.
- Weighted: W_txt = sum(conf x mm_txt) / sum(conf) and W_img = sum(conf x mm_img) / sum(conf) with the loss's thresholded conf.
- Checks reported (not gates): Euclidean argmin recomputed on z_v / z_t equals the stored indices (k/N); route A vs B differences in
  image / text indices (k/N); rows without a caption that pass the conf threshold (expected 0).
- NA: a denominator of 0 gives NA, never 0 or 1.

## 5. Triage (fixed now; not a verdict, no adoption)
- Statistic = W_txt of route B per slot and checkpoint (the conf-weighted share of the loss's target whose mode is not the codeword the
  quantizer gives the caption).
- All W_txt <= .05 -> "mismatch not active in practice; no change recommended".
- Any W_txt >= .20 at a P checkpoint -> "a Euclidean text_code_kl training arm is a candidate (user decides; flag default off, G1
  bit-identity, smoke, 3 datasets x 3 seeds, P and L, D1-D4 vs BU0)".
- Otherwise -> report; the user decides. Image-side W_img and route A are reported alongside, not used for triage.
- Not claimed: that a mismatch harms retrieval or interpretability, or that Euclidean logits would help.

## 6. Execution
- `ed0.py` (this directory), `run_ed0.sh`: smoke = COCO s42 e044 batch 0 (gates must pass, outputs inspected), then 3 CPU streams (one per
  dataset; OMP 8 each), 18 checkpoints, timeout 3600 s each, no retry; `table_ed0.py` once. tmux via stageT2CT/tmux_local_run.sh.
