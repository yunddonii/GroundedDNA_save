# Stage T1/T2 pre-registration — the text-similarity contrastive temperature, strengthened (T1) and applied to the deployment path (T2) (2026-10-13)

Written 2026-10-13 KST before any T1/T2 cell. Branch `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`. User decision
2026-10-13: run T1 and T2 together and read the result ("T1+T2 를 병행하고 결과를 보자"), after the user's judgement that the
temperature route (v42, 2026-05-19) is the more plausible device for the cross-image direction than K1′'s soft target.
Records: `result/analysis/textdiag_2026-10/stageT12/`, bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageT12_dynamic_tau_20261013/`.
Descriptive, n = 3 seeds; no significance test.

## What is being tested
The recipe already modulates the per-slot two-view contrastive temperature by caption similarity:
τ_ij = 0.3 · (1 + 0.3 · cos(raw caption_i, raw caption_j)) (`--cibhash_dynamic_tau --cibhash_dynamic_tau_alpha 0.3`, global slot
excluded). On the current captions the raw cross-image cosine is .3–.8, so τ_ij spans .31–.39 (max/min 1.1–1.25): similar-caption
pairs are pushed apart only slightly less. The term acts on the caption-routed forwards. Every base of this line (S1b, S1v, S2c)
trained with it and none showed deployed object-slot specificity; the K1′ screen showed that the same cross-image idea moved the
deployed codes only when applied to the deployment-routed tokens (K1′d). T1 asks whether a much stronger modulation changes that;
T2 asks whether applying the (dynamic-τ) contrastive to the deployment-routed forwards does.

## Change (base + one delta per arm; code 2026-10-13, uncommitted; `stageT12/SOURCE_DIGESTS.txt` pins 174 files)
- `--cibhash_dynamic_tau_space {raw, transformed}` (default raw = recipe): 'transformed' measures the per-pair caption cosine on the
  features after the text transform (partial whitening), the space the router and text_code_kl use (in raw space short phrases
  cluster by colour and style, S2 re-review 2026-10-09).
- `--cibhash_path {text, notext, both}` (default text = recipe) with `--cibhash_notext_weight w`: 'notext' computes the per-slot
  two-view contrastive on two extra caption-free forwards (deployment routing; EMA write and revival skipped once each, as K1′d);
  'both' = (1 − w)·text + w·notext. One term either way; the dynamic-τ caption features stay the caption path's.
- Tests `tests/test_cibhash_path.py` 16 pass; sandboxed mutants in `stageT12/mutants_t12.json`; full suite vs the known failures.

## Arms (base S2c = the S1b model with the v3 axis captions; COCO N39; seeds 42–44; 12 cells + gate + smoke)
| arm | flags appended to the S2c command (its `--cibhash_dynamic_tau_alpha 0.3` removed where an alpha is given) |
|---|---|
| T1a | `--cibhash_dynamic_tau_alpha 0.9` (τ_ij max/min up to ≈ 2.5 within a batch) |
| T1b | `--cibhash_dynamic_tau_alpha 0.9 --cibhash_dynamic_tau_space transformed` |
| T2a | `--cibhash_path both --cibhash_notext_weight 0.5` (recipe τ, half the term on the deployment path) |
| T2b | T2a + `--cibhash_dynamic_tau_alpha 0.9 --cibhash_dynamic_tau_space transformed` |
Comparison rows (existing cells): S2c base (gate ON) and the K1′ screen's K1d (gate ON; sharing on the deployment path).
Gate: the S1v Flickr seed-42 command unchanged (`td1_flickr_Tgate_s42`) → `log.csv` byte-identical to `td1_flickr_S1v_N4_s42`.
Smoke: S2c + T2b, `--stop_after_epoch 1` (`td1_coco_Tsmoke_s42`): args.txt flags, nonzero `train_loss_cibhash_ntxent`.
Runner `stageL/run_queue_main.sh`, 7,200 s per cell, two cells per GPU.

## Endpoints (deployed codes, validation rows, v3 reference; each arm against the S2c base)
- **P-DELTA_obj (primary):** S_obj codon (primary + secondary) arm − base ≥ T = .18 on 3/3 seeds (as every stage).
- **Secondary pooled reading (declared now, after the K1′ follow-up showed a per-seed spread ≈ T):** mean ΔS_obj ≥ T AND ≥ 2/3
  seeds positive. Reported beside the primary; it does not make a claim, it decides whether a seed extension is worth running.
- **P-ROBUST:** the ΔS_obj sign kept in the "global codeword differs" reading on 3/3 seeds.
- **P-RET:** mean mAP@R arm − base ≥ −.008 pass; −.008 to −.03 user zone; < −.03 stop. **P-HEALTH:** dead ≤ max(.30, base + .05),
  unique ≥ base − .08 per seed.
- **Secondary (evaluation only):** COCO-category slot-1 lift (`stageK1/label_codon_agreement.py`). Mechanism: d4d6 agreement and
  deployed codeword S, D7c slot-1 grounding, slot structure, the `train_loss_cibhash_ntxent` column.

## Pre-registered reading
| T1 (stronger τ, caption path) | T2 (τ-contrastive on the deployment path) | reading |
|---|---|---|
| passes | — | the temperature route suffices once strong enough; preferred over K1′ (no target change) |
| flat | passes | as for K1′: the cross-image signal must act on the deployment-routed tokens; the temperature form is then an alternative to the soft target (compare with K1d in the same table) |
| flat | flat | the temperature route does not make deployed slot codes element-specific at this strength/path; K1′ remains the only positive lever |
A passing arm goes to the K1′ follow-up protocol (COCO N44, NUS N4/N9) before any claim. Nothing here is a paper result.

## After scoring
Best-mid-eval checkpoint copies deleted (user order 2026-10-09); source digests re-checked.
