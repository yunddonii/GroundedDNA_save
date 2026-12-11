# Stage V8 round 3, section 2 — BH-C (written 2026-11-18 15:09 KST, before any BH-C cell)

Separate file because PREREGISTRATION_R3.md (section 1) is pinned by the running RLA seed-43 / 44 chain. User decision of 2026-11-18
(verbatim): "2. BH-C". Design history: OT_SPEC_20261117.md revisions 2, 2a, 2b, 2c.

## 2.1 What BH-C is
- Prior work: Bi-half Net (Li & van Gemert, AAAI 2021, arXiv 2012.12334). Per hash bit the mini-batch is sorted and the top half gets +1
  (the 1-D OT with target masses 1/2, 1/2; eqs. 7-8); backward dL/dU = dL/dB + gamma (U - B) (eq. 9); test time sign(U). Repo reference
  implementation: baseline/BiHalf.py.
- Mapping to GroundedDNA: bit -> codon position (15 = 5 slots x 3), {-1, +1} -> {A, C, G, T}, half-half -> one quarter each, sort -> exact
  EMD of the batch to the four bases with column mass B / 4 and cost 1 - p (the one-hot form of eq. 7: min ||p - e_b||^2 == max p(b)),
  sign at test time -> the head argmax (unchanged).
- Codeword level (the "C"): with the global gate off and no codon residual, the codon head reads the codeword, so every image with
  codeword k has the same probabilities p_k. Rows = the distinct codewords of the slot in the batch, with mass n_k (images using k); each
  codeword takes the base holding the largest share of its row (ties: the head argmax if tied, else the lowest base). Same codeword ->
  same base within a batch; across batches the assignment can change (batch-dependent, as in Bi-half).
- Exact quarters are not guaranteed (revisions 2a / 2c): a codeword heavier than a quarter, or masses that do not fit, leave the hard
  usage unbalanced; train_bihalf_split_rows counts the split EMD rows that were rounded.
- Where it acts in this model:
  (i) the training straight-through code (dna_hash_code_st / dna_hash_code) carries the balanced one-hot. Under the CURRENT weights no
      non-zero term reads it (lambda_hash, lambda_hash_hard and the DNA paired NT-Xent are 0; no hash-recon or dual-projection head), so this
      part is inert and kept only for fidelity to the method.
  (ii) the target of the codon commitment term loss_quant = lambda_quant * MSE(p, target): CURRENT uses the argmax one-hot, BH-C uses the
      balanced one-hot. This term already has the form of eq. 9's gamma (U - B) pull (gradient 2 lambda_quant (p - B) / numel), so BH-C
      changes one factor, namely which one-hot the head is pulled toward, at the CURRENT strength lambda_quant 0.05. The Bi-half image
      release uses gamma 6 on a different scale (binary codes of a linear layer). No dose is tuned.
- Evaluation, extraction and every scorer keep the head argmax.

## 2.2 Implementation and checks
Done before this file, in a sandbox copy only (the real tree is untouched while the RLA chain runs):
- Flag --codon_bihalf {off, codeword} in config / model / loss / trainer (patch script scratchpad/patch_bhc.py).
- Function model_siglip2.bihalf_codeword_assign: POT 0.9.6 ot.emd, deterministic, no random state.
- The startup validator refuses: lambda_quant 0, the global gate on, codon_residual_gamma != 0, routed codon input, Gumbel on, the codon text
  anchor and a fixed concept codebook.
- Monitoring columns (training forwards, no gradient):
  - train_bihalf_changed: share of entries whose balanced base differs from the head argmax.
  - train_bihalf_maxshare: largest base share of the balanced code, mean over the 15 positions.
  - train_bihalf_maxshare_argmax: the same for the head argmax.
  - train_bihalf_split_rows: split EMD rows per position.
- tests/test_codon_bihalf.py, 18 tests:
  - the pure assignment: equals a brute-force optimum, exact quarters when possible, unchanged when the argmax is already balanced, same
    codeword -> same base under rounding noise, the tie rule, no random state;
  - the parser and the validator;
  - the model forward with the flag off, on, and in eval;
  - the loss target and its gradient 2 (p - B) / numel.
- Related existing tests: 169 passed.
- Mutation battery: 13 / 13 detected.

To do after the RLA chain ends (no source edit before):
- Apply the identical patch with nothing running.
- Full suite (suite28) against the suite27 failed set.
- G1V10 = CURRENT unchanged under the new source: Flickr epochs 0-1 equal to the stored CURRENT log; args = G1V9 + codon_bihalf off. It is
  the parser reference of BHC.
- BHC smoke:
  - args = the reference + the flag; finite epochs;
  - train_bihalf_maxshare > 0 on every epoch (the path runs);
  - train_loss_quant at epoch 0 differs from CURRENT (the target changed);
  - the five scorers parse.
- Cell guards from the smoke (formula of PREREGISTRATION.md section 5).

## 2.3 Arm, readings, verdict
- Arm BHC = CURRENT + --codon_bihalf codeword. Seed 42 x COCO / NUS / Flickr, through this stage's run_step.sh / compare_step.py /
  check_step.py. BHC joins the monotone list: the deployed DNA is still a function of the codeword. Before side = CURRENT seed 42, with the
  42-44 range.
- Verdict: the unchanged PREREGISTRATION_U2 reference screen, as for every V8 arm.
- Mechanism readings named now. They are reported, not part of the verdict; the arm's direct target is base balance, not E1.
  - M1: train_bihalf_maxshare_argmax at epoch 0 and at the last epoch. Does the head's own argmax become balanced (toward .25)?
  - M2: codeword -> codon merging. Distinct RAW codons per slot and K -> RAW unique codes on the opt_train DB, against CURRENT.
  - M3: pair collision and P(collision | no shared label) against CURRENT; U1 per axis.
  - M4: mAP@R, decoding AP / coverage, and E1 / N1 per axis (the screen items).
- Limits stated in advance:
  - BH-C acts only on the codeword -> base map. It cannot separate images that share a codeword, so upstream collisions stay.
  - Balance per position does not make the three positions independent; Bi-half states this limitation for its own bits.
  - Fewer codon merges may lower E1 where the merged codewords shared an element.
  - A screen FAIL through item (a) alone would mean "E1 did not rise", not harm.
- No adoption without the user's decision. No dose, epsilon or seed is added after the reading.

## Corrections (2026-11-18 15:42 KST; supervision audit_v8_bhc_rlx_sandbox_20261118; before any BH-C cell; the text above is kept)
Checked at the source before writing. The execution design, the arm and lambda_quant .05 are unchanged.
- 2.1 (ii) / 2.3 "BH-C acts only on the codeword -> base map ... upstream collisions stay": holds only for a FIXED model (images with the
  same codeword get the same head output). During training the head input is the straight-through quantised token
  (model_siglip2.py: head_src = quantized_tokens, q_out "STE"), so the gradient of loss_quant also reaches the pre-VQ slot tokens and
  the encoder side and can change which codeword an image takes. BH-C is therefore not a head-only training change; its upstream effect
  is part of what the arm measures.
- 2.1 (ii) "this term already has the form of eq. 9's gamma (U - B) pull ... BH-C changes one factor": narrowed. loss_quant
  = lambda_quant * MSE(p, B) applies the form of the pull term of Bi-half eq. 9 to the head probabilities p; its gradient is
  2 lambda_quant (p - B) / numel in p and reaches the logits through the softmax Jacobian. It is not Bi-half eq. 9 itself: in
  Bi-half dL/dB from the task loss passes straight through, while no active CURRENT term reads the balanced straight-through code.
  The config help text was changed to this wording (patch_bhc.py; tree and sandbox otherwise byte-identical to the tested copy).
