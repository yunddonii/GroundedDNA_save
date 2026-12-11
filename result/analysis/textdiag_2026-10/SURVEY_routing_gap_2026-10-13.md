# Literature survey — closing the train/deploy routing gap (2026-10-13)

Produced by a research subagent (web survey, ~45 searches) at the user's request ("웹/학술 DB 전수 조사"); read-only, nothing run.
Items marked "[from memory, not re-verified]" in the body were not confirmed against a source during the session.
The full text follows; a Korean digest with my own checks (section D) is in the chat log of 2026-10-13 and in the MODI design record.

(survey body appended below by the session from the subagent report)

## Session checks on the subagent's open items (section D of the report)
- D1 (anchor space): the deployment anchors are means of codewords; codewords are EMA means of the slot tokens, which are
  transport-weighted means of the ADAPTED patch tokens (visual_adapter output); the router cost compares adapted patch keys with
  anchors in that same D-dim space (semantic_router.py: cost = 1 - cos(v_n, t_n)). Caption anchors are the text adapter's output in
  the same space. So the spaces match; the gap is the SOURCE (one fixed set vs per-image captions), not a space mismatch.
- D2 (level of our path-consistency): codeword-assignment distributions (code level; config.py help for --lambda_path_consistency),
  NOT the transport plan — consistent with the survey's prediction that code-level consistency is too weak.
- D3: the Sinkhorn epsilon schedule and iteration count are shared by both routings (model_siglip2.py _current_sinkhorn_epsilon).
- D4 (measured gap): Stage 3-C fidelity of memory anchors to caption anchors in adapter space .67 (tau .01); d4d6 cos between
  caption-routed and deployed slot tokens .83 (COCO S1v). Direct cos(caption anchor, codebook-mean anchor) per axis not yet measured.

## Subagent report (verbatim)
### Thread 1. Mixture-of-experts routing, OT routing, learned-query routing
1. BASE Layers (Lewis et al., ICML 2021, arXiv 2103.16716): token-expert assignment as balanced linear assignment; our Sinkhorn router is its entropic relaxation; consistency holds only if the affinity function is the same at train/test — ours changes (caption anchors → codeword means).
2. S-BASE / Unified Scaling Laws for Routed LMs (Clark et al., ICML 2022, 2202.01169): Sinkhorn routing against LEARNED expert embeddings used identically at train and test.
3. Selective Sinkhorn Routing (2511.08972): gating from the transport map; intermittent Sinkhorn + cost-matrix NOISE in training, disabled at inference. Untried on our side: anchor-side cost noise matched to the caption/deployment-anchor gap.
4. Expert Choice Routing (Zhou et al., NeurIPS 2022, 2202.09368): experts pick tokens over the batch; does not apply per image / small batches.
5. Soft MoE (Puigcerver et al., ICLR 2024, 2308.00951): learned slot parameter vectors used unchanged at inference; known collapse of slots toward the uniform token average in late layers (our T2 collapse).
6. StableMoE (Dai et al., ACL 2022, 2204.08396): routing fluctuation; stage 1 distil a balanced routing into a lightweight router, stage 2 FREEZE it and train the rest under it. Closest MoE analogue to "losses on the caption-routed forward do not transfer".
7–8. Hash Layers (2106.04426), THOR (ICLR 2022, 2110.04260): fixed/random routing with a consistency loss between two routings is competitive.
9. X-MoE representation collapse (NeurIPS 2022, 2204.09179): cosine routing in a low-dim learned space with learnable temperature.
10–11. Similarity-preserving routers (2506.14038), Latent Prototype Routing (2506.21328): router as clustering against prototypes; label-free relational consistency.
12. Routers in Vision MoE (TMLR 2024, 2401.15969): Sinkhorn expert-choice and soft routers best in vision — our router family is sound; the anchor source is the problem.
13–14. Slot Attention (NeurIPS 2020), Perceiver (ICML 2021): anchors refined iteratively from the image at inference, same iterations at train/test.
15. BO-QSA (ICLR 2023, 2210.08990): learned slot initial queries (with counter-evidence 2305.18890, 2508.05417).
16. MESH (ICML 2023, 2301.13197): slot attention as OT; entropy-minimised Sinkhorn for tie-breaking.
17. Conditional Slot Attention / Grounded Slot Dictionary (ICLR 2024, 2307.09437): a learned discrete dictionary of slot priors selected per image.
18. CTRL-O (CVPR 2025, 2503.21747): language-conditioned slots need the query at inference — warning for our design.
19. DN-DETR / DAB-DETR / DINO: a training-only denoising branch with privileged queries removed at inference.
20. Slot-TTA (ICML 2023): per-scene test-time optimisation; needs a decoder objective.
21. Sinkformers (AISTATS 2022, 2110.11773).
22. Routing-decision distillation (2502.12947; Teacher-Guided Routing for Sparse Vision MoE, CVPR 2026; Balanced KD for MoE, AAAI 2026): distil the transport PLAN into the deployment router.

### Thread 2. Privileged information, modality hallucination, exposure bias
23. Modality Hallucination (Hoffman et al., CVPR 2016): a SEPARATE network imitates the privileged modality's mid-level features.
24. Adversarial Discriminative Modality Distillation (Garcia et al., TPAMI 2020, 1810.08437).
25. Generalized Distillation (Lopez-Paz et al., ICLR 2016, 1511.03643): privileged teacher → student with soft targets; unsupervised extension.
26. Learning to Transfer Privileged Information (Sharmanska et al., 1410.0389).
27. Learning by Cheating (Chen et al., CoRL 2019, 1912.12294): train the privileged agent first, then the student on its OWN states (DAgger-style).
28. Coaching a Teachable Student (CVPR 2023, 2306.10014): output-level consistency too weak when inputs differ; supervise internal representations.
29. Multimodal Distillation for Egocentric Action Recognition (ICCV 2023, 2307.07483).
30. MDA-KD (CVPR 2024, 2403.04245): modality dropout alone induces bias; hidden-layer distillation with a separate adapter for the missing-modality regime — predicts our TD failure.
31. Scheduled Sampling (NeurIPS 2015), DAgger (AISTATS 2011), Scheduled Sampling for Transformers (1906.07651): biased objective; explains our P-mem+SS outcome.
32. Classifier-Free Guidance (2207.12598): a LEARNED null token for the unconditional mode (vs our hand-derived codeword mean).

### Thread 3. Text-trained components deployed without text
33. Mind the Gap (NeurIPS 2022, 2203.02053): modality cones; text and image-derived anchors are not interchangeable.
34. CapDec (EMNLP Findings 2022, 2211.00575): noise-injected text embeddings for text-only training.
35. DeCap (ICLR 2023, 2303.03032) and critiques (2401.02347, 2510.02898): projection limited to the memory distribution — matches our P-mem outcome.
36. C3 (ICLR 2024, 2401.08567): mean-centring per modality + noise ("collapse, corrupt").
37. LAFITE (CVPR 2022, 2111.13792): pseudo-text features synthesised from image features by fixed or learned perturbation.
38. CoOp / CoCoOp (CVPR 2022, 2203.05557) / MaPLe (CVPR 2023): global-feature meta-net gives one shared shift — our predictor's weakness.
39. TPT (NeurIPS 2022, 2209.07511): per-image test-time prompt tuning by entropy; over-confidence risk.
40. UPL (2204.03649): unsupervised prompt learning with balanced CLIP pseudo-labels.
41–42. TAC (ICML 2024, 2310.11989), DUH-EG (ICML 2025): external WordNet-noun guidance for unsupervised clustering/hashing — a caption-free text signal at deployment.
43. GroupViT (CVPR 2022, 2202.11094): text only as a LOSS TARGET; grouping is text-free at inference — the strongest precedent for the K1d0 finding.
44. GLASS (CVPR 2025, 2407.17929): captions only as training-time guidance.
45. MaskCLIP (ECCV 2022, 2112.01071), SCLIP (2312.01597), NACLIP (2404.08181), ClearCLIP (2407.12442): CLIP patch tokens are not text-aligned; use last-layer value / self-self attention features (our S0/S1 dense features).

### Thread 4. Prototype / codebook alternatives to a fixed mean anchor
46–47. SeLa (ICLR 2020, 1911.05371), SwAV (NeurIPS 2020, 2006.09882): learned prototypes + Sinkhorn equipartition across the batch.
48. DINO (ICCV 2021), Why Prototypes Collapse (2510.20108): centering/sharpening and Sinkhorn normalisation against prototype collapse.
49. Codebook-collapse remedies (2307.15139, 2507.10547, 2602.18896): a codeword mean inherits codebook pathologies.
50. Iterative Amortized Inference (Marino et al., ICML 2018): refine a one-shot prediction with a few steps.
51. MS-TTA (2507.00462), TPA (2608.08290): single-step mean-shift / prototype adaptation at test time.
52. PDiscoNet / PDiscoFormer / MPAE (2309.03173, 2407.04538, 2507.11985): text-free part-prototype regularisers (distinct, present, equivariant).
53. FIRe super-features (ICLR 2022, 2201.13182): learned templates + per-feature contrastive + diversity loss, motivated by a train/test mismatch in retrieval.
54–55. Product-Key Memory (NeurIPS 2019, 1907.05242), LOPQ (CVPR 2014): coarse key selects a per-cell codebook/anchor set.
56. Multi-Level Cross-Modal Alignment (AAAI 2024), DPA (2408.08855): align image prototypes to text prototypes without labels.

### Thread 5. Hashing / retrieval
57–58. SPQ (ICCV 2021, 2109.02244), MeCoQ (AAAI 2022, 2109.05205): codeword diversity regulariser needed against degeneration.
59. ExchNet (ECCV 2020), SEMICON (ECCV 2022): part-level hash codes with cross-image feature exchange (supervised).
60. Compositional codes (Shu & Nakayama, ICLR 2018). 61. VTM-UCH (AAAI 2025).
Not found: an exact precedent for text anchors in an OT router at training with fixed anchors at inference.

## Ranked shortlist for our deployment-anchor problem (subagent)
B.1 Two-stage frozen caption-free router with PLAN-level distillation (StableMoE + Learning by Cheating): stage 1 current training + KL(caption-routed plan → caption-free router's plan) per patch; stage 2 freeze the caption-free router, train codebooks/codon heads under caption-free routing only.
B.2 Text-aligned patch keys (MaskCLIP/ClearCLIP value features) as a diagnostic of how much of the .44–.57 disagreement is cost noise. (Our S0/S1/S1v already measured this: dense keys ground better but did not transfer by themselves.)
B.3 Learned anchors initialised from per-axis mean caption embeddings, trained with anchor-space noise (CapDec/C3) and per-modality mean-centring.
B.4 Iterative anchor refinement (Slot-Attention/mean-shift EM steps) identical at train and deploy; testable offline on existing checkpoints.
B.5 Anchor-set dictionary (k-means of caption-anchor tuples, M ≈ 16–64; global key selects a set).
B.6 Per-slot diversity + batch equipartition on the deployment path (needed before any contrastive there).
B.7 Axis-vocabulary deployment anchors (TAC/DUH-EG style WordNet nouns per axis).
B.8 Test-time anchor adaptation (costly; last resort).
Cross-cutting: keep text as a TARGET on the caption-free forward (GroupViT/GLASS), make the caption-routed forward a training-only auxiliary.

## What we tried, and what the literature predicted
TD + path consistency (code level, shared weights) → MDA-KD / Hoffman / StableMoE / Coaching predict no transfer. Training entirely with codebook-mean routing → no text source for axis semantics. DeCap memory / CoCoOp predictor + scheduled sampling → capped by memory distribution, global feature, biased schedule. Temperature from caption similarity → changes the loss, not the routing input. Two-view contrastive on the deployment path → Soft-MoE-style collapse without diversity/equipartition. CTRL-O-style text-conditioned slots → no text-free inference mode.
