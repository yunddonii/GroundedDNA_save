# Methodology references for the slot-specific interpretability validation protocol (2026-10-16)

Collected by a delegated literature search; each citation was checked by that search against a primary record (arXiv API / Crossref DOI /
PMLR / NeurIPS / MLSys / ACL Anthology / CVF pages); mechanism notes checked against abstract or full text unless marked. Correction to the
brief: LORL is Findings of ACL 2021.

## 1. Slot-specificity metric (A3: R(m) = log(own-slot lift / other-slot lift))
- Brin, Motwani, Silverstein 1997, "Beyond Market Baskets", SIGMOD '97, 265–276, doi 10.1145/253260.253327 — "interest" = observed / expected; our lift is this ratio. Direct precedent.
- Church & Hanks 1990, "Word Association Norms, Mutual Information, and Lexicography", Comp. Ling. 16(1):22–29 — PMI = log of the same ratio; R(m) is a contrast of two PMIs (the contrast is ours).
- Chen, Li, Grosse, Duvenaud 2018, "Isolating Sources of Disentanglement in VAEs" (MIG), NeurIPS 2018, arXiv 1802.04942 — per-factor gap; ours fixes the slot in advance (stricter).
- Kumar, Sattigeri, Balakrishnan 2018 (SAP), ICLR 2018, arXiv 1711.00848 — latents × factors gap.
- Eastwood & Williams 2018 (DCI), ICLR 2018 — factor × latent importance matrix (our 4×4); assumes true factors (ours are VLM caption words).
- Ridgeway & Mozer 2018 (modularity), NeurIPS 2018, arXiv 1802.05312 — row-wise criterion; report both row and column contrasts of the 4×4.
- Carbonneau et al. 2024, "Measuring Disentanglement: A Review of Metrics", IEEE TNNLS 35(7) — background.
- Bau et al. 2017, "Network Dissection", CVPR 2017, doi 10.1109/CVPR.2017.354 — unit–concept alignment; random rotation removes 80 % of detectors (basis matters).
- Hernandez et al. 2022 (MILAN), ICLR 2022, arXiv 2201.11114 — PMI between text and unit activations; Oikarinen & Weng 2023 (CLIP-Dissect), Mu & Andreas 2020 — background.
- Locatello et al. 2020 (Slot Attention), NeurIPS 2020; Seitzer et al. 2023 (DINOSAUR), ICLR 2023 — exchangeable slots need matching; ours are pre-assigned (contrast).
- Hubert & Arabie 1985 (ARI), J. Classification 2(1) — pair counting vs chance (record only).
- Wang, Mao, Gershman, Wu 2021 (LORL), Findings ACL 2021 — closest object-centric analogue (slots ↔ words).
- Ng, Zhu, Song, Xiang 2024 (ConceptHash), CVPRW 2024, arXiv 2406.08457 — closest hashing precedent (concept-wise sub-codes).

## 2. Text-necessity control (P-TXT)
- Lipton & Steinhardt 2019, "Troubling Trends in ML Scholarship", ACM Queue 17(1) — identify sources of gains.
- Ravichander, Belinkov, Hovy 2021, "Probing the Probing Paradigm", EACL 2021 — properties inherited from pretrained features; call for controls (direct argument for text-OFF).
- Elazar et al. 2021 (Amnesic Probing), TACL 9 — intervention logic; Hewitt et al. 2021 (Conditional probing), EMNLP 2021 — information beyond a baseline.
- Piaggio et al. 2012 (CONSORT non-inferiority), JAMA 308(24); Lakens 2017 (Equivalence Tests), SPPS 8(4) — margins fixed in advance (they pair margins with tests; we use a per-seed rule without a test).
- Vaux, Fidler, Cumming 2012, EMBO Rep. 13(4) — seeds are the independent repeats; image pairs are replicates.
- Meyes et al. 2019, arXiv 1901.08644 — ablation background.

## 3. Axis-permutation control
- Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks", EMNLP-IJCNLP 2019 — selectivity; keep everything but the hypothesised link.
- Adebayo et al. 2018, "Sanity Checks for Saliency Maps", NeurIPS 2018 — retrain on permuted labels; ours is a structured permutation that predicts the effect MOVES.
- Zhang et al. 2017, "Understanding deep learning requires rethinking generalization", ICLR 2017 — evaluate on held-out images.
- Ojala & Garriga 2010, "Permutation Tests for Studying Classifier Performance", JMLR 11 — grounds the shuffled floor; one retrained permutation is a control condition, not a permutation test.
- Shu et al. 2020, "Weakly Supervised Disentanglement with Guarantees", ICLR 2020 — supervision ties a designated latent block to the supervised factor (theory for distribution-matching learners).
- Locatello et al. 2020 (ICML, weakly supervised; ICLR, few labels); Locatello et al. 2019, "Challenging Common Assumptions…", ICML 2019 — unsupervised alignment not identifiable; seeds matter more than models.
- Kulkarni et al. 2015 (DC-IGN), NeurIPS 2015 — the designer's assignment decides the unit's role (no permutation control).
- Not found: a paper that retrains with the supervision-to-slot assignment permuted (our design).

## 4. Code → word decoding
- Alain & Bengio 2016 (linear probes), arXiv 1610.01644; Belinkov 2022, "Probing Classifiers", Comp. Ling. 48(1) — controls; present ≠ used; memorisation.
- Pimentel et al. 2020 (ACL); Voita & Titov 2020 (MDL probing, EMNLP) — probe capacity / random-task caveat.
- Kim et al. 2018 (TCAV), ICML 2018 — random-concept baseline.
- Tamkin, Taufeeque, Goodman 2024, "Codebook Features", ICML 2024 — VQ codes as concept classifiers; App. E.7 warns that post-hoc rules bias results → pre-register vocabulary.
- Yang et al. 2025 (CORTEX), ICML 2025 — concept tokens of VQ image models.
- Koh et al. 2020 (Concept Bottleneck Models), ICML 2020; Oikarinen et al. 2023 (Label-Free CBM), ICLR 2023; Margeloiu et al. 2021; Mahinpei et al. 2021 — concept leakage caveat (off-diagonal cells).
- Zhang et al. 1998 (J. Neurophysiol.); Quian Quiroga & Panzeri 2009 (Nat. Rev. Neurosci.) — Bayesian decoding of discrete responses.

## 5. Pre-registration, per-seed rules
- Bertinetto et al. (eds.) 2021, NeurIPS 2020 Workshop on Pre-registration in ML, PMLR 148.
- Nosek et al. 2018, "The preregistration revolution", PNAS 115(11); Kerr 1998 (HARKing); Simmons et al. 2011.
- Leavitt & Morcos 2020, "Towards falsifiable interpretability research", arXiv 2010.12016.
- Doshi-Velez & Kim 2017, arXiv 1702.08608 — our protocol is functionally grounded (no human study).
- Henderson et al. 2018 (Deep RL that Matters), AAAI; Agarwal et al. 2021 (Statistical Precipice), NeurIPS — argue for intervals/tests (counter-position to our no-test rule).
- Bouthillier et al. 2021 (MLSys); Dodge et al. 2019 (Show Your Work); Colas et al. 2018; Picard 2021 — variance background.
- Weissgerber et al. 2015, PLOS Biol. — show all points for small n; ASA statement 2016; Amrhein et al. 2019; Cumming 2014 — descriptive effect sizes.

## 6. Deployment vs training path (captions as privileged information)
- Vapnik & Vashist 2009, "Learning using privileged information", Neural Networks 22(5–6); Sharmanska et al. 2013, ICCV; Hoffman, Gupta, Darrell 2016 (modality hallucination), CVPR; Chen et al. 2019 (Learning by Cheating), CoRL; Lopez-Paz et al. 2016 (distillation + privileged information), ICLR; Hinton et al. 2015.
- Desai & Johnson 2021 (VirTex); Xu et al. 2022 (GroupViT) — text shapes visual structure.
- Jacovi & Goldberg 2020, ACL — explain the deployed model (faithfulness).
- Not found: an interpretability claim judged under privileged information.

## Expected reviewer objections (from the search)
1. A3: caption words are noisy factors; log-lift unstable for rare words and code base rates; report row AND column contrasts; axes co-occur.
2. P-TXT: removing text also removes loss terms (confound); T needs a rationale; n = 3 without intervals.
3. Permutation: one cyclic permutation of 23; slot asymmetries; criterion fixed in advance (done: addendum N).
4. Decoding: present ≠ used; vocabulary must be pre-registered (done); AP depends on word frequency; leakage.
5. No-test per-seed rule vs Henderson / Agarwal; defend with fixed margins, all seeds shown, replicates ≠ n.
