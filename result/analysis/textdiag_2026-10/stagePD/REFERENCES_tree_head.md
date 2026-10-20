# References for the tree (prefix-conditioned) codon head — addendum K (2026-10-15)

Collected by a delegated literature search; every citation below was checked by that search against a primary source
(arXiv abstract/PDF, PMLR / NeurIPS / CVF / IJCAI / ACM proceedings page, or DOI record). Mechanism notes come from the papers.
Verdict: no paper found that combines all four parts of our head — (1) a separate classifier per prefix applied to different chunks,
(2) hard prefix in the forward pass with straight-through gradients, (3) a uniformity KL on the exact batch joint over all 64 codes,
(4) children initialised as copies of the shared classifier. Each part has close precedents; cite it as a combination of known
pieces, and phrase any novelty as "to our knowledge" (the search was not exhaustive).

## Closest analogues
| paper | mechanism | difference from ours |
|---|---|---|
| Mnih & Hinton, "A Scalable Hierarchical Distributed Language Model", NIPS 21 (2008 proceedings; often cited 2009), pp. 1081–1088 | hierarchical softmax: each non-leaf node has its own vector q_i, P(d_i=1)=σ(r̂ᵀq_i+b_i) — one linear classifier per prefix; tree built from data | binary splits; tree fixed before training; no ST, no uniformity term |
| Morin & Bengio, "Hierarchical Probabilistic Neural Network Language Model", AISTATS 2005, PMLR R5:246–252 | exact product of per-node conditionals, per-node parameters (WordNet tree) | fixed tree, known targets |
| Wang et al., "A Neural Corpus Indexer for Document Retrieval" (NCI), NeurIPS 2022, arXiv 2206.02743 | Prefix-Aware Weight-Adaptive (PAWA) decoder: position-i classifier weights generated from the prefix ("the same token in the same position may have different semantics with different prefixes") | weights from a transformer, IDs fixed offline (hierarchical k-means), supervised, no ST / uniformity |
| Sun et al., "Learning to Tokenize for Generative Retrieval" (GenRet), NeurIPS 2023, arXiv 2304.04171 | jointly learned prefix-dependent IDs, z_t = argmax softmax(d_t·E_t), straight-through, Sinkhorn re-assignment for distinct IDs | one codebook per step (prefix enters via transformer state), Sinkhorn balance instead of exact-joint KL |
| Jin et al., "Language Models as Semantic Indexers" (LMIndexer), ICML 2024, PMLR 235:22244–22259 | per-position codebooks, hard argmax forward / soft backward, contrastive loss separating same-prefix items, T=3 | prefix via transformer; contrastive diversity |
| Gao et al., "Deep Retrieval", arXiv 2007.07203 (no peer-reviewed venue found) | p(c_d \| x, c_<d) per layer, learned path assignment (EM), path-crowding penalty | prefix as input embedding, EM not ST |
| Huijben et al., "Residual Quantization with Implicit Neural Codebooks" (QINCo), ICML 2024, PMLR 235:20682–20699 | codebooks specialised by the previous steps; notes that "a different specialized codebook for each hierarchical Voronoi cell" is ideal but "feasible only for very shallow RQs" — our 4³ case | conditioning on the reconstruction, nearest-neighbour encoding |
| Kalantidis & Avrithis, "Locally Optimized Product Quantization" (LOPQ), CVPR 2014 | first-level cell selects the second-level product quantizer | two levels, offline, non-neural, residuals |
| Dong et al., "Learning Space Partitions for Nearest Neighbor Search" (Neural LSH), ICLR 2020, arXiv 1901.08544 | two-level partition, separate model per bin (16×16), balanced bins | offline labels (KaHIP), supervised, no ST |
| Fahim et al., "Unsupervised Space Partitioning for Nearest Neighbor Search" (USP), EDBT 2023, arXiv 2206.08091 | tree of models, leaf probability = product down the tree, unsupervised balance term | level-by-level training, per-model balance |
| Frosst & Hinton, "Distilling a Neural Network Into a Soft Decision Tree", arXiv 1711.09784 (CEX@AI*IA 2017) | leaf probability = product of splits; per-node penalty pulling the batch-average split to uniform | binary, per-node penalty, not a KL on the exact leaf joint |
| Hu et al., "Learning Discrete Representations via Information Maximizing Self-Augmented Training" (IMSAT), ICML 2017, PMLR 70:1558–1567 | marginal-uniformity H(Y)=log K − KL[p(y)‖U] on mini-batches; for hashing the joint over bits is "intractable", so per-bit entropies + pairwise MI | bits conditionally independent (= our old head); our 64-code joint is computed exactly; direction note: ours is KL(U‖p̄), IMSAT's KL(p̄‖U) |

## Related ideas (dependence through residuals or RNN state rather than classifier selection)
- Lee et al., "Autoregressive Image Generation Using Residual Quantization" (RQ-VAE), CVPR 2022, pp. 11523–11532.
- Rajput et al., "Recommender Systems with Generative Retrieval" (TIGER), NeurIPS 2023, arXiv 2305.05065 (RQ-VAE semantic IDs, two-stage).
- Tay et al., "Transformer Memory as a Differentiable Search Index" (DSI), NeurIPS 2022, arXiv 2202.06991 (offline hierarchical k-means IDs).
- Song et al., "Deep Recurrent Quantization for Generating Sequential Binary Codes" (DRQ), IJCAI 2019, pp. 912–918.
- Gao et al., "Beyond Product Quantization: Deep Progressive Quantization for Image Retrieval" (DPQ), IJCAI 2019, pp. 723–729.
- Shan et al., "Recurrent Binary Embedding ..." (RBE), KDD 2018, pp. 2170–2179.
- Peng et al., "Deep Reinforcement Learning for Image Hashing" (DRLIH), IEEE TMM 22(8):2061–2073, 2020 (sequential bits via RNN agents).
- Lin et al., "Supervised Hashing Using Graph Cuts and Boosted Decision Trees" (FastHash), IEEE TPAMI 37(11), 2015 (bit-by-bit in training only).
- Babenko & Lempitsky, "Tree Quantization ...", CVPR 2015 (a dependency tree between codebooks, not a prefix tree); "Additive Quantization", CVPR 2014.
- Prabhu et al., "Parabel", WWW 2018 (per-node classifiers in a balanced label tree).
- Kontschieder et al., "Deep Neural Decision Forests", ICCV 2015; Karthikeyan et al., "Learning Accurate Decision Trees with Bandit Feedback via Quantized Gradient Descent", TMLR 2022 (hard trees with straight-through).

## Background
- Bengio, Léonard, Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation", arXiv 1308.3432, 2013 (straight-through estimator).
- Larochelle & Murray, "NADE", AISTATS 2011, PMLR 15:29–37; Germain et al., "MADE", ICML 2015, PMLR 37:881–889.
- Ji et al., "Invariant Information Clustering" (IIC), ICCV 2019; Gomes, Krause, Perona, "Discriminative Clustering by Regularized Information Maximization", NIPS 23 (2010); Weiss et al., "Spectral Hashing", NIPS 21 (2008); Lin et al., "DeepBit", CVPR 2016.

## Not fully verified
- Classical tree-structured VQ (child codebook chosen by the parent): Buzo et al. 1980 (IEEE Trans. ASSP 28(5)); Chou, Lookabaugh, Gray 1989 (IEEE Trans. IT 35(2)); Makhoul, Roucos, Gish 1985 (Proc. IEEE 73(11)); Gersho & Gray 1992, ch. 12 — bibliographic records only.
- Lu, Chen, Li, "Hierarchical Recurrent Neural Hashing ...", IEEE TIP 27(1), 2018 — citation confirmed, mechanism not read.
- No citation found for initialising the child classifiers as copies of the shared one.
