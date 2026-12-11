# CUB-200-2011 for the MAIN table — readiness summary (2026-12-01; review only, nothing started)

The user asked the supervision whether adding CUB to the MAIN table is appropriate. This page lists only what can be checked now.
Nothing was trained, extracted or evaluated. "Generated in the past" is not the same as "usable now".

| item | record | usable now? |
|---|---|---|
| Caption versions | Generators in /home/yschoi/GroundedDNA/tools: qwen3_v6_cub_trainset.py, qwen3_v6b_cub_trainset.py (PROMPT_VERSION v6b_cub), qwen3_v7_cub_trainset.py, qwen3_v7_1_cub_trainset.py (v7_1_cub). Outputs /home/yschoi/GroundedDNA/cache/cub200_qwen_v*_trainset*.jsonl. | **No.** Every cache entry except one 24-image sample (v6) lists with "?" (/data I/O error). |
| Field -> slot mapping | v7.1: global, head/face/eye, bill, wing/back, underparts, tail/legs → the 6 generic keys (tools/qwen3_v7_1_cub_trainset.py:68-74). v6b: head+bill, upperparts+wing, underparts, tail/appendages, pattern/markings. | — |
| 5-slot truncation | dataloaders.py:601-604 keeps the FIRST n text slots when GDNA_NUM_SEMANTIC_PARTS=5. | The current 15-nt model would silently drop v7.1 tail/legs (v6b: pattern/markings). "All six fields used" must not be claimed. A 5-field CUB schema would be a new caption design. |
| Images | /home/yschoi/GroundedDNA/dataset/CUB_200/images | **No.** "Input/output error". There is no CUB copy in /home/yschoi/remote_data_ailab (CIFAR10, Flickr25k, ImageNet100, MSCOCO, NUSWIDE only). |
| Split / loader | dataloaders.py:1315 ImgRtvCUB2011: closed-set, gallery = official train 5994, query = official test 5794. setting_name is ignored. setting1/{train,test,database}.txt exist. | The DML unseen-class split (100 / 100) would be a different protocol. Development must use a train-internal split; test is never used to choose axes, captions or epochs. |
| Baselines | No CUB rows in the 15-nt DNA baseline tables (stored 11-09 records cover COCO / NUS / Flickr). | A common protocol is needed: same split, backbone, input, 15-nt DP / BIO constraint, distance, mAP cutoff, selection budget and seeds for every adopted baseline. Native-bit or float numbers from other papers cannot be copied. |
| Text-OFF control | none on CUB | needed to separate the text-supervision contribution |
| Provenance risks | v7.1 prompt forbids species inference. Whether species / path / label reached the caption input is not verified (inputs unreadable). Official 312 attributes / 15 parts must stay evaluation ground truth. CLIP / VLM pre-training overlap means CUB is not unseen data. | to check when the files are readable |

**What it would show.** Species mAP is evidence of fine-grained retrieval. It is not evidence that within-species parts or
colours are kept, or of slot grounding. The 312 attributes and 15 parts are better suited to that separate question.

**Blocking now:** images and captions are unreadable (/data I/O error), and the 5-slot schema does not fit the existing
6-field captions. No CUB training or official evaluation is started.
