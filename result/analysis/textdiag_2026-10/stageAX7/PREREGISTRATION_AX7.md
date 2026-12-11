# Stage AX7 — caption pilot of the COCO-scheme axes on three datasets (pre-registration, written before any generation)

Origin: user order 2026-12-02 night, verbatim: "세 데이터셋에 대해서 COCO 안으로 caption 500장 pilot 진행하자". Schema = axis_schema_proposal
v2 c79771fd §3 (main entity / supporting entity + minimal link / activity or state of the main entity / physical setting), applied unchanged
to COCO, NUS-WIDE and MIRFLICKR-25K. Prompt stageAX7/prompt_v7.txt (sha 50c1bb65), generator tools/qwen3_axes_v7.py (copy of qwen3_axes_v6.py;
diff: prompt / fields / opt_train rows / COCO image root / NONE rule), Qwen3-VL-8B-Instruct, greedy, one sampled retry on a bad row (as v6).
Rows: 500 opt_train rows per dataset, numpy default_rng(20261202) (validation rows never used). No training, no cache, no prompt change
after seeing outputs (a revision would be a new version with its own pilot, reported).

Format gate (per dataset): rows with a missing field or none / n/a after the retry <= 1 %; otherwise reported as a failed pilot, no re-run.
Descriptive readings, v7 vs the existing v6 captions of the SAME 500 rows (COCO r3a, NUS / Flickr r1), no pass / fail:
1. share of each "not identifiable" value per field (and 'plain backdrop' in the setting field);
2. genericness: share of the top-1 and top-10 phrases per field;
3. cross-field similarity: mean CLIP ViT-B/16 text cosine between the four field captions of an image (raw, no whitening);
4. field predictability: uncertainty coefficient between fields (stageAX method, top-30 + other);
5. COCO only (human captions of the same opt_train images, first five): per field share of content words in >= 1 / >= 2 human captions
   (a mention proxy, not an error rate), main entity = human consensus object, partner noun = rule-derived human second object, setting with an
   object noun; appearance words in the main entity; posture-only share of the activity field.
6. cost: images / s per GPU.
Reading: the pilot informs the user's decision (full generation, or a prompt revision as a new version). It does not show retrieval or
collision effects; those need retraining on both bases.
