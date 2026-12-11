"""D1-lite input manifest (2026-11-05; review_contrastive_owner_critique_20261105 section 3). Fixed BEFORE any statistic. Read-only. Records exact inputs, dataset, seed, stage, and what is unavailable."""
import hashlib, json, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; RA = TD + "/stageRA"; O = sys.argv[1]; sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ARR = {"flickr25k": (RA + "/postbio/raw/flickr25k_base_s42.npy", RA + "/postbio/near/flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42__e009.json", "CURRENT Flickr base N9 e009, seed 42"),
       "nus": (RA + "/postbio/raw/nus_base_s42.npy", RA + "/postbio/near/nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s42__e009.json", "CURRENT NUS base N9 e009, seed 42")}
COL = {"coco": RA + "/collision/coco_T10W15_s42.json", "nus": RA + "/collision/nus_base_s42.json", "flickr25k": RA + "/collision/flickr25k_base_s42.json"}
m = {"review": "review_contrastive_owner_critique_20261105 sha ba3565a9", "seed": 42,
     "cohort_A_raw_arrays": {k: {"path": p, "sha256": sha(p), "bytes": os.path.getsize(p), "near_scorer_json": n, "near_sha256": sha(n), "recipe": r, "stage": "RAW 15 bases of deployment forwards; BIOG derived here by the pinned global-first projection",
                                 "row_ids": "NOT stored in the array; identity checked by comparing per-slot same-codon rates with the near scorer on the same rows"} for k, (p, n, r) in ARR.items()},
     "cohort_B_db_summaries": {k: {"path": p, "sha256": sha(p), "stage": "K / RAW / BIOG 5-slot summaries on the opt_train validation DB; no per-row codes, so no 4-local or per-slot statistics"} for k, p in COL.items()},
     "unavailable": {"coco_current_rows": "no stored RAW array for COCO T10W15; postbio/raw/coco_base_s42.npy is the W .05 parent, NOT CURRENT, and is excluded",
                     "codeword_tuple_rows": "no stored per-row codeword arrays; the K stage exists only as DB summaries",
                     "teacher_vs_deployment": "no stored caption-routed code array on matched clean rows; no model forward allowed", "caption_link": "arrays carry no row IDs, so caption tuples cannot be linked; omitted",
                     "excluded_by_scope": "shuffle baselines, MI, triple statistics, gradients, token radii, any sealed or test data, stageT/out"},
     "replay": {"caches": {"flickr25k": "flickr25k_clip_tokens_s1_v6f", "nus": "nuswide_clip_tokens_s1_v6f", "coco": "mscoco_clip_tokens_s1_v6c1f"}, "rows": "16 per dataset: opt_train_rows at np.linspace(0, n-1, 16).astype(int), fixed before running", "no_model": True}}
json.dump(m, open(os.path.join(O, "manifest.json"), "w"), indent=1); print("manifest", sha(os.path.join(O, "manifest.json"))[:8], {k: v["sha256"][:8] for k, v in m["cohort_A_raw_arrays"].items()})
