## 2026-12-09 [user order "1. entropy-adaptive top-k를 실험해보자." → stage TK arm BU0ETK: CURRENT-BU0 + `--no_routing_adaptive_topp --routing_entropy_adaptive_topk` (router block 4f′: per patch keep the k = clamp(round(exp H(q)), 1, 4) largest slots and rescale to the row mass, instead of the confidence-adaptive top-p mask), 3 datasets × seeds 42/43/44, validation only] 🟡 Pre-registered D1–D4: harm on NUS at P (D2: all three seeds' dmAP@R < 0, mean −.0062); no harm on COCO and Flickr at P; no harm on all three at L. The rule keeps MORE slots than the top-p mask (val effective k at P: COCO 2.97 → 3.59, NUS 1.98 → 3.53, Flickr 3.11 → 3.70) and the unique-code ratio falls in all 6 dataset × endpoint cells. Not an adoption; CURRENT-BU0 stays the final recipe

**Source (frozen before the smoke).** `models/semantic_router.py` 7ce93b5c (block 4f′; flag default off); the supervision-20 denominator
fix was applied before freezing (a live row is divided by its actual retained mass; pre-fix ad4eb5a0 kept in `stageTK/design/pre_fix_20261209/`).
`tests/test_stage_tk.py` 88001c7b (46 tests). Full suite ran once on the PRE-fix tree: 121 failed / 2162 passed / 55 skipped / 1 error, failed
and error lists identical to the EK final suite (+45 passed = the new tests) — "no new failure", not "suite PASS". Final tree: focused + related
175 passed; source-mutant battery v2 control 46 passed, 16/16 detected (M16 = the pre-fix denominator). PINS_TK 69dcdb3b (540 paths).

**Smoke (03:01:01–03:06:47, rc 0).** Gate R2 replay (BU0 Flickr s42 command, stop 9, new flag off): log rows 0..9 identical as strings in
every column, e004 / e009 tensors bit-identical (checker-reported). Arm smoke: epoch-0 train effective k 3.9822 vs BU0 3.9768 (passes; the
gap is small because the plan is near-uniform at epoch 0). SMOKE_OK 7224cd8b; checker mutants on copies of the real smoke 15/15.
Disk: the cells floor (27,600 MiB) was not met (21.6 GB); the user chose to delete this session's scratchpad and the conda tarballs
(`stageTK/disk_cleanup_20261209/`, free 20,606 → 29,843 MiB).

**Cells (13:56:28–15:28:20, rc 0, 5512 s).** 9/9 rc 0 (COCO 3542–3584 s, NUS 3645–3701 s, Flickr 1748–1764 s); checker 315/315;
CELLS_OK bddb07f6; `out/table/TABLE_TK.md` 8240039d / `.json` 8b9c83a9; curve `report/epoch_curve_BU0ETK.md` 3a24938e.

| endpoint | dataset | dmAP@R s42 / s43 / s44 | mean dmAP | mean dunique | mean ddead | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|
| P | COCO e044 | −.0046 / +.0091 / +.0040 | +.0028 | −.0123 | −.0010 | T T T T | no harm |
| P | NUS e009 | −.0030 / −.0124 / −.0031 | −.0062 | −.0480 | −.0010 | T F T T | harm |
| P | Flickr e009 | −.0120 / −.0095 / +.0013 | −.0067 | −.0385 | +.0156 | T T T T | no harm |
| L | COCO e059 | −.0041 / +.0183 / −.0074 | +.0023 | −.0124 | −.0021 | T T T T | no harm |
| L | NUS e059 | +.0055 / −.0111 / −.0142 | −.0066 | −.0182 | +.0000 | T T T T | no harm |
| L | Flickr e059 | −.0097 / +.0052 / +.0055 | +.0004 | −.0195 | +.0042 | T T T T | no harm |

Report only (BU0 mean → arm mean, P): val effective k COCO 2.97 → 3.59, NUS 1.98 → 3.53, Flickr 3.11 → 3.70 (L: 2.97 → 3.60,
1.82 → 3.41, 2.68 → 3.42; every seed up); val fraction of patches with one slot NUS .237 → .004; train plan-distill loss lower in all 6
(NUS P .81 → .46) while train pre-mask teacher / student argmax agreement is also lower in all 6 (NUS P .508 → .457); training-EMA effective
codewords mixed (−.98 … +.14). `val_free_plan_agree` = 0 in both arms is the default of a path that is not measured in validation (the
agreement is produced only in the caption-routed training branch), not zero agreement. Curve: NUS mean dmAP@R < 0 at all 12 checkpoints
e004 … e059; COCO mean ≥ −.0003 from e009 on.

**Reading (descriptive).** As specified, k = round(exp H) is a looser mask than BU0's top-p: BU0's per-patch plans have perplexity near
3–4, so the rule keeps 3–4 slots where top-p keeps 1.8–3. The experiment therefore tested less sparsity, and the dataset whose BU0 plan was
sparsest (NUS) lost retrieval at P with every seed. A lower plan-distill loss follows from a changed post-mask target and is not evidence
of better alignment; a larger k is not evidence of better semantics. No causal explanation of the retrieval change is claimed. Scope:
trainer validation RAW-code retrieval and training-EMA usage; not final BIOG 15-nt retrieval, not SR interpretability, no official test.
P and L reuse the same nine runs; harm / no harm is a fixed guard, not a significance or equivalence test.

