# Stage FGR — detail-condition retrieval evaluator (2026-12-01)

**Authorisation.** The user's request was made to the supervision chat and relayed to this agent by groundeddna-77 / 1f with the
verbatim text: "(1) 비판적 검토 (2) 일리가 있다고 판단되면 코드 구현 구체적인 지시". This stage implements B1–B4 of
audit_detail_retrieval_and_latest_orders_20261130: code plus synthetic verification only. There is no real-data evaluation, no
annotation campaign, and no official or sealed data.

**Claim tested (B0).** Does the deployed ranking of the final 15-nt code keep a detail condition (object AND action, object AND
scene)? A positive result would NOT show slot role division, patch grounding or human-level interpretability.

**Files.**

| file | role |
|---|---|
| fgr_core.py | rules: AND / actor binding / tie permutation / E1 top-K with fixed denominator (lower, upper, coverage) / expected-over-ties only with a fully judged boundary group / E2 AP only on a fully judged restricted gallery / cluster paired bootstrap / annotation validation (training captions and CLIP similarity refused as truth) / blind export |
| annotations.schema.json | one record per (image, condition, atom): value yes / no / unknown, binding_ok, evidence_source, annotator, adjudication, blind |
| spec_template.json | the fields to freeze before any ranking is looked at |
| build_detail_eval_manifest.py | ID alignment across models, duplicates, self pairs, train-split membership (official lists never opened), 15-nt range, spec hash |
| score_detail_retrieval.py | E1 and E2 per model and condition, JSON + CSV, paired vs a baseline |
| render_detail_grid.py | top-K grids with judgement borders (image and border helpers reused from stageVIZ) |
| tests/test_detail_eval.py | synthetic checks |

**Verification.**
- tests/test_detail_eval.py: 10 passed. Covered: AND rule; actor binding; unknown bounds with fixed denominator; model-independent
  tie policy and self exclusion; expected-over-ties NA rule; full vs restricted AP denominator; union-only judgement gives no AP;
  paired alignment and clusters; refusal of training text as truth; manifest refusals (order, self pair, outside train split);
  end-to-end paired scoring.
- Four deliberate rule errors in a scratch copy were all detected (4, 1, 1 and 1 failing tests).

**Input contract (v2, supervision f6; the v1 files are kept in v1_preserved/).**
- **One input loader for scorer and renderer** (fgr_core.load_inputs). It refuses:
  - a spec or code file whose sha256 differs from the frozen manifest;
  - a spec.models list that differs from the manifest;
  - query / gallery IDs or order that differ across models;
  - codes that are not a [n, 15] integer array in 0..3;
  - K outside 1..gallery size;
  - an unsupported tie policy or E2 mode (nothing is silently ignored).
- **E2 restricted gallery.** Built ONCE per condition and shared by every model, from either:
  - a fixed ID list given before results (`fixed_id_list`; this is how a small random gallery must be supplied); or
  - frozen reference labels (sha-checked and aligned):
    - `reference_labels_any_shared` = gallery items sharing >= 1 of the query's labels (the v1 rule);
    - `reference_labels_target` = the condition's ONE target object column.
- **Annotation validator** (matches annotations.schema.json v2):
  - evidence type per atom kind: caption mention never judges an action; coco_instances judges objects only;
  - visual judgements must be blind;
  - annotator_kind consistent with the evidence type; a model (Claude) judgement is never reported as human-verified;
  - exactly one final record per (image, condition, atom), duplicates refused;
  - "disputed" is read as unknown;
  - the evidence classes of the judged top-K items are written into every output row.
- **Paired output.** `lower_minus_lower` is named as a difference of lower bounds, NOT a bound of the true difference. The
  conservative range given unknowns is [lower_A - upper_B, upper_A - lower_B]. The query-cluster bootstrap does not remove the
  unknown range or the training-seed uncertainty.
- **v3 (supervision 71).**
  - `spec.models[name]` must name the same bytes as the manifest: `codes_sha256` equal, or `codes` with the same real path.
  - Declared epoch and checkpoint_sha256 are checked against the extraction sidecar when one exists. Any other declaration (seed,
    family, projection) is reported as "declared only".
  - `truth_mode`:
    - `visual_detail` (primary) refuses caption-mention truth for EVERY atom;
    - `mention_proxy` is a separate, explicitly labelled mode.
  - Tests: 17 passed (+2 fixtures: spec / manifest code binding with provenance status; caption mention refused in visual_detail
    and labelled in mention_proxy). The first run of the binding fixture failed because the fixture gave both models
    byte-identical codes. The fixture was fixed; the check itself was unchanged.
- **Tests (v2).** tests/test_detail_eval.py: 15 passed. These are the 10 earlier checks adapted, plus the supervision's three
  counterexamples (changed code file refused; arbitrary evidence / non-blind refused and disputed read as unknown; duplicate
  yes/no refused) and the E2 shared-reference checks (one shared restricted gallery; misaligned reference refused; unsupported
  policies, K and model lists refused).
- **Status.** The evaluator is implemented and synthetically verified. It is not yet a demonstration of detail-condition
  retrieval: independent truth and a fixed real population are still missing.

**Inventory of independent truth (what exists now).**

| dataset | object | action | scene / place |
|---|---|---|---|
| COCO | instance labels / masks — independent, available | only the mention in the 5 human captions — independent but text mention, not a visual judgement; no actor binding | caption mention only |
| NUS | 21 tags | none | tags |
| Flickr | 24 labels; column names supported by user tags | none | labels |

- V-COCO / HICO action-role annotations were not found under /home/yschoi (the search was incomplete, 60 s limit).
- No human visual judgement exists for any detail condition.
- Missing independent truth: action atoms with actor binding, and every E2 restricted gallery. E2 needs a full judgement of the
  restricted gallery.

**Real-run plan (not started).**
- COCO validation queries.
- Conditions fixed before ranking, from the query's own human-caption consensus (object category from instances AND an action
  word named by >= 2 of 5 captions); quota and number fixed from the inventory before results.
- Models: CURRENT vs matched text OFF (same seeds) as primary; baselines in their DNA form as a separate reference.
- Judgement: blind export of the union of every model's top-10 per query, judged on full images by a person. A Claude visual
  judgement may be used only if labelled "not human-verified".
- E2 only on a pre-fixed small random restricted gallery (supplied as `fixed_id_list` before results), judged in full, as a separate population.
