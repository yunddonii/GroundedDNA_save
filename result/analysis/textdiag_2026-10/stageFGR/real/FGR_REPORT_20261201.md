# FGR detail-condition retrieval, first real run (COCO validation, 2026-12-01; user order item 4, without a human panel by user decision)

**Scope.** COCO train split only: SR validation queries (1000) x opt_train gallery (9000). Not official / sealed test.
Spec spec_real_coco_20261201.json (52dff027, frozen before any ranking); manifest manifest_real_coco_20261201.json (c8edca43).
16 arms: CURRENT / text-OFF seeds 42, 43, 44 and CPD s42 (stored SR attempt-2 codes, e044, final BIOG global-first); 9 baselines,
seed-42 E* validation codes on substitute features, projected by the SAME global-first function (codes/*.json sidecars).

**Conditions** (build_conditions.py): 150 OA = obj:<actor> AND act:<verb> asked with that actor; 100 OS = obj:<category> AND
scene:<place>. Selected from the query's 5 HUMAN captions (>= 2 agree; first actor noun before the verb in the same caption; fixed
light-verb and surface-word exclusions) and the query labels; never training captions or codes. This is caption-based selection, not
a grammatical agent-binding check; the supplemental query check below tests whether the condition holds on the query image.

**Truth.** Object atoms: COCO instance labels (setting1). Action / scene atoms: blind MODEL visual judgement (Qwen2.5-VL-7B-Instruct,
not the training-caption model; greedy; full image; frozen question; no model / rank / query shown). Not human-verified ground truth.
An OA "yes" says that an actor of that category doing the verb is visible; it does not test the patient / theme, the identity of a
particular instance, or relation roles in general (make_annotations.py sets binding_ok only in that sense).

**Judge check** (run1/VALIDITY_20261201.json; fixed set of 600 before any score; balanced yes / no samples):
- objects against the instance labels: yes-precision .975, yes-recall .79 (object atoms in the evaluation use the labels, not the judge);
- action / scene: caption-consensus PROXY agreement .945 / .949 (negatives = caption non-mention). Not a visual ground-truth accuracy,
  not a calibration, and not an error correction of the scores; balanced-sample precision does not transfer to the evaluated population.

**Endpoint.** E1 = share of the top-10 (nucleotide Hamming, fixed model-independent tie permutation) whose AND judgement is yes;
denominator fixed at 10; lower = yes / 10, upper = (yes + unknown) / 10. E2 (AP on the common restricted gallery) is NA: the restricted
gallery was not fully judged.

**Primary result** (run1/FGR_SUMMARY_20261201.md; run1/SCORE_vs_OFF_s42.json; coverage >= .98, so lower ~ upper):

| | OA (150) | OS (100) | all (250) |
|---|---|---|---|
| CURRENT s42 / s43 / s44 | .522 / .503 / .489 | .545 / .544 / .544 | .531 / .520 / .511 |
| text-OFF s42 / s43 / s44 | .466 / .441 / .429 | .484 / .474 / .423 | .473 / .454 / .426 |
| CURRENT - OFF, same seed | +.056 / +.062 / +.060 (all CI > 0) | +.061 / +.070 / +.121 (all CI > 0) | +.058 / +.065 / +.084 (all CI > 0) |

Baselines (one seed; the query-cluster bootstrap does NOT include their training-seed variation): CURRENT 3-seed mean minus
SDC -.023 [-.054, +.005], CroVCA +.010 [-.023, +.042], CIBHash +.014 [-.017, +.044], OH +.052 [+.016, +.088], BiHalf / CIMON /
MLS3RDUH / GreedyHash / HHCH +.117 to +.374 (all set). CPD s42 -.006 [-.028, +.017].
Atom split (run1/FGR_ATOMS_20261201.json): P(action yes | object yes) CURRENT .570-.589, OFF .535-.551, SDC .583, CroVCA .543,
CIBHash .559, OH .498; P(scene yes | object yes) CURRENT .705-.743, OFF .675-.693, SDC .721.

**Supplemental: query-confirmed subset** (supp_query/; secondary reading only, the primary set is unchanged). The same judge on each
condition's query image: OA 130 yes / 20 no / 0 unknown; OS 91 / 9 / 0. On the 221 confirmed conditions: CURRENT - OFF +.065 / +.069 /
+.086 (all CI > 0); OA +.065 / +.067 / +.062; OS +.064 / +.073 / +.122 (supp_query/FGR_SUPP_QUERY_20261201.md).

**Limits.** Model judge, not human; one baseline seed; validation only; conditions limited to what >= 2 human captions agree on; OA
tests actor-category + verb co-occurrence only.
