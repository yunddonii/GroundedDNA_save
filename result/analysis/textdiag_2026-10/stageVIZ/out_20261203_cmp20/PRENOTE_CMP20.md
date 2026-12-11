# PRENOTE CMP20 — CURRENT P vs CPD+RO L, top-10 side by side on VALIDATION codes (written 2026-12-03 13:46 KST)

Written BEFORE any per-query value of this comparison was computed and before any rendering. Not to be changed after
any value is seen; if something below proves impossible, an addendum file (ADDENDUM_CMP20_*.md) explains why and this
file stays as it is.

Why: the user looked at one figure (fig3ro) and felt that CPD+RO's top-10 matches the query's detailed meaning less
well than CURRENT's. This checks that more broadly, side by side. Descriptive only.

Scope: stored VALIDATION codes only (SR attempt-2 population: COCO 1000 validation queries vs 9000 opt_train gallery;
NUS 1050 vs 9450). CPU only; no training, no model forward, no checkpoint, no official-test file, no
stageROT/official/out file. Supervised Koike rows are not used. Script: stageVIZ/fig3cmp.py (new). Outputs only in
stageVIZ/out_20261203_cmp20/.

Reading rules: everything is descriptive and conditional on these validation queries and training seed 42. The query
bootstrap interval is query-sampling variation only, NOT training-seed uncertainty. This is not an adoption test; no
threshold decides anything. Label P@10 / Jaccard use coarse dataset labels; caption similarity uses a fixed text
encoder (all-mpnet-base-v2, Stage CS) as a proxy for human meaning, not human judgement.

## 1. Models (all seed 42, final global-first (GF) 15-nt DNA codes)

Drawn in the figures:
- CURRENT P = stageSR/out/codes_attempt2_20261125/CURRENT_{ds}_s42.npz (the exact file fig3ro's CURRENT row used;
  expected sha256 prefix coco f44f7eb0 / nus 7e3c9d1e). Endpoint P: COCO e044, NUS e009.
- CPD+RO L = stageRO/score/out/codes/{ds}/e059/CPDXBRO_{ds}_s42.npz (the exact file fig3ro's CPD+RO row used; its sha
  must equal its sidecar npz_sha256 and the fig3ro record). Endpoint L: e059.

Context rows (numbers only, not drawn):
- CURRENT L = stageRO/score/out/codes/{ds}/e059/CURB_{ds}_s42.npz   (CURRENT re-run, e059)
- CPD L     = stageRO/score/out/codes/{ds}/e059/CPDXB_{ds}_s42.npz  (CPD base, e059)
- CPD+RO P  = stageRO/score/out/codes/coco/e044/CPDXBRO_coco_s42.npz and .../nus/e009/CPDXBRO_nus_s42.npz
They separate training length (CURRENT P vs CURRENT L), base (CURRENT L vs CPD L) and RO (CPD L vs CPD+RO L).

Every code file: sha256 = its sidecar json npz_sha256; sidecar epoch / dataset / n_query / n_gallery as stated;
population identical to CURRENT P's (q_rows, g_rows, q_paths, g_paths, q_labels, g_labels exactly equal); codes integer
[N, 15] in 0..3 and 100 % valid under dna_utils.bio_constraints.is_valid_batch (fig3ro code_ok).

Positive control for the CURRENT re-run: stageRO/score/out/codes/coco/e044/CURB_coco_s42.npz and
.../nus/e009/CURB_nus_s42.npz must equal CURRENT_{ds}_s42.npz exactly (file sha256 and every array). The result is
reported. If they are not equal this is stated, and the main comparison still uses the fig3ro CURRENT codes.

## 2. Ranking (identical to fig3ro)

Whole 15-nt GF DNA code, nucleotide Hamming distance d (make_figs.ranked: lexsort by (d, perm_rank)); ties broken by
ONE fixed gallery permutation per dataset, produced by replaying make_figs' RNG (numpy default_rng(20261130)) step by
step exactly as fig3ro does (coco permutation, coco 4 fig3 queries, coco codon picks, then nus). Top-10. The replay is
gated: replayed fig3 queries, codon picks and CURRENT top-10 must equal the stored fig3 record
(stageVIZ/out_20261201_gf/figs_record.json), as in fig3ro.

## 3. Eligible queries (make_figs / fig3ro rule)

- COCO: validation queries whose O (>= 1 of the 80 category labels), A (>= 1 action word, consensus >= 2 human
  captions) and L (>= 1 place word, consensus >= 2 human captions) sets are all non-empty (make_figs.axes_for).
  Expected n = 225 (fig3ro record).
- NUS: validation queries with >= 1 label in the object group AND >= 1 label in the scene group (sr_data.GROUPS).
  Expected n = 433 (fig3ro record).
If n differs from these, it is a gate failure (nothing rendered).

## 4. Per-query measures (computed for every eligible query, for all 5 models)

Let top = the 10 ranked gallery items, dist their d. Labels = the dataset label vector of the code file (COCO 80
columns, NUS 21 columns).
- COCO s@10 = stageCS/cs_score.s_at_k(D, S, 10) for that query, where D = nucleotide Hamming matrix [Q, G] and
  S = m_q . m_g from stageCS/out/caption_emb_mpnet.npz (mean_emb as float64; S[q, g] = mean of the pairwise human-caption
  cosines; exactly the ro_primary.py definition). s_at_k is tie-aware (the tie group at rank 10 fills the remaining places
  with its mean), so it does not depend on the tie permutation.
- label P@10 = fig3ro mean_p10 per-query value: make_figs.relevant(labels, q, top) gives True (>= 1 shared label) /
  False / None (gallery item unlabelled); P@10 = mean over the non-None items; undefined if all 10 are None.
- mean label Jaccard@10 = mean over the same labelled top-10 items of |Lq & Lg| / |Lq | Lg| (full label vector);
  unlabelled items are skipped as in P@10; undefined if none is labelled.
- d1 = d of the nearest gallery item (= dist[0] = min over the gallery).
- n_d0@10 = number of the top-10 items at d = 0 (= min(10, #gallery items at d = 0)).
NUS: label P@10, Jaccard@10, d1, n_d0@10 (no caption similarity on NUS).

Secondary (recorded, reported, clearly marked; not drawn from):
- COCO s@10 over ALL 1000 validation queries (the RO score's population; needed for control (b)).
- COCO shown-10 caption similarity = mean of S[q, g] over the 10 displayed items (permutation order). It equals s@10
  unless a tie group crosses rank 10; reported so the per-image values in the figure can be related to s@10.

## 5. Aggregates (all eligible queries, per dataset)

- Mean per model over the eligible queries where the measure is defined (n stated).
- Paired difference X - CURRENT P over the queries where both are defined: mean; 95 % interval by paired query
  bootstrap = cs_score.boot_diff (percentiles 2.5 / 97.5 of the resampled mean difference) with
  idx = numpy default_rng(20261203).integers(0, n, (2000, n)), a fresh generator for every (dataset, measure, comparison).
- Fraction of queries where X is lower / equal / higher than CURRENT P (equal iff |difference| <= 1e-12).
- Comparisons: MAIN  CPD+RO L - CURRENT P.
  Context (vs CURRENT P): CURRENT L - CURRENT P; CPD L - CURRENT P; CPD+RO P - CURRENT P.
  Stepwise (secondary, same statistics): CPD L - CURRENT L (base); CPD+RO L - CPD L (RO); CPD+RO L - CPD+RO P (length
  within CPD+RO).
For d1 and n_d0@10, lower / higher carry no good / bad direction by themselves.

## 6. Controls (all must pass before anything is rendered; any failure -> CMP20_RECORD.FAILED.json, exit 3, no figure)

(a) For the fig3 queries COCO q541 and NUS q579, the CURRENT P and CPD+RO L top-10 lists equal fig3ro's stored
    shown_top10 (stageVIZ/out_20261203_fig3ro/FIG3RO_RECORD.json).
(b) COCO all-1000-query mean s@10: CPD+RO L rounds to 0.3987 and CURRENT P to 0.3952 at 4 decimals (RO tables: CPDXB
    coco e059 arm; CURB coco e044 base). Also checked the same way, for the context rows: CURRENT L 0.3959 (RO_TABLE_CURB
    coco e059 base), CPD L 0.3943 (RO_TABLE_CPDXB coco e059 base), CPD+RO P 0.4039 (RO_TABLE_CPDXB coco e044 arm). The
    absolute difference from the float stored in the RO score json is recorded. The eligible-set s@10 (n 225) is a
    different population from the RO score's (all 1000); this is why the control uses all 1000.
(c) label P@10 eligible means equal fig3ro's P10 record exactly: COCO CPD+RO 0.908889 / CURRENT 0.924000 (n 225); NUS
    CPD+RO 0.917783 / CURRENT 0.914088 (n 433).
Plus fig3ro's replay gates (section 2), the input checks (section 1) and the eligible n (section 3).

## 7. Visual sample (fixed here, before rendering)

20 queries per dataset drawn uniformly at random without replacement from the eligible set (the sorted index array of
section 3) with ONE generator numpy default_rng(20261203): rng.choice(eligible_coco, 20, replace=False) first, then
rng.choice(eligible_nus, 20, replace=False) from the same generator. The draw order is the layout order. They need not
include the fig3 queries. (The bootstrap generators of section 5 are separate fresh generators.)

## 8. Figure layout

Per dataset 4 PNGs, CMP20_{ds}_{k}.png, k = 1..4, page k = draw positions 5k-4 .. 5k.
Each query block: the query image (blue border) with, in its title, q_index and its first human caption (COCO; the first
caption of that image in captions_*2014.json order, as sr_data.coco_captions returns them) or its labels (NUS); the
query's labels under it (COCO). Then two rows of top-10: row 1 CURRENT P, row 2 CPD+RO L. Under each retrieved image:
d, and its labels (up to 3, labels shared with the query listed first, "+n" for the rest); for COCO also s = S[q, g]
(the caption similarity used in s@10). Border green if >= 1 shared label, red if none, grey if the item is unlabelled.
Row label: model and endpoint, that query's P@10 for that model, and for COCO its s@10. Header text: validation split,
seed 42, endpoints (CURRENT P = COCO e044 / NUS e009; CPD+RO L = e059), the sampling rule, the ranking / tie rule, the
border rule, "illustrative, not a confirmatory result".

## 9. Outputs

CMP20_{coco,nus}_{1..4}.png; CMP20_RECORD.json (inputs with sha256, this prenote's sha256, controls, per-query values for
all eligible queries and all 5 models, aggregates, drawn query indices, top-10 lists of the drawn queries, images
opened); CMP20_TABLE.md (aggregate table incl. context and stepwise rows; per-query table for the 20 drawn queries per
dataset); script sha256 before and after the run.

## 10. After the run

The PNGs are looked at by one reader (the agent). The visual impression — where CURRENT P and CPD+RO L differ in what a
human would notice (scene, action, setting, number of people, objects), and how many of the 20 drawn queries per
dataset look clearly better for each model or similar — is reported separately from the numbers and labelled as one
reader's visual impression.
