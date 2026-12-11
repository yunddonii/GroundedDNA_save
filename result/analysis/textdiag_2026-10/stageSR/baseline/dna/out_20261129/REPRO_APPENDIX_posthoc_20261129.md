# SRB-DNA reproducibility appendix — POST-HOC check (2026-11-29 04:26:48 KST), not a run-time record

Written after the run (04:08:12–04:15:04 KST) at the supervision's request (groundeddna-ec, F4 / IP3). Everything below was read from the CURRENT source tree at the time above. It is NOT evidence of the bytes imported at execution and does not make the run PIN-supervised or retroactively cleared. The original result JSON SRB_DNA_s42.json (307994c6) is untouched.

## 1. What the run itself recorded
- tool_sha256 in SRB_DNA_s42.json: srb_dna_rescore, srb_score, sr_metrics, sr_axes (4 modules). All four equal the current files (table below).
- Input sha256 for all 18 code files (equal to their audited sidecar records). No import trace, no pre/post PIN, no hash of bio_constraints, of the indirect SR modules or of annotation/lexicon inputs.

## 2. Current source hashes (post hoc)

| module | path | sha256 now | recorded at run time |
|---|---|---|---|
| srb_dna_rescore.py | textdiag_2026-10/stageSR/baseline/dna/srb_dna_rescore.py | 9ac7d08de4b7222e1e7ae9f7bf9ef448d90b8fe8ad2f617076e4656e65a824d5 | yes |
| srb_score.py | textdiag_2026-10/stageSR/baseline/srb_score.py | f91705ec48f580263a395b6bb336cceca2ab283073c69839e33e6cc488e842f3 | yes |
| sr_metrics.py | textdiag_2026-10/stageSR/sr_metrics.py | f2016dcc875e6211a7f90ea481b2b90f25a8c01936589f6cebf1ec3946ae5ec6 | yes |
| sr_axes.py | textdiag_2026-10/stageSR/sr_axes.py | 044f330c31d92698a36a3cc3603442e4aeba052ac3c024cc9c7378a02fd97380 | yes |
| sr_score.py | textdiag_2026-10/stageSR/sr_score.py | 9742a53082ad9965103a8841279955237516dfa1cca4041ba0ea7ab2c8818aa6 | no |
| sr_data.py | textdiag_2026-10/stageSR/sr_data.py | a85ff08971ce19db9f1ba874ca09dc6703e911d6e7d21d84eea1ea1256422282 | no |
| srb_common.py | textdiag_2026-10/stageSR/baseline/srb_common.py | c92582c874d2d6a6834946d994aa841824fcafcb66e0ef109f3790ce8b884c4d | no |
| bio_constraints.py | gdna_textdiag/dna_utils/bio_constraints.py | d523a9a2ee11c976c85a3c0a6fcbd682fd2652053dbff793433bdf30d74b0a59 | no |
| __init__.py | gdna_textdiag/dna_utils/__init__.py | 385d762dc0332908c18c3a5beb1ba9421e51d49a106c4feba967cd70ec2152be | no |

## 3. Projection and constraint settings (read from current source)
- Baseline packbio: `dna_utils.batch_project_to_valid(codes, progress=False)` with every default: policy `dp_base_hamming_v1` (bio_constraints.py:58), GC_MIN_FRAC .40 / GC_MAX_FRAC .60 (:39-40) = 6..9 GC bases of 15, MAX_HOMOPOLYMER_RUN 3 (:41); valid rows are kept unchanged; the caller checked 100 % validity of the output.
- Ours: stored final BIOG codes (stageRA/postbio_score.py MODE BIOG, slot_aware_projection.batch_global_first = global-first tie-break among minimum-edit solutions); not re-projected here.
- Packing: base = 2*b0 + b1 over consecutive pairs of the stored native bits (z >= 0 -> 1), srb_dna_rescore.py:61-65.

## 4. Data inputs read through sr_axes / sr_data (paths only, not hashed here)
- dataset root /home/yschoi/GroundedDNA/dataset (MSCOCO setting1 train.txt, cache image_ids.json / opt_train_rows.npy / train_all_rows.npy), COCO instances annotation, COCO 2014 captions (/home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted), stageSR lexicon_action.txt / lexicon_place.txt.
- Baseline identity evidence is inherited from the SRB sidecars (template f44f7eb0, image-ID / opt_train / train_all metadata hashes); not re-verified here.

## 5. Known gaps of the tool (must be fixed before any reuse)
- No cross-model population/order gate (check_same_population) and no gallery-label alignment check; only internal row/path consistency and query labels.
- Our own input hashes are recorded but not compared with expected identities.
- No dependency pin (bio_constraints, sr_score, sr_data, srb_common, annotation and lexicon inputs), no import trace, no pre/post PIN receipt.
- Minor metadata: `levels` = max observed distance + 1, not the number of distinct occupied distance values.
