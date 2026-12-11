# Stage V7 — next design table after step 0 (proposal only, 2026-11-13)

Requested by the supervision audit `research_supervision_20261113/audit_v7_g0_20261113.txt` (491d75f7), section 4 and task 3.
Nothing here is authorised to run. Choosing and starting any arm is the user's decision, after the supervision reviews this table.
Priority (supervision mission): different images that share an element should share the same or a nearby local codon, and the final DNA
alone should let one infer that element reliably. Retrieval is a utility floor, not the goal.

## 1. What step 0 excluded (this setting only)
| setting | evidence | scope of the exclusion |
|---|---|---|
| MEAN anchor (one per slot, every image), raw or centred | G-a FAIL; COCO top-1 primary .37 / .24, other .32 / .12 vs STU .59 / .31 | caption k-means K 64, frozen dense keys, ε .015 or sparse γ 10 / 2 / .5; not learned or shared queries in general |
| NEAR (nearest text centroid) as a training-free drop-in for the student | G-a FAIL (primary −.021, other +.090); same-space caption agreement not higher than STU | untrained centroids on frozen keys; training with NEAR routing is untested |
| step 5 as "patches no slot received" | 0 zero-mass patches under both operators | the definition, not the idea of a global code for residual content |

## 2. Not yet tested (open)
| id | structure | user step | nearest past evidence |
|---|---|---|---|
| U1 | train with NEAR routing (no student; keys / adapter and codebook co-adapt) | 2 | arm S (codebook-mean training routing) lost slot meaning; NEAR itself never trained |
| U2 | text-anchored local codebooks C_m = E_m W_m (E_m frozen caption centroids, W_m learned), CURRENT routing kept | 1 | offline G5 / G6: a text-learned partition raised codon-only decoding AP +.03 … +.08 and NUS S4 to .93, at a retrieval cost −.02 … −.08; text init alone was forgotten under EMA |
| U3 | post-VQ cross / soft-quantised contrastive with caption relations used for exclusion only | 4 | FNE-LEO (pre-VQ exclusion): NUS / Flickr S4 up, action near down on all three |
| U4 | codeword → codon assignment after training with a pairwise distance objective | 4 | G7 Hungarian: decoding +.01 … +.02, retrieval −.013 … −.057; BIO projection edits not separated |
| U5 | global code from assignment ambiguity or a dustbin state | 5 | GR (residual global): collisions ÷1.6 … 2.9, retrieval −.03 … −.05, view agreement down |

## 3. Proposed first single change: U2 (text-anchored local codebooks)
- Why first: it is the only open item that acts on "which images share a codeword" directly through caption concepts, while routing, codon head, projection and losses stay as in CURRENT. The offline G5 / G6 results are its strongest prior; their retrieval cost is the main risk.
- Change (one package, disclosed): local codebooks 1–4 become E_m W_m; E_m = the step-0 centred caption centroids (K 64, opt_train captions only, frozen); W_m 512 → 768 trained by the existing VQ codebook loss instead of the EMA (the EMA cannot update a product). Slot 0, routing (student), codon head, global-first projection, all loss weights unchanged. Default off = bit-identical to CURRENT.
- Checks before any cell: default-off log.csv identity; codeword-index meaning check (the same index in E and in E W keeps its caption cluster: nearest-caption agreement per index on opt_train); usage at init.

## 4. Primary readings (final BIOG unless stated; per local axis; seed-paired against CURRENT)
| id | reading | role |
|---|---|---|
| M1 | P(same codon \| share element) and P(d ≤ 1 \| share element), different images | primary: same element → same / near codon |
| M2 | P(share element \| same codon) with coverage (share of images whose codon has ≥ 5 members), and codon-only decoding AP at hash 0 | primary: decoding from the final DNA, absolute and ranked |
| M3 | P(same codon \| no shared element) per axis; P(collision \| no shared label) and total pair for the whole DNA | unrelated sharing kept apart from intended sharing |
| M4 | M1–M3 at codeword, raw codon and BIOG | where meaning is lost |
| M5 | clean vs aug1 codon agreement per axis | descriptive only; no view is assumed to keep its element |
| G | retrieval mAP@R ≥ CURRENT − .02 on each dataset; ≥ 32 of 64 codewords used per local slot | utility and health floor (new, prospective) |
Old guards (S4, own, AP, near, U/N) are also reported; old failed gates are not relabelled.

## 5. Stop rules (seed 42 screen on COCO, NUS, Flickr; fixed setting, no threshold or K search)
- Stop if M1 (P(d ≤ 1 | share)) does not rise on at least 3 of 4 axes in at least 2 of 3 datasets.
- Stop if M2 precision falls by more than .02 on any axis, or M3 rises by more than 10 % relative on 2 or more datasets.
- Stop if G fails on any dataset.
- Only a passing screen goes to seeds 43 / 44 with the same rule on the 3-seed means.

## 6. Order and cost (estimates, not measured)
1. Tier A text-query evaluation design document (no run) — independent of U2; drafted next for review.
2. U2 implementation + tests + the checks in section 3 (no training).
3. U2 seed-42 screen: 3 cells (COCO N44 ≈ 40 min; NUS / Flickr N9 shorter) + existing scorers. /home has 5.1 GB free; cells would use the /data route.
Each step needs its own pre-registration and the user's go.
