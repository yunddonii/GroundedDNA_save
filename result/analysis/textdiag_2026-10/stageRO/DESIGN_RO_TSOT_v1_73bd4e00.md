# Student-router arms RO and TSOT — design and pre-registration draft (v1, 2026-12-03; nothing implemented or run)

Origin: user order 2026-12-03 ~01:4x KST, verbatim: "1번과 2번을 동시에 진행해줘." — answering my status list of student-router
candidates: 1 = per-slot readout (head m -> slot m), 2 = Sparse OT in the teacher router only. Read as TWO separate single-change arms run
in parallel on both bases (CURRENT and CPD), not a combined arm (a combination would confound; only on a later user order).
Background: 12-01 student anchors alike (pairwise cos ~.7); 12-02 T1 (sharpen) not met, T2 (teacher attention substituted) closed <= 20 %
of the anchor-similarity gap; 12-02 night CPU readout probe: per-slot readout on fixed attention gave less-alike anchors (COCO .74-.79 ->
.41-.44) closer to the teacher (.51 -> .58) — a probe, not a trained model. 12-02 night review of item 2: teacher-only sparse OT is an
untested design with a train / deploy pooling mismatch.

## Arm RO — per-slot low-rank readout in the student router (model_siglip2.py FreeAnchorRouter, 2173)
- Now: a_m = q_m + sum_n softmax_n(<q_m, W_k LN(k_n)> / sqrt(D)) W_v LN(k_n), W_v [768 x 768] shared, initialised to the identity.
- RO: the shared value map W_v is replaced by a per-slot map W_o^(m) W_c^(m) with W_c^(m) [192 x 768], W_o^(m) [768 x 192]:
  a_m = q_m + W_o^(m) W_c^(m) u_m, u_m = sum_n attn_mn LN(k_n). Queries, W_k, LayerNorm, attention unchanged. 1.18 M parameters (now 0.59 M).
- Init (fixed now): one orthonormal U [768 x 192] from the router's dedicated generator; every slot starts with W_c^(m) = U^T, W_o^(m) = U
  (identical slots at step 0, rank-192 projection instead of the identity — the arm's change, stated). No global RNG is consumed.
- Flag --free_router_readout {shared, per_slot_lowrank} (default shared = bit-identical); --free_router_readout_rank 192.
- Only the student changes; teacher, pooling, losses, deployment pipeline otherwise unchanged.

## Arm TSOT — sparse OT only in the caption-routed (teacher) call
- Now (CURRENT): every router call uses the entropic UOT plan + confidence-adaptive top-p mask; the training forward is caption-routed (its
  plan pools the slots, feeds the Wasserstein term and is the plan-distillation target, postmask); deployment uses the student anchors.
- TSOT: in caption-routed calls only, the plan becomes the quadratic UOT plan of addendum SOT (models/sparse_ot.py, gamma = 400 x current
  Sinkhorn epsilon, as in SOT) and replaces the top-p mask there; caption-free calls (the student-anchor / deployment path, eval) keep the
  entropic plan + top-p exactly as now. So training pooling, Wasserstein and the distillation target become sparse; deployment is unchanged
  (a stated train / deploy pooling mismatch). The student's distillation input stays routing_matrix_premask (entropic), as in SOT.
- Flag --routing_sparse_ot_teacher_only (needs --routing_sparse_ot_gamma_per_eps 400); validator refuses it with SOT-everywhere.

## Cells, bases, length
- Bases: CUR-B (stop-59 CURRENT, nest-verified) and TCX BASE (stop-59 CPD); arms = base + one flag set; seed 42 x COCO / NUS / Flickr;
  stop 59 (primary endpoint COCO e044, NUS / Flickr e009; longer endpoint e059 with its own verdict). 2 arms x 2 bases x 3 datasets = 12 cells.
  Seeds 43 / 44 only by a later decision.

## Endpoints (validation only; pre-registered before any arm result)
- Mechanism (descriptive, RO and TSOT): deployed student-anchor pairwise cosine (mean over slot pairs), plan agreement (student vs teacher,
  pre-mask top slot), patch share per slot.
- Primary (both arms): inappropriate exact shares on the final GF code (COCO: d = 0 pairs below the query's median human-caption similarity,
  Stage CS evaluator; NUS / Flickr: paired-label-valid label-disjoint d = 0 pairs), per-query counts, paired bootstrap vs base, interval < 0.
- Guards (as the CGR draft): own-slot SR precision per local axis >= base - .01; own-slot coverage E1 >= .90 x base; SR A-layer AP per axis
  >= base - .01; legacy val mAP@R >= base - .008 (and GF tie-aware mAP@R reported); P(>= 1 shared label | d = 0) >= base - .01; COCO s@10
  interval not < 0. Descriptive: P(d10 = 0), distinct codes, image-excess of anchors n/a.
- Verdict per arm and base: primary met AND all guards met on >= 2 of 3 datasets = "seed-expansion candidate"; nothing adopted automatically.

## Order
1. supervision review of this draft; 2. isolated implementation (default off; focused tests: default bit-identical, RO shapes / params /
gradient / init identity across slots, TSOT plan sparse only in caption calls and unchanged in caption-free / eval calls, validator), small
paired mutants; 3. apply to the shared tree after the running native-DNA lanes end (they import shared dna_utils), focused regression;
4. one Flickr smoke per arm (2 epochs, real launcher, both flags active as logged); 5. 12 cells; 6. extraction + scoring -> MODI -> report.
