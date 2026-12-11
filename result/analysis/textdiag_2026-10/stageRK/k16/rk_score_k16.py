"""Router screen R0-R3 (2026-11-02; supervision router_cbm_review_20261102.txt). No training, no source change. Runs an UNCHANGED scorer with the
DEPLOYMENT router plan replaced (patch active only on eval forwards without caption input, the criterion cwm_score.py / postbio_score.py use):
  R0  no patch (positive control: must reproduce the existing scores)
  R1  the SAME UOT plan with every post-plan sparsification removed: routing_matrix := routing_matrix_premask (in the working recipe the only
      post-plan mask is the confidence-adaptive top-p; topk / topp / ambiguity / perplexity / codebook-choice / sparse-OT are asserted off)
  R2  per image, spherical k-means (K = 4) on the SAME routing keys (deterministic init, 20 iterations); cluster key = mean of member keys;
      the SAME UOT (1 - cos cost, epsilon, lambda_a / lambda_b, iterations, the router's own _log_sinkhorn) between the K clusters and the 4
      anchors with cluster mass = member count / N; the cluster plan is lifted to patches (P[n, m] = P_c[c(n), m] / |c(n)|); no post mask.
  R3  the same with K = 8.
  R4  (2026-11-02, decision_rk_completed_r4) R3 + the CURRENT confidence-adaptive top-p applied to the cluster plan rows (each cluster's
      actual UOT row mass as the normaliser, the same max-probability / entropy signal, min / max, keep rule and row-mass restoration as
      models/semantic_router.py 4e), then lifted. R3 and R4 differ only by this mask. Controls on every call: the same mask function applied to
      the original N-patch premask reproduces the CURRENT routing_matrix; mask-then-lift == lift-then-mask. The cluster UOT is not an exact
      reduction of the patch UOT (the lift adds -sum Q log n_c to the entropy term), so R4 is a cluster-unit comparison, not a noise-only one.
Values, anchors, codebooks, codon heads, projection and IDs are unchanged (pooling uses the model's value tokens with the replaced plan).
Internal control on EVERY patched call: the re-implemented UOT on all N patches (one patch per cluster) must equal routing_matrix_premask
(max abs difference recorded; exit 4 if > 1e-5). Exit 3 if the patch never fired.
  rk_score.py --mode R0|R1|R2|R3 -- <scorer.py or stageRA/postbio_score.py ...> <args...>"""
import json, math, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import torch                                                 # noqa: E402
import torch.nn.functional as F                              # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  worktree module FIRST
from models.semantic_router import _log_sinkhorn             # noqa: E402
assert MS.__file__.startswith(WT + "/"), MS.__file__

argv = sys.argv[1:]
assert argv[:1] == ["--mode"] and argv[2:3] == ["--"] and argv[1] in ("R0", "R1", "R2", "R3", "R4"), "usage: rk_score.py --mode R0|R1|R2|R3|R4 -- <scorer> <args>"
MODE, REST = argv[1], argv[3:]
K_OF = {"R2": 4, "R3": 8, "R4": 16}   # (K16 copy, decision_k16_bounded_screen_20261104) the ONLY algorithm change
ST = {"patched": 0, "other": 0, "rows": 0, "ctrl_maxdiff": 0.0, "empty_reinit": 0, "argmax_agree_vs_R0": 0.0, "slot_mass": [0.0] * 4,
      "cluster_size_min": None, "cluster_size_mean_max": 0.0, "mask_ctrl_maxdiff": 0.0, "lift_order_maxdiff": 0.0,
      "finite_checks": 0, "final_empty_clusters": 0, "final_cluster_slots": 0, "images_with_empty": 0, "empty_row_mass_sum": 0.0, "empty_row_mass_max": 0.0,
      "image_mass_min": None}   # (K16 diagnostics: recorded only; no output-changing computation)


def _fin(name, x):
    """(K16 diagnostic) raise unless every element of x (tensor or scalar) is finite; counts the checks."""
    ok = bool(torch.isfinite(x).all()) if torch.is_tensor(x) else math.isfinite(float(x))
    if not ok:
        raise RuntimeError(f"[rk-k16] non-finite {name}")
    ST["finite_checks"] += 1
    return x
OFF = ("topk_per_patch", "topp_per_patch", "ambiguity_topk_threshold", "codebook_choice_capacity", "cost_bias", "sparse_ot_gamma", "free_part_mask",
       "part_marginal")
OFF_BOOL = ("perplexity_topk", "specificity_weighted_marginal", "centered_consensus_mask", "hard_visual_mask")


def kmeans_sph(x, K, iters=20):
    """x [B, N, D] -> assignment [B, N] long. Deterministic init: the patch most similar to the image's mean key, then farthest-point (lowest
    max-cos to the chosen centres). Empty cluster: keeps its previous centre (counted)."""
    xn = F.normalize(x.float(), dim=-1); B, N, _ = xn.shape
    mean = F.normalize(xn.mean(1, keepdim=True), dim=-1)
    idx = [(xn @ mean.transpose(1, 2)).squeeze(-1).argmax(1)]
    for _ in range(1, K):
        C = torch.stack([xn[torch.arange(B), i] for i in idx], 1)                        # [B, k, D]
        idx.append((xn @ C.transpose(1, 2)).max(-1).values.argmin(1))
    C = torch.stack([xn[torch.arange(B), i] for i in idx], 1)
    for _ in range(iters):
        a = (xn @ C.transpose(1, 2)).argmax(-1)                                          # [B, N]
        oh = F.one_hot(a, K).float()                                                     # [B, N, K]
        cnt = oh.sum(1)                                                                  # [B, K]
        newC = F.normalize(oh.transpose(1, 2) @ xn, dim=-1)
        empty = cnt == 0; ST["empty_reinit"] += int(empty.sum())
        C = torch.where(empty.unsqueeze(-1), C, newC)
    return (xn @ C.transpose(1, 2)).argmax(-1)


def uot(keys, anchors, mass, kw, router):
    """The router's UOT on arbitrary 'visual' units with given row masses. keys [B, U, D], mass [B, U] (sums to 1)."""
    cost = 1.0 - F.normalize(keys, dim=-1) @ F.normalize(anchors, dim=-1).transpose(1, 2)
    eps = float(kw["epsilon_override"]) if kw.get("epsilon_override") is not None else router.epsilon
    B, _, M = cost.shape
    pm = kw.get("part_mask")
    b = torch.full((B, M), 1.0 / M, device=cost.device, dtype=cost.dtype) if pm is None else pm.to(cost.dtype) / pm.to(cost.dtype).sum(1, keepdim=True).clamp_min(1e-12)
    return torch.exp(_log_sinkhorn(-cost / max(eps, 1e-6), torch.log(mass.clamp_min(1e-12)), torch.log(b.clamp_min(1e-12)), num_iters=router.num_iters,
                                   epsilon=eps, lambda_a=kw.get("uot_lambda_a"), lambda_b=kw.get("uot_lambda_b"), free_col_mask=None))


def topp_mask(P, kw):
    """models/semantic_router.py 4e, verbatim in effect: rows of P [B, U, M] masked with the confidence-adaptive top-p, row mass restored."""
    tmin, tmax = float(kw["adaptive_topp_min"]), float(kw["adaptive_topp_max"])
    assert 0.0 < tmin <= tmax < 1.0
    target = P.sum(dim=-1, keepdim=True).clamp_min(1e-12); Pp = P / target; M = P.shape[-1]
    if kw.get("adaptive_topp_use_entropy"):
        ent = -(Pp.clamp_min(1e-12) * Pp.clamp_min(1e-12).log()).sum(-1, keepdim=True)
        sig = (ent / torch.log(torch.tensor(float(M), device=P.device, dtype=P.dtype)).clamp_min(1e-12)).clamp(0.0, 1.0)
    else:
        sig = (1.0 - Pp.max(-1, keepdim=True).values).clamp(0.0, 1.0)
    tau = tmin + sig * (tmax - tmin)
    sp, si = Pp.sort(-1, descending=True); cum = sp.cumsum(-1); prev = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], -1)
    ks = prev < tau; ks[..., 0] = True
    keep = torch.zeros_like(P, dtype=torch.bool).scatter_(-1, si, ks)
    Pm = P * keep.to(P.dtype)
    return Pm / Pm.sum(-1, keepdim=True).clamp_min(1e-12) * target


def patch_router(model):
    orig = model.router.forward

    def fwd(*args, **kw):
        if not getattr(model, "_rk_deploy", False):
            ST["other"] += 1
            return orig(*args, **kw)
        assert not args and model.router.cost_mode == "one_minus_cos"
        assert all(kw.get(k) is None for k in OFF) and not any(kw.get(k) for k in OFF_BOOL), {k: kw.get(k) for k in OFF + OFF_BOOL}
        out = dict(orig(**kw)); v, t = kw["visual_tokens"], kw["text_part_tokens"]
        B, N, _ = v.shape; P0 = out["routing_matrix"]; Ppre = out["routing_matrix_premask"]
        _fin("P0", P0); _fin("Ppre", Ppre)
        vm = kw.get("visual_mask"); assert vm is None or bool(vm.all()), "partial visual masks are not handled"
        Pn = uot(v, t, torch.full((B, N), 1.0 / N, device=v.device, dtype=v.dtype), kw, model.router)        # internal control
        _fin("Pn", Pn)
        ST["ctrl_maxdiff"] = max(ST["ctrl_maxdiff"], _fin("ctrl_maxdiff", float((Pn - Ppre).abs().max())))
        if MODE == "R1":
            P = Ppre
        else:
            K = K_OF[MODE]; a = kmeans_sph(v, K); oh = F.one_hot(a, K).to(v.dtype); cnt = oh.sum(1)       # [B, N, K], [B, K]
            ck = (oh.transpose(1, 2) @ v) / cnt.clamp_min(1).unsqueeze(-1)                               # [B, K, D] mean member key
            Pc = uot(ck, t, cnt / N, kw, model.router)                                                     # [B, K, M]
            _fin("Pc_before_empty_zeroing", Pc)
            _em = (Pc * (cnt == 0).unsqueeze(-1).to(Pc.dtype)).sum((1, 2))                                  # [B] empty-row mass before zeroing
            ST["empty_row_mass_sum"] += float(_em.sum()); ST["empty_row_mass_max"] = max(ST["empty_row_mass_max"], float(_em.max()))
            _ne = (cnt == 0).sum(1); ST["final_empty_clusters"] += int(_ne.sum()); ST["final_cluster_slots"] += B * K; ST["images_with_empty"] += int((_ne > 0).sum())
            Pc = torch.where((cnt > 0).unsqueeze(-1), Pc, torch.zeros_like(Pc))
            lift = lambda Q: torch.gather(Q / cnt.clamp_min(1).unsqueeze(-1), 1, a.unsqueeze(-1).expand(B, N, Q.shape[-1]))
            if MODE == "R4":
                ST["mask_ctrl_maxdiff"] = max(ST["mask_ctrl_maxdiff"], _fin("mask_ctrl", float((topp_mask(Ppre, kw) - P0).abs().max())))
                P = lift(topp_mask(Pc, kw))
                ST["lift_order_maxdiff"] = max(ST["lift_order_maxdiff"], _fin("lift_order", float((topp_mask(lift(Pc), kw) - P).abs().max())))
            else:
                P = lift(Pc)
            mn = int(cnt.min()); ST["cluster_size_min"] = mn if ST["cluster_size_min"] is None else min(ST["cluster_size_min"], mn)
            ST["cluster_size_mean_max"] += float(cnt.max(1).values.sum())
        _fin("P", P); _im = P.sum((1, 2))
        if not bool((_im > 0).all()):
            raise RuntimeError("[rk-k16] an image has zero total routing mass")
        ST["image_mass_min"] = float(_im.min()) if ST["image_mass_min"] is None else min(ST["image_mass_min"], float(_im.min()))
        ST["patched"] += 1; ST["rows"] += B
        ST["argmax_agree_vs_R0"] += float((P.argmax(-1) == P0.argmax(-1)).float().mean(1).sum())
        sm = P.sum(1) / P.sum((1, 2)).clamp_min(1e-12).unsqueeze(-1)
        ST["slot_mass"] = [x + float(y) for x, y in zip(ST["slot_mass"], sm.sum(0))]
        out["routing_matrix"] = P.to(P0.dtype)
        return out
    model.router.forward = fwd


if MODE != "R0":
    _oi, _of = MS.SigLIP2SemanticOTModel.__init__, MS.SigLIP2SemanticOTModel.forward

    def _init(self, *a, **k):
        _oi(self, *a, **k)
        assert getattr(self, "router_type", "sinkhorn") == "sinkhorn", self.router_type
        patch_router(self)

    def _forward(self, *a, **kw):
        self._rk_deploy = (not self.training) and kw.get("cached_text_part_raw") is None
        try:
            return _of(self, *a, **kw)
        finally:
            self._rk_deploy = False
    MS.SigLIP2SemanticOTModel.__init__ = _init; MS.SigLIP2SemanticOTModel.forward = _forward

sys.argv = REST
try:
    g = runpy.run_path(REST[0], run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
assert sys.modules["model_siglip2"] is MS
n = max(ST["rows"], 1)
summ = {"mode": MODE, "patched_calls": ST["patched"], "other_router_calls": ST["other"], "rows": ST["rows"], "ctrl_maxdiff_vs_premask": ST["ctrl_maxdiff"],
        "argmax_agree_vs_R0_postmask": ST["argmax_agree_vs_R0"] / n, "slot_mass_fraction": [x / n for x in ST["slot_mass"]],
        "empty_cluster_events": ST["empty_reinit"], "cluster_size_min": ST["cluster_size_min"], "largest_cluster_mean": ST["cluster_size_mean_max"] / n,
        "mask_ctrl_maxdiff_vs_current": ST["mask_ctrl_maxdiff"], "lift_order_maxdiff": ST["lift_order_maxdiff"],
        "K": K_OF.get(MODE), "finite_checks": ST["finite_checks"], "final_empty_clusters": ST["final_empty_clusters"], "final_cluster_slots": ST["final_cluster_slots"],
        "images_with_empty_cluster": ST["images_with_empty"], "empty_row_mass_sum": ST["empty_row_mass_sum"], "empty_row_mass_max": ST["empty_row_mass_max"],
        "image_routing_mass_min": ST["image_mass_min"]}
print("[rk] " + json.dumps(summ), flush=True)
if MODE != "R0" and ST["patched"] == 0:
    print("[rk] the patch never fired", flush=True); sys.exit(3)
if MODE != "R0" and ST["ctrl_maxdiff"] > 1e-5:
    print("[rk] internal UOT control FAILED", flush=True); sys.exit(4)
if MODE == "R4" and (ST["mask_ctrl_maxdiff"] > 1e-6 or ST["lift_order_maxdiff"] > 1e-6):
    print("[rk] R4 mask control FAILED", flush=True); sys.exit(5)
