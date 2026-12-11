"""Router screen R0-R3 (2026-11-02; supervision router_cbm_review_20261102.txt). No training, no source change. Runs an UNCHANGED scorer with the
DEPLOYMENT router plan replaced (patch active only on eval forwards without caption input, the criterion cwm_score.py / postbio_score.py use):
  R0  no patch (positive control: must reproduce the existing scores)
  R1  the SAME UOT plan with every post-plan sparsification removed: routing_matrix := routing_matrix_premask (in the working recipe the only
      post-plan mask is the confidence-adaptive top-p; topk / topp / ambiguity / perplexity / codebook-choice / sparse-OT are asserted off)
  R2  per image, spherical k-means (K = 4) on the SAME routing keys (deterministic init, 20 iterations); cluster key = mean of member keys;
      the SAME UOT (1 - cos cost, epsilon, lambda_a / lambda_b, iterations, the router's own _log_sinkhorn) between the K clusters and the 4
      anchors with cluster mass = member count / N; the cluster plan is lifted to patches (P[n, m] = P_c[c(n), m] / |c(n)|); no post mask.
  R3  the same with K = 8.
Values, anchors, codebooks, codon heads, projection and IDs are unchanged (pooling uses the model's value tokens with the replaced plan).
Internal control on EVERY patched call: the re-implemented UOT on all N patches (one patch per cluster) must equal routing_matrix_premask
(max abs difference recorded; exit 4 if > 1e-5). Exit 3 if the patch never fired.
  rk_score.py --mode R0|R1|R2|R3 -- <scorer.py or stageRA/postbio_score.py ...> <args...>"""
import json, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import torch                                                 # noqa: E402
import torch.nn.functional as F                              # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  worktree module FIRST
from models.semantic_router import _log_sinkhorn             # noqa: E402
assert MS.__file__.startswith(WT + "/"), MS.__file__

argv = sys.argv[1:]
assert argv[:1] == ["--mode"] and argv[2:3] == ["--"] and argv[1] in ("R0", "R1", "R2", "R3"), "usage: rk_score.py --mode R0|R1|R2|R3 -- <scorer> <args>"
MODE, REST = argv[1], argv[3:]
K_OF = {"R2": 4, "R3": 8}
ST = {"patched": 0, "other": 0, "rows": 0, "ctrl_maxdiff": 0.0, "empty_reinit": 0, "argmax_agree_vs_R0": 0.0, "slot_mass": [0.0] * 4,
      "cluster_size_min": None, "cluster_size_mean_max": 0.0}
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
        vm = kw.get("visual_mask"); assert vm is None or bool(vm.all()), "partial visual masks are not handled"
        Pn = uot(v, t, torch.full((B, N), 1.0 / N, device=v.device, dtype=v.dtype), kw, model.router)        # internal control
        ST["ctrl_maxdiff"] = max(ST["ctrl_maxdiff"], float((Pn - Ppre).abs().max()))
        if MODE == "R1":
            P = Ppre
        else:
            K = K_OF[MODE]; a = kmeans_sph(v, K); oh = F.one_hot(a, K).to(v.dtype); cnt = oh.sum(1)       # [B, N, K], [B, K]
            ck = (oh.transpose(1, 2) @ v) / cnt.clamp_min(1).unsqueeze(-1)                               # [B, K, D] mean member key
            Pc = uot(ck, t, cnt / N, kw, model.router)                                                     # [B, K, M]
            Pc = torch.where((cnt > 0).unsqueeze(-1), Pc, torch.zeros_like(Pc))
            P = torch.gather(Pc / cnt.clamp_min(1).unsqueeze(-1), 1, a.unsqueeze(-1).expand(B, N, Pc.shape[-1]))
            mn = int(cnt.min()); ST["cluster_size_min"] = mn if ST["cluster_size_min"] is None else min(ST["cluster_size_min"], mn)
            ST["cluster_size_mean_max"] += float(cnt.max(1).values.sum())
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
        "empty_cluster_events": ST["empty_reinit"], "cluster_size_min": ST["cluster_size_min"], "largest_cluster_mean": ST["cluster_size_mean_max"] / n}
print("[rk] " + json.dumps(summ), flush=True)
if MODE != "R0" and ST["patched"] == 0:
    print("[rk] the patch never fired", flush=True); sys.exit(3)
if MODE != "R0" and ST["ctrl_maxdiff"] > 1e-5:
    print("[rk] internal UOT control FAILED", flush=True); sys.exit(4)
