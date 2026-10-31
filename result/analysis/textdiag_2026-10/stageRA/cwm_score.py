"""1-3 follow-up (plan v3 §00.4-2, 2026-10-28): run an UNCHANGED post scorer with the deployed router replaced by the codeword-memory
rule, so retrieval (offline_mideval), Slot Specificity (global_stratified), slot structure and Code-to-Word AP can be read for MX / AM.
No training, no source change. The wrapper imports the worktree `model_siglip2` first (the same module object every scorer imports),
wraps SigLIP2SemanticOTModel.__init__ to patch each instance's router, and activates the patch only on deployment forwards
(not training and no caption input -- the criterion global_stratified.py already uses). Then it runs the scorer as __main__.
  D   no patch (positive control: must reproduce the existing scores / the logged eval mAP@R),
  MX  router kernel cost 1 - max_k cos(v_n, e_{m,k}) over the active codewords of local codebook m (same epsilon, UOT, top-p),
  AM  one-hot argmax of the same score, row mass 1/N, no OT ("hard pooling" downstream).
  Q<gamma>  (Stage SOT, 2026-10-29) the deployed router's anchors and keys, but the plan replaced by the quadratically regularised UOT plan
      (stageSOT/qot.py; cost 1 - cos, the run's KL marginals, no top-p), e.g. Q10, Q40.
Fails (exit 3) if a patched mode never fired on a deployment forward. Usage:
  cwm_score.py --mode D|MX|AM -- <scorer.py> <scorer args...>
"""
import os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import torch                                                 # noqa: E402
import torch.nn.functional as F                              # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  worktree module FIRST
assert MS.__file__.startswith(WT + "/"), MS.__file__

L = 4
argv = sys.argv[1:]
assert argv[:1] == ["--mode"] and argv[2:3] == ["--"], "usage: cwm_score.py --mode D|MX|AM -- <scorer.py> <args...>"
MODE, SCORER, REST = argv[1], argv[3], argv[4:]
QGAMMA = float(MODE[1:]) if MODE.startswith("Q") else None
assert MODE in ("D", "MX", "AM") or QGAMMA is not None, MODE
if QGAMMA is not None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageSOT"))
    from qot import qot_plan  # noqa: E402
COUNT = {"deploy_patched": 0, "other_unpatched": 0}


def memory_cos(model, v):
    E = model.quantizer.get_effective_codebooks()[1:1 + L].to(v.dtype)                   # [L, K, D]
    act = model.quantizer.get_effective_active_mask()[1:1 + L].to(v.device).bool()      # [L, K]
    c = torch.einsum("bnd,mkd->bnmk", F.normalize(v, dim=-1), F.normalize(E, dim=-1))
    return c.masked_fill(~act[None, None], -2.0).max(-1).values                         # [B, N, L]


def patch_router(model):
    orig = model.router.forward

    def fwd(*args, **kw):
        if not getattr(model, "_cwm_deploy", False):
            COUNT["other_unpatched"] += 1
            return orig(*args, **kw)
        assert not args, "router called positionally"
        v, t = kw["visual_tokens"], kw["text_part_tokens"]
        assert t.shape[1] == L, t.shape
        COUNT["deploy_patched"] += 1
        if QGAMMA is not None:
            out = dict(orig(**kw))
            assert kw.get("cost_bias") is None and model.router.cost_mode == "one_minus_cos"
            C = (1.0 - F.normalize(v.double(), dim=-1) @ F.normalize(t.double(), dim=-1).transpose(1, 2))
            B_, N_, M_ = C.shape
            a_ = torch.full((B_, N_), 1.0 / N_, dtype=C.dtype, device=C.device); b_ = torch.full((B_, M_), 1.0 / M_, dtype=C.dtype, device=C.device)
            la, lb = getattr(model, "sinkhorn_lambda_a", None), getattr(model, "sinkhorn_lambda_b", None)
            assert lb is not None
            P, _, _ = qot_plan(C, a_, b_, QGAMMA, la, lb, n_outer=40, n_newton=10)
            out["routing_matrix"] = P.to(out["routing_matrix"].dtype)
            return out
        cm = memory_cos(model, v)
        if MODE == "MX":
            cur = F.normalize(v, dim=-1) @ F.normalize(t, dim=-1).transpose(1, 2)
            bias = cm - cur
            if kw.get("cost_bias") is not None:
                bias = bias + kw["cost_bias"]
            kw["cost_bias"] = bias
            return orig(**kw)
        out = dict(orig(**kw))
        P = F.one_hot(cm.argmax(-1), L).to(out["routing_matrix"].dtype) / v.shape[1]
        for k in ("routing_matrix", "routing_matrix_premask"):
            if k in out and out[k] is not None:
                assert out[k].shape == P.shape, (k, out[k].shape)
                out[k] = P
        return out
    model.router.forward = fwd


if MODE != "D":
    _orig_init, _orig_forward = MS.SigLIP2SemanticOTModel.__init__, MS.SigLIP2SemanticOTModel.forward

    def _init(self, *a, **k):
        _orig_init(self, *a, **k)
        assert getattr(self, "router_type", "sinkhorn") == "sinkhorn", self.router_type
        patch_router(self)

    def _forward(self, *a, **kw):
        self._cwm_deploy = (not self.training) and kw.get("cached_text_part_raw") is None
        try:
            return _orig_forward(self, *a, **kw)
        finally:
            self._cwm_deploy = False

    MS.SigLIP2SemanticOTModel.__init__ = _init
    MS.SigLIP2SemanticOTModel.forward = _forward

sys.argv = [SCORER] + REST
try:
    g = runpy.run_path(SCORER, run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
    g = {}
if "MS" in g:
    assert g["MS"] is MS, "the scorer imported a different model_siglip2 module object"
assert sys.modules["model_siglip2"] is MS
print(f"[cwm] mode {MODE}: deployment router calls patched {COUNT['deploy_patched']}, other router calls {COUNT['other_unpatched']}", flush=True)
if MODE != "D" and COUNT["deploy_patched"] == 0:
    print("[cwm] the patch never fired on a deployment forward", flush=True); sys.exit(3)
