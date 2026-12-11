"""SVT smoke path probe (2026-11-07; from stagePDS/path_probe.py). Observation only, around the UNCHANGED input probe, entry and trainer:
  path_probe.py --arm SV|NDT --out P.json -- <smoke_probe.py> --expect aug0 --out ... -- <entry.py> --route ... -- train_siglip2.py <args...>
Answers what the args cannot: is the plan gradient present (no Plan Detach), which target and temperature inputs does each visual NT-Xent call receive, did the soft branch run.
Plan (first 2 train forwards): the model flag, requires_grad of the plan and of the pooled tokens, and the gradient of the pooled local tokens with respect to the plan. No RNG, no write, no .grad.
Loss: per visual call, split by grad mode: target, target temperature, whether the dynamic branch has its inputs, alpha, skip_global; caption-centring calls split by grad mode; the text target attributes; the first target's self share per axis.
The verdict is summarize_svt.py --check-smoke."""
import atexit, json, os, runpy, sys
import torch

WT = "/home/yschoi/gdna_textdiag"


def plan_record(model, out):
    """Gradient of the pooled local tokens with respect to the plan. None or 0 = the pooling reads the plan without gradient."""
    P, V = out.get("local_routing_matrix"), out.get("semantic_visual_tokens")
    r = {"flag": bool(model.routing_plan_detach_pool), "plan_requires_grad": bool(P is not None and P.requires_grad), "tokens_requires_grad": bool(V is not None and V.requires_grad), "grad_norm": None}
    if r["plan_requires_grad"] and r["tokens_requires_grad"]:
        g = torch.autograd.grad(V[:, 1:].sum(), P, retain_graph=True, allow_unused=True)[0]
        r["grad_norm"] = None if g is None else float(g.norm())
    return r


def target_self_share(ax, tau):
    """ax [B, M, D] the centred unit-norm captions: mean self share of softmax(cos / tau) per local axis, the text-path form with the diagonal."""
    return [float(torch.softmax(ax[:, m].float() @ ax[:, m].float().T / tau, dim=1).diag().mean()) for m in range(1, ax.shape[1])]


def mode():
    return "grad" if torch.is_grad_enabled() else "nograd"


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a[0] == "--arm" and a[1] in ("SV", "NDT") and a[2] == "--out" and a[4] == "--", "usage: see docstring"
    arm, out_path, rest = a[1], a[3], a[5:]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sys.path.insert(0, WT)
    import model_siglip2                                     # same module object the trainer imports by name
    import loss_siglip2                                      # the storage entry imports this module by name
    rec = {"arm": arm, "plan": [], "local_calls": {"grad": 0, "nograd": 0}, "local_targets": [], "local_taus": [], "use_dyn": [], "alpha": [], "skip_global": [], "centred_calls": {"grad": 0, "nograd": 0},
           "text_target": None, "text_tau": None, "first_self_share": None, "first_shape": None}
    cls = model_siglip2.SigLIP2SemanticOTModel; of = cls.forward

    def forward(self, *x, **k):
        o = of(self, *x, **k)
        if self.training and len(rec["plan"]) < 2:
            rec["plan"].append(plan_record(self, o))
        return o
    cls.forward = forward

    L = loss_siglip2.DNACodonHashLoss; oc, ol = L._centred_axis_text, L._loss_cibhash_visual_per_codebook

    def centred(self, t):
        r = oc(self, t); rec["centred_calls"][mode()] += 1
        if rec["first_self_share"] is None:
            rec.update(first_self_share=target_self_share(r.detach(), .1), first_shape=list(r.shape))
        return r

    def local(self, *x, **k):
        rec["local_calls"][mode()] += 1
        if rec["text_target"] is None:
            rec.update(text_target=str(self.text_hash_ntxent_target), text_tau=float(self.text_hash_ntxent_target_tau))
        alpha = float(k.get("dynamic_tau_alpha", 0.0)); seen = {"local_targets": k.get("local_target"), "local_taus": k.get("local_target_tau"), "use_dyn": k.get("text_part_raw") is not None and alpha > 0.0, "alpha": alpha, "skip_global": k.get("dynamic_tau_skip_global")}
        for field, v in seen.items():
            if v not in rec[field]:
                rec[field].append(v)
        return ol(self, *x, **k)
    L._centred_axis_text = centred; L._loss_cibhash_visual_per_codebook = local

    def dump():
        tmp = out_path + ".tmp"; json.dump(rec, open(tmp, "w"), indent=0); os.replace(tmp, out_path)
    atexit.register(dump)
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")
