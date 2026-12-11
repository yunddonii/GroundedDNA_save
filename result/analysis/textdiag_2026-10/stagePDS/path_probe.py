"""PDS smoke path probe (2026-11-07). Observation only, around the UNCHANGED input probe, entry and trainer:
  path_probe.py --arm PPD|SVPD|STPD|SBPD --out P.json -- <smoke_probe.py> --expect ... --out ... -- <entry.py> --route ... -- train_siglip2.py <args...>
Answers two questions the args cannot answer: does the pooling really read no plan gradient, and did the soft-target branch really run?
Plan (all arms, first 2 train forwards): the model flag, requires_grad of the plan and of the pooled tokens, and the gradient of the pooled local tokens with respect to the plan. No RNG, no write, no .grad.
Soft (soft arms only; the PCM overlay's loss module is never imported here, so the PPD entry's module check stays valid): the local_target and tau each visual NT-Xent call receives, the text target attributes,
the number of _centred_axis_text calls (reached on the text path only inside its axis_soft branch), and the first batch's target self share per axis. The verdict is summarize_pds.py --check-smoke."""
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


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a[0] == "--arm" and a[1] in ("PPD", "SVPD", "STPD", "SBPD") and a[2] == "--out" and a[4] == "--", "usage: see docstring"
    arm, out_path, rest = a[1], a[3], a[5:]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sys.path.insert(0, WT)
    import model_siglip2                                     # same module object the trainer imports by name
    rec = {"arm": arm, "plan": [], "local_calls": 0, "local_targets": [], "local_taus": [], "centred_calls": 0, "text_target": None, "text_tau": None, "first_self_share": None, "first_shape": None}
    cls = model_siglip2.SigLIP2SemanticOTModel; of = cls.forward

    def forward(self, *x, **k):
        o = of(self, *x, **k)
        if self.training and len(rec["plan"]) < 2:
            rec["plan"].append(plan_record(self, o))
        return o
    cls.forward = forward

    if arm != "PPD":
        import loss_siglip2                                  # the storage entry imports this module by name
        L = loss_siglip2.DNACodonHashLoss; oc, ol = L._centred_axis_text, L._loss_cibhash_visual_per_codebook

        def centred(self, t):
            r = oc(self, t); rec["centred_calls"] += 1
            if rec["first_self_share"] is None:
                rec.update(first_self_share=target_self_share(r.detach(), .1), first_shape=list(r.shape), text_target=str(self.text_hash_ntxent_target), text_tau=float(self.text_hash_ntxent_target_tau))
            return r

        def local(self, *x, **k):
            rec["local_calls"] += 1
            for key, field in (("local_target", "local_targets"), ("local_target_tau", "local_taus")):
                if k.get(key) not in rec[field]:
                    rec[field].append(k.get(key))
            return ol(self, *x, **k)
        L._centred_axis_text = centred; L._loss_cibhash_visual_per_codebook = local

    def dump():
        tmp = out_path + ".tmp"; json.dump(rec, open(tmp, "w"), indent=0); os.replace(tmp, out_path)
    atexit.register(dump)
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")
