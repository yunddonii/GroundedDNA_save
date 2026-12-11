"""SPT smoke path probe (2026-11-08; from stageSVT/path_probe.py). Observation only, around the UNCHANGED input probe, this stage's entry and the unchanged trainer:
  path_probe.py --arm SPT --out P.json -- <smoke_probe.py> --expect aug0 --out ... -- <stageSPT/storage_entry.py> --route ... -- train_siglip2.py <args...>
Answers what the args cannot: the overlay is the loss module, the plan gradient is absent (Plan Detach on), which inputs each visual NT-Xent call receives, and which temperature form really produced the returned loss.
Plan (first 2 train forwards): the model flag, requires_grad of the plan and of the pooled tokens, and the gradient of the pooled local tokens with respect to the plan. No RNG, no write, no .grad.
Loss: per visual call, split by grad mode: target, target temperature, dynamic inputs, alpha, skip_global; caption-centring calls split by grad mode; the text target attributes; the first target's self share per axis; the overlay counters.
On the first HAND_CALLS train calls, the returned value next to hand computations of both forms on the same tensors, under no_grad, drawing no random number. The verdict is summarize_spt.py --check-smoke."""
import atexit, json, os, runpy, sys
import torch
import torch.nn.functional as F

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); HAND_CALLS = 3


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


@torch.no_grad()
def hand_forms(v1, v2, T, ttp, alpha, ax, tau):
    """One call's NT-Xent by hand, in two forms: tau_ij on the local slots, and static T on the local slots. Slot 0 is static instance in both. Returns (dyn, static, tau_min, tau_max over off-diagonal local pairs)."""
    B, M, _ = v1.shape; dv = v1.device; eye = torch.eye(2 * B, device=dv, dtype=torch.bool); pos = torch.cat([torch.arange(B, 2 * B, device=dv), torch.arange(0, B, device=dv)]); dyn, sta, lo, hi = [], [], [], []
    for m in range(M):
        v = F.normalize(torch.cat([v1[:, m], v2[:, m]]), dim=-1, eps=1e-8); s = (v @ v.T).float()
        if m == 0:
            x = F.cross_entropy((s / T).masked_fill(eye, -1e9), pos); dyn.append(x); sta.append(x); continue
        t = torch.cat([ax[:, m], ax[:, m]]).float(); tg = torch.softmax((t @ t.T).masked_fill(eye, -1e9) / tau, dim=1)
        n = F.normalize(ttp[:, m].float(), dim=-1); tij = T * (1.0 + alpha * (n @ n.T).clamp(-1.0, 1.0).repeat(2, 2)).clamp_min(1e-4); off = tij[~eye]; lo.append(off.min()); hi.append(off.max())
        dyn.append(-(tg * F.log_softmax((s / tij).masked_fill(eye, -1e9), dim=1)).sum(1).mean()); sta.append(-(tg * F.log_softmax((s / T).masked_fill(eye, -1e9), dim=1)).sum(1).mean())
    return float(torch.stack(dyn).mean()), float(torch.stack(sta).mean()), float(torch.stack(lo).min()), float(torch.stack(hi).max())


if __name__ == "__main__":
    a = sys.argv[1:]
    assert a[0] == "--arm" and a[1] == "SPT" and a[2] == "--out" and a[4] == "--", "usage: see docstring"
    arm, out_path, rest = a[1], a[3], a[5:]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sys.path.insert(0, WT); sys.path.insert(0, OVL)
    import model_siglip2                                     # same module object the trainer imports by name
    import loss_siglip2                                      # the overlay: this probe imports it first, so the entry's module check is on this object
    rec = {"arm": arm, "loss_file": os.path.realpath(loss_siglip2.__file__), "plan": [], "local_calls": {"grad": 0, "nograd": 0}, "local_targets": [], "local_taus": [], "use_dyn": [], "alpha": [], "skip_global": [], "centred_calls": {"grad": 0, "nograd": 0},
           "text_target": None, "text_tau": None, "first_self_share": None, "first_shape": None, "dyn_shape": None, "hand": [], "counts": None}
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
        ttp = k.get("text_part_raw"); alpha = float(k.get("dynamic_tau_alpha", 0.0)); seen = {"local_targets": k.get("local_target"), "local_taus": k.get("local_target_tau"), "use_dyn": ttp is not None and alpha > 0.0, "alpha": alpha, "skip_global": k.get("dynamic_tau_skip_global")}
        for field, v in seen.items():
            if v not in rec[field]:
                rec[field].append(v)
        if ttp is not None and rec["dyn_shape"] is None:
            rec["dyn_shape"] = list(ttp.shape)
        r = ol(self, *x, **k)
        if torch.is_grad_enabled() and len(rec["hand"]) < HAND_CALLS and ttp is not None and k.get("axis_text") is not None:
            d, s, lo, hi = hand_forms(x[0].detach(), x[1].detach(), max(float(k["temperature"]), 1e-6), ttp.detach(), min(alpha, .999), k["axis_text"].detach(), k["local_target_tau"])
            rec["hand"].append({"returned": float(r[0].detach()), "dyn": d, "static": s, "tau_min": lo, "tau_max": hi})
        return r
    L._centred_axis_text = centred; L._loss_cibhash_visual_per_codebook = local

    def dump():
        rec["counts"] = dict(loss_siglip2.SPT_COUNTS); tmp = out_path + ".tmp"; json.dump(rec, open(tmp, "w"), indent=0); os.replace(tmp, out_path)
    atexit.register(dump)
    sys.argv = rest
    runpy.run_path(rest[0], run_name="__main__")
