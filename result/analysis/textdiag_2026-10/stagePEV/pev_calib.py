"""PEV temperature scales (2026-11-03; directive_sib_pev_20261103.txt section 2), fixed before any PEV outcome. Run through
pev_entry.py --pev off (the overlay supplies the explicit image-call context; nothing else is patched):
  pev_entry.py --pev off -- stagePEV/pev_calib.py --parent PARENT_EPOCH_DIR --ids_json RCP.json
A FRESH-INITIALISATION copy built from the parent's args.txt (torch.manual_seed(random_seed), no checkpoint, eval: no optimizer / EMA /
revival), deterministic first <= 256 opt_train half-A rows of the RC-P split (ids hash-checked), clean cached view, caption-free deployment
forward. At the image quantizer call: alpha = P / sum P, s = (2 v . C - ||C||^2) / D on the 4 local slots, sbar = sum_i alpha s,
  sigma_p = median_{b,m,k} sqrt(sum_i alpha (s - sbar)^2),   sigma_c = median_{b,m} std_k(sbar)   (population std; active codewords).
tau_p = sigma_p, tau_c = sigma_c for BOTH arms -> calib/pev_calib_<dataset>.json. Non-finite or ~0 (< 1e-8) scales are a BLOCKER (exit 2),
never floored. The same statistics on the trained parent (the CURRENT checkpoint, same rows) are archived as a scale-drift REFERENCE only."""
import argparse, hashlib, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageGD"))
import numpy as np, torch                                   # noqa: E402
import global_dna as GD                                     # noqa: E402
import pev_ctx                                              # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

MS = GD.MS
CAP = {}
_orig = MS.SemanticCodebookQuantizer.forward


def _cap(self, z):
    c = pev_ctx.IMAGE_CALL.get()
    if c is not None:
        CAP.setdefault("V", []).append(c["patches"].detach().float()); CAP.setdefault("P", []).append(c["plan"].detach().float())
        CAP["C"] = self.get_effective_codebooks().detach().float().clone(); CAP["active"] = self.get_effective_active_mask().clone()
    return _orig(self, z)


MS.SemanticCodebookQuantizer.forward = _cap


def scales(model, smp):
    CAP.clear()
    with torch.no_grad():
        for b0 in range(0, len(smp), 64):
            s = smp[b0:b0 + 64]
            GD.fwd(model, torch.stack([x["cached_visual_tokens_raw"] for x in s]), torch.stack([x["cached_visual_global"] for x in s]))
        V, P, C, act = torch.cat(CAP["V"]), torch.cat(CAP["P"]), CAP["C"][1:], CAP["active"][1:]
        D = V.shape[-1]; mass = P.sum(1); alpha = (P / mass.clamp_min(1e-6).unsqueeze(1)).transpose(1, 2)        # [B, 4, N]
        S = (2.0 * torch.einsum("bnd,lkd->blnk", V, C) - (C * C).sum(-1)[None, :, None, :]) / D                  # [B, 4, N, K]
        sbar = torch.einsum("bln,blnk->blk", alpha, S)
        sp = (alpha.unsqueeze(-1) * (S - sbar.unsqueeze(2)) ** 2).sum(2).clamp_min(0).sqrt()                       # [B, 4, K]
        a = act.unsqueeze(0).expand_as(sp)
        sigma_p = float(sp[a].median())
        sd = torch.stack([sbar[:, m][:, act[m]].std(-1, unbiased=False) for m in range(sbar.shape[1])], 1)        # [B, 4]
        sigma_c = float(sd.median())
        return {"sigma_p": sigma_p, "sigma_c": sigma_c, "rows": int(V.shape[0]), "zero_mass_columns": int((mass <= 0).sum()),
                "codebook_norm_mean": float(C.norm(dim=-1).mean()), "patch_norm_mean": float(V.norm(dim=-1).mean()),
                "sbar_mean": float(sbar.mean()), "per_slot_sigma_p": [float(sp[:, m][a[:, m]].median()) for m in range(sp.shape[1])],
                "per_slot_sigma_c": [float(sd[:, m].median()) for m in range(sd.shape[1])]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", required=True); ap.add_argument("--ids_json", required=True); a = ap.parse_args()
    torch.set_grad_enabled(False)
    args = parse_args_txt(os.path.join(a.parent, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    rows = rowsA[:256]; smp = [trainset[int(r)] for r in rows]
    torch.manual_seed(int(args.random_seed)); fresh = MS.SigLIP2SemanticOTModel(args).eval()
    f = scales(fresh, smp)
    _, parent, *_ = GD.build(a.parent, "cpu")
    p = scales(parent, smp)
    ok = all(math.isfinite(x) and x > 1e-8 for x in (f["sigma_p"], f["sigma_c"]))
    dg = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest()
    rep = {"dataset": str(args.dataset), "tau_p": f["sigma_p"], "tau_c": f["sigma_c"], "rule": "fresh-init copy, first <=256 half-A clean rows, eval, "
           "sigma_p = median_{b,m,k} sqrt(sum_i alpha (s - sbar)^2), sigma_c = median_{b,m} std_k(sbar) (population), pooled over 4 local slots",
           "fresh_init": f, "trained_parent_reference_only": p,
           "drift_ratio_parent_over_fresh": {"sigma_p": p["sigma_p"] / f["sigma_p"] if f["sigma_p"] else None,
                                             "sigma_c": p["sigma_c"] / f["sigma_c"] if f["sigma_c"] else None},
           "ids": ids, "row_ids_sha256": hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest(), "n_rows": len(rows),
           "parent": a.parent, "seed": int(args.random_seed), "blocker": not ok,
           "sources": {"pev_calib.py": dg(__file__), "model_siglip2(overlay)": dg(MS.__file__), "global_dna.py": dg(GD.__file__)}}
    os.makedirs(os.path.join(HERE, "calib"), exist_ok=True)
    out = os.path.join(HERE, "calib", f"pev_calib_{args.dataset}.json")
    if not ok:
        out = out.replace(".json", "_BLOCKER.json")
    json.dump(rep, open(out, "w"), indent=1)
    print("[pev_calib]", out, json.dumps({k: rep[k] for k in ("dataset", "tau_p", "tau_c", "drift_ratio_parent_over_fresh", "blocker")}), flush=True)
    print("[pev_calib] fresh", json.dumps(f), "| parent", json.dumps(p), flush=True)
    sys.exit(2 if not ok else 0)


if __name__ == "__main__":
    main()
