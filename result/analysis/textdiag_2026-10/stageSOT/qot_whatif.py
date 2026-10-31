"""Stage SOT step 3 (plan v3 §00.6): training-free what-if — the deployed / caption routers of a trained base checkpoint with the plan
"entropic UOT + confidence-adaptive top-p" replaced by the quadratically regularised UOT plan (qot.py; same cost 1 - cos(key, anchor),
same KL marginal relaxation lambda_a = lambda_b as the run, no top-p), for a grid of gamma. No training, no codebook write, no source
change: the router's forward is wrapped per instance. Held-out training rows, plain cached view, snapshot GDNA_SNAP.
Modes: T (caption routing, original), D (deployment, original), Tq / Dq (same, QOT plan at gamma). Readings (vs T): slots per patch,
plan top-1 agreement and overlap with T, codeword agreement with T (local slots), slot-token cos, COCO GT mass ratios (primary -> 1,
other -> 2). Usage: qot_whatif.py --run RUN [--targets coco_targets_v6c1f.npz] [--n 500] --gammas 1,3,10,30 --out OUT.json
"""
import argparse, json, os, sys

SNAP = os.environ.get("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261028c")
sys.path.insert(0, SNAP); sys.path.insert(0, os.path.join(SNAP, "scripts"))
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import numpy as np, torch, torch.nn.functional as F         # noqa: E402
import model_siglip2 as MS                                   # noqa: E402
import dataloaders as DL                                     # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch    # noqa: E402
from slot_role_probe import parse_args_txt                   # noqa: E402
from qot import qot_plan                                     # noqa: E402

for _m in (MS, DL):
    assert os.path.abspath(_m.__file__).startswith(SNAP + os.sep), _m.__file__
L = 4


def boot(v, B=1000, seed=1234):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(v), (B, len(v)))
    lo, hi = np.percentile(v[ix].mean(1), [2.5, 97.5])
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n": int(len(v))}


def build(args, ckpt, dev):
    a = argparse.Namespace(**vars(args))
    model = MS.SigLIP2SemanticOTModel(a)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k], res.missing_keys[:5]
    apply_inference_epoch(model, ckpt, a)
    model.to(dev).eval(); model.quantizer.update_mode = "frozen_for_diag"
    return model


def patch_router(model, gamma, lam_a, lam_b, stats):
    orig = model.router.forward

    def fwd(*args, **kw):
        out = dict(orig(*args, **kw))
        if gamma is None:
            return out
        v, t = kw["visual_tokens"], kw["text_part_tokens"]
        assert t.shape[1] == L and kw.get("cost_bias") is None and model.router.cost_mode == "one_minus_cos"
        C = (1.0 - F.normalize(v.float(), dim=-1) @ F.normalize(t.float(), dim=-1).transpose(1, 2))          # [B, N, L]
        B, N, M = C.shape
        a = torch.full((B, N), 1.0 / N, device=C.device, dtype=C.dtype); b = torch.full((B, M), 1.0 / M, device=C.device, dtype=C.dtype)
        P, _, _ = qot_plan(C.double(), a.double(), b.double(), gamma, lam_a, lam_b, n_outer=40, n_newton=10)
        P = P.to(out["routing_matrix"].dtype)
        stats.setdefault("cost_gap12", []).append((C.sort(-1).values[..., 1] - C.sort(-1).values[..., 0]).flatten().cpu().numpy())
        for k in ("routing_matrix", "routing_matrix_premask"):
            if k in out and out[k] is not None:
                assert out[k].shape == P.shape, (k, out[k].shape); out[k] = P
        if out.get("ot_cost") is not None:
            out["ot_cost"] = (P * C.to(P.dtype)).sum((1, 2))
        return out
    model.router.forward = fwd


def run_mode(model, tr, idx, with_text, training, dev, bs=50):
    model.train(training); model.quantizer.update_mode = "frozen_for_diag"
    P, I, Z = [], [], []
    with torch.no_grad():
        for s0 in range(0, len(idx), bs):
            smp = [tr[i] for i in idx[s0:s0 + bs]]
            kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev))
            if with_text:
                kw.update(cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev),
                          cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev))
            else:
                kw.update(cached_text_part_raw=None, cached_has_text=None)
            o = model(**kw)
            P.append(o["local_routing_matrix"].float().cpu()); I.append(o["codebook_indices"][:, 1:1 + L].cpu())
            Z.append(o["semantic_visual_tokens"][:, 1:1 + L].float().cpu())
    model.eval()
    return torch.cat(P), torch.cat(I), torch.cat(Z)


def readings(P, I, Z, PT, IT, cov):
    eps = 1e-12; o = {}
    o["codeword_agree_with_T"] = boot((I == IT).float().mean(1).numpy())
    rowp, rowt = P.sum(-1), PT.sum(-1)
    pn, tn = P / rowp.unsqueeze(-1).clamp_min(eps), PT / rowt.unsqueeze(-1).clamp_min(eps)
    both = (rowp > 0) & (rowt > 0)
    o["plan_top1_agree_with_T"] = boot((((pn.argmax(-1) == tn.argmax(-1)) & both).float().sum(1) / both.float().sum(1).clamp_min(1)).numpy())
    o["plan_HI_with_T"] = boot(((torch.minimum(pn, tn).sum(-1) * both).sum(1) / both.float().sum(1).clamp_min(1)).numpy())
    o["slots_per_patch"] = boot(((P > 0).float().sum(-1)).mean(1).numpy())
    o["zero_mass_patches"] = boot((rowp <= 0).float().mean(1).numpy())
    colm = P.sum(1); o["empty_slot_rate"] = boot((colm <= 0).float().mean(1).numpy())
    zn = F.normalize(Z, dim=-1); G = zn @ zn.transpose(1, 2); iu = torch.triu_indices(L, L, 1)
    o["slot_token_cos"] = boot(G[:, iu[0], iu[1]].mean(-1).numpy())
    if cov is not None:
        w = (P / colm.unsqueeze(1).clamp_min(eps)).numpy()
        for name, slot in (("primary", 0), ("other", 1)):
            cv = cov[name]; ok = np.isfinite(cv).all(1) & (np.nan_to_num(cv).mean(1) >= .01) & (np.nan_to_num(cv).mean(1) <= .80) & (colm[:, slot].numpy() > 0)
            o[f"mass_ratio_{name}_slot{slot + 1}"] = boot((w[ok, :, slot] * cv[ok]).sum(1) / cv[ok].mean(1))
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_state_dict.pth")
    ap.add_argument("--targets", default=None); ap.add_argument("--n", type=int, default=500); ap.add_argument("--gammas", default="1,3,10,30")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    lam_a, lam_b = getattr(args, "sinkhorn_lambda_a", None), getattr(args, "sinkhorn_lambda_b", None)
    lam_a = None if lam_a in (None, "None") else float(lam_a); lam_b = None if lam_b in (None, "None") else float(lam_b)
    assert lam_b is not None, "hard column marginals are not supported by qot.py"
    ckpt = os.path.join(a.run, a.ckpt); cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                               load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows); idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    cov = None
    if a.targets:
        Tg = np.load(a.targets); pos = {int(r): j for j, r in enumerate(Tg["rows"])}; idx = [i for i in idx if int(rows[i]) in pos]
    idx = idx[:a.n]
    if a.targets:
        cov = {k: np.stack([Tg[k][pos[int(rows[i])]] for i in idx]).astype(np.float32) for k in ("primary", "other")}
    res = {"run": a.run, "dataset": args.dataset, "rows": len(idx), "snapshot": SNAP, "lam_a": lam_a, "lam_b": lam_b, "modes": {}}
    m = build(args, ckpt, dev); patch_router(m, None, lam_a, lam_b, {})
    PT, IT, ZT = run_mode(m, tr, idx, True, True, dev); PD, ID, ZD = run_mode(m, tr, idx, False, False, dev); del m
    res["modes"]["T"] = readings(PT, IT, ZT, PT, IT, cov); res["modes"]["D"] = readings(PD, ID, ZD, PT, IT, cov)
    for gm in [float(x) for x in a.gammas.split(",")]:
        st = {}; m = build(args, ckpt, dev); patch_router(m, gm, lam_a, lam_b, st)
        P1, I1, Z1 = run_mode(m, tr, idx, True, True, dev); P2, I2, Z2 = run_mode(m, tr, idx, False, False, dev); del m
        res["modes"][f"Tq_{gm:g}"] = readings(P1, I1, Z1, PT, IT, cov); res["modes"][f"Dq_{gm:g}"] = readings(P2, I2, Z2, PT, IT, cov)
        gap = np.concatenate(st["cost_gap12"]); res["modes"][f"Tq_{gm:g}"]["cost_gap_top2_pct"] = [round(float(x), 4) for x in np.percentile(gap, [10, 50, 90])]
    for k, r in res["modes"].items():
        print(k, json.dumps({x: (v["mean"] if isinstance(v, dict) else v) for x, v in r.items()}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
