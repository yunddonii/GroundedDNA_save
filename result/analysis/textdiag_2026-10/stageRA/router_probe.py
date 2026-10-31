"""Router analysis (2026-10-22, user question): do the slots read only a few similar patches (the "primary"), so that the OT split is
ambiguous? No training, no buffer update; held-out rows (train_all - opt_train) of the run's cache.

Source = a frozen snapshot of the worktree (GDNA_SNAP, default /home/yschoi/gdna_textdiag_snap/ra_20261022, sha256 list next to it), so the
analysis is not affected by code edits in the live tree.

Routing modes on the same images and checkpoint:
  T  caption-anchor routing (training mode with captions, quantizer frozen) = what the downstream losses saw in training,
  D  deployment (eval, no captions) = the student router for K64ap runs, the codebook mean for OFF runs,
  C  the same checkpoint with the student removed (codebook-mean anchors; diagnostic sibling).
Per image, P = local_routing_matrix [196, 4] (after the confidence-adaptive top-p mask; unbalanced Sinkhorn, so patch and slot totals vary),
w_m = P[:, m] / sum_p P[p, m], a = patch mass P.sum(1) / P.sum(), V = the adapted patch tokens (visual_adapter output = routing keys and
pooled values), X = raw cached CLIP patch tokens:
  patch selection   eff_patch_frac = exp(H(a)) / 196 (1 = every patch carries the same mass), top20_mass = mass of the 39 heaviest patches,
  per slot          eff_frac_m = exp(H(w_m)) / 196, slot_mass_m, max_ratio_m = 196 max_p w_m(p),
  slot overlap      histogram intersection HI(w_m, w_m') = sum_p min (1 = same patches, 0 = disjoint) and cos(w_m, w_m'), mean over pairs;
                    HI(w_m, a) = how much each slot just follows the common patch mass,
  patches/slot      k_p = number of slots a patch reaches after the mask (mean, fraction k = 1),
  feature geometry  mean pairwise patch cosine of X and of V (homogeneity), within- vs across-slot patch cosine (argmax slot labels),
  slot tokens       mean pairwise cosine of z_m = sum_p w_m(p) V_p, against partitions of the SAME V: random equal split, spatial 2 x 2
                    quadrants, cosine k-means (k = 4), uniform weights (= 1),
  spatial           weighted centroid distance between slots (grid units) and weighted spread per slot,
  COCO targets      mass ratio sum_p w_m(p) cov(p) / mean_p cov(p) (chance 1) for the primary / other-object / foreground maps
                    (build_coco_targets.py), per slot and for the patch mass a.
Image-bootstrap 95 % CIs on the main readings. Usage:
  router_probe.py --run RUN [--ckpt epoch_ckpt/e004/model_state_dict.pth] [--targets coco_targets.npz] [--n 1000] [--modes T,D,C] --out OUT.json
"""
import argparse, json, os, sys

SNAP = os.environ.get("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261022")
sys.path.insert(0, SNAP); sys.path.insert(0, os.path.join(SNAP, "scripts"))
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import numpy as np, torch, torch.nn.functional as F         # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  snapshot modules FIRST
import dataloaders as DL                                     # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch    # noqa: E402
from slot_role_probe import parse_args_txt                   # noqa: E402

for _m in (MS, DL):
    assert os.path.abspath(_m.__file__).startswith(SNAP + os.sep), _m.__file__

M = 4
GY, GX = np.divmod(np.arange(196), 14)


def boot(v, B=1000, seed=1234):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(v), (B, len(v)))
    lo, hi = np.percentile(v[ix].mean(1), [2.5, 97.5])
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n": int(len(v))}


def build(args, ckpt, dev, student=True):
    a = argparse.Namespace(**vars(args))
    if not student:
        a.free_router = "none"; a.lambda_plan_distill = 0.0; a.lambda_anchor_distill = 0.0
    model = MS.SigLIP2SemanticOTModel(a)
    if ckpt is not None:
        res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
        bad = [k for k in res.missing_keys if "backbone." not in k]
        assert not bad, bad[:5]
        if student:
            assert not [k for k in res.unexpected_keys if "backbone." not in k], res.unexpected_keys[:5]
        apply_inference_epoch(model, ckpt, a)
    model.to(dev).eval(); model.quantizer.update_mode = "frozen_for_diag"
    assert float(getattr(a, "adapter_dropout", 0.0)) == 0.0
    return model


def pairwise_mean_cos(Z):
    """Z [B, K, D] -> [B] mean cosine over the K(K-1)/2 pairs."""
    Zn = F.normalize(Z.float(), dim=-1); G = Zn @ Zn.transpose(1, 2); K = Z.shape[1]
    iu = torch.triu_indices(K, K, 1)
    return G[:, iu[0], iu[1]].mean(-1)


def group_means(V, lab, K=4):
    """V [B, N, D], lab [B, N] int -> [B, K, D] (empty group -> zeros; reported pairs then use the non-empty ones)."""
    oh = F.one_hot(lab, K).float()                                   # [B, N, K]
    cnt = oh.sum(1).clamp_min(1e-9)
    return (oh.transpose(1, 2) @ V.float()) / cnt.unsqueeze(-1), oh.sum(1) > 0


def kmeans_cos(V, K=4, iters=15):
    """Cosine k-means per image, deterministic farthest-point init from the patch nearest the image mean."""
    Vn = F.normalize(V.float(), dim=-1); B, N, _ = Vn.shape
    mean = F.normalize(Vn.mean(1), dim=-1)
    first = (Vn @ mean.unsqueeze(-1)).squeeze(-1).argmax(-1)          # [B]
    C = [Vn[torch.arange(B), first]]
    for _ in range(K - 1):
        sims = torch.stack([(Vn * c.unsqueeze(1)).sum(-1) for c in C], -1).max(-1).values   # [B, N]
        C.append(Vn[torch.arange(B), sims.argmin(-1)])
    C = torch.stack(C, 1)                                            # [B, K, D]
    for _ in range(iters):
        lab = (Vn @ C.transpose(1, 2)).argmax(-1)
        Cm, ok = group_means(Vn, lab, K)
        C = torch.where(ok.unsqueeze(-1), F.normalize(Cm, dim=-1), C)
    return (Vn @ C.transpose(1, 2)).argmax(-1)


def within_across(Vn, lab, valid):
    """mean patch-patch cosine for pairs with the same / different label among valid patches -> ([B], [B])."""
    G = Vn @ Vn.transpose(1, 2)
    eye = torch.eye(G.shape[1], dtype=torch.bool, device=G.device).unsqueeze(0)
    pv = valid.unsqueeze(2) & valid.unsqueeze(1) & ~eye
    same = (lab.unsqueeze(2) == lab.unsqueeze(1)) & pv; diff = (lab.unsqueeze(2) != lab.unsqueeze(1)) & pv
    w = (G * same).sum((1, 2)) / same.sum((1, 2)).clamp_min(1); x = (G * diff).sum((1, 2)) / diff.sum((1, 2)).clamp_min(1)
    return w, x


def homogeneity(Xn):
    G = Xn @ Xn.transpose(1, 2); N = G.shape[1]
    return (G.sum((1, 2)) - G.diagonal(dim1=1, dim2=2).sum(-1)) / (N * (N - 1))


def run_mode(model, tr, idx, with_text, training, dev, bs=50):
    cap = {}
    h = model.visual_adapter.register_forward_hook(lambda mod, i, o: cap.__setitem__("V", o.detach()))
    model.train(training); model.quantizer.update_mode = "frozen_for_diag"
    per = []
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for s0 in range(0, len(idx), bs):
            smp = [tr[i] for i in idx[s0:s0 + bs]]
            X = torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev)
            kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=X,
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev))
            if with_text:
                kw.update(cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev),
                          cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev))
            else:
                kw.update(cached_text_part_raw=None, cached_has_text=None)
            cap.clear(); o = model(**kw); V = cap["V"].float()               # [B, N, D]
            P = o["local_routing_matrix"].float()                            # [B, N, 4]
            assert P.shape[-1] == M and V.shape[:2] == P.shape[:2], (P.shape, V.shape)
            z_out = o["semantic_visual_tokens"][:, 1:].float()
            per.append(stats(P, V, X.float(), z_out, gen, o["routing_mode"]))
    h.remove(); model.eval()
    return {k: (np.concatenate([p[k] for p in per]) if not isinstance(per[0][k], str) else per[0][k]) for k in per[0]}


def stats(P, V, X, z_out, gen, mode):
    B, N, _ = P.shape; eps = 1e-12
    tot = P.sum((1, 2), keepdim=True).clamp_min(eps)
    a = P.sum(-1) / tot.squeeze(-1)                                     # [B, N]
    Ha = -(a * a.clamp_min(eps).log()).sum(-1)
    colm = P.sum(1)                                                      # [B, 4]
    w = P / colm.unsqueeze(1).clamp_min(eps)                             # [B, N, 4]
    Hw = -(w * w.clamp_min(eps).log()).sum(1)                            # [B, 4]
    iu = torch.triu_indices(M, M, 1)
    HI = torch.minimum(w[:, :, iu[0]], w[:, :, iu[1]]).sum(1)            # [B, 6]
    cosw = F.cosine_similarity(w[:, :, iu[0]], w[:, :, iu[1]], dim=1)    # [B, 6]
    HIa = torch.minimum(w, a.unsqueeze(-1)).sum(1)                       # [B, 4]
    k = (P > 0).float().sum(-1)                                          # [B, N]
    has = P.sum(-1) > 0
    Vn, Xn = F.normalize(V, dim=-1), F.normalize(X, dim=-1)
    lab = P.argmax(-1)
    wi, ac = within_across(Vn, lab, has)
    z = torch.einsum("bnm,bnd->bmd", w, V)
    zcos = pairwise_mean_cos(z)
    perm = torch.stack([torch.randperm(N, generator=gen) for _ in range(B)]).to(P.device)
    rlab = torch.empty_like(perm); rlab.scatter_(1, perm, (torch.arange(N, device=P.device) % M).expand(B, N).contiguous())
    qlab = torch.as_tensor((GY // 7) * 2 + (GX // 7), device=P.device).expand(B, N)
    klab = kmeans_cos(V)
    zr, _ = group_means(V, rlab); zq, _ = group_means(V, qlab); zk, okk = group_means(V, klab)
    wi_k, ac_k = within_across(Vn, klab, torch.ones_like(has)); wi_r, ac_r = within_across(Vn, rlab, torch.ones_like(has))
    gy = torch.as_tensor(GY, device=P.device, dtype=torch.float32); gx = torch.as_tensor(GX, device=P.device, dtype=torch.float32)
    cy, cx = (w * gy[None, :, None]).sum(1), (w * gx[None, :, None]).sum(1)                       # [B, 4]
    spread = ((w * ((gy[None, :, None] - cy[:, None]) ** 2 + (gx[None, :, None] - cx[:, None]) ** 2)).sum(1)).sqrt()
    cdist = ((cy[:, iu[0]] - cy[:, iu[1]]) ** 2 + (cx[:, iu[0]] - cx[:, iu[1]]) ** 2).sqrt().mean(-1)
    c = lambda t: t.detach().cpu().numpy()
    return {"mode": mode, "eff_patch_frac": c(Ha.exp() / N), "top20_mass": c(a.topk(39, dim=-1).values.sum(-1)),
            "eff_frac": c(Hw.exp() / N), "slot_mass": c(colm / colm.sum(-1, keepdim=True)), "max_ratio": c(w.max(1).values * N),
            "HI": c(HI), "cos_w": c(cosw), "HI_with_patch_mass": c(HIa), "k_mean": c(k.mean(-1)), "k1_frac": c((k == 1).float().mean(-1)),
            "homog_raw": c(homogeneity(Xn)), "homog_adapted": c(homogeneity(Vn)),
            "within_slot_cos": c(wi), "across_slot_cos": c(ac), "within_kmeans_cos": c(wi_k), "across_kmeans_cos": c(ac_k),
            "within_random_cos": c(wi_r), "across_random_cos": c(ac_r),
            "slot_token_cos": c(zcos), "slot_token_cos_model_out": c(pairwise_mean_cos(z_out)),
            "partition_random_cos": c(pairwise_mean_cos(zr)), "partition_quadrant_cos": c(pairwise_mean_cos(zq)),
            "partition_kmeans_cos": c(pairwise_mean_cos(zk)), "kmeans_nonempty": c(okk.float().sum(-1)),
            "centroid_dist": c(cdist), "spread": c(spread), "w": c(w).astype(np.float16), "a": c(a).astype(np.float16)}


def summarize(S, cov):
    out = {"routing_mode": S["mode"], "n": int(len(S["eff_patch_frac"]))}
    for k in ("eff_patch_frac", "top20_mass", "k_mean", "k1_frac", "homog_raw", "homog_adapted", "within_slot_cos", "across_slot_cos",
              "within_kmeans_cos", "across_kmeans_cos", "within_random_cos", "across_random_cos", "slot_token_cos", "slot_token_cos_model_out",
              "partition_random_cos", "partition_quadrant_cos", "partition_kmeans_cos", "kmeans_nonempty", "centroid_dist"):
        out[k] = boot(S[k])
    for k in ("eff_frac", "slot_mass", "max_ratio", "HI_with_patch_mass", "spread"):
        out[k + "_per_slot"] = [round(float(np.nanmean(S[k][:, m])), 4) for m in range(M)]
    out["HI_pairs_mean"] = boot(S["HI"].mean(1)); out["cos_w_pairs_mean"] = boot(S["cos_w"].mean(1))
    out["HI_pairs"] = [round(float(x), 4) for x in S["HI"].mean(0)]
    if cov is not None:
        w, a = S["w"].astype(np.float32), S["a"].astype(np.float32)
        for name, cv in cov.items():
            ok = np.isfinite(cv).all(1) & (np.nan_to_num(cv).mean(1) >= 0.01) & (np.nan_to_num(cv).mean(1) <= 0.80)
            if ok.sum() == 0:
                continue
            mc = cv[ok].mean(1, keepdims=True)
            r = (w[ok] * cv[ok][:, :, None]).sum(1) / mc                    # [n, 4]
            ra = (a[ok] * cv[ok]).sum(1) / mc[:, 0]
            out[f"mass_ratio_{name}"] = {"per_slot": [boot(r[:, m]) for m in range(M)], "patch_mass": boot(ra),
                                         "slot1_minus_mean234": boot(r[:, 0] - r[:, 1:].mean(1)),
                                         "slot2_minus_slot1": boot(r[:, 1] - r[:, 0]), "n": int(ok.sum())}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_state_dict.pth")
    ap.add_argument("--targets", default=None); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--modes", default="T,D,C")
    ap.add_argument("--init", action="store_true", help="also report the untrained model (adapter at initialisation, mode D)")
    ap.add_argument("--save_maps", default=None, help="npz with w / a for the first 64 rows per mode (figures)")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    ckpt = os.path.join(a.run, a.ckpt)
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                               load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    cov = None
    if a.targets:
        T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}
        idx = [i for i in idx if int(rows[i]) in pos]
    idx = idx[:a.n] if a.n else idx
    if a.targets:
        cov = {k: np.stack([T[k][pos[int(rows[i])]] for i in idx]) for k in ("primary", "other", "fg", "largest")}
    res = {"run": a.run, "ckpt": ckpt, "dataset": args.dataset, "rows": len(idx), "snapshot": SNAP,
           "free_router": getattr(args, "free_router", "none"), "disable_text_supervision": bool(getattr(args, "disable_text_supervision", False)),
           "sinkhorn_lambda_a": getattr(args, "sinkhorn_lambda_a", None), "sinkhorn_lambda_b": getattr(args, "sinkhorn_lambda_b", None),
           "topp": [getattr(args, "routing_adaptive_topp_min", None), getattr(args, "routing_adaptive_topp_max", None)], "modes": {}}
    maps = {}
    student = getattr(args, "free_router", "none") not in (None, "none")
    off = bool(getattr(args, "disable_text_supervision", False))
    for mode in a.modes.split(","):
        if mode == "T" and off:
            continue
        if mode == "C" and not student:
            continue
        model = build(args, ckpt, dev, student=(mode != "C"))
        rt = ckpt + ".runtime.json"
        res["effective_sinkhorn_epsilon"] = json.load(open(rt)).get("effective_sinkhorn_epsilon") if os.path.exists(rt) else None
        S = run_mode(model, tr, idx, with_text=(mode == "T"), training=(mode == "T"), dev=dev)
        res["modes"][mode] = summarize(S, cov)
        if a.save_maps:
            maps[f"{mode}_w"] = S["w"][:64]; maps[f"{mode}_a"] = S["a"][:64]
        print(mode, S["mode"], json.dumps({k: res["modes"][mode][k]["mean"] for k in ("eff_patch_frac", "HI_pairs_mean", "slot_token_cos",
                                                                                   "partition_kmeans_cos", "partition_random_cos", "homog_adapted")}), flush=True)
        del model
    if a.init:
        torch.manual_seed(int(getattr(args, "random_seed", 42)))
        model = build(args, None, dev, student=True)
        S = run_mode(model, tr, idx, with_text=False, training=False, dev=dev)
        res["modes"]["INIT"] = {k: boot(S[k]) for k in ("homog_raw", "homog_adapted", "partition_kmeans_cos", "partition_random_cos")}
        print("INIT", json.dumps({k: v["mean"] for k, v in res["modes"]["INIT"].items()}), flush=True)
    if a.save_maps:
        np.savez_compressed(a.save_maps, rows=rows[idx[:64]], **maps)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
