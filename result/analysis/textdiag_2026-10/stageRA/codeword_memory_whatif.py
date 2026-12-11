"""1-3 what-if (2026-10-28, user "학습 없이 바로 재보자"): at inference, route each patch with the codewords stored in each local codebook
(a memory of K prototypes per slot) instead of the student router / the codebook mean. No training, no codebook write, no source change:
the deployed router is called with a cost_bias that turns its kernel cost 1 - cos(v, anchor) into 1 - max_k cos(v, e_{m,k}).
Held-out training rows (train_all - opt_train) of the run's cache, plain cached view. Source = frozen snapshot (GDNA_SNAP).

Modes on the same images and checkpoint:
  T   caption-anchor routing (training mode, quantizer frozen) = the teacher; every other mode is compared with it,
  D   deployment as trained (student router for K64ap runs),
  C   the student removed: codebook-mean anchors (one anchor per slot),
  MX  C + cost 1 - max_k cos(v_n, e_{m,k}) over the active codewords of local codebook m (same epsilon, UOT, confidence-adaptive top-p),
  AM  no OT: patch n -> argmax_m max_k cos(v_n, e_{m,k}), one-hot with row mass 1/N (empty slots possible; their pooled token is 0).
Readings per mode: codeword agreement with T (local slots; = Train-Deploy Agreement), plan top-1 agreement and histogram intersection with
T per patch, slots per patch, empty-slot rate, mean pairwise local slot-token cosine, and on COCO the GT mass ratios (primary -> slot 1,
other object -> slot 2, chance 1). Image-bootstrap 95 % CIs. Descriptive, no test; retrieval is not measured here.
Usage: codeword_memory_whatif.py --run RUN [--targets coco_targets_v6c1f.npz] [--n 1000] --out OUT.json
"""
import argparse, json, os, sys

SNAP = os.environ.get("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261028")
sys.path.insert(0, SNAP); sys.path.insert(0, os.path.join(SNAP, "scripts"))
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import numpy as np, torch, torch.nn.functional as F         # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  snapshot modules FIRST
import dataloaders as DL                                     # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch    # noqa: E402
from slot_role_probe import parse_args_txt                   # noqa: E402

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


def build(args, ckpt, dev, student):
    a = argparse.Namespace(**vars(args))
    if not student:
        a.free_router = "none"; a.lambda_plan_distill = 0.0; a.lambda_anchor_distill = 0.0
    model = MS.SigLIP2SemanticOTModel(a)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k], res.missing_keys[:5]
    if student:
        assert not [k for k in res.unexpected_keys if "backbone." not in k], res.unexpected_keys[:5]
    apply_inference_epoch(model, ckpt, a)
    model.to(dev).eval(); model.quantizer.update_mode = "frozen_for_diag"
    return model


def memory_cos(model, v):
    """v [B, N, D] routing keys -> [B, N, L] max_k cos(v_n, e_{m,k}) over the active codewords of local codebook m."""
    E = model.quantizer.get_effective_codebooks()[1:1 + L].to(v.dtype)                   # [L, K, D]
    act = model.quantizer.get_effective_active_mask()[1:1 + L].to(v.device).bool()      # [L, K]
    c = torch.einsum("bnd,mkd->bnmk", F.normalize(v, dim=-1), F.normalize(E, dim=-1))
    return c.masked_fill(~act[None, None], -2.0).max(-1).values


def patch_router(model, mode):
    orig = model.router.forward

    def fwd(*args, **kw):
        assert not args, "router called positionally"
        v, t = kw["visual_tokens"], kw["text_part_tokens"]
        assert t.shape[1] == L, t.shape
        cm = memory_cos(model, v)                                                        # [B, N, L]
        if mode == "MX":
            cur = F.normalize(v, dim=-1) @ F.normalize(t, dim=-1).transpose(1, 2)        # [B, N, L]
            bias = cm - cur
            if kw.get("cost_bias") is not None:
                bias = bias + kw["cost_bias"]
            kw["cost_bias"] = bias
            return orig(**kw)
        out = dict(orig(**kw))                                                           # AM: keep the other outputs
        N = v.shape[1]
        P = F.one_hot(cm.argmax(-1), L).to(out["routing_matrix"].dtype) / N
        for k in ("routing_matrix", "routing_matrix_premask"):
            if k in out and out[k] is not None:
                assert out[k].shape == P.shape, (k, out[k].shape)
                out[k] = P
        return out
    model.router.forward = fwd


def run_mode(model, tr, idx, with_text, training, dev, bs=50):
    model.train(training); model.quantizer.update_mode = "frozen_for_diag"
    P, I, Z = [], [], []; modes = set()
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
            Z.append(o["semantic_visual_tokens"][:, 1:1 + L].float().cpu()); modes.add(str(o["routing_mode"]))
    model.eval()
    return torch.cat(P), torch.cat(I), torch.cat(Z), sorted(modes)


def readings(P, I, Z, PT, IT, cov):
    eps = 1e-12; o = {}
    o["codeword_agree_with_T"] = boot((I == IT).float().mean(1).numpy())
    o["codeword_agree_per_slot"] = [round(float((I[:, m] == IT[:, m]).float().mean()), 4) for m in range(L)]
    rowp, rowt = P.sum(-1), PT.sum(-1)
    pn, tn = P / rowp.unsqueeze(-1).clamp_min(eps), PT / rowt.unsqueeze(-1).clamp_min(eps)
    both = (rowp > 0) & (rowt > 0)
    top = ((pn.argmax(-1) == tn.argmax(-1)) & both).float().sum(1) / both.float().sum(1).clamp_min(1)
    hi = (torch.minimum(pn, tn).sum(-1) * both).sum(1) / both.float().sum(1).clamp_min(1)
    o["plan_top1_agree_with_T"] = boot(top.numpy()); o["plan_HI_with_T"] = boot(hi.numpy())
    o["slots_per_patch"] = boot(((P > 0).float().sum(-1)).mean(1).numpy())
    colm = P.sum(1)                                                                       # [n, L]
    o["empty_slot_rate"] = boot((colm <= 0).float().mean(1).numpy())
    zn = F.normalize(Z, dim=-1); G = zn @ zn.transpose(1, 2); iu = torch.triu_indices(L, L, 1)
    o["slot_token_cos"] = boot(G[:, iu[0], iu[1]].mean(-1).numpy())
    if cov is not None:
        w = (P / colm.unsqueeze(1).clamp_min(eps)).numpy()                               # [n, N, L]
        for name, slot in (("primary", 0), ("other", 1)):
            cv = cov[name]; ok = np.isfinite(cv).all(1) & (np.nan_to_num(cv).mean(1) >= .01) & (np.nan_to_num(cv).mean(1) <= .80) & (colm[:, slot].numpy() > 0)
            r = (w[ok, :, slot] * cv[ok]).sum(1) / cv[ok].mean(1)
            o[f"mass_ratio_{name}_slot{slot + 1}"] = boot(r)
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_state_dict.pth")
    ap.add_argument("--targets", default=None); ap.add_argument("--n", type=int, default=1000); ap.add_argument("--out", required=True); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    assert getattr(args, "router_type", "sinkhorn") == "sinkhorn" and getattr(args, "routing_space", "adapted") in ("adapted", None)
    ckpt = os.path.join(a.run, a.ckpt); cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                               load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    cov = None
    if a.targets:
        Tg = np.load(a.targets); pos = {int(r): j for j, r in enumerate(Tg["rows"])}
        idx = [i for i in idx if int(rows[i]) in pos]
    idx = idx[:a.n] if a.n else idx
    if a.targets:
        cov = {k: np.stack([Tg[k][pos[int(rows[i])]] for i in idx]).astype(np.float32) for k in ("primary", "other")}
    res = {"run": a.run, "ckpt": ckpt, "dataset": args.dataset, "rows": len(idx), "snapshot": SNAP, "modes": {}}
    ms = build(args, ckpt, dev, student=True)
    PT, IT, ZT, rmT = run_mode(ms, tr, idx, True, True, dev)
    PD, ID, ZD, rmD = run_mode(ms, tr, idx, False, False, dev)
    del ms
    out = {"T": (PT, IT, ZT, rmT), "D": (PD, ID, ZD, rmD)}
    mc = build(args, ckpt, dev, student=False); out["C"] = run_mode(mc, tr, idx, False, False, dev); del mc
    for mode in ("MX", "AM"):
        m = build(args, ckpt, dev, student=False); patch_router(m, mode); out[mode] = run_mode(m, tr, idx, False, False, dev); del m
    for mode, (P, I, Z, rm) in out.items():
        r = readings(P, I, Z, PT, IT, cov); r["routing_mode"] = rm; res["modes"][mode] = r
        print(mode, rm, json.dumps({k: (v["mean"] if isinstance(v, dict) else v) for k, v in r.items() if k not in ("routing_mode",)}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
