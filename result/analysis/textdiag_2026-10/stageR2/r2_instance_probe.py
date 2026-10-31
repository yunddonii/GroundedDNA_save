"""Stage R2 (2026-10-28): is the instance-identifying information that the per-slot two-view term (cibhash) trains carried by the
component the four local slots share, or by what distinguishes them? No training, no codebook write; held-out training rows
(train_all - opt_train) of the run's cache, both cached augmented views (visual_tokens_aug0 / aug1) = the two inputs the loss sees.

Source = a frozen snapshot of the worktree (GDNA_SNAP, default /home/yschoi/gdna_textdiag_snap/ra_20261028).

Modes on the same images and checkpoint:
  T  training mode with caption anchors, quantizer frozen (the tokens cibhash was computed on),
  D  deployment (eval, no captions; student router for K64ap runs, codebook mean for OFF runs).
Per image and view, z_m = pre-VQ slot token semantic_visual_tokens[:, m] (m = 0 global, 1..4 local), c = mean of the four local tokens,
r_m = z_m - c. Instance top-1 (view-1 query against view-2 candidates, cosine) for z_m, c, r_m at two difficulties: all n images, and
blocks of 64 images (the 2B = 128-row batch). Cross-slot top-1 (slot m vs slot m'), cosine geometry (positive / other-image same-slot /
same-image other-slot, B1 violation rate), energy share, NT-Xent values (static vs dynamic tau) and the dynamic-tau multiplier spread.
Usage:
  r2_instance_probe.py --run RUN [--ckpt model_state_dict.pth] [--n 1000] [--block 64] [--modes T,D] --out OUT.json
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

L = 4            # local slots
MS_ALL = 5       # global + local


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
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad, bad[:5]
    assert not [k for k in res.unexpected_keys if "backbone." not in k], res.unexpected_keys[:5]
    apply_inference_epoch(model, ckpt, a)
    model.to(dev).eval(); model.quantizer.update_mode = "frozen_for_diag"
    assert float(getattr(a, "adapter_dropout", 0.0)) == 0.0
    return model


def forward_views(model, tr, idx, with_text, training, dev, bs=50):
    """-> z[view] [n, 5, D] float32 (pre-VQ slot tokens), text_raw [n, 5, 512], routing_mode (one string)."""
    model.train(training); model.quantizer.update_mode = "frozen_for_diag"
    Z = {0: [], 1: []}; T = []; modes = set()
    torch.manual_seed(1234)
    with torch.no_grad():
        for s0 in range(0, len(idx), bs):
            smp = [tr[i] for i in idx[s0:s0 + bs]]
            tp = torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev)
            ht = torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev)
            T.append(tp[:, :MS_ALL].float().cpu())
            for v in (0, 1):
                kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=torch.stack([s[f"cached_visual_tokens_aug{v}"] for s in smp]).to(dev),
                          cached_visual_global=torch.stack([s[f"cached_visual_global_aug{v}"] for s in smp]).to(dev))
                if with_text:
                    kw.update(cached_text_part_raw=tp, cached_has_text=ht)
                else:
                    kw.update(cached_text_part_raw=None, cached_has_text=None)
                o = model(**kw)
                z = o["semantic_visual_tokens"].float()
                assert z.shape[1] == MS_ALL, z.shape
                Z[v].append(z.cpu()); modes.add(str(o["routing_mode"]))
    model.eval()
    assert len(modes) == 1, modes
    return {v: torch.cat(Z[v]) for v in (0, 1)}, torch.cat(T), modes.pop()


def top1(q, k):
    """q, k [n, D] -> [n] bool: nearest k (cosine) of q_i is k_i."""
    S = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).T
    return (S.argmax(1) == torch.arange(len(q))).float().numpy()


def top1_blocks(q, k, block):
    out = np.full(len(q), np.nan, dtype=np.float32)
    for s0 in range(0, len(q) - block + 1, block):       # only full blocks
        sl = slice(s0, s0 + block); out[sl] = top1(q[sl], k[sl])
    return out


def ntxent_blocks(z1, z2, block, tau=0.3, text=None, alpha=0.0):
    """mean NT-Xent over full blocks of `block` images (2*block rows), as in the loss: positive = the other view of the same image."""
    vals = []
    for s0 in range(0, len(z1) - block + 1, block):
        sl = slice(s0, s0 + block); B = block
        v = F.normalize(torch.cat([z1[sl], z2[sl]]), dim=-1); sim = v @ v.T
        if text is not None and alpha > 0:
            t = F.normalize(text[sl], dim=-1); ctt = (t @ t.T).clamp(-1, 1).repeat(2, 2)
            sim = sim / (tau * (1 + alpha * ctt)).clamp_min(1e-4)
        else:
            sim = sim / tau
        sim = sim.masked_fill(torch.eye(2 * B, dtype=torch.bool), -1e9)
        pos = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)])
        vals.append(float(F.cross_entropy(sim, pos)))
    return vals


def analyse(Z, Traw, block):
    z1, z2 = Z[0], Z[1]                                         # [n, 5, D]
    n = len(z1)
    c1, c2 = z1[:, 1:].mean(1), z2[:, 1:].mean(1)               # shared component of the local slots
    r1, r2 = z1[:, 1:] - c1.unsqueeze(1), z2[:, 1:] - c2.unsqueeze(1)
    out = {"n": int(n), "block": int(block)}
    per = {}
    for m in range(MS_ALL):
        d = {"full_all": boot(top1(z1[:, m], z2[:, m])), "full_b": boot(top1_blocks(z1[:, m], z2[:, m], block))}
        if m >= 1:
            d["residual_all"] = boot(top1(r1[:, m - 1], r2[:, m - 1]))
            d["residual_b"] = boot(top1_blocks(r1[:, m - 1], r2[:, m - 1], block))
            # cosine geometry on view-1 query vs view-2 candidates
            S = F.normalize(z1[:, m], dim=-1) @ F.normalize(z2[:, m], dim=-1).T
            pos = S.diagonal(); eye = torch.eye(n, dtype=torch.bool)
            neg_same_slot = S.masked_fill(eye, 0).sum(1) / (n - 1)
            others = [mm for mm in range(1, MS_ALL) if mm != m]
            so = torch.stack([F.cosine_similarity(z1[:, m], z2[:, mm], dim=-1) for mm in others], 1)      # [n, 3]
            d["cos_positive"] = boot(pos.numpy()); d["cos_other_image_same_slot"] = boot(neg_same_slot.numpy())
            d["cos_same_image_other_slot"] = boot(so.mean(1).numpy())
            d["b1_violation_rate"] = boot((so.max(1).values > pos).float().numpy())
            d["cross_slot_top1_b"] = {str(mm): boot(top1_blocks(z1[:, m], z2[:, mm], block))["mean"] for mm in others}
            d["ntxent_static_b"] = boot(ntxent_blocks(z1[:, m], z2[:, m], block))
            d["ntxent_dynamic_b"] = boot(ntxent_blocks(z1[:, m], z2[:, m], block, text=Traw[:, m], alpha=0.3))
            d["ntxent_residual_static_b"] = boot(ntxent_blocks(r1[:, m - 1], r2[:, m - 1], block))
            t = F.normalize(Traw[:, m], dim=-1); ctt = (t @ t.T)[torch.triu_indices(n, n, 1).unbind()]
            if torch.isfinite(ctt).all():
                q = np.percentile(ctt.numpy(), [1, 50, 99])
                d["dyn_tau_mult_p1_p50_p99"] = [round(float(1 + 0.3 * x), 4) for x in q]
        per[str(m)] = d
    out["per_slot"] = per
    out["common_all"] = boot(top1(c1, c2)); out["common_b"] = boot(top1_blocks(c1, c2, block))
    out["ntxent_common_static_b"] = boot(ntxent_blocks(c1, c2, block))
    e_c = (c1.norm(dim=-1) ** 2); e_z = (z1[:, 1:].norm(dim=-1) ** 2).mean(1)
    out["energy_share_common"] = boot((e_c / e_z.clamp_min(1e-12)).numpy())
    zn = F.normalize(z1[:, 1:], dim=-1); G = zn @ zn.transpose(1, 2); iu = torch.triu_indices(L, L, 1)
    out["slot_cos_local"] = boot(G[:, iu[0], iu[1]].mean(-1).numpy())
    rn = F.normalize(r1, dim=-1); Gr = rn @ rn.transpose(1, 2)
    out["residual_slot_cos_local"] = boot(Gr[:, iu[0], iu[1]].mean(-1).numpy())
    # pre-declared reading (batch-64 difficulty)
    full_b = np.array([per[str(m)]["full_b"]["mean"] for m in range(1, MS_ALL)])
    res_b = np.array([per[str(m)]["residual_b"]["mean"] for m in range(1, MS_ALL)])
    out["reading"] = {
        "residual_le_half_full_count": int((res_b <= 0.5 * full_b).sum()),
        "residual_ge_0p8_full_count": int((res_b >= 0.8 * full_b).sum()),
        "common_b_over_mean_full_b": round(float(out["common_b"]["mean"] / max(full_b.mean(), 1e-12)), 4),
    }
    rd = out["reading"]
    rd["verdict"] = ("R2 supported" if rd["residual_le_half_full_count"] >= 3 and rd["common_b_over_mean_full_b"] >= 0.8
                     else "R2 not supported" if rd["residual_ge_0p8_full_count"] >= 3 else "partial")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_state_dict.pth")
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--block", type=int, default=64); ap.add_argument("--modes", default="T,D")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    ckpt = os.path.join(a.run, a.ckpt); cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                               load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    idx = idx[:a.n] if a.n else idx
    s0 = tr[idx[0]]
    assert "cached_visual_tokens_aug0" in s0 and "cached_visual_tokens_aug1" in s0, sorted(s0.keys())
    off = bool(getattr(args, "disable_text_supervision", False))
    res = {"run": a.run, "ckpt": ckpt, "dataset": args.dataset, "rows": len(idx), "snapshot": SNAP, "disable_text_supervision": off,
           "free_router": getattr(args, "free_router", "none"), "lambda_cibhash_ntxent": getattr(args, "lambda_cibhash_ntxent", None),
           "cibhash_temperature": getattr(args, "cibhash_temperature", None), "slot_map": json.load(open(os.path.join(cache, "SLOT_MAP.json")))["slots"],
           "modes": {}}
    model = build(args, ckpt, dev)
    for mode in a.modes.split(","):
        if mode == "T" and off:
            continue
        Z, Traw, rm = forward_views(model, tr, idx, with_text=(mode == "T"), training=(mode == "T"), dev=dev)
        r = analyse(Z, Traw, a.block); r["routing_mode"] = rm
        res["modes"][mode] = r
        print(mode, rm, json.dumps({"full_b": [r["per_slot"][str(m)]["full_b"]["mean"] for m in range(1, MS_ALL)],
                                    "residual_b": [r["per_slot"][str(m)]["residual_b"]["mean"] for m in range(1, MS_ALL)],
                                    "common_b": r["common_b"]["mean"], "slot_cos": r["slot_cos_local"]["mean"],
                                    "b1_viol": [r["per_slot"][str(m)]["b1_violation_rate"]["mean"] for m in range(1, MS_ALL)],
                                    "reading": r["reading"]["verdict"]}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
