"""Slot structure of a trained run on its held-out validation rows (analysis only; CPU, no gradient, no buffer update).

Deployed forward (eval, no captions) and caption-routed forward (train mode with captions, frozen quantizer), both via
d4d6_train_vs_deploy.forward. Per run and forward:
  * routing: per-slot patch distribution w_m(p) = P[p,m] / sum_p P[p,m]; effective patches per slot exp(H(w_m));
    pairwise overlap sum_p min(w_m, w_k) (1 = the two slots read the same patches, 0 = disjoint), mean over the 6 local pairs;
    effective slots per patch exp(H(P[p,:] / sum_m P[p,m])) averaged over patches with mass;
  * slot tokens: mean within-image cosine between local slot tokens (pre-quantisation), mean over pairs;
  * codes: per-slot used codewords and perplexity; pairwise NMI between local slots' codewords (mean over pairs);
    unique 4-slot codeword tuples / rows.
Usage: slot_structure.py --out OUT.json RUN_DIR [RUN_DIR ...]
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, TD)
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import model_siglip2 as MS                 # noqa: E402  (worktree modules first: slot_role_probe prepends the main tree)
import dataloaders as DL                   # noqa: E402
import dna_utils.runtime_state as RS       # noqa: E402
from d4d6_train_vs_deploy import forward   # noqa: E402
for _m in (MS, DL, RS):
    assert os.path.abspath(_m.__file__).startswith(ROOT + os.sep), (_m.__name__, _m.__file__)
from slot_role_probe import parse_args_txt  # noqa: E402


def nmi(a, b):
    a = np.asarray(a); b = np.asarray(b); n = len(a)
    _, ia = np.unique(a, return_inverse=True); _, ib = np.unique(b, return_inverse=True)
    C = np.zeros((ia.max() + 1, ib.max() + 1)); np.add.at(C, (ia, ib), 1); P = C / n
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    mi = float((P[nz] * np.log(P[nz] / (pa[:, None] * pb[None, :])[nz])).sum())
    ha = float(-(pa[pa > 0] * np.log(pa[pa > 0])).sum()); hb = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return mi / max(1e-12, np.sqrt(ha * hb))


def describe(X):
    plan = X["plan"].double()                                   # [n,196,4]
    w = plan / plan.sum(1, keepdim=True).clamp_min(1e-12)       # per-slot patch distribution
    H = -(w * w.clamp_min(1e-12).log()).sum(1)                  # [n,4]
    M = w.shape[-1]; pairs = [(i, j) for i in range(M) for j in range(i + 1, M)]
    ov = torch.stack([torch.minimum(w[:, :, i], w[:, :, j]).sum(1) for i, j in pairs], 1)   # [n,6]
    pm = plan.sum(-1); q = plan / pm.unsqueeze(-1).clamp_min(1e-12)
    hs = -(q * q.clamp_min(1e-12).log()).sum(-1); has = pm > 1e-9
    z = F.normalize(X["z"].double(), dim=-1)                     # [n,4,D]
    zc = torch.stack([(z[:, i] * z[:, j]).sum(-1) for i, j in pairs], 1)
    cb = X["cb"].numpy()
    per_slot = []
    for m in range(M):
        _, c = np.unique(cb[:, m], return_counts=True); p = c / c.sum()
        per_slot.append({"used": int(len(c)), "perplexity": round(float(np.exp(-(p * np.log(p)).sum())), 2)})
    return {"rows": int(cb.shape[0]), "mode": X["mode"],
            "eff_patches_per_slot": [round(float(x), 2) for x in H.exp().mean(0)],
            "slot_overlap_mean": round(float(ov.mean()), 4), "slot_overlap_pairs": [round(float(x), 4) for x in ov.mean(0)],
            "eff_slots_per_patch": round(float(hs.exp()[has].mean()), 3),
            "slot_token_cos_mean": round(float(zc.mean()), 4), "slot_token_cos_pairs": [round(float(x), 4) for x in zc.mean(0)],
            "codes_per_slot": per_slot, "nmi_mean": round(float(np.mean([nmi(cb[:, i], cb[:, j]) for i, j in pairs])), 4),
            "nmi_pairs": [round(nmi(cb[:, i], cb[:, j]), 4) for i, j in pairs],
            "unique_tuple_ratio": round(float(len({tuple(r) for r in cb.tolist()}) / cb.shape[0]), 4)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("runs", nargs="+"); a = ap.parse_args()
    res = {}
    for rd in a.runs:
        args = parse_args_txt(os.path.join(rd, "args.txt")); args.lambda_mec = 0.0; args.device = "cpu"
        ckpt = os.path.join(rd, "model_state_dict.pth")
        model = MS.SigLIP2SemanticOTModel(args).eval()
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
        RS.apply_inference_epoch(model, ckpt, args)
        cache = args.siglip2_feature_cache_dir
        tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"),
                                   train_transform=None, test_transform=None, load_train=True, load_database=False, load_test=False,
                                   return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                   siglip2_feature_cache_dir=cache)
        rows = np.asarray(tr._feat_cache_rows)
        opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
        allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
        idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
        prune = bool(model.bidirectional_token_prune)
        D = forward(model, tr, idx, with_text=False, training=False, prune=prune)
        C = forward(model, tr, idx, with_text=True, training=True, prune=prune)
        _b = os.path.basename(rd.rstrip("/"))
        name = _b.split("+", 1)[1].split("+bs")[0] if "+" in _b else _b   # (2026-10-15) epoch-checkpoint dirs (e<eee>) have no '+'
        res[name] = {"deployed": describe(D), "caption_routed": describe(C),
                     "routing_key_source": getattr(args, "routing_key_source", "residual")}
        d = res[name]["deployed"]
        print(f"{name}: overlap {d['slot_overlap_mean']} effP {d['eff_patches_per_slot']} effS/patch {d['eff_slots_per_patch']} "
              f"zcos {d['slot_token_cos_mean']} nmi {d['nmi_mean']} uniq4 {d['unique_tuple_ratio']}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
