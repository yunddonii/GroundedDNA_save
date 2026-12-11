"""U2 cause diagnostic (2026-11-14; post-hoc, exploratory, NOT a pre-registered test; no training, no weight is written).
Deployment forward (eval, no captions) of one model over opt_train rows of its cache, as u2_usage.py does. Rows A = the first 1000
opt_train rows (the gate rows); rows B = the next 1000 (used only to estimate the token mean for the what-if).
Per local slot it reports
  geometry   token norm, share of token energy in the common (mean) vector, mean pairwise token cosine, codeword norm, norm of the
             codebook mean, cos(token mean, codebook mean), mean squared token-codeword distance, participation ratio of the token covariance
  usage      as run (must reproduce the model's own indices); what-if: tokens minus the rows-B mean; what-if: normalised tokens
             (control: with unit-norm codewords this must not change the assignment)
  winners    Spearman(count_k, cos(codeword_k, token mean)); share of the most used codeword
  rigid only share of token energy inside span(Q); relative change of Q from its initial value; agreement of the image index with the
             caption cluster of the same image (argmax cos(caption - tmean, E)), with chance from the two marginals, as run and centred
Usage: u2_cause_diag.py --run RUN_DIR [--ckpt REL | --init] --out OUT.json"""
import argparse, json, os, random, sys
WT = "/home/yschoi/gdna_textdiag"; sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch, torch.nn.functional as F         # noqa: E402
import model_siglip2 as MS                                  # noqa: E402
import dataloaders as DL                                    # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402
for _m in (MS, DL):
    assert os.path.abspath(_m.__file__).startswith(WT + os.sep), _m.__file__


def usage(idx, K):
    c = torch.bincount(idx, minlength=K).double(); p = c / c.sum()
    return {"used": int((c > 0).sum()), "perplexity": round(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), 3),
            "top1_share": round(float(p.max()), 4)}, c


def avg_rank(x):
    """Average ranks (ties share the mean of their positions)."""
    _, inv, cnt = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    end = cnt.cumsum(0).double(); return ((end - cnt.double() + end - 1.0) / 2.0)[inv]


def spearman(a, b):
    """Spearman with average ranks. (2026-11-14 correction, supervision audit: the efd43595 version ranked by double argsort, which
    gives tied values distinct ranks; the field it wrote into out_v2/cause/*.json is invalid and unused.)"""
    ra = avg_rank(a); rb = avg_rank(b)
    ra = ra - ra.mean(); rb = rb - rb.mean(); return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


def nearest(Z, C):
    return ((Z.unsqueeze(1) - C.unsqueeze(0)) ** 2).sum(-1).argmin(-1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default=None); ap.add_argument("--init", action="store_true")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    assert bool(a.ckpt) != bool(a.init), "give --ckpt or --init"
    args = parse_args_txt(os.path.join(a.run, "args.txt")); dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev
    seed = int(getattr(args, "random_seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = MS.SigLIP2SemanticOTModel(args); rigid = bool(model.quantizer.rigid_local)
    Q0 = [model.quantizer.rigid_maps[m].weight.detach().double().cpu().clone() for m in range(4)] if rigid else None
    if a.ckpt:
        ck = os.path.join(a.run, a.ckpt)
        res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
        assert not [k for k in res.missing_keys if "backbone." not in k], res.missing_keys[:5]
        assert not [k for k in res.unexpected_keys if "backbone." not in k], res.unexpected_keys[:5]
        apply_inference_epoch(model, ck, args)
    model.to(dev).eval()
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True, load_database=False,
                               load_test=False, return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in opt][:2000]; assert len(idx) == 2000, len(idx)
    Z, I, QI = [], [], []
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            smp = [tr[i] for i in idx[s0:s0 + 50]]
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev), cached_text_part_raw=None, cached_has_text=None)
            Z.append(o["semantic_visual_tokens"].double().cpu()); I.append(o["codebook_indices"].cpu()); QI.append(o["quantizer_input"].double().cpu())
        CB = model.quantizer.get_effective_codebooks().detach().double().cpu()
    Z = torch.cat(Z); I = torch.cat(I); QI = torch.cat(QI); sphere = bool(getattr(model.quantizer, "sphere_local", False)); K = int(model.quantizer.codebook_size); A = slice(0, 1000); B = slice(1000, 2000)
    crow = rows[np.asarray(idx[:1000])]
    out = {"run": a.run, "ckpt": a.ckpt, "init": a.init, "rigid_local": rigid, "K": K, "rows_A": 1000, "rows_B": 1000, "slots": {}}
    if rigid:
        E = model.quantizer.rigid_E.detach().double().cpu(); tmean = model.u2_tmean.detach().double().cpu()
        ht = np.load(os.path.join(cache, "has_text.bool.npy"))[crow]
        T = torch.from_numpy(np.asarray(np.load(os.path.join(cache, "text_part.f16.npy"), mmap_mode="r")[np.sort(crow)], dtype=np.float64))
        T = T[torch.from_numpy(np.argsort(np.argsort(crow)))][:, 1:5]                       # back to the row order of A
    for m in range(1, 5):
        z = Z[A, m]; zb = Z[B, m]; C = CB[m]; r = {}
        raw = nearest(z, C); assert bool((raw == I[A, m]).all()), f"slot {m}: recomputed indices differ from the model's"
        mu = z.mean(0); mub = zb.mean(0); zn = F.normalize(z, dim=-1); n = z.shape[0]; cm = C.mean(0)
        zc = z - mu; ev = torch.linalg.eigvalsh((zc.T @ zc) / n).clamp_min(0)
        r["geometry"] = {"token_norm_mean": round(float(z.norm(dim=-1).mean()), 4), "token_norm_sd": round(float(z.norm(dim=-1).std()), 4),
                         "common_energy_share": round(float(mu.pow(2).sum() / z.pow(2).sum(-1).mean()), 4),
                         "token_pairwise_cos_mean": round(float((zn.sum(0).pow(2).sum() - n) / (n * (n - 1))), 4),
                         "token_spread_rms": round(float(zc.pow(2).sum(-1).mean().sqrt()), 4),
                         "codeword_norm_mean": round(float(C.norm(dim=-1).mean()), 4), "codebook_mean_norm": round(float(cm.norm()), 4),
                         "cos_token_mean_vs_codebook_mean": round(float(F.cosine_similarity(mu, cm, dim=0)), 4),
                         "sq_dist_to_assigned_per_dim": round(float((z - C[raw]).pow(2).mean()), 5),
                         "token_cov_participation_ratio": round(float(ev.sum() ** 2 / ev.pow(2).sum()), 2)}
        # (2026-11-14, U2S) the token the quantiser consumed (= the raw token unless the sphere is on): its norm, its squared distance to the
        # assigned codeword per dimension, the radial share of that distance, and the mean cosine to the assigned codeword.
        qi = QI[A, m]; cq = C[raw]; d2 = (qi - cq).pow(2).sum(-1); rad = (qi.norm(dim=-1) - cq.norm(dim=-1)).pow(2)
        r["consumed"] = {"sphere_local": sphere, "norm_mean": round(float(qi.norm(dim=-1).mean()), 4), "sq_dist_to_assigned_per_dim": round(float(d2.mean() / qi.shape[-1]), 5),
                         "radial_share": round(float(rad.sum() / d2.sum().clamp_min(1e-30)), 6), "cos_to_assigned_mean": round(float(F.cosine_similarity(qi, cq, dim=-1).mean()), 4)}
        u_raw, c_raw = usage(raw, K); cen = nearest(z - mub, C); u_cen, _ = usage(cen, K); nrm = nearest(zn, C); u_nrm, _ = usage(nrm, K)
        r["usage"] = {"as_run": u_raw, "tokens_minus_rowsB_mean": u_cen, "tokens_normalised": u_nrm,
                      "normalised_equals_as_run": bool((nrm == raw).all())}
        r["winners"] = {"spearman_avgrank_count_vs_cos_codeword_tokenmean": round(spearman(c_raw, F.normalize(C, dim=-1) @ F.normalize(mu, dim=0)), 4),
                        "counts_as_run": [int(v) for v in c_raw.tolist()]}
        if rigid:
            Qm = model.quantizer.rigid_maps[m - 1].weight.detach().double().cpu()            # [D, P], orthonormal columns
            r["rigid"] = {"Q_orthonormal_err": float((Qm.T @ Qm - torch.eye(Qm.shape[1], dtype=torch.float64)).abs().max()),
                          "token_energy_in_span_Q": round(float((z @ Qm).pow(2).sum() / z.pow(2).sum()), 4),
                          "token_mean_energy_in_span_Q": round(float((mu @ Qm).pow(2).sum() / mu.pow(2).sum()), 4),
                          "centred_token_energy_in_span_Q": round(float((zc @ Qm).pow(2).sum() / zc.pow(2).sum()), 4),
                          "Q_rel_change_from_init": round(float((Qm - Q0[m - 1]).norm() / Q0[m - 1].norm()), 5)}
            y = (F.normalize(T[:, m - 1] - tmean[m - 1], dim=-1) @ F.normalize(E[m - 1], dim=-1).T).argmax(-1); k = torch.from_numpy(ht)
            py = torch.bincount(y[k], minlength=K).double(); py /= py.sum(); ag = {"rows_with_caption": int(k.sum()), "caption_clusters_used": int((py > 0).sum())}
            for nm, ii in (("as_run", raw), ("centred", cen)):
                pi = torch.bincount(ii[k], minlength=K).double(); pi /= pi.sum()
                ag[nm] = {"agree": round(float((ii[k] == y[k]).double().mean()), 4), "chance": round(float((pi * py).sum()), 4)}
            r["caption_cluster_agreement"] = ag
        out["slots"][m] = r
    z0 = Z[A, 0]; out["global_slot"] = {"token_norm_mean": round(float(z0.norm(dim=-1).mean()), 4), "codeword_norm_mean": round(float(CB[0].norm(dim=-1).mean()), 4),
                                        "sq_dist_to_assigned_per_dim": round(float((z0 - CB[0][I[A, 0]]).pow(2).mean()), 5), "usage": usage(I[A, 0], K)[0]}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({m: (r["usage"]["as_run"]["used"], r["usage"]["tokens_minus_rowsB_mean"]["used"]) for m, r in out["slots"].items()}))


if __name__ == "__main__":
    main()
