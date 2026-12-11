"""Stage V7 step 0 (2026-11-12, PREREGISTRATION.md in this folder): routing without per-image captions or a student, from a text-derived
codebook, measured on an existing checkpoint. No training, no buffer write, no source change; the snapshot router is called through its
existing keywords (epsilon_override, cost_bias, sparse_ot_gamma).

Keys = frozen dense CLIP patch embeddings (visual_projection(post_layernorm(dense half of the packed cache)), 512-d).
Text centroids = per local axis, spherical k-means K 64 on the opt_train rows' raw (or centred) axis caption features.
Variants: STU (the run's deployment forward), CAP / MEAN / NEAR (+ "-c" centred), each under E (entropic UOT + the run's adaptive top-p,
epsilon .015) and S<g> (quadratic sparse UOT, no top-p). Readings in PREREGISTRATION.md.
Usage: g0_route.py --run RUN [--targets coco_targets_v6c1f.npz] [--n 1000] [--gammas 10,2,0.5] --out OUT.json
"""
import argparse, json, os, sys

SNAP = os.environ.setdefault("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261029a")
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageRA"))
import router_probe as RP                                   # noqa: E402  (imports the snapshot modules first and asserts it)
import numpy as np, torch, torch.nn.functional as F         # noqa: E402
sys.path.insert(0, os.path.join(TD, "stageS0"))
import dense_clip as DC                                     # noqa: E402

assert RP.SNAP == SNAP, (RP.SNAP, SNAP)
assert os.path.abspath(RP.MS.__file__).startswith(SNAP + os.sep), RP.MS.__file__
L = 4; EPS = 0.015; TINY = 1e-12
MASK_KEYS_NONE = ("topk_per_patch", "topp_per_patch", "ambiguity_topk_threshold", "adaptive_topp_min", "adaptive_topp_max",
                  "codebook_choice_capacity", "free_part_mask")
MASK_KEYS_FALSE = ("perplexity_topk", "specificity_weighted_marginal", "centered_consensus_mask", "hard_visual_mask")


def skmeans(X, K=64, iters=30, seed=0):
    """Spherical k-means on unit rows X [n, d] (torch); deterministic k-means++ init from a seeded generator."""
    g = torch.Generator(device="cpu").manual_seed(seed); n = X.shape[0]
    C = [X[int(torch.randint(n, (1,), generator=g))]]
    for _ in range(K - 1):
        d = 1.0 - (X @ torch.stack(C).T).max(1).values
        p = (d.clamp_min(0) ** 2).cpu(); p = p / p.sum()
        C.append(X[int(torch.multinomial(p, 1, generator=g))])
    C = torch.stack(C)
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        for k in range(K):
            m = a == k
            if m.any():
                C[k] = F.normalize(X[m].mean(0), dim=0)
    return C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--targets", default=None)
    ap.add_argument("--ckpt", default="model_state_dict.pth", help="relative to --run (COCO CURRENT: epoch_ckpt/e044/model_state_dict.pth)")
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--gammas", default="10,2,0.5"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); gammas = [float(x) for x in a.gammas.split(",")]
    args = RP.parse_args_txt(os.path.join(a.run, "args.txt")); dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    assert getattr(args, "routing_space", "adapted") == "adapted" and getattr(args, "router_type", "sinkhorn") == "sinkhorn"
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = RP.DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                  load_database=False, load_test=False, return_index=True,
                                  qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    optr = np.load(os.path.join(cache, "opt_train_rows.npy")); opt = set(optr.tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    T = None
    if a.targets:
        T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}; idx = [i for i in idx if int(rows[i]) in pos]
    idx = idx[:a.n]

    bb = DC.load_backbone(dev); vm = bb.model.vision_model
    head = lambda z: bb.model.visual_projection(vm.post_layernorm(z))

    # ---- text centroids from opt_train captions only; dense-key mean from the first 1,000 opt rows ----
    tp_all = np.load(os.path.join(cache, "text_part.f16.npy"), mmap_mode="r"); ht = np.load(os.path.join(cache, "has_text.bool.npy"))
    oc = np.sort(optr); oc = oc[ht[oc]]
    Tc = torch.from_numpy(np.asarray(tp_all[oc][:, 1:5], dtype=np.float32)).to(dev)            # [n_opt, 4, 512] raw
    tmean = Tc.mean(0, keepdim=True)                                                             # [1, 4, 512]
    cent = {"raw": [], "c": []}
    for m in range(L):
        cent["raw"].append(skmeans(F.normalize(Tc[:, m], dim=-1)))
        cent["c"].append(skmeans(F.normalize(Tc[:, m] - tmean[0, m], dim=-1)))
    cent = {k: torch.stack(v) for k, v in cent.items()}                                         # [4, 64, 512]
    vt = np.load(os.path.join(cache, "visual_tokens.f16.npy"), mmap_mode="r")
    with torch.no_grad():
        kacc = []
        for s0 in range(0, 1000, 100):
            Xo = torch.from_numpy(np.asarray(vt[np.sort(optr)[s0:s0 + 100]], dtype=np.float32)).to(dev)
            kacc.append(head(Xo[..., 768:]).float().mean((0, 1)))
        kmean = torch.stack(kacc).mean(0)                                                       # [512]

    model = RP.build(args, os.path.join(a.run, a.ckpt), dev, student=True)
    calls = []; orig = model.router.forward
    def rec(**kw):
        calls.append(dict(kw)); out = orig(**kw); calls[-1]["_out"] = out; return out
    model.router.forward = rec
    capV = {}
    model.visual_adapter.register_forward_hook(lambda mod, i, o: capV.__setitem__("V", o.detach().float()))

    acc = {}; assign = {}
    def add(key, v):
        acc.setdefault(key, []).extend(np.atleast_1d(np.asarray(v, float)).tolist())

    def read(name, P, V, Kraw, Kc, capraw, capc, cov, ht_b):
        """P [B, N, 4] post plan (routing_matrix)."""
        rowm = P.sum(-1); colm = P.sum(1)
        add(f"{name}|slots_per_patch", (P > TINY).float().sum(-1).mean(-1).cpu().numpy())
        add(f"{name}|zero_row", (rowm <= TINY).float().mean(-1).cpu().numpy())
        add(f"{name}|nearzero_row", (rowm < .01 * rowm.mean(-1, keepdim=True)).float().mean(-1).cpu().numpy())
        add(f"{name}|empty_slot", (colm <= TINY).float().mean(-1).cpu().numpy())
        w = P / colm.unsqueeze(1).clamp_min(TINY)
        z = F.normalize(torch.einsum("bnm,bnd->bmd", w, V), dim=-1); iu = torch.triu_indices(L, L, 1)
        add(f"{name}|slot_token_cos", (z @ z.transpose(1, 2))[:, iu[0], iu[1]].mean(-1).cpu().numpy())
        for sp, K_, cap in (("raw", Kraw, capraw), ("c", Kc, capc)):                              # G-b in both spaces
            zk = F.normalize(torch.einsum("bnm,bnd->bmd", w, K_), dim=-1)
            ia = torch.einsum("bmd,mkd->bmk", zk, cent[sp]).argmax(-1)                          # [B, 4]
            ic = torch.einsum("bmd,mkd->bmk", F.normalize(cap, dim=-1), cent[sp]).argmax(-1)
            assign.setdefault(f"{name}|{sp}", {"img": [], "cap": [], "ht": []})
            assign[f"{name}|{sp}"]["img"].append(ia.cpu()); assign[f"{name}|{sp}"]["cap"].append(ic.cpu()); assign[f"{name}|{sp}"]["ht"].append(ht_b.cpu())
        if cov is not None:
            top = P.argmax(-1).cpu().numpy(); routed = (rowm > TINY).cpu().numpy()
            for t, (mt, cv) in cov.items():
                ok = np.isfinite(cv).all(1); tg = (np.nan_to_num(cv) >= 0.5) & ok[:, None]
                for i in np.where(tg.any(1))[0]:
                    add(f"{name}|{t}_top1", ((top[i, tg[i]] == mt) & routed[i, tg[i]]).mean())
            wn = w.cpu().numpy(); cm = colm.cpu().numpy()
            for t, slot in (("primary", 0), ("other", 1)):
                cv = cov[t][1]; ok = np.isfinite(cv).all(1) & (np.nan_to_num(cv).mean(1) >= .01) & (np.nan_to_num(cv).mean(1) <= .80) & (cm[:, slot] > TINY)
                add(f"{name}|mass_ratio_{t}", (wn[ok, :, slot] * cv[ok]).sum(1) / cv[ok].mean(1))

    n_stu_calls = []
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            ii = idx[s0:s0 + 50]; smp = [tr[i] for i in ii]
            X = torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev)
            tp = torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev).float()
            ht_b = torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev)
            vg = torch.stack([s["cached_visual_global"] for s in smp]).to(dev)
            # teacher (training) forward: router kwargs template + adapted values V
            calls.clear(); model.train(); model.quantizer.update_mode = "frozen_for_diag"
            model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=X,
                  cached_visual_global=vg, cached_text_part_raw=tp, cached_has_text=ht_b)
            kw0 = {k: v for k, v in calls[0].items() if k != "_out"}; V = capV["V"]
            assert kw0.get("cost_bias") is None and kw0.get("sparse_ot_gamma") is None, "unexpected router kwargs in CURRENT"
            # deployment forward: the student plan (STU)
            calls.clear(); model.eval(); model.quantizer.update_mode = "frozen_for_diag"
            model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=X,
                  cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
            n_stu_calls.append(len(calls)); P_stu = calls[0]["_out"]["routing_matrix"].float()
            cov = None
            if T is not None:
                cov = {"primary": (0, np.stack([T["primary"][pos[int(rows[i])]] for i in ii])), "other": (1, np.stack([T["other"][pos[int(rows[i])]] for i in ii])),
                       "background": (3, 1.0 - np.stack([T["fg"][pos[int(rows[i])]] for i in ii]))}
            Kraw = head(X[..., 768:]).float(); Kc = Kraw - kmean
            capraw = tp[:, 1:5]; capc = capraw - tmean
            read("STU", P_stu, V, Kraw, Kc, capraw, capc, cov, ht_b)
            B = X.shape[0]
            variants = {}
            for sp, K_, cap in (("", Kraw, capraw), ("-c", Kc, capc)):
                C = cent["raw" if sp == "" else "c"]
                meanA = F.normalize(C.mean(1), dim=-1).unsqueeze(0).expand(B, L, -1)                # [B, 4, 512] same for every image
                mx = torch.einsum("bnd,mkd->bnmk", F.normalize(K_, dim=-1), C).max(-1).values      # [B, N, 4]
                cur = F.normalize(K_, dim=-1) @ meanA.transpose(1, 2)
                variants["CAP" + sp] = (K_, cap, None)
                variants["MEAN" + sp] = (K_, meanA, None)
                variants["NEAR" + sp] = (K_, meanA, mx - cur)                                       # kernel cost = 1 - max_k cos
            for vname, (K_, A_, bias) in variants.items():
                for op in ["E"] + [f"S{g:g}" for g in gammas]:
                    kw = dict(kw0); kw["visual_tokens"] = K_; kw["text_part_tokens"] = A_; kw["epsilon_override"] = EPS; kw["cost_bias"] = bias
                    if op != "E":
                        for k in MASK_KEYS_NONE:
                            if k in kw:
                                kw[k] = None
                        for k in MASK_KEYS_FALSE:
                            if k in kw:
                                kw[k] = False
                        kw["sparse_ot_gamma"] = float(op[1:])
                    r = orig(**kw)
                    read(f"{vname}|{op}", r["routing_matrix"].float(), V, Kraw, Kc, capraw, capc, cov, ht_b)
            print(f"[g0] {s0 + len(ii)}/{len(idx)}", flush=True)

    res = {"run": a.run, "ckpt": a.ckpt, "dataset": args.dataset, "rows": len(idx), "snapshot": SNAP, "eps": EPS, "gammas": gammas,
           "stu_router_calls_per_forward": sorted(set(n_stu_calls)), "kw0_keys_set": sorted(k for k, v in kw0.items() if v is not None and k not in ("visual_tokens", "text_part_tokens")),
           "readings": {k: round(float(np.mean(v)), 4) for k, v in acc.items()}, "codebook": {}}
    for key, d in assign.items():
        ia = torch.cat(d["img"]); ic = torch.cat(d["cap"]); hm = torch.cat(d["ht"])
        out = {}
        for m in range(L):
            cnt = torch.bincount(ia[:, m], minlength=64).float(); p = cnt / cnt.sum()
            q = torch.bincount(ic[hm[:, m + 1] if hm.dim() == 2 else hm, m], minlength=64).float(); q = q / q.sum().clamp_min(1)
            hk = hm[:, m + 1] if hm.dim() == 2 else hm
            out[m + 1] = {"used": int((cnt > 0).sum()), "perplexity": round(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), 2),
                          "agree_with_caption": round(float((ia[hk, m] == ic[hk, m]).float().mean()), 4), "chance": round(float((p * q).sum()), 4)}
        res["codebook"][key] = out
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("readings", "codebook")}))
    names = ["STU"] + [f"{v}|{op}" for v in ("CAP", "CAP-c", "MEAN", "MEAN-c", "NEAR", "NEAR-c") for op in ["E"] + [f"S{g:g}" for g in gammas]]
    print("variant | slots/patch | zero-row | slot cos | top-1 prim / other / bg | mass prim / other")
    for n in names:
        g = lambda k: res["readings"].get(f"{n}|{k}", float("nan"))
        print(f"{n:14s} | {g('slots_per_patch'):.2f} | {g('zero_row'):.3f} | {g('slot_token_cos'):.3f} | "
              f"{g('primary_top1'):.2f} / {g('other_top1'):.2f} / {g('background_top1'):.2f} | {g('mass_ratio_primary'):.2f} / {g('mass_ratio_other'):.2f}")


if __name__ == "__main__":
    main()
