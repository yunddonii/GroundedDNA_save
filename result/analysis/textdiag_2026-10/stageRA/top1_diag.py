"""Top-1 diagnosis (2026-10-23, user question: why does only about half of a named object's patches pick the named slot first?). No training.

COCO held-out rows with GT maps (build_coco_targets.py; primary -> slot 1, other object -> slot 2, background = 1 - all instances -> slot 4). Target patches: coverage >= .5; non-target
patches: coverage 0. Four similarity spaces, each giving S[p, m] = cos(patch p, anchor m) for the four local slots:
  frozen_res    visual_projection(post_layernorm(residual last-layer patch token))  vs the image's raw CLIP caption embeddings (text_part[:, 1:5])
  frozen_dense  the same head on the ClearCLIP-style dense half of the packed cache  vs the same caption embeddings
  adapted_T     the router's own inputs in the caption-routed training forward (adapted keys, caption anchors after whitening + text adapters)
  adapted_D     the router's inputs in the deployment forward (adapted keys, student anchors)
  *_centered    the frozen spaces with the image's mean patch removed (CLIP-Surgery-style removal of the shared component)
  frozen_dense also gets a plan: the trained router module (same epsilon, unbalanced marginals, adaptive top-p kwargs as the caption-routed call) run on
               the frozen dense patches and the raw caption embeddings, no adapters
Readings per space and target: within-image AUC of S[:, m_t] (target vs non-target patches: does the slot's anchor prefer its object?);
top-1 by similarity (target patches whose highest-similarity anchor is m_t; chance .25); the margin S[p, m_t] - max_{m != m_t} S[p, m]; which slot
wins when m_t loses; the spread of S[:, m_t] over patches (and spread / epsilon for the router spaces); anchor-anchor cosine and anchor-to-mean-
patch cosine. For the router spaces also top-1 of the pre-mask plan and of the post-mask plan (does the Sinkhorn scaling move the top slot?).
Frozen source snapshot (router_probe.SNAP); the frozen CLIP head from stageS0/dense_clip.py.
Usage: top1_diag.py --run RUN --targets coco_targets.npz [--n 1000] --out OUT.json
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import router_probe as RP                                   # noqa: E402
import numpy as np, torch, torch.nn.functional as F         # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageS0"))
M = 4


def auc_rows(S, pos, neg):
    """S [n, N], pos/neg [n, N] bool -> per-image AUC (NaN if a class is empty)."""
    out = np.full(S.shape[0], np.nan)
    for i in range(S.shape[0]):
        a, b = S[i, pos[i]], S[i, neg[i]]
        if len(a) and len(b):
            out[i] = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--targets", required=True)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--out", required=True); a = ap.parse_args()
    args = RP.parse_args_txt(os.path.join(a.run, "args.txt")); dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    cache = args.siglip2_feature_cache_dir; eps = float(getattr(args, "sinkhorn_epsilon_final", 0.1))
    tr, _, _ = RP.DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                  load_database=False, load_test=False, return_index=True,
                                  qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt) and int(rows[i]) in pos][:a.n]
    import dense_clip as DC
    bb = DC.load_backbone(dev); vm = bb.model.vision_model; head = lambda z: bb.model.visual_projection(vm.post_layernorm(z))
    model = RP.build(args, os.path.join(a.run, "model_state_dict.pth"), dev, student=True)
    calls = []
    orig = model.router.forward
    def rec(**kw):
        calls.append({"keys": kw["visual_tokens"].detach().float(), "anchors": kw["text_part_tokens"].detach().float(), "kw": dict(kw)})
        return orig(**kw)
    model.router.forward = rec
    acc = {}
    def add(space, key, v):
        acc.setdefault(space, {}).setdefault(key, []).append(np.asarray(v, float))
    with torch.no_grad():
        for s0 in range(0, len(idx), 50):
            ii = idx[s0:s0 + 50]; smp = [tr[i] for i in ii]
            X = torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev).float()
            assert X.shape[-1] == 1536, X.shape
            tp = torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev).float()
            ht = torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev)
            vg = torch.stack([s["cached_visual_global"] for s in smp]).to(dev)
            cov = {"primary": np.stack([T["primary"][pos[int(rows[i])]] for i in ii]), "other": np.stack([T["other"][pos[int(rows[i])]] for i in ii]),
                   "background": 1.0 - np.stack([T["fg"][pos[int(rows[i])]] for i in ii])}
            base = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=X.half() if smp[0]["cached_visual_tokens_raw"].dtype == torch.float16 else X,
                        cached_visual_global=vg)
            calls.clear(); model.train(); model.quantizer.update_mode = "frozen_for_diag"
            oT = model(**base, cached_text_part_raw=tp, cached_has_text=ht)
            cT = calls[0]
            calls.clear(); model.eval()
            oD = model(**base, cached_text_part_raw=None, cached_has_text=None)
            cD = calls[0]
            Fr, Fd = head(X[..., :768]), head(X[..., 768:])
            kwT = dict(cT["kw"]); kwT.update(visual_tokens=Fd, text_part_tokens=tp[:, 1:5], part_mask=None)
            rd = orig(**kwT)                                                                    # the trained router's Sinkhorn + mask on the frozen dense space
            spaces = {
                "frozen_res": (Fr, tp[:, 1:5], None, None),
                "frozen_res_centered": (Fr - Fr.mean(1, keepdim=True), tp[:, 1:5], None, None),
                "frozen_dense": (Fd, tp[:, 1:5], rd["routing_matrix_premask"].float(), rd["routing_matrix"].float()),
                "frozen_dense_centered": (Fd - Fd.mean(1, keepdim=True), tp[:, 1:5], None, None),
                "adapted_T": (cT["keys"], cT["anchors"], oT["routing_matrix_premask"].float(), oT["local_routing_matrix"].float()),
                "adapted_D": (cD["keys"], cD["anchors"], oD["routing_matrix_premask"].float(), oD["local_routing_matrix"].float()),
            }
            for sp, (K, A, Ppre, Ppost) in spaces.items():
                assert A.shape[1] == M and K.shape[1] == 196, (sp, A.shape, K.shape)
                Kn, An = F.normalize(K, dim=-1), F.normalize(A, dim=-1)
                S = torch.einsum("bnd,bmd->bnm", Kn, An).cpu().numpy()                         # [B, 196, 4]
                Ac = torch.einsum("bmd,bkd->bmk", An, An).cpu().numpy(); iu = np.triu_indices(M, 1)
                add(sp, "anchor_anchor_cos", Ac[:, iu[0], iu[1]].mean(1))
                add(sp, "anchor_meanpatch_cos", F.cosine_similarity(An, F.normalize(Kn.mean(1), dim=-1).unsqueeze(1), dim=-1).cpu().numpy().mean(1))
                add(sp, "patch_patch_cos", ((Kn @ Kn.transpose(1, 2)).sum((1, 2)).cpu().numpy() - 196) / (196 * 195))
                for t, mt in (("primary", 0), ("other", 1), ("background", 3)):
                    cv = cov[t]; ok = np.isfinite(cv).all(1)
                    if not ok.any():
                        continue
                    cvz = np.nan_to_num(cv); tg = (cvz >= 0.5) & ok[:, None]; ng = (cvz == 0) & ok[:, None]
                    has = tg.any(1)
                    add(sp, f"{t}_auc_within", auc_rows(S[:, :, mt], tg, ng)[has])
                    top = S.argmax(-1)
                    for i in np.where(has)[0]:
                        tp_ = tg[i]
                        add(sp, f"{t}_top1_sim", (top[i, tp_] == mt).mean())
                        oth = np.delete(S[i][tp_], mt, axis=1)
                        add(sp, f"{t}_margin", (S[i][tp_, mt] - oth.max(1)).mean())
                        w = np.bincount(top[i, tp_][top[i, tp_] != mt], minlength=M) / max(1, tp_.sum())
                        add(sp, f"{t}_wrong_winner_share", w)
                        add(sp, f"{t}_spread", S[i, :, mt].std())
                        if Ppre is not None:
                            pr, po = Ppre[i].cpu().numpy(), Ppost[i].cpu().numpy()
                            add(sp, f"{t}_top1_plan_premask", (pr[tp_].argmax(-1) == mt).mean())
                            add(sp, f"{t}_top1_plan_postmask", (po[tp_].argmax(-1) == mt).mean())
                            add(sp, f"{t}_plan_flips_top", (pr[tp_].argmax(-1) != top[i, tp_]).mean())
    res = {"run": a.run, "rows": len(idx), "epsilon_final": eps, "snapshot": RP.SNAP, "spaces": {}}
    for sp, d in acc.items():
        r = {}
        for k, v in d.items():
            if k.endswith("winner_share"):
                r[k] = np.stack(v).mean(0).round(4).tolist()
            else:
                flat = np.concatenate([np.atleast_1d(x) for x in v]); r[k] = RP.boot(flat)
        if "adapted" in sp:
            for t in ("primary", "other", "background"):
                if f"{t}_spread" in r and r[f"{t}_spread"]:
                    r[f"{t}_spread_over_eps"] = round(r[f"{t}_spread"]["mean"] / eps, 3)
        res["spaces"][sp] = r
    json.dump(res, open(a.out, "w"), indent=1)
    for sp, r in res["spaces"].items():
        print(sp, {k: (v["mean"] if isinstance(v, dict) else v) for k, v in r.items() if any(x in k for x in ("auc", "top1", "margin", "anchor_anchor", "spread_over", "flips"))})


if __name__ == "__main__":
    main()
