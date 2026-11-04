"""Addendum G6b (2026-10-31; copy of requant.py + --space): deploy-time re-quantisation of the local slots in a chosen partition space.
  space word = G6 (ridge-predicted axis-word scores); vis = the standardised slot token; hyb = [standardised token / sqrt(width) ; standardised
  predicted word scores / sqrt(width)] (equal block weight). requant.py itself is unchanged.
  build:  requant2.py build --space word|vis|hyb --result_dir E --caption_file C --slot2_field F --out FIT.pkl     (fitted on opt_train rows only)
  score:  requant2.py score --fit FIT.pkl --variant MAJ|BIJ -- <scorer.py> <args>
score wraps SigLIP2SemanticOTModel.forward: on deployment forwards each local slot's token -> scaler -> ridge -> nearest k-means centre -> cell ->
codon (table), then the adopted global-first projection; the global slot keeps the model's own codon."""
import os, pickle, runpy, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TD, "stagePD")); sys.path.insert(0, HERE)
import numpy as np, torch                                    # noqa: E402
import codon_word_decoding as CWD                            # noqa: E402  (worktree model module first)
from slot_aware_projection import batch_global_first          # noqa: E402
MS = CWD.MS
HAM = np.array([[sum(((a >> s) & 3) != ((b >> s) & 3) for s in (0, 2, 4)) for b in range(64)] for a in range(64)])


def feat(space, X, P, sc2):
    if space == "word":
        return P
    if space == "vis":
        return X
    assert space == "hyb", space
    Q = sc2.transform(P)
    return np.concatenate([X / np.sqrt(X.shape[1]), Q / np.sqrt(Q.shape[1])], axis=1)


def build(a):
    import json
    from sklearn.cluster import KMeans
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from scipy.optimize import linear_sum_assignment
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    CWD.AXES[1] = a["slot2_field"]; CWD.AXES[2] = "C_action"
    args = parse_args_txt(os.path.join(a["result_dir"], "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    ck = os.path.join(a["result_dir"], "model_state_dict.pth"); model = MS.SigLIP2SemanticOTModel(args)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    cache = args.siglip2_feature_cache_dir; opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    tr, _, _ = CWD.DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"), train_transform=None,
                                   test_transform=None, load_train=True, load_database=False, load_test=False, return_index=True,
                                   qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows); image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    captions = {}
    for line in open(a["caption_file"]):
        r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
    idx = [i for i in range(len(tr)) if int(rows[i]) in opt and str(image_ids[int(rows[i])]) in captions]
    Z, BC = [], []
    with torch.no_grad():
        for s0 in range(0, len(idx), 64):
            b = [tr[i] for i in idx[s0:s0 + 64]]
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([x["cached_visual_tokens_raw"] for x in b]),
                      cached_visual_global=torch.stack([x["cached_visual_global"] for x in b]), cached_text_part_raw=None, cached_has_text=None)
            z = o.get("semantic_visual_tokens"); z = z if z is not None else o["quantizer_input"]
            Z.append(z.float().cpu().numpy()); bi = o["base_indices_per_codebook"].long().cpu().numpy(); BC.append(bi[:, :, 0] * 16 + bi[:, :, 1] * 4 + bi[:, :, 2])
    Z, BC = np.concatenate(Z), np.concatenate(BC); caps = [captions[str(image_ids[int(rows[i])])] for i in idx]
    vocab = CWD.distinctive_vocab(caps); fit = {"slots": {}}
    for m, ax in enumerate(CWD.AXES):
        s = m + 1; Y = CWD.multi_hot(caps, ax, vocab[ax]).astype(np.float32)
        sc = StandardScaler().fit(Z[:, s]); X = sc.transform(Z[:, s]); reg = Ridge(alpha=10.0).fit(X, Y); Pp = reg.predict(X)
        sc2 = StandardScaler().fit(Pp) if a["space"] == "hyb" else None
        km = KMeans(64, n_init=4, random_state=0).fit(feat(a["space"], X, Pp, sc2)); lab = km.labels_
        maj = np.array([np.bincount(BC[lab == c, s], minlength=64).argmax() if (lab == c).any() else 0 for c in range(64)])
        cost = HAM[maj] + 1e-3 * np.arange(64)[None, :] / 64; r_, c_ = linear_sum_assignment(cost); bij = np.zeros(64, dtype=np.int64); bij[r_] = c_
        cen = km.cluster_centers_; e = cen / np.maximum(np.linalg.norm(cen, axis=1, keepdims=True), 1e-9); C = e @ e.T; C = C - C[np.triu_indices(64, 1)].mean()
        w = np.bincount(lab, minlength=64).astype(float); w = (w + 1e-6) / w.sum(); W = np.outer(w, w) * C; np.fill_diagonal(W, 0)
        J = lambda p: float((W * (3 - HAM[p][:, p])).sum()); p = bij.copy(); best = J(p); rng = np.random.default_rng(s)
        for _ in range(20000):
            i, j = rng.integers(0, 64, 2)
            if i == j:
                continue
            p[i], p[j] = p[j], p[i]; v = J(p)
            if v > best:
                best = v
            else:
                p[i], p[j] = p[j], p[i]
        fit["slots"][s] = {"scaler": sc, "ridge": reg, "kmeans": km, "MAJ": maj, "BIJ": p, "maj_distinct": int(len(set(maj.tolist()))), "space": a["space"], "sc2": sc2}
    pickle.dump(fit, open(a["out"], "wb")); print("[requant] fitted", a["out"], {s: v["maj_distinct"] for s, v in fit["slots"].items()}, flush=True)


def score(fit_path, variant, rest):
    fit = pickle.load(open(fit_path, "rb")); cnt = {"fw": 0}; orig = MS.SigLIP2SemanticOTModel.forward

    def fwd(self, *a, **kw):
        out = orig(self, *a, **kw)
        if self.training or kw.get("cached_text_part_raw") is not None or out.get("base_indices_per_codebook") is None:
            return out
        z = out.get("semantic_visual_tokens"); z = z if z is not None else out["quantizer_input"]; z = z.float().cpu().numpy()
        bpc = out["base_indices_per_codebook"]; B = bpc.shape[0]; new = bpc.detach().cpu().long().clone()
        for s, f in fit["slots"].items():
            X = f["scaler"].transform(z[:, s]); cell = f["kmeans"].predict(feat(f["space"], X, f["ridge"].predict(X), f["sc2"])); c = torch.from_numpy(f[variant][cell]).long()
            new[:, s] = torch.stack([c // 16, (c // 4) % 4, c % 4], -1)
        proj = torch.from_numpy(batch_global_first(new.reshape(B, -1).numpy().astype(np.int8)).astype(np.int64))
        out = dict(out); out["base_indices"] = proj.to(out["base_indices"].device, out["base_indices"].dtype)
        out["base_indices_per_codebook"] = proj.reshape(B, 5, 3).to(bpc.device, bpc.dtype); cnt["fw"] += 1
        return out
    MS.SigLIP2SemanticOTModel.forward = fwd
    sys.argv = list(rest)
    try:
        runpy.run_path(rest[0], run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    print(f"[requant] variant {variant}: deployment forwards re-quantised {cnt['fw']}", flush=True)
    if cnt["fw"] == 0:
        sys.exit(3)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build({"space": a[a.index("--space") + 1], "result_dir": a[a.index("--result_dir") + 1], "caption_file": a[a.index("--caption_file") + 1],
               "slot2_field": a[a.index("--slot2_field") + 1], "out": a[a.index("--out") + 1]})
    else:
        k = a.index("--"); o = a[1:k]; score(o[o.index("--fit") + 1], o[o.index("--variant") + 1], a[k + 1:])
