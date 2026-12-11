"""SIB pseudo-relation graph, revision r2 (2026-11-03; directive_sib_pev_20261103.txt section 1 + decision_ia_completed_sib_review_20261103:
fit / runtime use one normalised float32 feature space and the explicit right CDF). Fitted on optimization-training rows only.
  sib_graph.py --result_dir PARENT_EPOCH_DIR --ids_json RCP.json --out GRAPH.npz
Per local axis m (text_part columns 1-4):
  * representation: the raw CLIP caption embedding of axis m in the model's fixed per-slot partial-whitening space (_whiten_slots), L2-
    normalised in float32 and STORED AS float32 (the runtime reads exactly these vectors, without renormalising);
  * cosine: qcos = round(float64 dot of the stored float32 vectors, 1e-7) -- the same function at fit and at runtime (sib_core.qcos), so
    identical caption pairs give identical values;
  * valid row: has_text and a non-empty axis-m caption string (missing axes masked);
  * affinity s = F_right(qcos) = #knots <= qcos / len(knots), knots = qcos over a deterministic seed-42 sample of <= 100000 distinct-image
    valid pairs (rank, not a calibrated probability);
  * positive edge: reciprocal top-8 (exact chunked neighbours; ties broken by trainset position via a stable sort) AND s >= .995;
    negative: s <= .5; every other cross-image pair unknown (excluded by the loss).
Thresholds and K are frozen across datasets. Saved: float32 unit features, validity, sorted knots, the positive edge list (trainset positions,
i < j) with affinities, coverage / degree statistics."""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(TD, "stageGD")); sys.path.insert(0, HERE)
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402
from sib_core import qcos, f_right                          # noqa: E402  (the runtime's own functions)

K_NN, S_POS, S_NEG, N_CDF = 8, 0.995, 0.5, 100000


def main():
    ap = argparse.ArgumentParser()
    for k in ("--result_dir", "--ids_json", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(); torch.set_grad_enabled(False)
    args, model, *_ = GD.build(a.result_dir, "cpu")
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    cache = args.siglip2_feature_cache_dir
    slots = json.load(open(os.path.join(cache, "SLOT_MAP.json")))["slots"][:5]
    image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    fr = np.asarray(trainset._feat_cache_rows)
    tp_all = np.load(os.path.join(cache, "text_part.f16.npy"), mmap_mode="r")
    caps = {}
    for line in open(args.qwen_text_cache_path):
        x = json.loads(line); caps[str(x["image_id"])] = x.get("codebook_texts") or x.get("descriptions") or {}
    hp = os.path.join(cache, "has_text.bool.npy"); hasT = np.load(hp) if os.path.exists(hp) else None
    N = len(trainset); opt = np.asarray(opt, dtype=np.int64)
    feat = np.zeros((N, 4, 512), dtype=np.float32); valid = np.zeros((N, 4), dtype=bool)
    raw = torch.from_numpy(np.stack([np.asarray(tp_all[int(fr[i])], dtype=np.float32) for i in opt]))   # [n, 5, 512]
    wh = F.normalize(model._whiten_slots(raw[:, 1:5], slot_offset=1).float(), dim=-1)                   # [n, 4, 512] float32 unit
    for k, i in enumerate(opt):
        iid = str(image_ids[int(fr[i])]); c = caps.get(iid) or {}
        ht = bool(hasT[int(fr[i])]) if hasT is not None else True
        for m in range(4):
            valid[i, m] = ht and bool(str(c.get(slots[m + 1], "") or "").strip())
        feat[i] = wh[k].numpy()
    rng = np.random.default_rng(42)
    out = {"feat": feat, "valid": valid, "opt": opt}
    stats = {"revision": "r2", "N_trainset": int(N), "n_opt": int(len(opt)), "slots": slots[1:], "K": K_NN, "s_pos": S_POS, "s_neg": S_NEG,
             "n_cdf_pairs_max": N_CDF, "cos_quantum": 1e-7, "axes": {}}
    E_all, W_all, A_all = [], [], []
    for m in range(4):
        rows = opt[valid[opt, m]]; n = len(rows); X = torch.from_numpy(feat[rows, m])
        i1 = rng.integers(0, n, size=3 * N_CDF); i2 = rng.integers(0, n, size=3 * N_CDF); keep = i1 != i2
        i1, i2 = i1[keep][:N_CDF], i2[keep][:N_CDF]
        knots = torch.cat([qcos(X[i1[s:s + 4096]], X[i2[s:s + 4096]], pairwise=True) for s in range(0, len(i1), 4096)])
        knots = torch.sort(knots).values
        top = np.zeros((n, K_NN), dtype=np.int64)
        for s0 in range(0, n, 2048):
            S = qcos(X[s0:s0 + 2048], X); S[torch.arange(S.shape[0]), torch.arange(s0, s0 + S.shape[0])] = -9.0
            top[s0:s0 + 2048] = torch.sort(-S, dim=1, stable=True).indices[:, :K_NN].numpy()
        nb = [set(t.tolist()) for t in top]
        edges, aff = [], []
        for u in range(n):
            for v in top[u]:
                v = int(v)
                if u < v and u in nb[v]:
                    s = float(f_right(knots, qcos(X[u:u + 1], X[v:v + 1]))[0, 0])
                    if s >= S_POS:
                        edges.append((int(rows[u]), int(rows[v]))); aff.append(s)
        deg = np.zeros(N, dtype=np.int64)
        for u, v in edges:
            deg[u] += 1; deg[v] += 1
        E_all += edges; W_all += aff; A_all += [m] * len(edges)
        L = len(knots); stats["axes"][slots[m + 1]] = {
            "valid_rows": int(n), "missing_rows": int(len(opt) - n), "edges": len(edges), "rows_with_edge": int((deg[rows] > 0).sum()),
            "coverage_rows_with_edge": float((deg[rows] > 0).mean()) if n else 0.0,
            "degree_mean_over_covered": float(deg[rows][deg[rows] > 0].mean()) if (deg[rows] > 0).any() else 0.0, "degree_max": int(deg.max()),
            "knot_at_s_pos": float(knots[min(L - 1, int(np.ceil(S_POS * L)) - 1)]), "largest_knot_with_F_right_le_.5": float(knots[L // 2 - 1]),
            "knots_equal_1": int((knots >= 1.0).sum())}
        out[f"knots_{m}"] = knots.numpy()
    out["edges"] = np.asarray(E_all, dtype=np.int64).reshape(-1, 2); out["edge_aff"] = np.asarray(W_all, dtype=np.float64)
    out["edge_axis"] = np.asarray(A_all, dtype=np.int64)
    np.savez(a.out, **out)
    stats.update(ids=ids, result_dir=a.result_dir, out=a.out, sha256=hashlib.sha256(open(a.out, "rb").read()).hexdigest(),
                 caption_file=args.qwen_text_cache_path, whiten_npz=getattr(args, "text_whiten_npz", None))
    json.dump(stats, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print("[sib_graph r2]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
