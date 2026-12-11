"""PCM relation for all three datasets (2026-11-05). CPU, train captions and features only. Takes the frozen FNE relation (filtered element words on opt rows) and adds the two per-axis thresholds:
t_pos = lower quartile of c on overlapping opt pairs; t_neg = .70 quantile of c on all opt pairs. c = cosine of per-axis caption features minus the opt mean. Same rule on every axis; no per-axis choice. All opt rows, no sampling, no RNG.
Also writes P / N / unknown shares and the share of anchors with no positive at B = 64, from the full pair matrix."""
import hashlib, json, os, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); FN = os.path.join(os.path.dirname(HERE), "stageFNE", "relation"); C = "/home/yschoi/gdna_cache_dense/"; OUT = os.path.join(HERE, "relation"); os.makedirs(OUT, exist_ok=True)
DS = {"coco": ("mscoco_clip_tokens_s1_v6c1f", "rel_coco"), "nus": ("nuswide_clip_tokens_s1_v6f", "rel_nus"), "flickr25k": ("flickr25k_clip_tokens_s1_v6f", "rel_flickr25k")}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); ALL = {}
for ds, (c, r) in DS.items():
    src = os.path.join(FN, r + ".npz"); z = dict(np.load(src, allow_pickle=False)); meta = json.load(open(os.path.join(FN, r + ".json"))); d = os.path.join(C, c)
    tp = np.load(os.path.join(d, "text_part.f16.npy"), mmap_mode="r"); ot = np.load(os.path.join(d, "opt_train_rows.npy")); ids = json.load(open(os.path.join(d, "image_ids.json")))
    _, code = np.unique(np.asarray([str(ids[int(x)]) for x in ot]), return_inverse=True); assert np.array_equal(code.astype(np.int64), z["img"].astype(np.int64)), ds
    N = len(ot); off = ~np.eye(N, dtype=bool); tpos, tneg, st = [], [], {}
    for m in range(1, 5):
        ip, ix, va = z[f"indptr_{m}"], z[f"indices_{m}"], z[f"valid_{m}"].astype(bool)
        T = np.asarray(tp[ot, m], dtype=np.float32); T = T - T.mean(0, keepdims=True); T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1e-8); G = T @ T.T
        # overlap from the CSR, in blocks
        V = int(ix.max()) + 1; I = np.zeros((N, V), dtype=np.float32)
        for k in range(N):
            I[k, ix[ip[k]:ip[k + 1]]] = 1
        L = (I @ I.T) > 0; el = va & (ip[1:] > ip[:-1]); ok = el[:, None] & el[None, :] & (z["img"][:, None] != z["img"][None, :]) & off   # cross-image eligibility: valid caption AND a non-empty filtered word set
        tn = float(np.quantile(G[off], .70)); tq = min(float(np.quantile(G[L & ok], .25)), .999); tpos.append(tq); tneg.append(tn)   # .999: identical phrases give c = 1 up to float error, so a threshold of 1.0 would drop them arbitrarily
        Pm = L & (G >= tq) & ok; Nm = (~L) & (G <= tn) & ok; P = float(Pm.sum()) / off.sum(); Q = float(Nm.sum()) / off.sum()
        np0 = float(np.mean((1 - Pm.sum(1) / (N - 1)) ** 63)); st[meta["slots"][m - 1]] = {"t_pos": tq, "t_neg": tn, "P": P, "N": Q, "unknown": 1 - P - Q, "no_positive_B64": np0, "pos_per_anchor_B64": 63 * P, "overlap_rate": float((L & ok).sum()) / off.sum(), "eligible_rows": float(el.mean()), "largest_row_positive_share": float(Pm.sum(1).max()) / (N - 1)}
    z["t_pos"] = np.asarray(tpos); z["t_neg"] = np.asarray(tneg); out = os.path.join(OUT, f"pcm_rel_{ds}.npz"); np.savez(out, **z)
    meta2 = dict(meta, source_relation=src, source_relation_sha256=sha(src), npz_sha256=sha(out), rule="t_pos = Q1 of c on overlapping opt pairs; t_neg = q.70 of c on all opt pairs", stats=st); json.dump(meta2, open(out.replace(".npz", ".json"), "w"), indent=1); ALL[ds] = st
    print(ds, os.path.getsize(out) // 1024, "KiB"); [print(f"  {k:18s} elig {v['eligible_rows']:.3f} P {v['P']:.3f} N {v['N']:.3f} unk {v['unknown']:.3f} noPos {v['no_positive_B64']:.2f} pos/anchor {v['pos_per_anchor_B64']:.2f} t+ {v['t_pos']:+.2f} t- {v['t_neg']:+.2f} maxRow {v['largest_row_positive_share']:.2f}") for k, v in st.items()]
json.dump(ALL, open(os.path.join(OUT, "stats_all.json"), "w"), indent=1)
