"""Relation statistics for the PCME++ adaptation review (2026-11-05; pcmepp_adaptation_review_20261105 section D). CPU, opt_train captions and text features only; no model, no checkpoint, no image, no test, no label.
Lexical relation L = the frozen FNE relation (filtered element-word overlap, opt rows, max_df .20). Embedding relation c = per-axis caption feature minus the opt mean, unit norm (the loss's _centred_axis_text at its limit).
Output: JSON with, per dataset and axis: overlap rate, cos quantiles, P(L | c >= quantile), recall, P(L | c <= quantile), candidate P / N / unknown shares, anchors without a positive at B = 64. Sample of opt rows, numpy default_rng(0)."""
import json, os, sys
import numpy as np
C = "/home/yschoi/gdna_cache_dense/"; R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageFNE", "relation")
DS = {"coco": ("mscoco_clip_tokens_s1_v6c1f", "rel_coco"), "nus": ("nuswide_clip_tokens_s1_v6f", "rel_nus"), "flickr25k": ("flickr25k_clip_tokens_s1_v6f", "rel_flickr25k")}
S = 3000; Q_HI = (.99, .98, .95, .90, .80); Q_LO = (.30, .50, .70, .80); out = {}; ex = {}
for ds, (c, r) in DS.items():
    z = np.load(os.path.join(R, r + ".npz"), allow_pickle=False); meta = json.load(open(os.path.join(R, r + ".json")))
    d = os.path.join(C, c); tp = np.load(os.path.join(d, "text_part.f16.npy"), mmap_mode="r"); ot = np.load(os.path.join(d, "opt_train_rows.npy")); ids = json.load(open(os.path.join(d, "image_ids.json")))
    _, code = np.unique(np.asarray([str(ids[int(x)]) for x in ot]), return_inverse=True)
    if not np.array_equal(code.astype(np.int64), z["img"].astype(np.int64)):
        sys.exit(f"{ds}: opt_train_rows order differs from the relation's opt order")
    caps = {}
    for ln in open(os.path.join(d, "captions_axes_v6r3a.jsonl" if ds == "coco" else "captions_axes_v6r1.jsonl")):
        o = json.loads(ln); caps[str(o.get("image_id"))] = o.get("codebook_texts") or {}
    sl = meta["slots"]; rng = np.random.default_rng(0); pick = np.sort(rng.choice(len(ot), min(S, len(ot)), replace=False)); res = {}
    for m in range(1, 5):
        ip, ix, va = z[f"indptr_{m}"], z[f"indices_{m}"], z[f"valid_{m}"].astype(bool)
        T = np.asarray(tp[ot, m], dtype=np.float32); T = T - T.mean(0, keepdims=True); T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1e-8)
        A = T[pick]; G = A @ A.T; n = len(pick); off = ~np.eye(n, dtype=bool)
        V = int(ix.max()) + 1 if len(ix) else 1; I = np.zeros((n, V), dtype=np.float32)
        for k, o in enumerate(pick):
            I[k, ix[ip[o]:ip[o + 1]]] = 1
        L = (I @ I.T) > 0; L &= va[pick][:, None] & va[pick][None, :]
        phr = [str((caps.get(str(ids[int(ot[o])])) or {}).get(sl[m - 1], "")).strip().lower() for o in pick]; _, pid = np.unique(phr, return_inverse=True); E = pid[:, None] == pid[None, :]
        g = G[off]; l = L[off]; base = float(l.mean()); row = {"base_lexical_overlap": base, "exact_phrase_rate": float(E[off].mean()), "cos_quantiles": {str(q): float(np.quantile(g, q)) for q in (.05, .5, .8, .9, .95, .98, .99)}, "hi": {}, "lo": {}}
        nop = lambda P: float(np.mean((1 - P.sum(1) / (n - 1)) ** 63))
        row["no_positive_B64_lexical"] = nop(L & off); row["pos_per_anchor_B64_lexical"] = 63 * base
        for q in Q_HI:
            t = float(np.quantile(g, q)); s = g >= t; P = (G >= t) & off
            row["hi"][str(q)] = {"t": t, "precision_lexical": float(l[s].mean()), "recall_lexical": float((l & s).sum() / max(1, l.sum())), "no_positive_B64": nop(P), "pos_per_anchor_B64": 63 * float(s.mean())}
        for q in Q_LO:
            t = float(np.quantile(g, q)); s = g <= t
            row["lo"][str(q)] = {"t": t, "lexical_rate_inside": float(l[s].mean())}
        # candidate: positive = overlap AND cos >= median cos of overlapping pairs' lower quartile; negative = no overlap AND cos <= the .70 quantile; the rest unknown
        tp_ = float(np.quantile(g[l], .25)) if l.any() else 1.0; tn = float(np.quantile(g, .70))
        Pm = L & (G >= tp_) & off; Nm = (~L) & (G <= tn) & off; val = va[pick][:, None] & va[pick][None, :] & off; Nm &= val
        row["candidate"] = {"t_pos": tp_, "t_neg": tn, "P_share": float(Pm[off].mean()), "N_share": float(Nm[off].mean()), "unknown_share": float(1 - Pm[off].mean() - Nm[off].mean()), "no_positive_B64": nop(Pm), "pos_per_anchor_B64": 63 * float(Pm[off].mean()), "phrase_equal_in_P": float(E[Pm].mean()) if Pm.any() else None}
        res[sl[m - 1]] = row
        # a few candidate-positive pairs to read by eye
        ii, jj = np.where(Pm & (np.triu(np.ones((n, n), dtype=bool), 1)))
        if len(ii):
            sel = rng.choice(len(ii), min(6, len(ii)), replace=False); ex.setdefault(ds, {})[sl[m - 1]] = [(phr[ii[k]], phr[jj[k]], round(float(G[ii[k], jj[k]]), 3)) for k in sel]
    out[ds] = res
print(json.dumps(out)[:200]); os.makedirs("/data/yschoi/gdna_fixedh_route/pcm_prep", exist_ok=True)
json.dump({"stats": out, "examples": ex}, open("/data/yschoi/gdna_fixedh_route/pcm_prep/relation_stats.json", "w"), indent=1)
for ds, res in out.items():
    print("==", ds)
    for ax, r in res.items():
        h = r["hi"]; c = r["candidate"]
        print(f"{ax:18s} L {r['base_lexical_overlap']:.3f} phrase {r['exact_phrase_rate']:.4f} noPosL {r['no_positive_B64_lexical']:.2f} | cos q50 {r['cos_quantiles']['0.5']:+.2f} q98 {r['cos_quantiles']['0.98']:+.2f} | P(L|top2%) {h['0.98']['precision_lexical']:.2f} rec {h['0.98']['recall_lexical']:.2f} noPos {h['0.98']['no_positive_B64']:.2f} | P(L|top10%) {h['0.9']['precision_lexical']:.2f} rec {h['0.9']['recall_lexical']:.2f} | L in bottom70% {r['lo']['0.7']['lexical_rate_inside']:.3f} | cand P {c['P_share']:.3f} N {c['N_share']:.3f} unk {c['unknown_share']:.3f} noPos {c['no_positive_B64']:.2f} pos/anchor {c['pos_per_anchor_B64']:.2f} phraseEq {c['phrase_equal_in_P']:.2f}")
for ds, e in ex.items():
    print("==ex", ds)
    for ax, v in e.items():
        print(ax, v[:4])
