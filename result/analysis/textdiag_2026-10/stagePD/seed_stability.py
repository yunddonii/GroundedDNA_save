"""Seed stability of the image-similarity -> code-similarity relation (2026-10-17, user request; no training).

For one arm's three seed runs (same cache, same held-out rows = the A3 validation rows), the deployed codes (no captions) of every row:
codeword indices and codons of the 5 slots. Image similarity = cosine of the cached frozen-CLIP global feature (identical for all
seeds). Per pair of images:
  H     = share of the 15 DNA bases that are equal (the retrieval code; 1 - normalised Hamming distance),
  Hloc  = the same over the 12 local bases,
  same_m = slot m's codon is identical (m = 0 global, 1..4 local),
  cw_m   = slot m's codeword is identical.
Reports
  (1) the relation curve per seed: mean H and same_m in CLIP-similarity percentile bins (top 0.5 %, 0.5-2, 2-5, 5-20, 20-50, bottom 50 %),
      with the across-seed mean / SD / range per bin;
  (2) cross-seed agreement over all pairs and over the top-2 % CLIP pairs: Spearman of H between seeds; per slot, for pairs sharing
      the slot-m codon in seed s, the share also sharing it in seed t (and the base rate), Cohen's kappa;
  (3) per-query stability: mean over queries of the Spearman correlation of H(query, .) between seeds; Jaccard of the neighbour sets
      within Hamming distance <= 3 bases;
  (4) code-vs-image agreement per seed: Spearman(H, CLIP cosine) over all pairs.
Usage: seed_stability.py --runs RUN42 RUN43 RUN44 --label NAME --out OUT.json   (each RUN may be a run or an epoch_ckpt/eXXX dir)
"""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402
import dataloaders as DL                                    # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

for _m in (MS, DL):
    assert _m.__file__.startswith(WT + "/"), _m.__file__

BINS = [("top0.5%", 99.5, 100.0), ("0.5-2%", 98.0, 99.5), ("2-5%", 95.0, 98.0), ("5-20%", 80.0, 95.0), ("20-50%", 50.0, 80.0), ("bottom50%", 0.0, 50.0)]


def rankdata(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x), dtype=np.float64); r[o] = np.arange(len(x), dtype=np.float64)
    xs = x[o]; i = 0
    while i < len(xs):                                    # average ties
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rankdata(np.asarray(a, np.float64)), rankdata(np.asarray(b, np.float64))
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def kappa(x, y):
    x = x.astype(bool); y = y.astype(bool); po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def codes_for(run, dev):
    args = parse_args_txt(os.path.join(run, "args.txt")); args.device = dev; args.lambda_mec = 0.0
    ck = os.path.join(run, "model_state_dict.pth")
    m = MS.SigLIP2SemanticOTModel(args); res = m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
    apply_inference_epoch(m, ck, args); m.to(dev).eval()
    cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy"))); allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting="setting1", train_transform=None, test_transform=None,
                               load_train=True, load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows); idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    cw, cd, vg = [], [], []
    with torch.no_grad():
        for s0 in range(0, len(idx), 64):
            b = [tr[i] for i in idx[s0:s0 + 64]]
            vt = torch.stack([x["cached_visual_tokens_raw"] for x in b]).to(dev); g = torch.stack([x["cached_visual_global"] for x in b])
            o = m(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                  cached_visual_global=g.to(dev), cached_text_part_raw=None, cached_has_text=None)
            cw.append(o["codebook_indices"].cpu().long()); cd.append(o["base_indices_per_codebook"].cpu().long()); vg.append(g.float())
    return [int(rows[i]) for i in idx], torch.cat(cw).numpy(), torch.cat(cd).numpy(), torch.cat(vg).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R = [codes_for(r, dev) for r in a.runs]
    assert all(R[0][0] == x[0] for x in R), "seeds must share the held-out rows"
    rows, _, _, vg = R[0]; N = len(rows)
    vg = vg / np.linalg.norm(vg, axis=1, keepdims=True).clip(1e-9)
    iu = np.triu_indices(N, 1)
    clip = (vg @ vg.T)[iu]
    pct = np.percentile(clip, [b[1] for b in BINS] + [100.0])
    bins = {}
    for name, lo, hi in BINS:
        lo_v, hi_v = np.percentile(clip, lo), np.percentile(clip, hi)
        bins[name] = (clip >= lo_v) & (clip <= hi_v) if hi == 100.0 else (clip >= lo_v) & (clip < hi_v)
    top2 = clip >= np.percentile(clip, 98.0)
    per_seed = []
    for rows_s, cw, cd, _ in R:
        B = cd.reshape(N, -1)                                 # [N, 15] bases
        H = np.zeros(len(iu[0])); Hl = np.zeros(len(iu[0]))
        for k in range(B.shape[1]):
            eq = (B[:, k][:, None] == B[:, k][None, :])[iu]
            H += eq; Hl += eq if k >= 3 else 0
        H /= B.shape[1]; Hl /= (B.shape[1] - 3)
        codon = cd[:, :, 0] * 16 + cd[:, :, 1] * 4 + cd[:, :, 2]
        same = [((codon[:, m][:, None] == codon[:, m][None, :])[iu]) for m in range(codon.shape[1])]
        cws = [((cw[:, m][:, None] == cw[:, m][None, :])[iu]) for m in range(cw.shape[1])]
        dist = np.zeros((N, N));
        for k in range(B.shape[1]):
            dist += (B[:, k][:, None] != B[:, k][None, :])
        per_seed.append({"H": H, "Hl": Hl, "same": same, "cw": cws, "dist": dist})
    out = {"label": a.label, "runs": a.runs, "n_rows": N, "n_pairs": int(len(iu[0])), "clip_bin_thresholds": [round(float(x), 4) for x in pct]}
    # (1) relation curves
    curve = {}
    for name, msk in bins.items():
        e = {"n_pairs": int(msk.sum()), "clip_mean": round(float(clip[msk].mean()), 4)}
        hv = [float(p["H"][msk].mean()) for p in per_seed]
        e["H_per_seed"] = [round(x, 4) for x in hv]; e["H_mean"] = round(float(np.mean(hv)), 4); e["H_sd"] = round(float(np.std(hv, ddof=1)), 4)
        for m in range(5):
            v = [float(p["same"][m][msk].mean()) for p in per_seed]
            e[f"same_codon_slot{m}"] = [round(x, 4) for x in v]
        curve[name] = e
    out["relation_curve"] = curve
    # (2) cross-seed agreement
    agree = {}
    for i in range(len(per_seed)):
        for j in range(i + 1, len(per_seed)):
            key = f"s{i}-s{j}"; P, Q = per_seed[i], per_seed[j]
            e = {"spearman_H_all_pairs": round(spearman(P["H"], Q["H"]), 4), "spearman_H_top2pct": round(spearman(P["H"][top2], Q["H"][top2]), 4),
                 "pearson_H_all_pairs": round(float(np.corrcoef(P["H"], Q["H"])[0, 1]), 4)}
            for m in range(5):
                x, y = P["same"][m][top2], Q["same"][m][top2]
                e[f"slot{m}_top2_same_s"] = round(float(x.mean()), 4); e[f"slot{m}_top2_same_t"] = round(float(y.mean()), 4)
                e[f"slot{m}_top2_P_same_t_given_same_s"] = round(float(y[x].mean()), 4) if x.any() else None
                e[f"slot{m}_top2_kappa"] = round(kappa(x, y), 4)
                xa, ya = P["same"][m], Q["same"][m]
                e[f"slot{m}_all_P_same_t_given_same_s"] = round(float(ya[xa].mean()), 4) if xa.any() else None
                e[f"slot{m}_all_base_rate_t"] = round(float(ya.mean()), 4)
            # (3) per-query
            rho = []
            for q in range(N):
                a1 = np.delete(P["dist"][q], q); b1 = np.delete(Q["dist"][q], q)
                rho.append(spearman(-a1, -b1))
            e["per_query_spearman_mean"] = round(float(np.nanmean(rho)), 4)
            jac = []
            for q in range(N):
                A_ = set(np.where(P["dist"][q] <= 3)[0]) - {q}; B_ = set(np.where(Q["dist"][q] <= 3)[0]) - {q}
                if A_ or B_:
                    jac.append(len(A_ & B_) / len(A_ | B_))
            e["radius3_neighbour_jaccard_mean"] = round(float(np.mean(jac)), 4) if jac else None
            e["radius3_neighbours_mean_count"] = [round(float(((P["dist"] <= 3).sum(1) - 1).mean()), 2), round(float(((Q["dist"] <= 3).sum(1) - 1).mean()), 2)]
            agree[key] = e
    out["cross_seed"] = agree
    # (4) code vs image
    out["spearman_H_vs_clip_per_seed"] = [round(spearman(p["H"], clip), 4) for p in per_seed]
    out["spearman_Hloc_vs_clip_per_seed"] = [round(spearman(p["Hl"], clip), 4) for p in per_seed]
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("label", "n_rows", "spearman_H_vs_clip_per_seed")}))
    for name, e in curve.items():
        print(f"  {name:10s} clip {e['clip_mean']:.3f}  H {e['H_per_seed']} (sd {e['H_sd']})  same slot1 {e['same_codon_slot1']}  slot4 {e['same_codon_slot4']}")
    for k, e in agree.items():
        print(f"  {k}: spearman H all {e['spearman_H_all_pairs']} top2 {e['spearman_H_top2pct']} per-query {e['per_query_spearman_mean']} "
              f"jaccard r3 {e['radius3_neighbour_jaccard_mean']} | slot1 top2 P(same_t|same_s) {e['slot1_top2_P_same_t_given_same_s']} base {e['slot1_top2_same_t']} kappa {e['slot1_top2_kappa']}")


if __name__ == "__main__":
    main()
