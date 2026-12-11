"""Stage V7 U2 (2026-11-13): build the fixed caption-centroid files for --u2_local_codebook_npz. CPU only; opt_train captions only
(rows with a caption); no image tensor, model or checkpoint. Per local axis m (text_part columns 1..4 = local banks 1..4):
tmean_m = mean of the raw CLIP caption features over the opt_train rows; E_m = spherical k-means (K 64) of the centred, row-normalised
features, using the same routine as step 0 and the rank diagnostic (g0_route.skmeans: D^4-type seeding, see the 2026-11-13 correction).
Writes u2_E/<ds>.npz (E [4, 64, 512] row-normalised, tmean [4, 512]) and u2_E/<ds>.json (provenance)."""
import hashlib, json, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g0_route import skmeans                                 # noqa: E402

C = "/home/yschoi/gdna_cache_dense/"
DS = {"coco": "mscoco_clip_tokens_s1_v6c1f", "nus": "nuswide_clip_tokens_s1_v6f", "flickr": "flickr25k_clip_tokens_s1_v6f"}
OUT = os.path.join(HERE, "u2_E"); os.makedirs(OUT, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
for ds, c in DS.items():
    d = os.path.join(C, c); rows_f = os.path.join(d, "opt_train_rows.npy")
    optr = np.sort(np.load(rows_f)); ht = np.load(os.path.join(d, "has_text.bool.npy")); oc = optr[ht[optr]]
    T = torch.from_numpy(np.asarray(np.load(os.path.join(d, "text_part.f16.npy"), mmap_mode="r")[oc][:, 1:5], dtype=np.float32))
    tmean = T.mean(0)                                                                  # [4, 512]
    E = torch.stack([skmeans(F.normalize(T[:, m] - tmean[m], dim=-1)) for m in range(4)])   # [4, 64, 512], unit rows
    assert E.shape == (4, 64, 512) and torch.isfinite(E).all()
    p = os.path.join(OUT, f"{ds}.npz")
    np.savez(p, E=E.numpy().astype(np.float32), tmean=tmean.numpy().astype(np.float32))
    meta = {"dataset": ds, "cache_dir": d, "opt_train_rows_sha256": sha(rows_f), "n_captions": int(len(oc)), "K": 64,
            "columns": "text_part 1..4 (local axes, SLOT_MAP order)", "space": "raw CLIP caption features minus their opt_train mean, rows L2-normalised",
            "kmeans": "g0_route.skmeans (seed 0, 30 Lloyd iterations; seeding p ~ (1 - max cos)^2)", "npz_sha256": sha(p),
            "builder_sha256": sha(os.path.abspath(__file__))}
    json.dump(meta, open(os.path.join(OUT, f"{ds}.json"), "w"), indent=1)
    print(ds, meta["n_captions"], meta["npz_sha256"][:16], flush=True)
