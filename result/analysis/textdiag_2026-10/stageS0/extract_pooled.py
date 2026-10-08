"""Pooled CLIP image features for the train rows of a cache (Stage S0 D8e; no training).

Writes, under --out_dir, float16 memmaps indexed by CACHE ROW (rows outside train_all stay zero):
  global.f16.npy        visual_projection(post_layernorm(CLS))      (positive control vs cached visual_global)
  current_mean.f16.npy  mean over patches of the projected current tokens
  clear_mean.f16.npy    mean over patches of the projected ClearCLIP-style dense tokens
  value_mean.f16.npy    mean over patches of the projected value-path tokens
plus rows.npy (the rows filled) and meta.json (definitions, source cache, PC result).
Usage: extract_pooled.py --dataset {flickr25k,nuswide,mscoco} --out_dir DIR [--batch 128]
"""
import argparse, hashlib, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dense_clip as DC  # noqa: E402

KEYS = ("global", "current_mean", "clear_mean", "value_mean")


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.p, self.tf = paths, tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        try:
            return self.tf(Image.open(self.p[i]).convert("RGB")), True
        except Exception:
            return torch.zeros(3, 224, 224), False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch", type=int, default=128); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True); t0 = time.time()
    c = DC.CACHES[a.dataset]; ids = json.load(open(c + "/image_ids.json")); N = len(ids)
    rows = np.asarray(sorted(int(r) for r in np.load(c + "/train_all_rows.npy")), np.int64)
    paths = [os.path.join(DC.DATASET_ROOTS[a.dataset], ids[r]) for r in rows]
    mm = {k: np.lib.format.open_memmap(os.path.join(a.out_dir, f"{k}.f16.npy"), mode="w+", dtype=np.float16, shape=(N, 512)) for k in KEYS}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb = DC.load_backbone(dev)
    dl = torch.utils.data.DataLoader(_DS(paths, DC.transform()), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    vg = np.load(c + "/visual_global.f16.npy", mmap_mode="r")
    pc, bad, s0 = [], 0, 0
    for pix, ok in dl:
        f = DC.patch_features(bb, pix.to(dev))
        r = rows[s0:s0 + pix.shape[0]]; s0 += pix.shape[0]
        vals = {"global": f["global"], "current_mean": f["current"].mean(1), "clear_mean": f["clear"].mean(1), "value_mean": f["value"].mean(1)}
        for k in KEYS:
            mm[k][r] = vals[k].float().cpu().numpy().astype(np.float16)
        okn = ok.numpy().astype(bool); bad += int((~okn).sum())
        ref = torch.from_numpy(np.asarray(vg[r], np.float32)).to(dev)
        pc.append(F.cosine_similarity(f["global"].float()[torch.from_numpy(okn).to(dev)], ref[torch.from_numpy(okn).to(dev)], dim=-1).cpu().numpy())
    for k in KEYS:
        mm[k].flush()
    pc = np.concatenate(pc)
    np.save(os.path.join(a.out_dir, "rows.npy"), rows)
    meta = {"dataset": a.dataset, "source_cache": c, "n_cache_rows": N, "rows": "train_all_rows.npy", "n_rows": int(len(rows)),
            "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(), "transform": "extract_clip_features._default_transform(224)",
            "backbone": DC.DEFAULT_CLIP_BACKBONE, "definitions": {
                "global": "visual_projection(post_layernorm(last_hidden_state[:,0]))",
                "current_mean": "mean_p visual_projection(post_layernorm(last_hidden_state[:,1:]))",
                "clear_mean": "mean_p visual_projection(post_layernorm(out_proj(softmax(q q^T*scale) v)(ln_1(h_{L-1}))[:,1:])), no residual, no FFN",
                "value_mean": "mean_p visual_projection(post_layernorm(out_proj(v(ln_1(h_{L-1})))[:,1:])), no residual, no FFN"},
            "unreadable_images": bad, "PC2_global_vs_cached_visual_global": {"mean_cos": round(float(pc.mean()), 6), "min_cos": round(float(pc.min()), 6)},
            "seconds": round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))
    assert pc.mean() > 0.999, "PC2 failed: recomputed global does not match the cache"


if __name__ == "__main__":
    main()
