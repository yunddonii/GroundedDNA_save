"""Stage S1 compact packed cache (plan v2.1 S1; no training).

For the train rows of a source cache (plus, on Flickr25K, the 1,500 evaluation-DB rows named in a caption file),
write a cache whose patch tokens are PACKED per patch as [residual | dense] (2 x 768 = 1536, float16):
  residual = last_hidden_state[:, 1:]  (exactly what the source cache stores and the router uses today)
  dense    = ClearCLIP-style last layer, out_proj(softmax(q q^T * scale) v)(ln_1(h_{L-1}))[:, 1:], no residual, no FFN
             (the `clear768` tokens of stageS0/dense_clip.py, i.e. the feature S0/D7 found grounded)
for the plain view (the cache transform) and two FRESHLY DRAWN augmented views (same recipe as the source cache:
extract_clip_features._build_aug_transform). The source cache's augmented views cannot be reproduced exactly (batch
size and worker count were not recorded), so both halves of every view here come from the same augmented image, and
the base is re-run on this cache (--routing_key_source packed_residual).

Files (copies, never links): visual_tokens[_aug{0,1}].f16.npy [n,196,1536]; visual_global[_aug{0,1}].f16.npy [n,512]
(recomputed from the same forward); text_part.f16.npy, has_text.bool.npy, image_ids.json (row subset);
train_all_rows.npy / opt_train_rows.npy remapped to the new row numbers (source order kept); source_rows.npy;
meta.json (the source meta, updated, with the positive-control results). Text tokens are not copied (B1 does not use
them). Augmentation is seeded per row: torch / random / numpy seeded with aug_seed*1e8 + (view+1)*1e7 + source_row
right before the transform, so the views do not depend on batch size or worker count.

Positive controls (the build fails unless all pass):
  PC-A plain residual half == source visual_tokens (all rows; mean cos > .9999, min cos > .999)
  PC-B recomputed visual_global == source visual_global (all rows; mean cos > .9999)
  PC-C dense half == stageS0 dense_clip.patch_features()['clear768'] on the first batch (max |diff| < 1e-3 before f16)
  PC-D augmented views differ from the plain view (mean residual cos < .995) and from each other; re-drawing 8 rows'
       aug views in the main process reproduces the stored tokens (min per-token cos > .9999, both halves)
  PC-E text_part / has_text rows are byte-identical to the source rows
  PC-F the real loader admits the cache (provenance, geometry, aug views) and the train split maps onto it with the
       same image ids as on the source cache
Usage: build_s1_cache.py --dataset {flickr25k,nuswide,mscoco} --out_dir DIR [--extra_ids_jsonl FILE]
                         [--aug_seed 2027] [--batch 64] [--workers 8]
"""
import argparse, hashlib, json, os, random, shutil, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(TD, "stageS0"))
import dense_clip as DC  # noqa: E402
from extract_clip_features import _default_transform, _build_aug_transform  # noqa: E402

H = 768


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def view_seed(aug_seed, view, src_row):
    return int(aug_seed) * 100_000_000 + (int(view) + 1) * 10_000_000 + int(src_row)


def seeded(tf, img, seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed % (2 ** 32))
    return tf(img)


class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, src_rows, aug_seed):
        self.p, self.r, self.s = paths, src_rows, aug_seed
        self.plain, self.aug = _default_transform(224), _build_aug_transform(224)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        try:
            img = Image.open(self.p[i]).convert("RGB"); ok = True
        except Exception:
            img = Image.new("RGB", (224, 224), 0); ok = False
        r = int(self.r[i])
        return (i, self.plain(img), seeded(self.aug, img, view_seed(self.s, 0, r)),
                seeded(self.aug, img, view_seed(self.s, 1, r)), ok)


@torch.no_grad()
def packed_features(bb, pix):
    """[B,196,768] residual, [B,196,768] dense (ClearCLIP-style), [B,512] global — same math as dense_clip."""
    vm = bb.model.vision_model
    out = vm(pixel_values=pix, output_hidden_states=True)
    h_last, h_prev = out.last_hidden_state, out.hidden_states[-2]
    layer = vm.encoder.layers[-1]; attn = layer.self_attn
    x = layer.layer_norm1(h_prev); B, T, C = x.shape; nh, d = int(attn.num_heads), int(attn.head_dim)
    q = attn.q_proj(x).view(B, T, nh, d).transpose(1, 2); v = attn.v_proj(x).view(B, T, nh, d).transpose(1, 2)
    A = torch.softmax((q @ q.transpose(-1, -2)) * float(attn.scale), dim=-1)
    dense = attn.out_proj((A @ v).transpose(1, 2).reshape(B, T, C))
    glob = bb.model.visual_projection(vm.post_layernorm(h_last[:, 0]))
    return h_last[:, 1:], dense[:, 1:], glob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DC.CACHES)); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--extra_ids_jsonl", default=None); ap.add_argument("--aug_seed", type=int, default=2027)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); t0 = time.time()
    src = DC.CACHES[a.dataset]; root = DC.DATASET_ROOTS[a.dataset]
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise SystemExit(f"refusing to write into a non-empty directory: {a.out_dir}")
    os.makedirs(a.out_dir, exist_ok=True)
    ids_src = json.load(open(os.path.join(src, "image_ids.json")))
    train_all = np.load(os.path.join(src, "train_all_rows.npy")); opt = np.load(os.path.join(src, "opt_train_rows.npy"))
    extra = []
    if a.extra_ids_jsonl:
        pos = {str(v): k for k, v in enumerate(ids_src)}; ta = set(int(r) for r in train_all)
        for line in open(a.extra_ids_jsonl):
            iid = str(json.loads(line)["image_id"]); r = pos.get(iid)
            if r is None:
                raise SystemExit(f"extra image id not in the source cache: {iid}")
            if r not in ta:
                extra.append(r)
    src_rows = np.asarray(sorted(set(int(r) for r in train_all) | set(extra)), np.int64)
    n = len(src_rows); new_of = {int(s): i for i, s in enumerate(src_rows)}
    need = n * 196 * 2 * H * 2 * 3 + n * 512 * 2 * 3
    free = shutil.disk_usage(a.out_dir).free
    print(f"{a.dataset}: {n} rows ({len(train_all)} train_all + {len(extra)} extra); need {need/1e9:.1f} GB, free {free/1e9:.1f} GB", flush=True)
    if free < need + 10e9:
        raise SystemExit("not enough free disk (need + 10 GB margin)")

    # ---- row-level sidecars (copies) + PC-E
    tp = np.load(os.path.join(src, "text_part.f16.npy"), mmap_mode="r"); ht = np.load(os.path.join(src, "has_text.bool.npy"), mmap_mode="r")
    tp_new = np.ascontiguousarray(tp[src_rows]); ht_new = np.ascontiguousarray(ht[src_rows])
    np.save(os.path.join(a.out_dir, "text_part.f16.npy"), tp_new); np.save(os.path.join(a.out_dir, "has_text.bool.npy"), ht_new)
    pc = {"PC-E_text_rows_identical": bool(all(np.array_equal(tp_new[i], tp[s]) and ht_new[i] == ht[s] for i, s in enumerate(src_rows)))}
    json.dump([ids_src[int(s)] for s in src_rows], open(os.path.join(a.out_dir, "image_ids.json"), "w"))
    np.save(os.path.join(a.out_dir, "train_all_rows.npy"), np.asarray([new_of[int(s)] for s in train_all], np.int64))
    np.save(os.path.join(a.out_dir, "opt_train_rows.npy"), np.asarray([new_of[int(s)] for s in opt], np.int64))
    np.save(os.path.join(a.out_dir, "source_rows.npy"), src_rows)

    # ---- visual views
    names = ["", "_aug0", "_aug1"]
    tok = {v: np.lib.format.open_memmap(os.path.join(a.out_dir, f"visual_tokens{v}.f16.npy.partial"), mode="w+", dtype=np.float16, shape=(n, 196, 2 * H)) for v in names}
    glo = {v: np.lib.format.open_memmap(os.path.join(a.out_dir, f"visual_global{v}.f16.npy.partial"), mode="w+", dtype=np.float16, shape=(n, 512)) for v in names}
    vt_src = np.load(os.path.join(src, "visual_tokens.f16.npy"), mmap_mode="r"); vg_src = np.load(os.path.join(src, "visual_global.f16.npy"), mmap_mode="r")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb = DC.load_backbone(dev)
    paths = [os.path.join(root, ids_src[int(s)]) for s in src_rows]
    dl = torch.utils.data.DataLoader(_DS(paths, src_rows, a.aug_seed), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    cosA, cosB, cos_pa, cos_aa, bad, pcC = [], [], [], [], 0, None
    for bi, (idx, p0, p1, p2, ok) in enumerate(dl):
        Bn = p0.shape[0]; pix = torch.cat([p0, p1, p2]).to(dev)
        res, den, gl = packed_features(bb, pix)
        if bi == 0:
            ref = DC.patch_features(bb, p0.to(dev))["clear768"]
            pcC = float((ref - den[:Bn]).abs().max())
        rows = idx.numpy()
        for k, v in enumerate(names):
            sl = slice(k * Bn, (k + 1) * Bn)
            tok[v][rows] = torch.cat([res[sl], den[sl]], dim=-1).float().cpu().numpy().astype(np.float16)
            glo[v][rows] = gl[sl].float().cpu().numpy().astype(np.float16)
        okm = ok.numpy().astype(bool); bad += int((~okm).sum())
        s_rows = src_rows[rows]
        ref_t = torch.from_numpy(np.asarray(vt_src[s_rows], np.float32)).to(dev); ref_g = torch.from_numpy(np.asarray(vg_src[s_rows], np.float32)).to(dev)
        cosA.append(F.cosine_similarity(res[:Bn].float(), ref_t, dim=-1).mean(1).cpu().numpy())
        cosB.append(F.cosine_similarity(gl[:Bn].float(), ref_g, dim=-1).cpu().numpy())
        cos_pa.append(F.cosine_similarity(res[:Bn].float(), res[Bn:2 * Bn].float(), dim=-1).mean(1).cpu().numpy())
        cos_aa.append(F.cosine_similarity(res[Bn:2 * Bn].float(), res[2 * Bn:].float(), dim=-1).mean(1).cpu().numpy())
        if bi % 20 == 0:
            print(f"  batch {bi}  rows {rows[-1] + 1}/{n}  {time.time() - t0:.0f}s", flush=True)
    for v in names:
        tok[v].flush(); glo[v].flush()
    cosA, cosB, cos_pa, cos_aa = map(np.concatenate, (cosA, cosB, cos_pa, cos_aa))
    pc["PC-A_residual_vs_source_tokens"] = {"mean_cos": round(float(cosA.mean()), 6), "min_cos": round(float(cosA.min()), 6)}
    pc["PC-B_global_vs_source_global"] = {"mean_cos": round(float(cosB.mean()), 6), "min_cos": round(float(cosB.min()), 6)}
    pc["PC-C_dense_vs_stageS0_clear768_maxabs"] = pcC
    pc["PC-D_aug_differs"] = {"plain_vs_aug0_mean_cos": round(float(cos_pa.mean()), 4), "aug0_vs_aug1_mean_cos": round(float(cos_aa.mean()), 4)}
    # PC-D reproducibility: re-draw 8 rows' aug views in this process
    pick = np.linspace(0, n - 1, 8).astype(int); aug_tf = _build_aug_transform(224); md = 1.0
    for i in pick:
        img = Image.open(paths[i]).convert("RGB")
        for k, v in ((1, "_aug0"), (2, "_aug1")):
            px = seeded(aug_tf, img, view_seed(a.aug_seed, k - 1, src_rows[i])).unsqueeze(0).to(dev)
            r_, d_, _ = packed_features(bb, px)
            got = torch.from_numpy(np.asarray(tok[v][i], np.float32)).to(dev)
            md = min(md, float(F.cosine_similarity(r_[0].float(), got[:, :H], dim=-1).min()),
                     float(F.cosine_similarity(d_[0].float(), got[:, H:], dim=-1).min()))
    pc["PC-D_aug_redraw_min_token_cos"] = round(md, 6)
    ok_all = (pc["PC-E_text_rows_identical"] and cosA.mean() > .9999 and cosA.min() > .999 and cosB.mean() > .9999
              and pcC is not None and pcC < 1e-3 and cos_pa.mean() < .995 and cos_aa.mean() < .995 and md > .9999 and bad == 0)
    del tok, glo
    for v in names:
        for stem in ("visual_tokens", "visual_global"):
            os.replace(os.path.join(a.out_dir, f"{stem}{v}.f16.npy.partial"), os.path.join(a.out_dir, f"{stem}{v}.f16.npy"))

    meta = json.load(open(os.path.join(src, "meta.json")))
    for k in ("text_token_encoder", "text_token_max_length", "text_token_dim", "text_token_source", "failed_image_indices"):
        meta.pop(k, None)
    meta.update({
        "N": int(n), "num_tokens": 196, "H_v": 2 * H, "n_failed_image_decode": int(bad), "save_aug_views": 2,
        "augmentation_seed": int(a.aug_seed),
        "augmentation_seeding": "per row: torch/random/numpy seeded with aug_seed*1e8 + (view+1)*1e7 + source_row before the transform",
        "augmentation_views_redrawn": True,
        "packed_tokens": {"layout": "[residual | dense] along the last axis", "H_v_each": H,
                          "residual": "last_hidden_state[:, 1:] (the source cache's visual_tokens)",
                          "dense": "ClearCLIP-style last layer: out_proj(softmax(q q^T * scale) v)(ln_1(h_{L-1}))[:, 1:], no residual, no FFN",
                          "consumer": "model_siglip2 --routing_key_source packed_residual|packed_dense"},
        "text_tokens_copied": False,
        "source_cache": src, "source_rows_file": "source_rows.npy", "source_rows_sha256": hashlib.sha256(src_rows.tobytes()).hexdigest(),
        "rows_definition": "source train_all_rows" + (f" + {len(extra)} non-train rows named in {a.extra_ids_jsonl}" if extra else ""),
        "built_by": os.path.abspath(__file__), "built_by_sha256": sha256_file(os.path.abspath(__file__)),
        "positive_controls": pc, "seconds": round(time.time() - t0, 1)})
    json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)

    # ---- PC-F: the real loader and the train-split row map
    os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
    from dataloaders import load_dataset, _SigLIP2FeatureCache  # noqa: E402
    c = _SigLIP2FeatureCache(a.out_dir)
    def _tr(cache_dir):
        tr, _, _ = load_dataset("/home/yschoi/GroundedDNA/dataset", {"flickr25k": "Flickr25k", "nuswide": "NUSWIDE", "mscoco": "MSCOCO"}[a.dataset],
                                setting="setting1", train_transform=None, test_transform=None, load_train=True, load_database=False,
                                load_test=False, return_index=True, siglip2_feature_cache_dir=cache_dir)
        return tr
    tr_new, tr_src = _tr(a.out_dir), _tr(src)
    ids_new = json.load(open(os.path.join(a.out_dir, "image_ids.json")))
    same = [ids_new[int(r)] for r in tr_new._feat_cache_rows] == [ids_src[int(r)] for r in tr_src._feat_cache_rows]
    pc["PC-F_loader_and_split"] = {"aug_views": len(c.visual_tokens_aug), "token_width": int(c.visual_tokens.shape[2]),
                                   "train_items": len(tr_new), "same_image_ids_as_source": bool(same)}
    ok_all = ok_all and same and len(c.visual_tokens_aug) == 2
    meta["positive_controls"] = pc; meta["positive_controls_pass"] = bool(ok_all); meta["seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(os.path.join(a.out_dir, "meta.json"), "w"), indent=1)
    print(json.dumps({"rows": n, "positive_controls": pc, "pass": bool(ok_all), "seconds": meta["seconds"]}, indent=1), flush=True)
    if not ok_all:
        raise SystemExit("positive controls FAILED")


if __name__ == "__main__":
    main()
