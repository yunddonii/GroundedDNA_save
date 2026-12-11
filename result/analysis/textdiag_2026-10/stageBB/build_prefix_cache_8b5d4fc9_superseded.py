"""Stage BB (2026-11-25; docs/research_supervision_20261031/plan_backbone_adaptation_20261125.md v2 section 2.1, supervision audit
audit_SR_W_BB_plans_20261125 C1-C2): CLIP vision layer-10 INPUT cache ("prefix") for the suffix-adaptation arms.

For the setting1 TRAIN-SPLIT rows of a donor v6 cache (whitelist = donor train_all_rows, which must be 0..n-1 and equal the
setting1 train.txt size; the Flickr donor's extra evaluation-DB rows n..N-1 are never read), and for the three views of the donor
(plain = extract_clip_features._default_transform; aug0 / aug1 = _build_aug_transform seeded per row with
aug_seed*1e8 + (view+1)*1e7 + source_row right before the transform, exactly as stageS1/build_s1_cache.py), store
  visual_prefix_l10{,_aug0,_aug1}.f16.npy  [n, 197, 768] = HF hidden_states[10] = the input of vision block 10 (CLS included).

Positive controls (thresholds fixed in advance; a failure is investigated, never relaxed):
  P0 suffix implementation: pretrained blocks 10-11 applied to the fp32 hidden_states[10] reproduce the same forward's
     last_hidden_state[:,1:], the ClearCLIP dense tokens and the global feature (max |diff| < 1e-4).
  P1 fp16 prefix -> pretrained blocks 10-11 -> residual, dense, global vs the donor cache's packed tokens / global of the same
     row and view: per-token min cos >= .999 (residual and dense), global min cos >= .999.
  P2 rows / ids: image ids, source_rows and view seeds are the donor's; every view's global is compared with that view's donor
     global (inside P1).
  P3 image decode failures 0; row count and order equal the whitelist.
Modes:
  --pc_rows K   positive-control subset only (K rows evenly spaced over the whitelist); writes pc_<dataset>.json, no cache.
  --full        the whole whitelist into --out_dir (a NEW directory; refuses a non-empty one). Runs only after the
                supervision confirms the execution condition. Row files of a donor whose rows equal the whitelist are
                hard-linked read-only; a donor with extra rows (Flickr) gets row-subset copies. A new meta.json is written.
Usage: build_prefix_cache.py --dataset {flickr25k,nuswide,mscoco} (--pc_rows K --report_dir DIR | --full --out_dir DIR)
       [--batch 64] [--workers 8]
"""
import argparse, hashlib, json, os, random, shutil, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(TD, "stageS0"))
import dense_clip as DC  # noqa: E402
from extract_clip_features import _default_transform, _build_aug_transform  # noqa: E402

H = 768; PREFIX_LAYER = 10
DONOR = {"mscoco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f",
         "nuswide": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
         "flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f"}
TRAIN_TXT = {"mscoco": "/home/yschoi/GroundedDNA/dataset/MSCOCO/setting1/train.txt",
             "nuswide": "/home/yschoi/GroundedDNA/dataset/NUSWIDE/setting1/train.txt",
             "flickr25k": "/home/yschoi/GroundedDNA/dataset/Flickr25k/setting1/train.txt"}
VIEWS = ["", "_aug0", "_aug1"]
COS_MIN = 0.999; P0_MAXABS = 1e-4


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
    def __init__(self, paths, rows, src_rows, aug_seed):
        self.p, self.rows, self.r, self.s = paths, rows, src_rows, aug_seed
        self.plain, self.aug = _default_transform(224), _build_aug_transform(224)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        try:
            img = Image.open(self.p[i]).convert("RGB"); ok = True
        except Exception:
            img = Image.new("RGB", (224, 224), 0); ok = False
        r = int(self.r[i])
        return (int(self.rows[i]), self.plain(img), seeded(self.aug, img, view_seed(self.s, 0, r)),
                seeded(self.aug, img, view_seed(self.s, 1, r)), ok)


def suffix_pretrained(bb, h10):
    """Pretrained vision blocks 10-11 on a block-10 input [B,197,768] -> residual [B,196,768], dense [B,196,768], global [B,512]
    (dense = block 11's layer_norm1 / q / v / out_proj, ClearCLIP style, as stageS1 packed_features)."""
    vm = bb.model.vision_model; L = vm.encoder.layers
    h11 = L[10](h10, None)
    h_last = L[11](h11, None)
    layer = L[11]; attn = layer.self_attn
    x = layer.layer_norm1(h11); B, T, C = x.shape; nh, d = int(attn.num_heads), int(attn.head_dim)
    q = attn.q_proj(x).view(B, T, nh, d).transpose(1, 2); v = attn.v_proj(x).view(B, T, nh, d).transpose(1, 2)
    A = torch.softmax((q @ q.transpose(-1, -2)) * float(attn.scale), dim=-1)
    dense = attn.out_proj((A @ v).transpose(1, 2).reshape(B, T, C))
    glob = bb.model.visual_projection(vm.post_layernorm(h_last[:, 0]))
    return h_last[:, 1:], dense[:, 1:], glob


@torch.no_grad()
def forward_all(bb, pix):
    vm = bb.model.vision_model
    out = vm(pixel_values=pix, output_hidden_states=True)
    h10 = out.hidden_states[PREFIX_LAYER]
    assert h10.shape[1:] == (197, H), h10.shape
    return h10, out.last_hidden_state


def whitelist(ds, donor):
    ta = np.load(os.path.join(donor, "train_all_rows.npy")); n_train = sum(1 for _ in open(TRAIN_TXT[ds]))
    if not (len(ta) == n_train and np.array_equal(ta, np.arange(n_train))):
        raise SystemExit(f"{ds}: donor train_all_rows is not 0..{n_train - 1} (len {len(ta)})")
    return ta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DONOR))
    ap.add_argument("--pc_rows", type=int, default=0); ap.add_argument("--report_dir", default=None)
    ap.add_argument("--full", action="store_true"); ap.add_argument("--out_dir", default=None)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=8)
    # (2026-11-25) the COCO images under dataset/MSCOCO/images resolve to /data, which now returns EIO on read; a second copy is
    # mounted at /home/yschoi/remote_data_ailab/MSCOCO. Any root is admitted only through P1 (same features as the donor cache).
    ap.add_argument("--image_root", default=None, help="dataset root holding the donor's relative image paths (default dense_clip.DATASET_ROOTS)")
    a = ap.parse_args(); t0 = time.time()
    if a.full == (a.pc_rows > 0):
        raise SystemExit("choose exactly one of --pc_rows K or --full")
    donor = DONOR[a.dataset]; root = a.image_root or DC.DATASET_ROOTS[a.dataset]
    dmeta = json.load(open(os.path.join(donor, "meta.json"))); aug_seed = int(dmeta["augmentation_seed"])
    assert dmeta.get("save_aug_views") == 2 and dmeta["packed_tokens"]["H_v_each"] == H, "unexpected donor layout"
    ids = json.load(open(os.path.join(donor, "image_ids.json"))); src_rows_all = np.load(os.path.join(donor, "source_rows.npy"))
    wl = whitelist(a.dataset, donor); n_donor = len(ids)
    pick = wl if a.full else np.unique(np.linspace(0, len(wl) - 1, a.pc_rows).astype(np.int64))
    rows = wl[pick] if a.full else pick
    print(f"{a.dataset}: donor rows {n_donor}, whitelist {len(wl)} (extra donor rows not read: {n_donor - len(wl)}), "
          f"this run {len(rows)} rows; aug_seed {aug_seed}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb = DC.load_backbone(dev)
    hf = dmeta.get("hf_provenance", {})
    if hf.get("model_weight_file") and os.path.exists(hf["model_weight_file"]):
        assert sha256_file(hf["model_weight_file"]) == hf["model_weight_sha256"], "CLIP weight file differs from the donor's provenance"
    paths = [os.path.join(root, ids[int(r)]) for r in rows]
    dl = torch.utils.data.DataLoader(_DS(paths, rows, src_rows_all[rows], aug_seed), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    vt = {v: np.load(os.path.join(donor, f"visual_tokens{v}.f16.npy"), mmap_mode="r") for v in VIEWS}
    vg = {v: np.load(os.path.join(donor, f"visual_global{v}.f16.npy"), mmap_mode="r") for v in VIEWS}
    out = None
    if a.full:
        if not a.out_dir or (os.path.exists(a.out_dir) and os.listdir(a.out_dir)):
            raise SystemExit(f"refusing: --out_dir missing or non-empty: {a.out_dir}")
        os.makedirs(a.out_dir, exist_ok=True)
        need = len(rows) * 197 * H * 2 * 3
        if shutil.disk_usage(a.out_dir).free < need + 22e9:
            raise SystemExit(f"not enough free disk: need {need / 1e9:.1f} GB + 22 GB margin")
        out = {v: np.lib.format.open_memmap(os.path.join(a.out_dir, f"visual_prefix_l10{v}.f16.npy.partial"), mode="w+",
                                            dtype=np.float16, shape=(len(rows), 197, H)) for v in VIEWS}
    st = {v: {"res_min": 1.0, "res_mean": [], "den_min": 1.0, "den_mean": [], "glob_min": 1.0} for v in VIEWS}
    p0_max, bad, done = 0.0, 0, 0
    for bi, (r_idx, p0, p1, p2, ok) in enumerate(dl):
        Bn = p0.shape[0]; pix = torch.cat([p0, p1, p2]).to(dev)
        with torch.no_grad():
            h10, h_last = forward_all(bb, pix)
            if bi == 0:                                   # P0: the suffix implementation on the fp32 prefix
                r0, d0, g0 = suffix_pretrained(bb, h10)
                ref = DC.patch_features(bb, p0.to(dev))
                p0_max = max(float((r0 - h_last[:, 1:]).abs().max()), float((d0[:Bn] - ref["clear768"]).abs().max()))
            h16 = h10.half()
            r, d, g = suffix_pretrained(bb, h16.float())   # P1: from the fp16-stored prefix
        rr = r_idx.numpy()
        for k, v in enumerate(VIEWS):
            sl = slice(k * Bn, (k + 1) * Bn)
            ref_t = torch.from_numpy(np.asarray(vt[v][rr], np.float32)).to(dev); ref_g = torch.from_numpy(np.asarray(vg[v][rr], np.float32)).to(dev)
            cr = F.cosine_similarity(r[sl].float(), ref_t[..., :H], dim=-1); cd = F.cosine_similarity(d[sl].float(), ref_t[..., H:], dim=-1)
            cg = F.cosine_similarity(g[sl].float(), ref_g, dim=-1)
            s = st[v]; s["res_min"] = min(s["res_min"], float(cr.min())); s["den_min"] = min(s["den_min"], float(cd.min()))
            s["glob_min"] = min(s["glob_min"], float(cg.min())); s["res_mean"].append(float(cr.mean())); s["den_mean"].append(float(cd.mean()))
            if out is not None:
                pos = np.searchsorted(rows, rr)
                out[v][pos] = h16[sl].cpu().numpy()
        bad += int((~ok.numpy().astype(bool)).sum()); done += Bn
        if bi % 20 == 0:
            print(f"  batch {bi}  rows {done}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    rep = {"dataset": a.dataset, "donor": donor, "image_root": root, "image_root_realpath": os.path.realpath(root), "rows": int(len(rows)), "whitelist_rows": int(len(wl)), "donor_rows": int(n_donor),
           "aug_seed": aug_seed, "prefix_layer_input": PREFIX_LAYER, "builder_sha256": sha256_file(os.path.abspath(__file__)),
           "P0_suffix_impl_maxabs": p0_max, "P0_pass": p0_max < P0_MAXABS,
           "P1": {v or "_plain": {"residual_min_cos": round(st[v]["res_min"], 6), "residual_mean_cos": round(float(np.mean(st[v]["res_mean"])), 7),
                                  "dense_min_cos": round(st[v]["den_min"], 6), "dense_mean_cos": round(float(np.mean(st[v]["den_mean"])), 7),
                                  "global_min_cos": round(st[v]["glob_min"], 6)} for v in VIEWS},
           "decode_failures": bad, "seconds": round(time.time() - t0, 1)}
    rep["P1_pass"] = all(min(x["residual_min_cos"], x["dense_min_cos"], x["global_min_cos"]) >= COS_MIN for x in rep["P1"].values())
    rep["P3_pass"] = bad == 0 and done == len(rows)
    rep["pass"] = bool(rep["P0_pass"] and rep["P1_pass"] and rep["P3_pass"])
    if a.full:
        for v in VIEWS:
            out[v].flush()
        del out
        for v in VIEWS:
            os.replace(os.path.join(a.out_dir, f"visual_prefix_l10{v}.f16.npy.partial"), os.path.join(a.out_dir, f"visual_prefix_l10{v}.f16.npy"))
        finish_full(a, donor, dmeta, wl, n_donor, rep)
    else:
        os.makedirs(a.report_dir, exist_ok=True)
        json.dump(rep, open(os.path.join(a.report_dir, f"pc_{a.dataset}.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    if not rep["pass"]:
        raise SystemExit("positive controls FAILED")


ROW_ARRAYS = ["visual_global.f16.npy", "visual_global_aug0.f16.npy", "visual_global_aug1.f16.npy", "text_part.f16.npy", "has_text.bool.npy", "source_rows.npy"]
STATIC = ["SLOT_MAP.json"]


def finish_full(a, donor, dmeta, wl, n_donor, rep):
    """Row files and metadata of the new cache (full mode only)."""
    o = a.out_dir; n = len(wl); linked, copied = [], []
    exact = (n == n_donor)
    for f in ROW_ARRAYS:
        src = os.path.join(donor, f)
        if exact:
            os.link(src, os.path.join(o, f)); linked.append(f)
        else:
            arr = np.load(src, mmap_mode="r"); np.save(os.path.join(o, f), np.ascontiguousarray(arr[:n])); copied.append(f)
    ids = json.load(open(os.path.join(donor, "image_ids.json")))
    if exact:
        os.link(os.path.join(donor, "image_ids.json"), os.path.join(o, "image_ids.json")); linked.append("image_ids.json")
    else:
        json.dump(ids[:n], open(os.path.join(o, "image_ids.json"), "w")); copied.append("image_ids.json")
    for f in ("train_all_rows.npy", "opt_train_rows.npy"):
        arr = np.load(os.path.join(donor, f)); assert int(arr.max()) < n, f
        if exact:
            os.link(os.path.join(donor, f), os.path.join(o, f)); linked.append(f)
        else:
            np.save(os.path.join(o, f), arr); copied.append(f)
    statics = STATIC + [os.path.basename(dmeta["captions_file"])] + [x for x in os.listdir(donor) if x.startswith("text_whiten") ]
    for f in statics:
        os.link(os.path.join(donor, f), os.path.join(o, f)); linked.append(f)
    meta = {k: dmeta[k] for k in ("backbone", "tokenizer", "text_max_length", "dtype", "image_normalize_mean", "image_normalize_std",
                                  "canonical_transform", "augmentation_transform", "augmentation_seed", "augmentation_seeding", "hf_provenance",
                                  "backbone_family", "D_proj", "text_part_source", "text_part_slot_map", "captions_file", "captions_sha256",
                                  "prompt_version", "text_encoder") if k in dmeta}
    meta.update({"N": int(n), "num_tokens": 197, "H_v": H, "save_aug_views": 2, "cls_token_stripped": False,
                 "visual_input": "clip_prefix_l10",
                 "visual_prefix": {"files": [f"visual_prefix_l10{v}.f16.npy" for v in VIEWS], "shape": [n, 197, H],
                                   "definition": "HF CLIPVisionModel hidden_states[10] = the input of vision encoder block 10 (CLS first)",
                                   "consumer": "model_siglip2 --clip_vision_suffix (blocks 10-11 run in the model)"},
                 "whitelist": f"setting1 train split = donor train_all_rows 0..{n - 1}" + ("" if n == n_donor else f"; donor rows {n}..{n_donor - 1} (extra evaluation DB) not included"),
                 "donor_cache": donor, "donor_meta_sha256": sha256_file(os.path.join(donor, "meta.json")),
                 "hard_linked_read_only": linked, "row_subset_copies": copied,
                 "built_by": os.path.abspath(__file__), "built_by_sha256": rep["builder_sha256"], "positive_controls": rep,
                 "positive_controls_pass": rep["pass"]})
    json.dump(meta, open(os.path.join(o, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
