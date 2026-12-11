"""Stage BB (2026-11-25; docs/research_supervision_20261031/plan_backbone_adaptation_20261125.md v2 section 2.1; supervision audits
audit_SR_W_BB_plans_20261125 C1-C2 and the 2026-11-25 prefix review P1-P3): CLIP vision layer-10 INPUT cache ("prefix").

For the setting1 TRAIN-SPLIT rows of a donor v6 cache (whitelist = donor train_all_rows, which must be 0..n-1 and equal the setting1
train.txt size; the Flickr donor's extra evaluation-DB rows n..N-1 are never read), and for the donor's three views (plain =
extract_clip_features._default_transform; aug0 / aug1 = _build_aug_transform seeded per row with aug_seed*1e8 + (view+1)*1e7 +
source_row right before the transform, exactly as stageS1/build_s1_cache.py), store
  visual_prefix_l10{,_aug0,_aug1}.f16.npy  [n, 197, 768] = HF hidden_states[10] = the input of vision block 10 (CLS included).

Model identity (review P3): the CLIP weights are loaded ONLY from the immutable local snapshot directory that the donor's
hf_provenance names (.../models--openai--clip-vit-base-patch16/snapshots/<model_revision>), with local_files_only=True, never by
model name. Before loading: the snapshot directory must name the donor revision; its pytorch_model.bin must resolve to the donor's
model_weight_file and hash to model_weight_sha256; every donor tokenizer blob must hash to its recorded value; the runtime transformers
version must equal the donor's. The donor provenance records no config hash: config.json is bound only by the revision snapshot
directory; its sha256 is recorded, and the loaded model is further bound by the feature agreement P1 below. A missing provenance
field, a missing path or a hash mismatch raises.

Positive controls (thresholds fixed in advance; a failure is investigated, never relaxed; the gate uses the UNROUNDED values):
  P0 suffix implementation, every batch: pretrained blocks 10-11 applied to the fp32 hidden_states[10] reproduce the same forward's
     last_hidden_state[:,1:] (max |diff| < 1e-4); first batch only: the ClearCLIP dense tokens equal stageS0 dense_clip (max |diff| < 1e-4).
  P1 every row and view: fp16 prefix -> pretrained blocks 10-11 -> residual, dense, global vs the donor cache's packed tokens / global
     of the same row and view: per-token min cos >= .999 (residual and dense), global min cos >= .999.
  P2 finiteness, every batch: stored prefix, suffix outputs and donor references are all finite (a non-finite value fails the build;
     it is never absorbed into a running minimum).
  P3 rows / images: decode failures 0; rows written = whitelist rows, in order.
Modes:
  --pc_rows K   positive-control subset only (K rows evenly spaced over the whitelist); writes pc_<dataset>.json, no cache.
  --full        the whole whitelist into --out_dir (a NEW directory; refuses a non-empty one). Prefix arrays are written as .partial;
                ONLY when every check passes are they renamed, the row files linked / copied and meta.json (positive_controls_pass
                true) written. On any failure the .partial files and FAILED_REPORT.json stay, no meta.json and no final array exist,
                and the loader (visual_input clip_prefix_l10 requires positive_controls_pass true) refuses the directory.
Usage: build_prefix_cache.py --dataset {flickr25k,nuswide,mscoco} (--pc_rows K --report_dir DIR | --full --out_dir DIR)
       [--image_root DIR] [--batch 64] [--workers 8]
"""
import argparse, hashlib, json, math, os, random, shutil, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(TD, "stageS0"))

H = 768; PREFIX_LAYER = 10
DONOR = {"mscoco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f",
         "nuswide": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
         "flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f"}
TRAIN_TXT = {"mscoco": "/home/yschoi/GroundedDNA/dataset/MSCOCO/setting1/train.txt",
             "nuswide": "/home/yschoi/GroundedDNA/dataset/NUSWIDE/setting1/train.txt",
             "flickr25k": "/home/yschoi/GroundedDNA/dataset/Flickr25k/setting1/train.txt"}
DATASET_ROOTS = {"flickr25k": "/home/yschoi/GroundedDNA/dataset/Flickr25k", "nuswide": "/home/yschoi/GroundedDNA/dataset/NUSWIDE",
                 "mscoco": "/home/yschoi/GroundedDNA/dataset/MSCOCO"}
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


# ------------------------------------------------------------------ model identity (P3)

class _BB:
    """Minimal holder with the attribute layout stageS0/dense_clip expects (bb.model = CLIPModel)."""
    def __init__(self, model):
        self.model = model


def load_pinned_clip(dmeta, device):
    """Load CLIP only from the donor's revision snapshot; verify weight / tokenizer / transformers identity; raise on any gap."""
    import transformers
    from transformers import CLIPModel
    hf = dmeta.get("hf_provenance")
    need = ("checkpoint", "model_revision", "model_weight_file", "model_weight_sha256", "tokenizer_files_sha256", "transformers_version")
    if not isinstance(hf, dict) or any(k not in hf or hf[k] in (None, "") for k in need):
        raise RuntimeError(f"donor hf_provenance incomplete: needs {need}")
    rev = str(hf["model_revision"])
    if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
        raise RuntimeError(f"donor model_revision is not an immutable 40-hex revision: {rev!r}")
    wfile = os.path.realpath(str(hf["model_weight_file"]))
    if not os.path.isfile(wfile):
        raise RuntimeError(f"donor model_weight_file missing: {wfile}")
    blobs = os.path.dirname(wfile)
    repo = os.path.dirname(blobs)
    if os.path.basename(blobs) != "blobs" or os.path.basename(repo) != "models--" + str(hf["checkpoint"]).replace("/", "--"):
        raise RuntimeError(f"donor model_weight_file is not a blob of {hf['checkpoint']}: {wfile}")
    snap = os.path.join(repo, "snapshots", rev)
    if not os.path.isdir(snap):
        raise RuntimeError(f"revision snapshot directory missing: {snap}")
    wlink = os.path.join(snap, "pytorch_model.bin")
    if not os.path.exists(wlink) or os.path.realpath(wlink) != wfile:
        raise RuntimeError(f"snapshot weight {wlink} does not resolve to the donor weight blob {wfile}")
    if os.path.exists(os.path.join(snap, "model.safetensors")):
        raise RuntimeError("snapshot also holds model.safetensors; the loaded weight file would be ambiguous")
    wsha = sha256_file(wfile)
    if wsha != str(hf["model_weight_sha256"]):
        raise RuntimeError(f"weight sha256 {wsha} != donor {hf['model_weight_sha256']}")
    tok = hf["tokenizer_files_sha256"]
    if not isinstance(tok, dict) or not tok:
        raise RuntimeError("donor tokenizer_files_sha256 missing")
    for p, s in tok.items():
        if not os.path.isfile(p) or sha256_file(p) != s:
            raise RuntimeError(f"tokenizer blob {p} missing or hash differs from the donor")
    if transformers.__version__ != str(hf["transformers_version"]):
        raise RuntimeError(f"transformers {transformers.__version__} != donor {hf['transformers_version']}")
    cfg = os.path.join(snap, "config.json")
    if not os.path.isfile(cfg):
        raise RuntimeError(f"config.json missing in {snap}")
    model = CLIPModel.from_pretrained(snap, local_files_only=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ident = {"snapshot_dir": snap, "revision": rev, "weight_file": wfile, "weight_sha256": wsha,
             "tokenizer_files_verified": len(tok), "transformers_version": transformers.__version__,
             "config_file": os.path.realpath(cfg), "config_sha256_recorded_not_in_donor": sha256_file(cfg),
             "loaded_with": "CLIPModel.from_pretrained(snapshot_dir, local_files_only=True)"}
    return _BB(model), ident


# ------------------------------------------------------------------ data

class _DS(torch.utils.data.Dataset):
    def __init__(self, paths, rows, src_rows, aug_seed):
        from extract_clip_features import _default_transform, _build_aug_transform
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
    """Pretrained vision blocks 10-11 on a block-10 input [B,197,768] -> residual [B,196,768], dense [B,196,768], global [B,512]."""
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
    out = bb.model.vision_model(pixel_values=pix, output_hidden_states=True)
    h10 = out.hidden_states[PREFIX_LAYER]
    assert h10.shape[1:] == (197, H), h10.shape
    return h10, out.last_hidden_state


def whitelist(ds, donor):
    ta = np.load(os.path.join(donor, "train_all_rows.npy")); n_train = sum(1 for _ in open(TRAIN_TXT[ds]))
    if not (len(ta) == n_train and np.array_equal(ta, np.arange(n_train))):
        raise SystemExit(f"{ds}: donor train_all_rows is not 0..{n_train - 1} (len {len(ta)})")
    return ta


# ------------------------------------------------------------------ gate (pure; tested in stageBB/tests)

def new_stats():
    return {"views": {v: {"res_min": math.inf, "den_min": math.inf, "glob_min": math.inf, "res_sum": 0.0, "den_sum": 0.0, "n_tok": 0}
                      for v in VIEWS},
            "nonfinite": [], "p0_res_max": 0.0, "p0_dense_max": None, "decode_failures": 0, "rows_done": 0}


def note_finite(stats, batch, name, t):
    """P2: record a non-finite tensor; never let it pass silently into a minimum."""
    if not bool(torch.isfinite(t).all()):
        stats["nonfinite"].append(f"batch {batch}: {name}")
        return False
    return True


def update_view(stats, batch, v, cr, cd, cg):
    """Unrounded running minima of per-token / per-row cos (each tensor must already be finite-checked)."""
    s = stats["views"][v]
    for name, t in (("residual cos", cr), ("dense cos", cd), ("global cos", cg)):
        note_finite(stats, batch, f"{v or 'plain'} {name}", t)
    if all(bool(torch.isfinite(t).all()) for t in (cr, cd, cg)):
        s["res_min"] = min(s["res_min"], float(cr.min())); s["den_min"] = min(s["den_min"], float(cd.min()))
        s["glob_min"] = min(s["glob_min"], float(cg.min()))
        s["res_sum"] += float(cr.sum()); s["den_sum"] += float(cd.sum()); s["n_tok"] += int(cr.numel())


def gate(stats, n_rows_expected):
    """Decision on the UNROUNDED values."""
    p1 = all(min(s["res_min"], s["den_min"], s["glob_min"]) >= COS_MIN for s in stats["views"].values())
    p0 = stats["p0_res_max"] < P0_MAXABS and stats["p0_dense_max"] is not None and stats["p0_dense_max"] < P0_MAXABS
    p2 = not stats["nonfinite"]
    p3 = stats["decode_failures"] == 0 and stats["rows_done"] == n_rows_expected
    return {"P0_pass": bool(p0), "P1_pass": bool(p1), "P2_pass": bool(p2), "P3_pass": bool(p3), "pass": bool(p0 and p1 and p2 and p3)}


def report_view(s):
    """Rounded copy for display only (the gate never reads it)."""
    r = lambda x: None if not math.isfinite(x) else round(x, 7)
    return {"residual_min_cos": r(s["res_min"]), "dense_min_cos": r(s["den_min"]), "global_min_cos": r(s["glob_min"]),
            "residual_mean_cos": r(s["res_sum"] / s["n_tok"]) if s["n_tok"] else None,
            "dense_mean_cos": r(s["den_sum"] / s["n_tok"]) if s["n_tok"] else None,
            "residual_min_cos_unrounded_repr": repr(s["res_min"]), "dense_min_cos_unrounded_repr": repr(s["den_min"]),
            "global_min_cos_unrounded_repr": repr(s["glob_min"])}


def finalize_or_fail(out_dir, verdict, report, finish):
    """Full mode: rename the .partial arrays and write the cache metadata ONLY if every check passed; otherwise leave the .partial
    arrays, write FAILED_REPORT.json and no meta.json. Returns True on success."""
    if not verdict["pass"]:
        json.dump(dict(report, verdict=verdict, status="FAILED"), open(os.path.join(out_dir, "FAILED_REPORT.json"), "w"), indent=1)
        return False
    for v in VIEWS:
        os.replace(os.path.join(out_dir, f"visual_prefix_l10{v}.f16.npy.partial"), os.path.join(out_dir, f"visual_prefix_l10{v}.f16.npy"))
    finish()
    return True


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DONOR))
    ap.add_argument("--pc_rows", type=int, default=0); ap.add_argument("--report_dir", default=None)
    ap.add_argument("--full", action="store_true"); ap.add_argument("--out_dir", default=None)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--workers", type=int, default=8)
    # (2026-11-25) the COCO images under dataset/MSCOCO/images resolve to /data, which returns EIO on read; a second copy is mounted
    # at /home/yschoi/remote_data_ailab/MSCOCO (a remote substitute path). Any root is used only through P1 / P3.
    ap.add_argument("--image_root", default=None)
    a = ap.parse_args(); t0 = time.time()
    if a.full == (a.pc_rows > 0):
        raise SystemExit("choose exactly one of --pc_rows K or --full")
    os.environ["HF_HUB_OFFLINE"] = "1"
    donor = DONOR[a.dataset]; root = a.image_root or DATASET_ROOTS[a.dataset]
    dmeta = json.load(open(os.path.join(donor, "meta.json"))); aug_seed = int(dmeta["augmentation_seed"])
    assert dmeta.get("save_aug_views") == 2 and dmeta["packed_tokens"]["H_v_each"] == H, "unexpected donor layout"
    ids = json.load(open(os.path.join(donor, "image_ids.json"))); src_rows_all = np.load(os.path.join(donor, "source_rows.npy"))
    wl = whitelist(a.dataset, donor); n_donor = len(ids)
    rows = wl if a.full else np.unique(np.linspace(0, len(wl) - 1, a.pc_rows).astype(np.int64))
    print(f"{a.dataset}: donor rows {n_donor}, whitelist {len(wl)} (extra donor rows not read: {n_donor - len(wl)}), "
          f"this run {len(rows)} rows; aug_seed {aug_seed}; image root {root}", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb, ident = load_pinned_clip(dmeta, dev)
    import dense_clip as DC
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
    st = new_stats()
    for bi, (r_idx, p0, p1, p2, ok) in enumerate(dl):
        Bn = p0.shape[0]; pix = torch.cat([p0, p1, p2]).to(dev)
        with torch.no_grad():
            h10, h_last = forward_all(bb, pix)
            r0, d0, _ = suffix_pretrained(bb, h10)                          # P0 on the fp32 prefix, every batch (residual)
            if note_finite(st, bi, "fp32 suffix residual", r0) and note_finite(st, bi, "forward last_hidden_state", h_last):
                st["p0_res_max"] = max(st["p0_res_max"], float((r0 - h_last[:, 1:]).abs().max()))
            if bi == 0:                                                     # P0 dense: first batch, against stageS0
                ref = DC.patch_features(bb, p0.to(dev))["clear768"]
                if note_finite(st, bi, "stageS0 clear768", ref) and note_finite(st, bi, "fp32 suffix dense", d0):
                    st["p0_dense_max"] = float((d0[:Bn] - ref).abs().max())
            h16 = h10.half()
            note_finite(st, bi, "stored prefix (fp16)", h16)
            r, d, g = suffix_pretrained(bb, h16.float())                    # P1 from the fp16-stored prefix
            for name, t in (("suffix residual", r), ("suffix dense", d), ("suffix global", g)):
                note_finite(st, bi, name, t)
        rr = r_idx.numpy()
        for k, v in enumerate(VIEWS):
            sl = slice(k * Bn, (k + 1) * Bn)
            ref_t = torch.from_numpy(np.asarray(vt[v][rr], np.float32)).to(dev); ref_g = torch.from_numpy(np.asarray(vg[v][rr], np.float32)).to(dev)
            note_finite(st, bi, f"donor tokens{v}", ref_t); note_finite(st, bi, f"donor global{v}", ref_g)
            cr = F.cosine_similarity(r[sl].float(), ref_t[..., :H], dim=-1); cd = F.cosine_similarity(d[sl].float(), ref_t[..., H:], dim=-1)
            cg = F.cosine_similarity(g[sl].float(), ref_g, dim=-1)
            update_view(st, bi, v, cr, cd, cg)
            if out is not None:
                out[v][np.searchsorted(rows, rr)] = h16[sl].cpu().numpy()
        st["decode_failures"] += int((~ok.numpy().astype(bool)).sum()); st["rows_done"] += Bn
        if bi % 20 == 0:
            print(f"  batch {bi}  rows {st['rows_done']}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    verdict = gate(st, len(rows))
    rep = {"dataset": a.dataset, "donor": donor, "image_root": root, "image_root_realpath": os.path.realpath(root),
           "image_root_note": ("remote substitute path for the /data COCO images (EIO on read since 2026-11-25)" if a.image_root else "default dataset root"),
           "rows": int(len(rows)), "whitelist_rows": int(len(wl)), "donor_rows": int(n_donor), "aug_seed": aug_seed,
           "prefix_layer_input": PREFIX_LAYER, "builder_sha256": sha256_file(os.path.abspath(__file__)), "model_identity": ident,
           "P0": {"residual_maxabs_all_batches": st["p0_res_max"], "dense_maxabs_first_batch": st["p0_dense_max"]},
           "P1": {v or "_plain": report_view(st["views"][v]) for v in VIEWS},
           "P2_nonfinite": st["nonfinite"][:50], "decode_failures": st["decode_failures"], "rows_done": st["rows_done"],
           "thresholds": {"cos_min": COS_MIN, "p0_maxabs": P0_MAXABS}, "verdict": verdict, "seconds": round(time.time() - t0, 1)}
    if a.full:
        for v in VIEWS:
            out[v].flush()
        del out
        done = finalize_or_fail(a.out_dir, verdict, rep, lambda: finish_full(a, donor, dmeta, wl, n_donor, rep))
        print(json.dumps(rep, indent=1), flush=True)
        if not done:
            raise SystemExit("positive controls FAILED: .partial arrays and FAILED_REPORT.json kept; no meta.json written")
    else:
        os.makedirs(a.report_dir, exist_ok=True)
        json.dump(rep, open(os.path.join(a.report_dir, f"pc_{a.dataset}.json"), "w"), indent=1)
        print(json.dumps(rep, indent=1), flush=True)
        if not verdict["pass"]:
            raise SystemExit("positive controls FAILED")


ROW_ARRAYS = ["visual_global.f16.npy", "visual_global_aug0.f16.npy", "visual_global_aug1.f16.npy", "text_part.f16.npy", "has_text.bool.npy", "source_rows.npy"]
STATIC = ["SLOT_MAP.json"]


def finish_full(a, donor, dmeta, wl, n_donor, rep):
    """Row files and metadata of the new cache (full mode, called only after every check passed)."""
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
    statics = STATIC + [os.path.basename(dmeta["captions_file"])] + [x for x in os.listdir(donor) if x.startswith("text_whiten")]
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
                 "whitelist": f"setting1 train split = donor train_all_rows 0..{n - 1}" + ("" if exact else f"; donor rows {n}..{n_donor - 1} (extra evaluation DB) not included"),
                 "donor_cache": donor, "donor_meta_sha256": sha256_file(os.path.join(donor, "meta.json")),
                 "hard_linked_read_only": linked, "row_subset_copies": copied,
                 "built_by": os.path.abspath(__file__), "built_by_sha256": rep["builder_sha256"], "positive_controls": rep,
                 "positive_controls_pass": True})
    json.dump(meta, open(os.path.join(o, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
