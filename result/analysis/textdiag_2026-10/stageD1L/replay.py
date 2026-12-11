"""CPU replay of cached augmentation parameters (2026-11-05). No model, no GPU, no re-encoding, no cache. For 16 fixed opt_train rows per dataset and both views: run the pinned transform with the build's seed, twice plain and once with a logger that only records values returned by the transform's own RNG calls.
Reports: repeat parity, logger parity (no extra RNG draw), parameters. This is transform-level parity, NOT historical CLIP feature parity (that is the build-time PC-D record, 8 rows, quoted from the build logs)."""
import json, os, sys, hashlib
import numpy as np, torch
from PIL import Image
import torchvision.transforms as T
import torchvision
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; O = sys.argv[1]; ROOT = json.loads(sys.argv[2])
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, TD + "/stageS0"); sys.path.insert(0, TD + "/stageS1")
from extract_clip_features import _build_aug_transform          # noqa: E402
import build_s1_cache as B                                      # noqa: E402
C = "/home/yschoi/gdna_cache_dense/"; M = json.load(open(os.path.join(O, "manifest.json")))["replay"]["caches"]; out = {"torchvision": torchvision.__version__, "torch": torch.__version__, "datasets": {}}
LOG = {}; _gp = T.RandomResizedCrop.get_params; _cj = T.ColorJitter.get_params; _rand = torch.rand


def install():
    def gp(img, scale, ratio):
        r = _gp(img, scale, ratio); LOG["crop"] = [int(x) for x in r]; LOG["size"] = list(img.size); return r
    def cj(*a, **k):
        r = _cj(*a, **k); LOG["jitter"] = [[int(i) for i in r[0]]] + [None if v is None else float(v) for v in r[1:]]; return r
    def rd(*a, **k):
        r = _rand(*a, **k); LOG.setdefault("rand", []).append(float(r.flatten()[0])); return r
    T.RandomResizedCrop.get_params = staticmethod(gp); T.ColorJitter.get_params = staticmethod(cj); torch.rand = rd


def remove():
    T.RandomResizedCrop.get_params = staticmethod(_gp); T.ColorJitter.get_params = staticmethod(_cj); torch.rand = _rand


tf = _build_aug_transform(224)
for ds, name in M.items():
    p = C + name; opt = np.load(p + "/opt_train_rows.npy"); src = np.load(p + "/source_rows.npy"); ids = json.load(open(p + "/image_ids.json")); seed = json.load(open(p + "/meta.json"))["augmentation_seed"]
    rows = [int(opt[i]) for i in np.linspace(0, len(opt) - 1, 16).astype(int)]; res = []; bad = 0; miss = 0
    for r in rows:
        path = os.path.join(ROOT[ds], ids[r])
        if not os.path.exists(path):
            miss += 1; continue
        img = Image.open(path).convert("RGB")
        for v in (0, 1):
            s = B.view_seed(seed, v, int(src[r])); a = B.seeded(tf, img, s); b = B.seeded(tf, img, s)
            LOG.clear(); install()
            try:
                c = B.seeded(tf, img, s)
            finally:
                remove()
            rep, par = bool(torch.equal(a, b)), bool(torch.equal(a, c)); bad += (not rep) + (not par); ra = LOG.get("rand", [])
            (i, j, h, w), (W, H) = LOG["crop"], LOG["size"]
            res.append({"row": r, "src": int(src[r]), "view": v, "repeat": rep, "logger": par, "crop_ijhw": LOG["crop"], "img_wh": LOG["size"], "area": h * w / (W * H), "flip": ra[0] < .5, "jitter_on": not (.8 < ra[1]), "jitter": LOG.get("jitter"), "gray": ra[2] < .2, "n_rand": len(ra)})
    a = [x["area"] for x in res]
    out["datasets"][ds] = {"cache": name, "rows_sha256": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "rows": rows, "missing_images": miss, "views": len(res), "repeat_ok": sum(x["repeat"] for x in res), "logger_ok": sum(x["logger"] for x in res), "mismatches": bad, "n_rand_set": sorted({x["n_rand"] for x in res}),
                           "area_min_mean_max": [min(a), float(np.mean(a)), max(a)] if a else None, "flip_share": float(np.mean([x["flip"] for x in res])) if res else None, "jitter_share": float(np.mean([x["jitter_on"] for x in res])) if res else None, "gray_share": float(np.mean([x["gray"] for x in res])) if res else None, "per_view": res}
    d = out["datasets"][ds]; print(ds, {k: d[k] for k in ("missing_images", "views", "repeat_ok", "logger_ok", "mismatches", "n_rand_set", "area_min_mean_max", "flip_share", "jitter_share", "gray_share")})
json.dump(out, open(os.path.join(O, "replay.json"), "w"), indent=1)
