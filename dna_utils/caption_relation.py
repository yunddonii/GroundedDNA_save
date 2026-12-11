"""(2026-11-17, stage V8 arms PRX / PRP / CWGS) Caption relation between training images, per local axis, for the per-slot
visual-token NT-Xent. Port of the relation part of stagePCM/pcm_core.py (load_relation / bind / relation_masks; same file format,
same rule, same checks), so the main source can use the existing tables (stagePCM/relation/pcm_rel_<dataset>.npz, built from
opt_train captions only).

Rule for local axis m (pairs of DIFFERENT images, both rows "eligible" = valid caption AND a non-empty filtered word set):
  positive = the filtered element words overlap AND c >= t_pos[m]
  negative = no word overlap AND c <= t_neg[m]
  unknown  = every other pair: the middle band of an eligible pair (too close to call) and every pair involving an
             ineligible row (absent or empty caption). Unknown pairs are in neither mask; a loss using this relation leaves
             them out of both its numerator and its denominator (they never become negatives automatically).
c = cosine of the per-axis caption features (raw CLIP text features of the cache, minus the opt-row mean, unit norm).
Thresholds and word sets come from the npz (fixed before any run). Nothing here draws random numbers."""
import hashlib
import json
import os

import numpy as np


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class CaptionRelation:
    def __init__(self, path):
        self.path = os.path.realpath(path)
        meta_p = self.path[:-4] + ".json" if self.path.endswith(".npz") else None
        if meta_p is None or not os.path.isfile(meta_p):
            raise ValueError(f"[caption_relation] {path}: needs an .npz with its .json meta next to it")
        self.meta = json.load(open(meta_p))
        if _sha(self.path) != self.meta.get("npz_sha256"):
            raise ValueError(f"[caption_relation] {path}: npz sha256 differs from its meta")
        z = np.load(self.path, allow_pickle=False)
        self.opt = z["opt"].astype(np.int64)
        self.img = z["img"].astype(np.int64)
        self.n_train = int(z["n_train"])
        self.t_pos = z["t_pos"].astype(np.float64)
        self.t_neg = z["t_neg"].astype(np.float64)
        self.axes = [(z[f"indptr_{m}"].astype(np.int64), z[f"indices_{m}"].astype(np.int64), z[f"valid_{m}"].astype(bool)) for m in range(1, 5)]
        self.T = None
        self.pos2opt = None

    @property
    def bound(self):
        return self.T is not None

    def bind(self, trainset, opt_idx, cache_dir, caption_file):
        """Pin the relation to the trainer's own rows and load the per-axis caption features (opt order, centred, unit norm)."""
        opt = np.asarray(opt_idx, dtype=np.int64)
        if not np.array_equal(opt, self.opt):
            raise ValueError("[caption_relation] relation opt rows differ from the trainer's opt_train rows")
        if len(trainset) != self.n_train:
            raise ValueError(f"[caption_relation] trainset has {len(trainset)} rows, relation {self.n_train}")
        if os.path.realpath(str(cache_dir)) != self.meta["cache_dir"]:
            raise ValueError(f"[caption_relation] cache dir {cache_dir} != relation {self.meta['cache_dir']}")
        if os.path.realpath(str(caption_file)) != self.meta["caption_file"]:
            raise ValueError(f"[caption_relation] caption file {caption_file} != relation {self.meta['caption_file']}")
        ids = json.load(open(os.path.join(cache_dir, "image_ids.json")))
        fr = np.asarray(trainset._feat_cache_rows)
        _, code = np.unique(np.asarray([str(ids[int(fr[int(p)])]) for p in opt]), return_inverse=True)
        if not np.array_equal(code.astype(np.int64), self.img):
            raise ValueError("[caption_relation] relation image ids differ from the trainer's rows")
        tp = np.load(os.path.join(cache_dir, "text_part.f16.npy"), mmap_mode="r")
        T = np.asarray(tp[fr[opt]][:, 1:5], dtype=np.float32)
        T = T - T.mean(0, keepdims=True)
        T /= np.linalg.norm(T, axis=2, keepdims=True).clip(1e-8)
        p2o = np.full(self.n_train, -1, dtype=np.int64)
        p2o[opt] = np.arange(len(opt))
        self.T, self.pos2opt = T, p2o

    def masks(self, rows):
        """rows: trainset positions [B] -> list of 4 (pos, neg) bool arrays [B, B] (one per local axis), symmetric, False on the
        diagonal and for pairs of the same image. Everything outside pos | neg is unknown."""
        if not self.bound:
            raise RuntimeError("[caption_relation] masks() before bind()")
        o = self.pos2opt[np.asarray(rows, dtype=np.int64)]
        if (o < 0).any():
            raise ValueError("[caption_relation] a training row outside the bound opt_train rows")
        B = len(o)
        diff = self.img[o][:, None] != self.img[o][None, :]
        out = []
        for k, (indptr, indices, valid) in enumerate(self.axes):
            lens = indptr[o + 1] - indptr[o]
            S = np.zeros((B, B), dtype=bool)
            if lens.sum() > 0:
                rid = np.repeat(np.arange(B), lens)
                wid = np.concatenate([indices[indptr[x]:indptr[x + 1]] for x in o])
                u, inv = np.unique(wid, return_inverse=True)
                I = np.zeros((B, len(u)), dtype=np.float32)
                I[rid, inv] = 1.0
                S = (I @ I.T) > 0
            Tk = self.T[o, k]
            c = Tk @ Tk.T
            e = valid[o] & (lens > 0)
            ok = e[:, None] & e[None, :] & diff
            np.fill_diagonal(ok, False)
            pos = S & (c >= self.t_pos[k]) & ok
            neg = (~S) & (c <= self.t_neg[k]) & ok
            out.append((pos, neg))
        return out
