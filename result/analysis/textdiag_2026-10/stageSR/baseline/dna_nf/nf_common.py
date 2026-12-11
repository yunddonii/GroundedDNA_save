"""SRB-DNA NF (2026-11-29): dataset-aware layer over the audited COCO SRB tools for the NUS-WIDE / Flickr25k baseline
DNA comparison. Imports srb_common (constants, guards, bit rules, sha helpers) and never modifies it. COCO is accepted ONLY
for the control (re-extracting one audited COCO checkpoint to prove the generalized path reproduces extract14 bit-exactly).

Comparison rule (user order 2026-11-29): baselines are always compared as 4-base DNA with nucleotide Hamming; native bit
Hamming is only a labelled control column.
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# fixed production paths (a mutation copy of this folder still imports the real, unmodified srb_* / sr_* modules)
BASE_DIR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline"
SR_DIR = os.environ.get("SR_SRC", os.path.dirname(BASE_DIR))
for _p in (BASE_DIR, SR_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import srb_common as C  # noqa: E402
import sr_data as D  # noqa: E402
import sr_score as SC  # noqa: E402

DATASETS = ("nus", "flickr")
ALL_DS = ("coco", "nus", "flickr")                     # coco = control only
PARAMS_DS = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
CFG_DATASET = {"coco": ("mscoco", "coco"), "nus": ("nuswide", "nus-wide", "nus_wide", "nus"),
               "flickr": ("flickr25k", "flickr", "mirflickr25k")}
N_CACHE = {"coco": 10000, "nus": 10500, "flickr": 6500}           # meta N (Flickr rows >= 5000 = extra DB rows, never used)
POP_SIZE = {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}
SR_CODES = os.path.join(C.PROD_SR, "out", "codes_attempt2_20261125")
TCX_CODES = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/out/codes"
TCX_VERIFY = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score/out/verify"
V4_STORED = {"CURRENT_nus_s42": 0.6928502035916433, "CPD_nus_s42": 0.7011678143560872,
             "CURRENT_flickr_s42": 0.7424796972008032, "CPD_flickr_s42": 0.7482097352210001}
ORIG_CACHE = {"coco": "/data/yschoi/groundeddna_cache_v6prov/mscoco_clip_tokens",
              "nus": "/data/yschoi/groundeddna_cache_v6prov/nuswide_clip_tokens",
              "flickr": "/data/yschoi/groundeddna_cache_v6prov/flickr25k_clip_tokens"}
LABEL = ("substitute-feature exploratory comparison; post hoc on the selection validation set (E* was chosen by the D6 raw "
         "15-base Hamming mAP@R on the same carved validation queries); seed 42; baselines compared as 4-base DNA")


def expected_identity(ds):
    e = dict(C.EXPECTED_IDENTITY)
    e["N"] = N_CACHE[ds]
    return e


def check_identity(meta, ds):
    got = C.meta_identity(meta)
    exp = expected_identity(ds)
    bad = {k: (got.get(k), v) for k, v in exp.items() if got.get(k) != v}
    if bad:
        raise C.SRBError(f"{ds}: substitute-feature identity mismatch (got, expected): {bad}")
    return got


def guard_checkpoint(path, ds):
    """Only a stage-1 (opt_train-only) seed-42 30-bit checkpoint of dataset ds under params_baseline_d6 (no refit)."""
    p = C.guard_path(path, "checkpoint")
    root = os.path.realpath(C.PARAMS_ROOT) + "/"
    if not p.startswith(root):
        raise C.SRBError(f"checkpoint outside {C.PARAMS_ROOT}: {path}")
    leaf = os.path.basename(os.path.dirname(p))
    if f"_{PARAMS_DS[ds]}_30b_P0s1_seed42_" not in leaf or not re.fullmatch(r"epoch_\d{3}\.pth", os.path.basename(p)):
        raise C.SRBError(f"not a P0s1 seed-42 30-bit {PARAMS_DS[ds]} epoch checkpoint: {path}")
    return p


def check_config(cfg, method, ds):
    want = {"bit": 30, "seed": 42, "val_split_ratio": 0.1, "val_split_seed": 42}
    bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
    if str(cfg.get("method")) not in C.NAMES[method][3]:
        bad["method"] = cfg.get("method")
    dsv = cfg.get("dataset")
    if dsv is None or str(dsv).lower() not in CFG_DATASET[ds]:
        bad["dataset"] = dsv
    if bad:
        raise C.SRBError(f"checkpoint config mismatch for {method}/{ds}: {bad}")
    return {k: cfg.get(k) for k in ("method", "bit", "seed", "val_split_ratio", "val_split_seed", "max_epoch", "dataset",
                                     "cache_dir")}


def cache_rows_for_paths(paths, image_ids, ds):
    if len(image_ids) != N_CACHE[ds]:
        raise C.SRBError(f"{ds}: image_ids has {len(image_ids)} rows, expected {N_CACHE[ds]}")
    pos = {}
    for i, s in enumerate(image_ids):
        if s in pos:
            raise C.SRBError(f"duplicate image id in the cache: {s}")
        pos[s] = i
    canon = SC.canonical_paths(paths, D.DS_ROOT[ds])
    if len(set(canon)) != len(canon):
        raise C.SRBError("duplicate paths in the population")
    missing = [p for p in canon if p not in pos]
    if missing:
        raise C.SRBError(f"{len(missing)} population paths are not in the cache (first {missing[0]})")
    rows = np.asarray([pos[p] for p in canon], dtype=np.int64)
    if rows.max() >= D.N_TRAIN[ds]:
        raise C.SRBError(f"{ds}: a population row maps beyond the train split (cache row {int(rows.max())} >= {D.N_TRAIN[ds]})")
    return rows


def import_trace():
    """sha256 of every loaded module file under /home/yschoi (site-packages excluded): the import trace of this process."""
    out = {}
    for name, m in sorted(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and os.path.realpath(f).startswith("/home/yschoi/") and "/site-packages/" not in f and os.path.isfile(f):
            out[name] = {"path": os.path.realpath(f), "sha256": C.sha(f)}
    return out


def pack(bits01):
    """Consecutive bit pairs -> 15 bases: base = 2*b0 + b1 (00,01,10,11 -> A,C,G,T = 0,1,2,3; base_model.py:691-702)."""
    b = np.asarray(bits01)
    if b.ndim != 2 or b.shape[1] != C.N_BITS or not np.isin(b, (0, 1)).all():
        raise C.SRBError(f"pack: expected [N, {C.N_BITS}] bits in {{0,1}}, got {b.shape}")
    p = b.astype(np.int8).reshape(b.shape[0], C.N_BITS // 2, 2)
    return (2 * p[..., 0] + p[..., 1]).astype(np.int8)
