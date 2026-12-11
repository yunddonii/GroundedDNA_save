"""stageAX shared data access (opt_train rows only) + output guard + pair statistics. CPU only.

Data rules enforced here:
  * COCO human captions: only the 9,000 opt_train rows = g_paths of CURRENT_coco_s42.npz. The 1,000 q_paths are
    asserted disjoint and their captions are never requested (sr_data.coco_captions keeps only requested paths).
  * VLM captions: only cache rows in opt_train_rows.npy, joined by image_id (the jsonl is keyed by image_id).
  * No setting1 split file is opened here (labels / codes come from the stageSR code npz, g_* = opt_train rows).
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SR = os.path.join(os.path.dirname(HERE), "stageSR")
CODES = os.path.join(SR, "out", "codes_attempt2_20261125")
CACHE = {
    "coco": ("/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f", "captions_axes_v6r3a.jsonl"),
    "nus": ("/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f", "captions_axes_v6r1.jsonl"),
    "flickr": ("/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f", "captions_axes_v6r1.jsonl"),
}
AXES = {
    "coco": ["C_primary_object", "C_other_object", "C_action", "C_scene_type"],
    "nus": ["C_primary_object", "C_condition", "C_action", "C_scene_type"],
    "flickr": ["C_primary_object", "C_condition", "C_action", "C_scene_type"],
}


def out_path(name):
    """Refuse to overwrite: every output file name must be new."""
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        raise SystemExit(f"REFUSE: {p} exists (stageAX never overwrites outputs)")
    return p


def save_json(name, obj):
    p = out_path(name)
    with open(p, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return p


def save_text(name, text):
    p = out_path(name)
    with open(p, "w") as f:
        f.write(text)
    return p


def code_npz(ds):
    """CURRENT s42 code file; g_* rows are the opt_train rows (asserted)."""
    z = np.load(os.path.join(CODES, f"CURRENT_{ds}_s42.npz"))
    root = CACHE[ds][0]
    ot = np.load(os.path.join(root, "opt_train_rows.npy"))
    assert np.array_equal(np.sort(z["g_rows"]), np.sort(ot)), "g_rows != opt_train rows"
    assert not set(z["q_rows"].tolist()) & set(ot.tolist()), "q rows overlap opt_train"
    return z


def vlm_rows(ds, rows):
    """VLM axis captions for the given cache rows (opt_train only), joined by image_id."""
    root, fn = CACHE[ds]
    ot = set(np.load(os.path.join(root, "opt_train_rows.npy")).tolist())
    assert set(int(r) for r in rows) <= ot, "requested rows outside opt_train"
    with open(os.path.join(root, "image_ids.json")) as f:
        ids = json.load(f)
    want = {ids[int(r)]: k for k, r in enumerate(rows)}
    out = [None] * len(rows)
    with open(os.path.join(root, fn)) as f:
        for line in f:
            d = json.loads(line)
            k = want.get(d["image_id"])
            if k is not None:
                out[k] = d["codebook_texts"]
    assert all(o is not None for o in out), "missing VLM rows"
    return out


def coco_human_captions(g_paths, q_paths):
    """Human captions for opt_train (g_paths) only. q_paths captions are never requested."""
    assert not set(g_paths) & set(q_paths)
    sys.path.insert(0, SR)
    import sr_data  # noqa: E402  (reads only the requested paths' captions; drops all others after parsing)
    caps = sr_data.coco_captions(list(g_paths))
    assert set(caps) == set(g_paths)
    return caps


def group_ids(keys):
    """keys: list of hashable -> list of index arrays (groups of size >= 2)."""
    d = collections.defaultdict(list)
    for i, k in enumerate(keys):
        d[k].append(i)
    return [v for v in d.values() if len(v) >= 2]


def pair_split(groups, values):
    """Pair statistics within groups. values[i] = hashable or None (no consensus value).
    Returns dict: n_pairs, cov (share of same-group pairs with both values defined), p_differ (share of defined pairs
    whose values differ), split (share of all same-group pairs that are defined AND differ)."""
    tot = dfd = dif = 0
    for g in groups:
        n = len(g)
        tot += n * (n - 1)
        vals = [values[i] for i in g if values[i] is not None]
        d = len(vals)
        dfd += d * (d - 1)
        same = sum(c * (c - 1) for c in collections.Counter(vals).values())
        dif += d * (d - 1) - same
    return {"n_ordered_pairs": tot, "cov": dfd / tot if tot else None, "p_differ": dif / dfd if dfd else None,
            "split": dif / tot if tot else None}


def r3(x):
    return None if x is None else round(float(x), 3)
