"""SR contract v2 sections 1-3: data access restricted to the setting1 TRAIN split (no official query / DB rows).

Paths are fixed constants; every reader asserts the train-split whitelist. No model code is imported here.
"""
import json
import os
import re

import numpy as np

DATASET_ROOT = "/home/yschoi/GroundedDNA/dataset"
CACHE = {
    "coco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f",
    "nus": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1_v6f",
    "flickr": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1_v6f",
}
SETTING1 = {
    "coco": os.path.join(DATASET_ROOT, "MSCOCO", "setting1"),
    "nus": os.path.join(DATASET_ROOT, "NUSWIDE", "setting1"),
    "flickr": os.path.join(DATASET_ROOT, "Flickr25k", "setting1"),
}
N_TRAIN = {"coco": 10000, "nus": 10500, "flickr": 5000}
# Fixed per-dataset image roots. The loader (dataloaders.ImgRtvDataset) emits ABSOLUTE image paths = root + "/" +
# the train.txt relative path; sr_score.canon_path maps them back onto the train.txt form (incident 2026-11-25).
DS_ROOT = {"coco": os.path.join(DATASET_ROOT, "MSCOCO"), "nus": os.path.join(DATASET_ROOT, "NUSWIDE"),
           "flickr": os.path.join(DATASET_ROOT, "Flickr25k")}
CAPTION_DIR = "/home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted"
INSTANCES = {
    "train2014": os.path.join(DATASET_ROOT, "MSCOCO", "annotations", "instances_train2014.json"),
    "val2014": os.path.join(DATASET_ROOT, "MSCOCO", "annotations", "instances_val2014.json"),
}
COCO_PATH_RE = re.compile(r"images/(train2014|val2014)/COCO_\1_(\d+)\.jpg$")

NUS_COLUMNS = ["animal", "beach", "buildings", "clouds", "flowers", "grass", "lake", "mountain", "ocean", "person",
               "plants", "reflection", "road", "rocks", "sky", "snow", "sunset", "tree", "vehicle", "water", "window"]
# Empirical order (caption-word peaks + MIRFlickr tags); no column-name file exists -> every Flickr axis is PROVISIONAL.
FLICKR_COLUMNS = ["people", "plant_life", "car", "portrait", "female", "indoor", "night", "baby", "structures", "clouds",
                  "tree", "flower", "transport", "animals", "water", "dog", "sunset", "male", "food", "sea", "lake",
                  "river", "sky", "bird"]
GROUPS = {
    "nus": {
        "object": ["animal", "buildings", "flowers", "person", "plants", "tree", "vehicle", "window"],
        "scene": ["beach", "clouds", "grass", "lake", "mountain", "ocean", "road", "sky", "snow", "sunset", "water"],
        "ambiguous": ["reflection", "rocks"],
    },
    "flickr": {
        "object": ["people", "car", "female", "male", "baby", "animals", "dog", "bird", "tree", "flower", "food",
                   "structures", "transport"],
        "scene": ["indoor", "night", "sunset", "sky", "clouds", "sea", "lake", "river", "water"],
        "ambiguous": ["portrait", "plant_life"],
    },
}


def read_split_file(path):
    """setting1 txt: '<relative path> <0/1 ...>' per line -> (paths, multi-hot int8 [N, C])."""
    paths, rows = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            paths.append(parts[0])
            rows.append([int(x) for x in parts[1:]])
    return paths, np.asarray(rows, dtype=np.int8)


def train_split(ds):
    """setting1 train.txt for one dataset (the only rows SR reads)."""
    paths, lab = read_split_file(os.path.join(SETTING1[ds], "train.txt"))
    assert len(paths) == N_TRAIN[ds], (ds, len(paths))
    return paths, lab


def cache_ids(ds):
    with open(os.path.join(CACHE[ds], "image_ids.json")) as f:
        return json.load(f)


def opt_train_rows(ds):
    rows = np.load(os.path.join(CACHE[ds], "opt_train_rows.npy"))
    assert rows.max() < N_TRAIN[ds], "opt_train rows outside the train split"
    return rows


def train_cache_paths(ds):
    """Cache rows 0..N_TRAIN-1 are the train split (Flickr rows >= 5000 are extra DB rows and are never returned)."""
    ids = cache_ids(ds)
    tr = np.load(os.path.join(CACHE[ds], "train_all_rows.npy"))
    assert (tr == np.arange(N_TRAIN[ds])).all(), "train_all_rows is not 0..N-1"
    return ids[:N_TRAIN[ds]]


def coco_key(path):
    m = COCO_PATH_RE.search(path)
    assert m, path
    return m.group(1), int(m.group(2))


def _split_paths(ds, name):
    with open(os.path.join(SETTING1[ds], name)) as f:
        return {line.split()[0] for line in f if line.strip()}


def official_query_paths(ds):
    """Official query rows (test.txt). Paths only (no labels read); SR asserts it never touches them."""
    return _split_paths(ds, "test.txt")


def official_db_only_paths(ds):
    """Official DB rows outside the train split (database.txt minus train.txt). NUS / Flickr DBs CONTAIN the train
    split by protocol (measured 2026-11-25: 10,500 / 5,000 train rows in the DB; COCO 0), so only the DB rows outside
    the train split are off-limits. Paths only."""
    tr, _ = train_split(ds)
    return _split_paths(ds, "database.txt") - set(tr)


def official_paths(ds):
    """Every row SR must never read: official queries + DB rows outside the train split."""
    return official_query_paths(ds) | official_db_only_paths(ds)


def coco_captions(paths):
    """Captions of the given COCO train-split image paths (dict path -> list of captions). Captions of every other
    image in the JSON are dropped right after parsing."""
    want = {coco_key(p): p for p in paths}
    out = {p: [] for p in paths}
    for split in ("train2014", "val2014"):
        with open(os.path.join(CAPTION_DIR, f"captions_{split}.json")) as f:
            d = json.load(f)
        for a in d["annotations"]:
            k = (split, int(a["image_id"]))
            if k in want:
                out[want[k]].append(a["caption"])
        del d
    missing = [p for p, c in out.items() if not c]
    assert not missing, f"{len(missing)} images without captions"
    return out


def coco_category_names_alphabetical():
    """The 80 COCO category names sorted alphabetically (= setting1 column order, per the 2026-10-13 check)."""
    with open(INSTANCES["val2014"]) as f:
        cats = json.load(f)["categories"]
    names = sorted(c["name"] for c in cats)
    assert len(names) == 80
    return names
