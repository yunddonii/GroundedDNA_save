"""SR contract v2 section 3.2, step 1: COCO action / place CANDIDATES from opt_train captions only.

opt_train rows = <coco cache>/opt_train_rows.npy indexing <coco cache>/image_ids.json; captions = the downloaded 2014
caption JSONs matched by image id. Validation captions are never read here (asserted). Writes, under --out_dir:
  candidates_action.tsv          token <TAB> n_opt_train_images   (-ing, length >= 5, >= 20 images)
  candidates_place_unigram.tsv   token <TAB> n_images             (>= 20 images)
  candidates_place_bigram.tsv    'a b' <TAB> n_images             (>= 20 images)
  candidates_meta.json           counts, thresholds, row-file and caption-file sha256
Usage: build_lexicons.py --out_dir DIR [--rows_source opt_train|val]   (val exists ONLY for the V6(d) mutant test)
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sr_data as D  # noqa: E402
import sr_text as T  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def candidate_counts(captions_by_image):
    """Per candidate, the number of images with the candidate in at least one caption."""
    act, uni, bi = {}, {}, {}
    for caps in captions_by_image.values():
        a_img, u_img, b_img = set(), set(), set()
        for c in caps:
            tk = T.tokens(c)
            a_img |= T.action_candidates(tk)
            u, b = T.place_candidates(tk)
            u_img |= u
            b_img |= b
        for s, d in ((a_img, act), (u_img, uni), (b_img, bi)):
            for e in s:
                d[e] = d.get(e, 0) + 1
    keep = lambda d: {k: v for k, v in d.items() if v >= T.MIN_IMAGES}  # noqa: E731
    return keep(act), keep(uni), keep(bi)


def rows_for(source):
    ids = D.train_cache_paths("coco")
    opt = D.opt_train_rows("coco")
    if source == "opt_train":
        rows = opt
    elif source == "val":                                  # mutant V6(d) only
        rows = np.setdiff1d(np.arange(len(ids)), opt)
    else:
        raise ValueError(source)
    return [ids[i] for i in rows], rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--rows_source", default="opt_train", choices=("opt_train", "val"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    paths, rows = rows_for(a.rows_source)
    if a.rows_source == "opt_train":
        val = set(np.setdiff1d(np.arange(D.N_TRAIN["coco"]), D.opt_train_rows("coco")).tolist())
        assert not (set(rows.tolist()) & val), "validation rows in the lexicon source"
    assert not (set(paths) & D.official_paths("coco")), "official rows in the lexicon source"
    caps = D.coco_captions(paths)
    act, uni, bi = candidate_counts(caps)
    for name, d in (("candidates_action.tsv", act), ("candidates_place_unigram.tsv", uni),
                    ("candidates_place_bigram.tsv", bi)):
        with open(os.path.join(a.out_dir, name), "w") as f:
            for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])):
                f.write(f"{k}\t{v}\n")
    meta = {"rows_source": a.rows_source, "n_images": len(paths), "n_captions": sum(len(c) for c in caps.values()),
            "min_images": T.MIN_IMAGES, "action_min_len": T.ACTION_MIN_LEN, "max_phrase": T.MAX_PHRASE,
            "n_action": len(act), "n_place_unigram": len(uni), "n_place_bigram": len(bi),
            "opt_train_rows_sha256": sha(os.path.join(D.CACHE["coco"], "opt_train_rows.npy")),
            "image_ids_sha256": sha(os.path.join(D.CACHE["coco"], "image_ids.json")),
            "captions_train_sha256": sha(os.path.join(D.CAPTION_DIR, "captions_train2014.json")),
            "captions_val_sha256": sha(os.path.join(D.CAPTION_DIR, "captions_val2014.json")),
            "sr_text_sha256": sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sr_text.py"))}
    with open(os.path.join(a.out_dir, "candidates_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
