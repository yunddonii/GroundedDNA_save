"""S2-0 cache variants: slot 4 = the existing C_scene_type captions instead of C_color_texture (data only).

For each dataset, dst = <S1 cache>_scene4:
  * text_part.f16.npy with columns 4 (C_color_texture) and 5 (C_scene_type) swapped; GDNA_NUM_SEMANTIC_PARTS=5 keeps
    columns 0-4, so the model's slot 4 reads the scene caption and the colour caption is dropped;
  * the six visual files HARD-LINKED to the S1 cache (same inode: no copy, no symlink);
  * image_ids.json, has_text.bool.npy, train_all_rows.npy, opt_train_rows.npy, source_rows.npy copied;
  * meta.json = the S1 meta plus the derivation record; SLOT_MAP.json for the scoring wrapper.
Also writes the swapped Flickr scoring reference (text only): stageS2r/ref_scene4_flickr/.
Positive controls (the build fails unless all pass): A column identity; B hard links (os.path.samefile);
C the real loader returns slot 4 = source scene caption; D the train split maps with the same image ids;
E the Flickr reference keeps image ids and swaps only columns 4/5.
Usage: build_scene4_cache.py [--datasets flickr25k nuswide mscoco]
"""
import argparse, hashlib, json, os, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
S1C = "/home/yschoi/gdna_cache_dense/{}_clip_tokens_s1"
NAME = {"flickr25k": "Flickr25k", "nuswide": "NUSWIDE", "mscoco": "MSCOCO"}
FIELDS = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_color_texture", "C_scene_type"]
SWAP = [0, 1, 2, 3, 5, 4]
VISUAL = ["visual_tokens.f16.npy", "visual_tokens_aug0.f16.npy", "visual_tokens_aug1.f16.npy",
          "visual_global.f16.npy", "visual_global_aug0.f16.npy", "visual_global_aug1.f16.npy"]
SMALL = ["image_ids.json", "has_text.bool.npy", "train_all_rows.npy", "opt_train_rows.npy", "source_rows.npy"]
FLICKR_REF = os.path.join(ROOT, "cache_eval", "ref_text_flickr_v4_plus_evaldb")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def slot_map():
    return {"slots": [FIELDS[i] for i in SWAP], "note": "text_part column order; GDNA_NUM_SEMANTIC_PARTS=5 uses the first five"}


def build(ds):
    src = S1C.format(ds); dst = src + "_scene4"
    if os.path.exists(dst):
        raise SystemExit(f"refusing to overwrite {dst}")
    os.makedirs(dst)
    for f in VISUAL:
        os.link(os.path.join(src, f), os.path.join(dst, f))
    for f in SMALL:
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    tp = np.load(os.path.join(src, "text_part.f16.npy"))
    new = np.ascontiguousarray(tp[:, SWAP, :]); np.save(os.path.join(dst, "text_part.f16.npy"), new)
    json.dump(slot_map(), open(os.path.join(dst, "SLOT_MAP.json"), "w"), indent=1)
    pc = {"A_columns": bool(np.array_equal(new[:, :4], tp[:, :4]) and np.array_equal(new[:, 4], tp[:, 5]) and np.array_equal(new[:, 5], tp[:, 4])),
          "B_hard_links": all(os.path.samefile(os.path.join(src, f), os.path.join(dst, f)) for f in VISUAL)}
    meta = json.load(open(os.path.join(src, "meta.json")))
    meta["source_positive_controls"] = meta.pop("positive_controls", None); meta.pop("positive_controls_pass", None)
    meta.update({"derived_from": src, "text_part_slot_map": slot_map()["slots"],
                 "derivation": "text_part columns 4 (C_color_texture) and 5 (C_scene_type) swapped; visual files hard-linked to the source cache",
                 "text_part_sha256": sha(os.path.join(dst, "text_part.f16.npy")),
                 "built_by_scene4": os.path.abspath(__file__), "built_by_scene4_sha256": sha(os.path.abspath(__file__))})
    json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=1)
    # C: the real loader, slot 4 = source scene caption
    from dataloaders import _SigLIP2FeatureCache, load_dataset
    c = _SigLIP2FeatureCache(dst); rng = np.random.default_rng(0)
    rows = rng.choice(len(c.image_ids), 20, replace=False)
    pc["C_loader_slot4_is_scene"] = all(
        np.array_equal(c.get(int(r))["cached_text_part_raw"].numpy(), tp[int(r), [0, 1, 2, 3, 5]].astype(np.float32)) for r in rows)
    def _tr(cd):
        tr, _, _ = load_dataset("/home/yschoi/GroundedDNA/dataset", NAME[ds], setting="setting1", train_transform=None,
                                test_transform=None, load_train=True, load_database=False, load_test=False,
                                return_index=True, siglip2_feature_cache_dir=cd)
        return tr
    ids_d = json.load(open(os.path.join(dst, "image_ids.json"))); ids_s = json.load(open(os.path.join(src, "image_ids.json")))
    td, ts = _tr(dst), _tr(src)
    pc["D_split_same_ids"] = [ids_d[int(r)] for r in td._feat_cache_rows] == [ids_s[int(r)] for r in ts._feat_cache_rows]
    ok = all(pc.values())
    meta["positive_controls_scene4"] = pc; meta["positive_controls_scene4_pass"] = bool(ok)
    json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=1)
    print(ds, dst, pc, "PASS" if ok else "FAIL", flush=True)
    return ok


def build_flickr_ref():
    dst = os.path.join(HERE, "ref_scene4_flickr")
    if os.path.exists(dst):
        raise SystemExit(f"refusing to overwrite {dst}")
    os.makedirs(dst)
    shutil.copy2(os.path.join(FLICKR_REF, "image_ids.json"), os.path.join(dst, "image_ids.json"))
    tp = np.load(os.path.join(FLICKR_REF, "text_part.f16.npy")); new = np.ascontiguousarray(tp[:, SWAP, :])
    np.save(os.path.join(dst, "text_part.f16.npy"), new)
    json.dump(slot_map() | {"source": FLICKR_REF}, open(os.path.join(dst, "SLOT_MAP.json"), "w"), indent=1)
    ok = bool(np.array_equal(new[:, :4], tp[:, :4]) and np.array_equal(new[:, 4], tp[:, 5]) and np.array_equal(new[:, 5], tp[:, 4]))
    print("flickr reference", dst, "E_columns", ok, flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--datasets", nargs="+", default=["flickr25k", "nuswide", "mscoco"])
    a = ap.parse_args()
    ok = all([build(ds) for ds in a.datasets])
    if "flickr25k" in a.datasets:
        ok = build_flickr_ref() and ok
    if not ok:
        raise SystemExit("positive controls FAILED")


if __name__ == "__main__":
    main()
