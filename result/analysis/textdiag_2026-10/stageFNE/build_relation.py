"""Build the frozen FNE-LEO relation for one dataset (2026-11-03; decision_fne_leo_screen_20261103 B1). CPU, no model, no RNG in training.
  build_relation.py --parent RUN_DIR --axes v6o|v6c --out stageFNE/relation/rel_<ds>.npz
Rows = the trainer's own opt rows: carve_val_indices(get_train_labels(trainset), val_split_ratio, val_split_seed) from the parent's args.txt
(the CURRENT seed-42 recipe of the dataset); bind() re-checks them in the training process. Captions = args.qwen_text_cache_path
(descriptions / codebook_texts), axis fields = the cache SLOT_MAP.json slots 1-4. Elements = the existing imported A3 v6 rules (stageFN/fn_mass.
element_rules: COCO noun / list / cond / noun, NUS / Flickr noun / cond / cond / noun). Valid row on axis m = cache has_text AND a non-empty
axis-m caption string. Generic words: df_m(w) = share of ALL opt rows whose element set contains w; w dropped if df > .20 (fixed). Stored:
per axis CSR (opt order) of kept word ids, valid flags, image-id codes, opt rows; JSON meta with hashes and descriptive counts (a 200k
random opt-pair overlap rate, numpy default_rng(0), offline only -- not the training-batch rate, which the run logs)."""
import argparse, hashlib, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(TD, "stageFN"), os.path.join(TD, "stageGD"), os.path.join(TD, "stageS2"), TD):
    sys.path.insert(0, p)
import numpy as np                                          # noqa: E402
import global_dna as GD                                     # noqa: E402
import fn_mass as FM                                        # noqa: E402

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
asha = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
RULES = [os.path.join(TD, "a3_v2.py")] + [os.path.join(TD, "stageS2", f) for f in ("a3_v2_s2.py", "a3_v2_s2c.py", "a3_v2_v6o.py", "a3_v2_s2l.py")] + [os.path.join(TD, "stageFN", "fn_mass.py")]
V6C = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", required=True); ap.add_argument("--axes", required=True, choices=["v6o", "v6c"])
    ap.add_argument("--out", required=True); ap.add_argument("--max_df", type=float, default=0.20); a = ap.parse_args()
    assert a.max_df == 0.20, "max_df is fixed at .20 by the protocol"
    args = GD.parse_args_txt(os.path.join(a.parent, "args.txt"))
    trainset, _, _ = GD.DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=GD.TR.get_transform("train"), test_transform=GD.TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt, val, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    opt = np.asarray(opt, dtype=np.int64); val = np.asarray(val, dtype=np.int64)
    assert not set(opt.tolist()) & set(val.tolist())
    cache = os.path.realpath(args.siglip2_feature_cache_dir); capf = os.path.realpath(args.qwen_text_cache_path)
    ids = json.load(open(os.path.join(cache, "image_ids.json"))); ht = np.load(os.path.join(cache, "has_text.bool.npy"), mmap_mode="r")
    fr = np.asarray(trainset._feat_cache_rows); iid = [str(ids[int(fr[int(p)])]) for p in opt]; has = np.asarray([bool(ht[int(fr[int(p)])]) for p in opt])
    _, img = np.unique(np.asarray(iid), return_inverse=True)
    smap = json.load(open(os.path.join(cache, "SLOT_MAP.json")))["slots"][:5]
    slots, kind, elem = FM.element_rules(a.axes, cache)
    if a.axes == "v6c":
        assert smap[1:5] == V6C, smap
    assert list(slots) == list(smap[1:5]), (slots, smap)
    caps = {}
    for line in open(capf):
        x = json.loads(line); caps[str(x["image_id"])] = x.get("descriptions") or x.get("codebook_texts") or {}
    n = len(opt); out = {"opt": opt, "img": img.astype(np.int64), "n_train": np.int64(len(trainset))}
    meta = {"parent": os.path.realpath(a.parent), "dataset": args.dataset, "axes_rule": a.axes, "slots": list(slots), "kinds": [kind[s] for s in slots],
            "caption_file": capf, "caption_sha256": sha(capf), "cache_dir": cache, "slot_map_sha256": sha(os.path.join(cache, "SLOT_MAP.json")),
            "image_ids_sha256": sha(os.path.join(cache, "image_ids.json")), "has_text_sha256": sha(os.path.join(cache, "has_text.bool.npy")),
            "rule_sha256": {os.path.relpath(p, TD): sha(p) for p in RULES}, "opt_rows": n, "opt_sha256": asha(opt), "val_rows": len(val),
            "val_split_ratio": float(args.val_split_ratio), "val_split_seed": int(getattr(args, "val_split_seed", 42)), "max_df": a.max_df,
            "n_train": int(len(trainset)), "axes": {}}
    rng = np.random.default_rng(0); pa, pb = rng.integers(0, n, 200000), rng.integers(0, n, 200000); keep_pair = pa != pb
    for m, ax in enumerate(slots, start=1):
        E = []
        for k, i in enumerate(iid):
            s = (caps.get(i) or {}).get(ax, "")
            E.append(set(elem(s, kind[ax])) if (has[k] and isinstance(s, str) and s.strip()) else set())
        valid = np.asarray([bool(has[k]) and isinstance((caps.get(i) or {}).get(ax, ""), str) and bool(str((caps.get(i) or {}).get(ax, "")).strip()) for k, i in enumerate(iid)])
        cnt = {}
        for s in E:
            for w in s:
                cnt[w] = cnt.get(w, 0) + 1
        keep = sorted(w for w, c in cnt.items() if c / n <= a.max_df); drop = sorted(((w, c / n) for w, c in cnt.items() if c / n > a.max_df), key=lambda t: -t[1])
        wid = {w: j for j, w in enumerate(keep)}
        Ek = [sorted(wid[w] for w in s if w in wid) for s in E]
        indptr = np.zeros(n + 1, dtype=np.int64); indptr[1:] = np.cumsum([len(s) for s in Ek])
        indices = np.asarray([j for s in Ek for j in s], dtype=np.int64)
        out[f"indptr_{m}"], out[f"indices_{m}"], out[f"valid_{m}"] = indptr, indices, valid
        ne = np.asarray([len(s) > 0 for s in Ek])
        sets = [set(s) for s in Ek]
        ov = np.asarray([bool(sets[x] & sets[y]) and img[x] != img[y] for x, y in zip(pa[keep_pair], pb[keep_pair])])
        meta["axes"][ax] = {"valid_rows": int(valid.sum()), "nonempty_filtered_rows": int(ne.sum()), "kept_vocab": len(keep), "dropped_generic": [[w, round(f, 4)] for w, f in drop],
                            "random_pair_overlap_rate_200k": float(ov.mean()), "vocab_sha256": hashlib.sha256("\n".join(keep).encode()).hexdigest()}
        print(f"[rel] {ax}: valid {valid.sum()}/{n}, nonempty {ne.sum()}, vocab {len(keep)}, dropped {[w for w, _ in drop]}, random-pair overlap {ov.mean():.4f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **out)
    meta["npz_sha256"] = sha(a.out)
    json.dump(meta, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print("[rel] wrote", a.out, meta["npz_sha256"], flush=True)


if __name__ == "__main__":
    main()
