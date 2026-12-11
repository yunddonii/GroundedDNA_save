"""Caption file for the condition-axis cache (addendum O, 2026-10-20; no training).

Per row of the S1 cache: C_global, C_primary_object, C_activity_or_relation from the S2 v3 captions (unchanged), C_condition from the
full generation (--slot2_field, default C_condition from v5d), C_scene_type from v5d (--scene new = option B) or v3 (--scene v3 = option A). Problems are carried from the source
of every field used. Refuses unless every S1 row has both captions and every shard of the v5d generation is present.
Usage: merge_slot2_captions.py --dataset nuswide --full_dir DIR --n_shards 6 --scene new --out OUT.jsonl
"""
import argparse, glob, json, os

C = "/home/yschoi/gdna_cache_dense"
V3_FROM = ["C_global", "C_primary_object", "C_activity_or_relation"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["flickr25k", "nuswide", "mscoco"])
    ap.add_argument("--full_dir", required=True); ap.add_argument("--version", default="v5d"); ap.add_argument("--n_shards", type=int, required=True)
    ap.add_argument("--scene", required=True, choices=["new", "v3"]); ap.add_argument("--out", required=True)
    ap.add_argument("--slot2_field", default="C_condition", help="addendum P: C_other_things for the COCO list axis (v5p)")
    a = ap.parse_args(); F2 = a.slot2_field
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    ids = json.load(open(os.path.join(C, f"{a.dataset}_clip_tokens_s1", "image_ids.json")))
    v3 = {}
    for line in open(os.path.join(C, f"{a.dataset}_clip_tokens_s1_s2cap", "captions_s2v3.jsonl")):
        r = json.loads(line); v3[r["image_id"]] = r
    shards = sorted(glob.glob(os.path.join(a.full_dir, f"{a.dataset}_s2{a.version}_full.shard*of{a.n_shards}.jsonl")))
    if len(shards) != a.n_shards:
        raise SystemExit(f"expected {a.n_shards} shards, found {len(shards)}: {shards}")
    new = {}
    for f in shards:
        for line in open(f):
            r = json.loads(line)
            if r["image_id"] in new:
                raise SystemExit(f"duplicate row {r['image_id']} in {f}")
            new[r["image_id"]] = r
    miss_v3 = [i for i in ids if i not in v3]; miss_new = [i for i in ids if i not in new]
    if miss_v3 or miss_new:
        raise SystemExit(f"missing captions: v3 {len(miss_v3)}, {a.version} {len(miss_new)}")
    psha = {r.get("prompt_sha256") for r in new.values()}; psha3 = {r.get("prompt_sha256") for r in v3.values()}
    if len(psha) != 1:
        raise SystemExit(f"{a.version} rows carry several prompt digests: {psha}")
    n_prob = 0
    with open(a.out, "w") as fo:
        for i in ids:
            o, n = v3[i], new[i]; ot, nt = o.get("codebook_texts") or {}, n.get("codebook_texts") or {}
            txt = {"C_global": ot.get("C_global", ""), "C_primary_object": ot.get("C_primary_object", ""), F2: nt.get(F2, ""),
                   "C_activity_or_relation": ot.get("C_activity_or_relation", ""),
                   "C_scene_type": nt.get("C_scene_type", "") if a.scene == "new" else ot.get("C_scene_type", "")}
            used_v3 = V3_FROM + ([] if a.scene == "new" else ["C_scene_type"]); used_new = [F2] + (["C_scene_type"] if a.scene == "new" else [])
            prob = [f"v3:{p}" for p in (o.get("_problems") or []) if any(k in str(p) for k in used_v3) or str(p).startswith("parse")]
            prob += [f"{a.version}:{p}" for p in (n.get("_problems") or []) if any(k in str(p) for k in used_new) or str(p).startswith("parse")]
            rec = {"image_id": i, "image_path": n.get("image_path"), "codebook_texts": txt, "prompt_version": f"s2v3+{a.version}",
                   "sources": {"C_global": "s2v3", "C_primary_object": "s2v3", F2: f"s2{a.version}", "C_activity_or_relation": "s2v3",
                               "C_scene_type": f"s2{a.version}" if a.scene == "new" else "s2v3"},
                   "prompt_sha256": {"s2v3": sorted(x for x in psha3 if x), f"s2{a.version}": sorted(psha)}, "scene_option": "B" if a.scene == "new" else "A"}
            if prob:
                rec["_problems"] = prob; n_prob += 1
            fo.write(json.dumps(rec) + "\n")
    print(json.dumps({"dataset": a.dataset, "rows": len(ids), "shards": len(shards), "rows_with_problems": n_prob, "scene": a.scene, "out": a.out}))


if __name__ == "__main__":
    main()
