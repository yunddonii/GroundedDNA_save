"""S2 v5 pilot gates (stageS2/PREREGISTRATION.md amendment 6). Reuses validate_pilot's word lists and rules; adds the length band
8-14, the one-head-per-field rule and the PRIMARY gate: CLIP image -> own-caption R@1 among the pilot rows per field, new >= old
(global within -.02). Image features = the S1 cache's `visual_global` rows; text features = the same CLIP text encoder as the caches
(stageS0/dense_clip.text_features). Usage: validate_pilot_v5.py --dataset DS --pilot JSONL --out OUT.json"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(TD, "stageS0"))
import validate_pilot as VP  # noqa: E402
from validate_pilot import BANNED, BANNED_BIGRAMS, LOCAL, NOUN_AX, OLD, STUFF, elements, head_noun, whitener, words  # noqa: E402

CACHE = {"flickr25k": "/home/yschoi/gdna_cache_dense/flickr25k_clip_tokens_s1", "nuswide": "/home/yschoi/gdna_cache_dense/nuswide_clip_tokens_s1",
         "mscoco": "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1"}
FIELDS = ["C_global"] + LOCAL
OLD_FIELDS = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]   # old files carry a scene field too


def r_at_1(V, T):
    Tn = T / np.linalg.norm(T, axis=1, keepdims=True); S = V @ Tn.T
    return round(float(np.mean(((S > np.diag(S)[:, None]).sum(1)) < 1)), 4)


def within_cos(T4, fit_on):
    wf = whitener(fit_on.reshape(-1, fit_on.shape[-1]).astype(np.float64))
    X = np.stack([wf(T4[:, k].astype(np.float64)) for k in range(4)], 1); X /= np.linalg.norm(X, axis=-1, keepdims=True)
    return round(float(np.mean([np.mean(np.sum(X[:, i] * X[:, j], -1)) for i in range(4) for j in range(i + 1, 4)])), 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--pilot", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pilot)]; n = len(rows)
    old = {}
    for l in open(OLD[a.dataset]):
        r = json.loads(l); old[r["image_id"]] = r.get("codebook_texts") or r.get("descriptions")
    C = [r["codebook_texts"] for r in rows]; ids = [r["image_id"] for r in rows]
    keep = [i for i in range(n) if ids[i] in old]
    res = {"dataset": a.dataset, "rows": n, "rows_with_old_caption": len(keep), "prompt_sha256": sorted(set(r.get("prompt_sha256") for r in rows))}
    g = {}
    parse_fail = sum(any(str(p).startswith("parse") for p in r.get("_problems", [])) for r in rows); bad = sum(bool(r.get("_problems")) for r in rows)
    g["1_format"] = {"parse_fail_rate": round(parse_fail / n, 4), "empty_or_none_rate": round(bad / n, 4), "pass": parse_fail / n <= .01 and bad / n <= .005}
    lens = np.array([len(words(c.get(ax, ""))) for c in C for ax in LOCAL]); glen = np.array([len(words(c.get("C_global", ""))) for c in C])
    g["2_length"] = {"median_words_axis": float(np.median(lens)), "share_5_20": round(float(((lens >= 5) & (lens <= 20)).mean()), 4),
                     "per_axis_median": {ax: float(np.median([len(words(c.get(ax, ""))) for c in C])) for ax in LOCAL}, "global_median": float(np.median(glen)),
                     "pass": 8 <= float(np.median(lens)) <= 14 and float(((lens >= 5) & (lens <= 20)).mean()) >= .95}
    heads = {ax: [head_noun(c.get(ax, "")) for c in C] for ax in NOUN_AX}
    found = float(np.mean([h is not None for ax in NOUN_AX for h in heads[ax]]))
    uniq = []
    for i, c in enumerate(C):
        for ax in NOUN_AX:
            h = heads[ax][i]
            if h is None:
                continue
            others = set(w for o in LOCAL if o != ax for w in words(c.get(o, "")))
            others = set(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in others)
            uniq.append(h not in others)
    g["3_head_concept"] = {"head_found": round(found, 4), "head_absent_from_other_fields": round(float(np.mean(uniq)), 4),
                           "pass": found >= .98 and float(np.mean(uniq)) >= .95}
    # amendment 7: the rule's own measure -- no two noun fields share a head
    shared = [len({heads[a][i] for a in NOUN_AX if heads[a][i]}) < sum(1 for a in NOUN_AX if heads[a][i]) for i in range(n)]
    g["3b_no_two_noun_fields_share_a_head"] = {"share_rows_sharing": round(float(np.mean(shared)), 4), "head_found": round(found, 4),
                                               "pass": found >= .98 and float(np.mean(shared)) <= .05}
    # amendment 8: the secondary field may legitimately repeat the primary's head (fallback rule 2: another instance / a part),
    # so the one-concept rule is checked between the OBJECT fields and the SCENE field only; primary == secondary is reported.
    hp, hs, hc = heads["C_primary_object"], heads["C_secondary_object"], heads["C_scene_type"]
    obj_scene = [bool(c) and (c == a or c == b) for a, b, c in zip(hp, hs, hc)]
    g["3c_object_scene_heads_differ"] = {"share_rows_object_scene_same_head": round(float(np.mean(obj_scene)), 4),
                                         "share_rows_primary_secondary_same_head": round(float(np.mean([bool(a) and a == b for a, b in zip(hp, hs)])), 4),
                                         "head_found": round(found, 4), "pass": found >= .98 and float(np.mean(obj_scene)) <= .05}
    import torch, dense_clip as DC  # noqa: F401
    bb = DC.load_backbone("cpu")
    cache = CACHE[a.dataset]; cid = json.load(open(os.path.join(cache, "image_ids.json"))); pos = {str(v): k for k, v in enumerate(cid)}
    vg = np.load(os.path.join(cache, "visual_global.f16.npy"), mmap_mode="r")
    kk = [i for i in keep if str(ids[i]) in pos]
    V = np.asarray(vg[[pos[str(ids[i])] for i in kk]], dtype=np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
    newT = DC.text_features(bb, [C[i].get(f, "") for i in kk for f in FIELDS], "cpu").numpy().reshape(len(kk), 5, -1).astype(np.float64)
    oldT = DC.text_features(bb, [(old[ids[i]].get(f, "") or "") for i in kk for f in OLD_FIELDS], "cpu").numpy().reshape(len(kk), 5, -1).astype(np.float64)
    spec = {f: {"new": r_at_1(V, newT[:, k]), "old": r_at_1(V, oldT[:, k])} for k, f in enumerate(FIELDS)}
    ok = all(spec[f]["new"] >= spec[f]["old"] for f in LOCAL) and spec["C_global"]["new"] >= spec["C_global"]["old"] - .02
    g["4_image_specificity"] = {"rows": len(kk), "R@1": spec, "pass": ok}
    nw = within_cos(newT[:, 1:], newT[:, 1:]); ow = within_cos(oldT[:, 1:], oldT[:, 1:])
    rc4 = lambda T: round(float(np.mean([np.mean(np.sum((T / np.linalg.norm(T, axis=-1, keepdims=True))[:, i] * (T / np.linalg.norm(T, axis=-1, keepdims=True))[:, j], -1)) for i in range(4) for j in range(i + 1, 4)])), 4)
    g["5_distinctness"] = {"new_within_cos_whitened": nw, "old_within_cos_whitened": ow, "new_within_cos_raw": rc4(newT[:, 1:]), "old_within_cos_raw": rc4(oldT[:, 1:]),
                           "pass": nw <= ow, "note": "amendment 7: reported at the pilot (whitening fitted on 2,000 phrases is unreliable); decided at the full file"}
    loc = [(ax, c.get(ax, "")) for c in C for ax in LOCAL]
    def banned(s):
        s2 = str(s).lower(); return bool(set(words(s2)) & BANNED) or any(b in s2 for b in BANNED_BIGRAMS)
    b = float(np.mean([banned(s) for _, s in loc]))
    g["6_banned_words"] = {"share": round(b, 4), "examples": [s for _, s in loc if banned(s)][:8], "pass": b <= .01}
    st = float(np.mean([h in STUFF for h in heads["C_secondary_object"]]))
    g["7_stuff_in_secondary"] = {"share": round(st, 4), "examples": [c.get("C_secondary_object") for c, h in zip(C, heads["C_secondary_object"]) if h in STUFF][:8], "pass": st <= .03}
    rep = {"colour_words_per_field": {f: round(float(np.mean([len(elements(c.get(f, ""), "colour")) for c in C])), 3) for f in FIELDS},
           "fields_with_more_than_two_colour_words": round(float(np.mean([len(elements(c.get(f, ""), "colour")) > 2 for c in C for f in FIELDS])), 4),
           "examples": [{f[2:]: c.get(f) for f in FIELDS} for c in C[:6]]}
    res["gates"] = g; res["reported"] = rep; res["pass_all"] = all(v["pass"] for v in g.values())
    res["pass_all_amended"] = all(g[k]["pass"] for k in ("1_format", "2_length", "3c_object_scene_heads_differ", "4_image_specificity", "6_banned_words", "7_stuff_in_secondary"))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: {kk2: v for kk2, v in g[k].items() if kk2 != "examples"} for k in g}, indent=0)); print("pass_all", res["pass_all"], "pass_all_amended", res["pass_all_amended"])


if __name__ == "__main__":
    main()
