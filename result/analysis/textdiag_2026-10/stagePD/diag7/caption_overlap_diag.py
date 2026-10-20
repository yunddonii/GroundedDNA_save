"""Cross-axis noun overlap in the current axis captions, and a noun-free activity / relation simulation (2026-10-20, user request; CPU).

Captions = the caches the cells train on: NUS / Flickr s2cond (primary v3, condition v5d, activity v3, scene v5d; + the v3 secondary from s2cap,
which the v3 activity prompt refers to), COCO s2list (primary v3, other_things v5p, activity v3, scene v3; + v3 secondary). Rows = train_all.
(1) Overlap matrix: for each ordered field pair (a, b), the share of images whose field-a words contain a noun element of field b (the scorer's
    noun rule + head noun; for other_things each comma item's head noun); plus "other nouns" = field-a noun elements absent from every other field.
(2) Verbs in non-activity fields: share of primary phrases containing a verb element (scorer verb rule) or a participle phrase ("holding",
    "wearing", "with").
(3) Noun-free activity (the user's proposal, simulated by deletion, not generated): from each activity phrase delete every word that is a noun
    element of any field of any image of the dataset (a dataset noun lexicon), then articles; report the residual phrases (top, distinct, empty,
    pose-only), and the same-image CLIP text cosine of the original vs the residual activity phrase with the primary, secondary and scene phrases
    (frozen CLIP ViT-B/16 text tower, stageS0/dense_clip, on 2,000 sampled rows).
Usage: caption_overlap_diag.py --dataset nus|flickr|coco --out OUT.json
"""
import argparse, collections, json, os, random, re, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0")):
    sys.path.insert(0, p)
import a3_v2 as A                                    # noqa: E402
import a3_v2_s2 as W                                 # noqa: E402
import a3_v2_s2l as L                                # noqa: E402
from validate_pilot import head_noun                 # noqa: E402

C = "/home/yschoi/gdna_cache_dense"
CFG = {"nus": ("nuswide", "s2cond", "captions_s2v3v5d.jsonl", "C_condition"), "flickr": ("flickr25k", "s2cond", "captions_s2v3v5d.jsonl", "C_condition"),
       "coco": ("mscoco", "s2list", "captions_s2v3v5p.jsonl", "C_other_things")}
POSE = set("stand stands standing sit sits sitting lie lies lying rest rests resting park parks parked still stationary motionless "
           "placed positioned displayed perched hang hangs hanging float floats floating lean leans leaning wait waits waiting".split())
ART = {"a", "an", "the", "its", "their", "his", "her", "some", "of"}


def words(s):
    return re.findall(r"[a-z]+", str(s).lower())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(CFG)); ap.add_argument("--out", required=True)
    a = ap.parse_args(); nm, suf, capf, f2 = CFG[a.dataset]
    cache = f"{C}/{nm}_clip_tokens_s1_{suf}"; ids = json.load(open(os.path.join(cache, "image_ids.json")))
    rows = sorted(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    cap = {}
    for line in open(os.path.join(cache, capf)):
        r = json.loads(line); cap[str(r["image_id"])] = r.get("codebook_texts") or {}
    sec = {}
    for line in open(f"{C}/{nm}_clip_tokens_s1_s2cap/captions_s2v3.jsonl"):
        r = json.loads(line); sec[str(r["image_id"])] = (r.get("codebook_texts") or {}).get("C_secondary_object", "")
    F = ["C_primary_object", f2, "C_activity_or_relation", "C_scene_type", "C_secondary_object(v3)"]
    get = lambda i, f: (sec.get(i, "") if f == "C_secondary_object(v3)" else (cap.get(i) or {}).get(f, "")) or ""
    img = [str(ids[r]) for r in rows]
    nouns = lambda f, s: (L.el_list(s) if f == "C_other_things" else set(W.elements_s2(s, "noun")))
    N = {f: [nouns(f, get(i, f)) for i in img] for f in F}
    Wd = {f: [set(A.norm(w) for w in words(get(i, f))) | set(words(get(i, f))) for i in img] for f in F}
    out = {"dataset": a.dataset, "rows": len(img), "fields": F, "overlap": {}}
    for fa in F:
        out["overlap"][fa] = {}
        for fb in F:
            if fa == fb:
                continue
            out["overlap"][fa][fb] = round(float(np.mean([bool(Wd[fa][k] & N[fb][k]) for k in range(len(img))])), 4)
        others = [g for g in F if g != fa]
        out["overlap"][fa]["own_nouns_absent_elsewhere"] = round(float(np.mean([bool(N[fa][k] - set().union(*[N[g][k] for g in others])) for k in range(len(img))])), 4)
    prim = [get(i, "C_primary_object") for i in img]
    out["primary_phrase"] = {"with_verb_element": round(float(np.mean([bool(A.elements(s, "verb")) for s in prim])), 4),
                             "with_holding_wearing_with": round(float(np.mean([bool({"holding", "wearing", "with", "carrying", "riding"} & set(words(s))) for s in prim])), 4),
                             "with_two_or_more_noun_elements": round(float(np.mean([len(n) >= 2 for n in N["C_primary_object"]])), 4)}
    # noun-free activity simulation
    lex = set().union(*[set().union(*N[f]) for f in F])
    lex |= {w for f in F for s in N[f] for w in s}
    act = [get(i, "C_activity_or_relation") for i in img]
    def strip(s):
        ws = [w for w in words(s) if w not in lex and A.norm(w) not in lex]
        ws = [w for w in ws if w not in ART]
        return " ".join(ws)
    res = [strip(s) for s in act]
    cnt = collections.Counter(res)
    out["noun_free_activity"] = {"top_residual": cnt.most_common(20), "distinct_residual": len(cnt), "distinct_original": len(set(s.strip().lower() for s in act)),
                                 "empty": round(float(np.mean([not r for r in res])), 4),
                                 "pose_or_placement_only": round(float(np.mean([bool(r) and set(r.split()) - (A.STOP | ART) <= POSE for r in res])), 4),
                                 "top10_share": round(sum(c for _, c in cnt.most_common(10)) / len(res), 4),
                                 "examples": [(o, r) for o, r in random.Random(3).sample(list(zip(act, res)), 15)]}
    # CLIP cosine, original vs residual
    import torch, dense_clip as DC
    torch.set_num_threads(8)
    bb = DC.load_backbone("cpu"); idx = random.Random(7).sample(range(len(img)), min(2000, len(img)))
    enc = lambda T: DC.text_features(bb, [t if t.strip() else "." for t in T], "cpu").numpy()
    E = {}
    for name, T in (("act", [act[k] for k in idx]), ("act_nf", [res[k] for k in idx]), ("prim", [prim[k] for k in idx]),
                    ("sec", [get(img[k], "C_secondary_object(v3)") for k in idx]), ("scene", [get(img[k], "C_scene_type") for k in idx]),
                    ("f2", [get(img[k], f2) for k in idx])):
        E[name] = np.concatenate([enc(T[s:s + 256]) for s in range(0, len(T), 256)])
    cs = lambda x, y: round(float((E[x] * E[y]).sum(1).mean()), 4)
    out["clip_cosine"] = {f"{x}~{y}": cs(x, y) for x in ("act", "act_nf") for y in ("prim", "sec", "scene", "f2")}
    out["clip_cosine"]["act~act_nf"] = cs("act", "act_nf")
    E["act_nf_c"] = E["act_nf"] - E["act_nf"].mean(0); E["act_c"] = E["act"] - E["act"].mean(0)
    def erank(X):
        s = np.linalg.svd(X, compute_uv=False); p = s / s.sum(); p = p[p > 0]; return round(float(np.exp(-(p * np.log(p)).sum())), 1)
    out["effective_rank"] = {"activity_original": erank(E["act_c"]), "activity_noun_free": erank(E["act_nf_c"])}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(out, default=str)[:4000])


if __name__ == "__main__":
    main()
