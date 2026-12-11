"""S2 pilot gates (rules fixed in stageS2/PREREGISTRATION.md before generation). CPU.

For one dataset: the pilot jsonl (tools/qwen3_s2_axes.py) and the SAME images' existing V4 / V5b captions.
Gates 1-7 as pre-registered; reported-only statistics alongside. Text features: frozen CLIP ViT-B/16 text tower
(stageS0/dense_clip.text_features: get_text_features, max_length 64, L2-normalised), the same encoder for new and old
captions, so the comparison is like for like.
Usage: validate_pilot.py --dataset {flickr25k,nuswide,mscoco} --pilot JSONL --out OUT.json
"""
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, os.path.join(TD, "stageS0"))
from a3_v2 import COLOUR, STOP, VERB_HINT, elements  # noqa: E402

OLD = {"flickr25k": "/data/yschoi/dataset/deephashing/cache/flickr25k_qwen3_v4_trainset.jsonl",
       "nuswide": "/data/yschoi/dataset/deephashing/cache/nuswide_qwen3_v4_trainset.jsonl",
       "mscoco": "/data/yschoi/dataset/deephashing/cache/mscoco_qwen3_v5b_trainset.jsonl"}
LOCAL = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
OLD_LOCAL = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_color_texture"]
NOUN_AX = ["C_primary_object", "C_secondary_object", "C_scene_type"]
BANNED = set("""dramatic moody mood atmosphere atmospheric ambient ambiance ambience lighting glow glowing hazy serene peaceful cozy
close-up closeup framed framing composition angle perspective focus focused blurred blurry bokeh silhouette silhouetted vibrant
muted tone tones hue hues exposure warm""".split())
BANNED_BIGRAMS = ["soft light", "natural light", "warm light", "soft lighting", "natural lighting"]
STUFF = set("""sky skies water grass grassy sand sandy snow snowy road roads street streets floor floors field fields sea ocean lake
river beach ground lawn pavement sidewalk""".split())
TIME_WEATHER = set("""night nighttime sunset sunrise dusk dawn twilight evening morning daytime day noon rain rainy snow snowy snowing
fog foggy mist misty cloudy overcast sunny storm stormy""".split())
PREP = set("on in at with near behind beside under over of by along across against between from for to into onto above below around inside outside next".split())
W = re.compile(r"[a-z][a-z\-']+")


def words(s):
    return W.findall(str(s).lower())


COLOUR_ADJ = set("""red orange yellow green blue purple pink brown black white gray grey beige tan cream ivory gold golden silver bronze
navy teal turquoise maroon olive violet magenta cyan amber crimson scarlet lavender khaki dark pale bright vivid muted pastel neon dull warm
cool monochrome sepia colorful colourful multicolored metallic wooden sandy rocky grassy leafy smooth rough glossy matte shiny textured
striped spotted checkered patterned plain soft hard wet dry rusty worn weathered polished translucent transparent reflective fluffy furry
feathered woolen""".split())


def head_noun(s):
    """Amendment 2 head rule: cut the phrase at its first preposition, or at a verb-like word (-ing or A3 verb list) that
    follows a content word; the head is the rightmost remaining word that is not an A3 stop word or a pure colour/texture
    adjective. Material nouns (stone, glass, brick) and -ing nouns (building, railing) count as heads."""
    ws = words(s); cut = []
    for w in ws:
        content_seen = any(x not in STOP and x not in COLOUR_ADJ for x in cut)
        if cut and (w in PREP or (content_seen and (w in VERB_HINT or (w.endswith("ing") and len(w) > 4)))):
            break
        cut.append(w)
    cand = [w for w in cut if w not in STOP and w not in COLOUR_ADJ]
    if not cand:
        return None
    w = cand[-1]
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def front_modifiers(s):
    """Colour/material/pattern words standing in front of the head noun, in the head's chunk (amendment 3)."""
    ws = words(s); cut = []
    for w in ws:
        content_seen = any(x not in STOP and x not in COLOUR_ADJ for x in cut)
        if cut and (w in PREP or (content_seen and (w in VERB_HINT or (w.endswith("ing") and len(w) > 4)))):
            break
        cut.append(w)
    h = head_noun(s)
    if h is None:
        return set()
    norm = lambda w: w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
    pos = [i for i, w in enumerate(cut) if norm(w) == h]
    if not pos:
        return set()
    return set(w for w in cut[:pos[-1]] if w in COLOUR or w in COLOUR_ADJ)


def whitener(X, gamma=0.25, eps=1e-5):
    mu = X.mean(0); Xc = X - mu; C = Xc.T @ Xc / len(X); S, U = np.linalg.eigh(C)
    Wm = U @ np.diag((np.clip(S, 0, None) + eps) ** (-gamma)) @ U.T
    return lambda Z: (Z - mu) @ Wm


def distinct(T):
    """T [n,4,D] unit vectors -> within-image cross-axis cos (mean of 6 pairs), axis-id accuracy (half split)."""
    n = len(T); pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    within = float(np.mean([(T[:, i] * T[:, j]).sum(-1).mean() for i, j in pairs]))
    tr = np.arange(n) % 2 == 0
    cent = T[tr].mean(0); cent /= np.linalg.norm(cent, axis=-1, keepdims=True)
    pred = np.argmax(T[~tr] @ cent.T, axis=-1)
    return round(within, 4), round(float((pred == np.arange(4)[None, :]).mean()), 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--pilot", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pilot)]
    n = len(rows)
    old = {}
    for l in open(OLD[a.dataset]):
        r = json.loads(l); old[r["image_id"]] = r.get("codebook_texts") or r.get("descriptions")
    res = {"dataset": a.dataset, "rows": n, "prompt_sha256": sorted(set(r.get("prompt_sha256") for r in rows))}
    parse_fail = sum(any(str(p).startswith("parse") for p in r.get("_problems", [])) for r in rows)
    bad_field = sum(bool(r.get("_problems")) for r in rows)
    retried = sum("retry" in r for r in rows)
    C = [r["codebook_texts"] for r in rows]
    loc = [(ax, c.get(ax, "")) for c in C for ax in LOCAL]
    lens = np.array([len(words(s)) for _, s in loc])
    g = {}
    g["1_format"] = {"parse_fail_rate": round(parse_fail / n, 4), "empty_or_none_rate": round(bad_field / n, 4), "retry_rate": round(retried / n, 4),
                     "pass": parse_fail / n <= .01 and bad_field / n <= .005}
    g["2_length"] = {"median_words": float(np.median(lens)), "share_1_10": round(float(((lens >= 1) & (lens <= 10)).mean()), 4),
                     "per_axis_median": {ax: float(np.median([len(words(c.get(ax, ""))) for c in C])) for ax in LOCAL},
                     "pass": 2 <= float(np.median(lens)) <= 8 and float(((lens >= 1) & (lens <= 10)).mean()) >= .90}
    hn = [bool(elements(c.get(ax, ""), "noun")) for c in C for ax in NOUN_AX]
    g["3_head_noun"] = {"share": round(float(np.mean(hn)), 4), "pass": float(np.mean(hn)) >= .98}
    def banned(s):
        s2 = str(s).lower(); return bool(set(words(s2)) & BANNED) or any(b in s2 for b in BANNED_BIGRAMS)
    bshare = float(np.mean([banned(s) for _, s in loc]))
    g["4_banned_words"] = {"share": round(bshare, 4), "examples": [s for _, s in loc if banned(s)][:8], "pass": bshare <= .01}
    sec_head = [head_noun(c.get("C_secondary_object", "")) for c in C]
    stuff = float(np.mean([h in STUFF for h in sec_head]))
    g["5_stuff_in_secondary"] = {"share": round(stuff, 4), "examples": [c.get("C_secondary_object") for c, h in zip(C, sec_head) if h in STUFF][:8],
                                 "pass": stuff <= .05}
    # ---- CLIP text features (new and old captions, same encoder)
    import torch, dense_clip as DC
    bb = DC.load_backbone("cpu")
    ids = [r["image_id"] for r in rows]; has_old = [i in old for i in ids]
    newT = DC.text_features(bb, [c.get(ax, "") for c in C for ax in LOCAL], "cpu").numpy().reshape(n, 4, -1)
    oc = [old[i] for i in ids if i in old]
    oldT = DC.text_features(bb, [c.get(ax, "") for c in oc for ax in OLD_LOCAL], "cpu").numpy().reshape(len(oc), 4, -1)
    oldT_scene = DC.text_features(bb, [c.get(ax, "") for c in oc for ax in LOCAL], "cpu").numpy().reshape(len(oc), 4, -1)
    nw, na = distinct(newT[np.array(has_old)]); ow, oa = distinct(oldT); sw, sa = distinct(oldT_scene)
    g["6_distinctness"] = {"new_within_cos": nw, "old_within_cos_PSA_colour": ow, "old_within_cos_PSA_scene": sw,
                           "new_axis_id": na, "old_axis_id_PSA_colour": oa, "old_axis_id_PSA_scene": sa, "rows_compared": len(oc),
                           "pass": nw < ow and na >= oa}
    # ---- colour/material modifiers: nearest neighbour within the axis, partial whitening fitted on the pilot's local phrases
    wf = whitener(newT.reshape(-1, newT.shape[-1]).astype(np.float64))
    noun_hits = col_hits = m = 0; per_axis = {}
    for k, ax in enumerate(LOCAL):
        if ax not in NOUN_AX:
            continue
        X = wf(newT[:, k].astype(np.float64)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T; np.fill_diagonal(S, -np.inf); nn = S.argmax(1)
        txt = [c.get(ax, "") for c in C]; col = [elements(t, "colour") for t in txt]; nou = [elements(t, "noun") for t in txt]
        idx = [i for i in range(n) if col[i]]
        a_n = sum(bool(nou[i] & nou[nn[i]]) for i in idx); a_c = sum(bool(col[i] & col[nn[i]]) for i in idx)
        per_axis[ax] = {"phrases_with_modifier": len(idx), "modifier_rate": round(len(idx) / n, 4), "nn_shares_noun": a_n, "nn_shares_modifier": a_c}
        noun_hits += a_n; col_hits += a_c; m += len(idx)
    ratio = (noun_hits / col_hits) if col_hits else float("inf")
    g["7_modifier_neighbours"] = {"phrases": m, "nn_shares_noun": noun_hits, "nn_shares_modifier": col_hits, "ratio": round(ratio, 3) if col_hits else None,
                                  "per_axis": per_axis, "measurable": m >= 30, "pass": (m < 30) or ratio >= 1.5}
    # ---- Amendment 1 gates (recorded in PREREGISTRATION.md before pilot v2)
    hn2 = [bool(head_noun(c.get(ax, ""))) for c in C for ax in NOUN_AX]
    g["3b_head_noun_plain_rule"] = {"share": round(float(np.mean(hn2)), 4), "pass": float(np.mean(hn2)) >= .98}
    def excess(T):
        pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]; m_ = len(T)
        within = float(np.mean([(T[:, i] * T[:, j]).sum(-1).mean() for i, j in pairs]))
        rng = np.random.default_rng(1234); x = rng.integers(0, m_, 20000); y = rng.integers(0, m_, 20000); k = x != y
        cross = float(np.mean([(T[x[k], i] * T[y[k], j]).sum(-1).mean() for i, j in pairs]))
        return round(within - cross, 4)
    ne, oe = excess(newT[np.array(has_old)].astype(np.float64)), excess(oldT.astype(np.float64))
    g["6b_image_excess"] = {"new_image_excess": ne, "old_image_excess_PSA_colour": oe, "new_axis_id": na, "old_axis_id_PSA_colour": oa,
                            "pass": ne < oe and na >= oa}
    tot_n = tot_c = m2 = 0
    for k, ax in enumerate(LOCAL):
        if ax not in NOUN_AX:
            continue
        X = wf(newT[:, k].astype(np.float64)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        S = X @ X.T; np.fill_diagonal(S, -np.inf); nn = S.argmax(1)
        txt = [c.get(ax, "") for c in C]; col = [elements(t, "colour") for t in txt]; hd = [head_noun(t) for t in txt]
        idx = [i for i in range(n) if col[i]]
        tot_n += sum(bool(hd[i]) and hd[i] == hd[nn[i]] for i in idx); tot_c += sum(bool(col[i] & col[nn[i]]) for i in idx); m2 += len(idx)
    r2 = (tot_n / tot_c) if tot_c else float("inf")
    g["7b_modifier_plain_head_selfwhitened"] = {"phrases": m2, "modifier_rate_object_scene": round(m2 / (3 * n), 4), "nn_same_head_noun": tot_n,
                                               "nn_shares_modifier": tot_c, "ratio": round(r2, 3) if tot_c else None, "measurable": m2 >= 30,
                                               "pass": (m2 < 30) or r2 >= 1.5}
    # ---- Amendment 3 (v4, no colour words): compliance = colour/material words in front of the head noun on <= 2 %
    fm = [bool(front_modifiers(c.get(ax, ""))) for c in C for ax in NOUN_AX]
    g["7n_no_modifier_compliance"] = {"share_with_front_modifier": round(float(np.mean(fm)), 4),
                                      "examples": [c.get(ax) for c in C for ax in NOUN_AX if front_modifiers(c.get(ax, ""))][:8],
                                      "pass": float(np.mean(fm)) <= .02}
    # ---- reported only
    pri_head = [head_noun(c.get("C_primary_object", "")) for c in C]
    same = float(np.mean([bool(p and s and (p == s or p in words(c.get("C_secondary_object", "")))) for p, s, c in zip(pri_head, sec_head, C)]))
    rep = {"secondary_fallback": {"same_noun_as_primary": round(same, 4), "stuff_head": round(stuff, 4), "other_thing": round(1 - same - stuff, 4)},
           "primary_noun_in_scene": round(float(np.mean([bool(p and p in words(c.get("C_scene_type", ""))) for p, c in zip(pri_head, C)])), 4),
           "time_weather_in_scene": round(float(np.mean([bool(set(words(c.get("C_scene_type", ""))) & TIME_WEATHER) for c in C])), 4),
           "time_weather_outside_scene": round(float(np.mean([bool(set(words(c.get(ax, ""))) & TIME_WEATHER) for c in C for ax in LOCAL[:3]])), 4),
           "examples": [{ax[2:]: c.get(ax) for ax in LOCAL} for c in C[:6]]}
    res["gates"] = g; res["reported"] = rep
    res["pass_all_original"] = all(g[k]["pass"] for k in ("1_format", "2_length", "3_head_noun", "4_banned_words", "5_stuff_in_secondary",
                                                          "6_distinctness", "7_modifier_neighbours"))
    res["pass_all"] = all(g[k]["pass"] for k in ("1_format", "2_length", "3b_head_noun_plain_rule", "4_banned_words", "5_stuff_in_secondary",
                                                 "6b_image_excess", "7b_modifier_plain_head_selfwhitened"))
    res["pass_all_nocolour_arm"] = all(g[k]["pass"] for k in ("1_format", "2_length", "3b_head_noun_plain_rule", "4_banned_words",
                                                              "5_stuff_in_secondary", "6b_image_excess", "7n_no_modifier_compliance"))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("examples", "per_axis")} for k, v in g.items()}, indent=1))
    print("reported:", json.dumps({k: v for k, v in rep.items() if k != "examples"}))
    print("PASS ALL:", res["pass_all"])


if __name__ == "__main__":
    main()
