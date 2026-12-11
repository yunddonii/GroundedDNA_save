"""stageAX: statistics of VLM axis fields (shared by Q2 / Q3). CPU only; rules from ax_lex.py."""
import collections
import itertools
import math
import re

import ax_common as C
import ax_lex as L


def norm_phrase(s):
    s = re.sub(r"\s+", " ", s.lower().strip().strip(".").strip())
    s = re.sub(r"^(a|an|the) ", "", s)
    return s


def content_stems(text):
    return {L.stem(t) for t in L.tokenize(text) if L.is_content(t)}


def head_class(text):
    """First object-lexicon noun in a field -> canonical class (None if none)."""
    t = L.tag(text)
    return t["objects"][0] if t["objects"] else None


def genericness(strings, top=12):
    n = len(strings)
    c = collections.Counter(norm_phrase(s) for s in strings)
    h = -sum((v / n) * math.log2(v / n) for v in c.values())
    return {"n": n, "n_distinct": len(c), "distinct_per_image": C.r3(len(c) / n),
            "top1_share": C.r3(c.most_common(1)[0][1] / n),
            "top10_share": C.r3(sum(v for _, v in c.most_common(10)) / n),
            "top20_share": C.r3(sum(v for _, v in c.most_common(20)) / n),
            "singleton_share": C.r3(sum(1 for v in c.values() if v == 1) / n),
            "entropy_bits": round(h, 2), "effective_n(2^H)": round(2 ** h, 1),
            "top": [(k, v, C.r3(v / n)) for k, v in c.most_common(top)]}


def leakage(strings, kind):
    """kind 'action': any noun (object/clothing/body/place/stuff) in the field.
    kind 'scene': countable object noun (FORM2OBJ) or clothing in the field (+ without structure/plant)."""
    n = len(strings)
    hit = hit_np = 0
    words = collections.Counter()
    for s in strings:
        t = L.tag(s)
        if kind == "action":
            nouns = t["objects"] + t["clothing"] + t["body"] + t["place"] + t["stuff"]
            if nouns:
                hit += 1
                words.update(nouns)
        else:
            nouns = t["objects"] + t["clothing"]
            if nouns:
                hit += 1
                words.update(nouns)
            if any(sup not in ("structure", "plant") for sup in t["obj_super"]) or t["clothing"]:
                hit_np += 1
    out = {"share_with_noun": C.r3(hit / n), "top_nouns": words.most_common(15)}
    if kind == "scene":
        out["share_with_countable_excl_structure_plant"] = C.r3(hit_np / n)
    return out


def word_rates(strings):
    n = len(strings)
    tags = [L.tag(s) for s in strings]
    return {"colour": C.r3(sum(bool(t["colour"]) for t in tags) / n),
            "material": C.r3(sum(bool(t["material"]) for t in tags) / n),
            "age_gender": C.r3(sum(bool(t["agegender"]) for t in tags) / n),
            "clothing_or_hair": C.r3(sum(bool(t["clothing"] or "hair" in t["body"]) for t in tags) / n),
            "count_word": C.r3(sum(bool(t["count_exact"] or t["count_vague"]) for t in tags) / n),
            "spatial_prep": C.r3(sum(bool(t["rel_specific"] or t["rel_generic"]) for t in tags) / n),
            "light_camera_drift_word": C.r3(sum(bool(t["drift"]) for t in tags) / n),
            "condition_word": C.r3(sum(bool(t["condition"]) for t in tags) / n),
            "photo_word": C.r3(sum(bool(t["photo"]) for t in tags) / n),
            "mean_tokens": C.r3(sum(len(t["tokens"]) for t in tags) / n)}


def cross_axis_overlap(fields, axes):
    """Share of images where two fields share >= 1 content stem (per pair + any pair) and mean Jaccard."""
    n = len(fields)
    stems = [{a: content_stems(f[a]) for a in axes} for f in fields]
    res = {}
    anyp = [False] * n
    for a, b in itertools.combinations(axes, 2):
        sh = 0
        jac = 0.0
        for i, s in enumerate(stems):
            inter = s[a] & s[b]
            if inter:
                sh += 1; anyp[i] = True
            u = s[a] | s[b]
            jac += len(inter) / len(u) if u else 0
        res[f"{a.replace('C_', '')}~{b.replace('C_', '')}"] = {"share_ge1_shared_word": C.r3(sh / n),
                                                                "mean_jaccard": C.r3(jac / n)}
    res["any_pair"] = C.r3(sum(anyp) / n)
    return res


def top_words(strings, k=25):
    c = collections.Counter()
    for s in strings:
        c.update({t for t in L.tokenize(s) if L.is_content(t)})
    n = len(strings)
    return [(w, C.r3(v / n)) for w, v in c.most_common(k)]


def field_values(fields, axes):
    """Per-image values for pair splitting: normalised phrase and head (object class / verb base / place-stuff)."""
    vals = {}
    for a in axes:
        vals[f"{a}:phrase"] = [norm_phrase(f[a]) for f in fields]
        heads = []
        for f in fields:
            t = L.tag(f[a])
            toks = [x for x in t["tokens"] if L.is_content(x)]
            if "scene" in a:
                h = (t["place"][0] if t["place"] else t["stuff"][-1] if t["stuff"] else
                     ("plain_backdrop" if "backdrop" in toks else (L.stem(toks[-1]) if toks else None)))
            elif "action" in a:
                h = t["verbs"][0][0] if t["verbs"] else (L.stem(toks[0]) if toks else None)
            elif "condition" in a:
                h = condition_category(f[a])
            else:
                h = t["objects"][0] if t["objects"] else (L.stem(toks[-1]) if toks else None)
            heads.append(h)
        vals[f"{a}:head"] = heads
    return vals


SKY_W = set("sky skies cloud clouds cloudy clear overcast hazy haze sunset sunrise dusk dawn twilight starry".split())
WEATHER_W = set("rain raining rainy snow snowfall snowing snowy fog foggy mist misty storm stormy drizzle".split())
TIME_W = set("day daytime night nighttime evening morning afternoon midday noon dusk dawn twilight".split())
LIGHT_W = set("""light lighting lights lit sunlight daylight lamp studio indoor artificial flash window backlight
backlit dim bright soft diffuse diffused shade shaded shadow shadows spotlight neon candle candlelight fluorescent
overhead direct natural golden sun sunny""".split())


def condition_category(text):
    """Coarse class of a condition field: sky / weather / time_only / light_only / other (priority in that order)."""
    toks = set(L.tokenize(text))
    if toks & SKY_W:
        return "sky"
    if toks & WEATHER_W:
        return "weather"
    if toks & LIGHT_W:
        return "light_only" if not (toks & TIME_W) else "light+time"
    if toks & TIME_W:
        return "time_only"
    return "other"


def _entropy(counter, n):
    return -sum((v / n) * math.log2(v / n) for v in counter.values() if v)


def uncertainty_coef(x, y, k=30, n_shuffle=5, seed=0):
    """U(Y|X) = I(X;Y)/H(Y) on images where both are defined; categories beyond the top-k of each variable are
    merged into 'other' (limits plug-in bias). Shuffle baseline = mean U after permuting y (bias floor).
    Reported: n, U, U_shuffled, U_minus_shuffled."""
    import random
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    if n < 50:
        return {"n": n}
    topx = {v for v, _ in collections.Counter(a for a, _ in pairs).most_common(k)}
    topy = {v for v, _ in collections.Counter(b for _, b in pairs).most_common(k)}
    xs = [a if a in topx else "_other" for a, _ in pairs]
    ys = [b if b in topy else "_other" for _, b in pairs]

    def u(xs, ys):
        hy = _entropy(collections.Counter(ys), n)
        if hy == 0:
            return 0.0
        joint = collections.Counter(zip(xs, ys)); cx = collections.Counter(xs)
        hyx = _entropy(joint, n) - _entropy(cx, n)
        return 1 - hyx / hy
    obs = u(xs, ys)
    rnd = random.Random(seed)
    sh = []
    for _ in range(n_shuffle):
        yy = ys[:]
        rnd.shuffle(yy)
        sh.append(u(xs, yy))
    s = sum(sh) / len(sh)
    return {"n": n, "U": C.r3(obs), "U_shuffled": C.r3(s), "U_minus_shuffled": C.r3(obs - s)}


def axis_dependency(vals, names):
    """Ordered-pair U(B|A) between per-image head values (dict name -> list)."""
    out = {}
    for a in names:
        for b in names:
            if a != b:
                out[f"U({b}|{a})"] = uncertainty_coef(vals[a], vals[b])
    return out
