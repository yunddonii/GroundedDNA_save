"""(2026-12-01) Judge reliability set, fixed before any score: 600 blind tasks on opt_train gallery images with an approximate
reference answer (never shown to the judge).
  object (200): random image x category; 100 with the category label (ref yes), 100 without (ref no)          [setting1 labels]
  action (200): ref yes = >= 3 of 5 human captions have (person-noun ... verb); ref no = person image, no caption has the verb,
                and >= 3 captions share another lexicon verb; verbs drawn from the OA conditions' verb list          [human captions]
  scene  (200): ref yes = place word in >= 3 captions; ref no = in none and another place in >= 3; places from the OS list  [human captions]
Caption consensus is an approximate reference (not visual truth). Usage: build_validity.py SPEC OUT.jsonl"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import build_conditions as B  # noqa: E402
D, T = B.D, B.T
spec = json.load(open(sys.argv[1])); out = sys.argv[2]; assert not os.path.exists(out)
z = np.load(os.path.join(B.CODES, "CURRENT_coco_s42.npz")); gp = [str(x) for x in z["g_paths"]]; gl = z["g_labels"].astype(bool)
names = D.coco_category_names_alphabetical(); act, uni, bi = B.AX.load_lexicons(os.path.join(B.TD, "stageSR"))
act = sorted(set(act) - B.LIGHT); pu = set(uni) - B.SURFACE
verbs = sorted({c["selection"]["verb"] for c in spec["conditions"].values() if c["type"] == "OA"})
places = sorted({c["selection"]["place"] for c in spec["conditions"].values() if c["type"] == "OS"})
caps = D.coco_captions(gp); r = np.random.default_rng(777); tasks = []
rel = lambda p: p.split("/images/", 1)[-1]
pidx = names.index("person")
for k in range(200):
    while True:
        i = int(r.integers(len(gp))); c = int(r.integers(80))
        if gl[i, c] == (k < 100):
            break
    n = names[c]; tasks.append({"kind": "object", "image_id": rel(gp[i]), "ref": "yes" if k < 100 else "no",
                                "question": f"Is there a {n} in this image? Answer yes only if a {n} is clearly visible."})
pv = {}; pl = {}
for i, p in enumerate(gp):
    toks = [T.tokens(c) for c in caps[p]]
    vc = {}
    for tk in toks:
        seen = {w for j, w in enumerate(tk) if w in act and any(x in B.ACTOR_TOK and B.ACTOR_TOK[x] == "person" for x in tk[:j])}
        for w in seen:
            vc[w] = vc.get(w, 0) + 1
    pv[i] = vc
    lc = {}
    for tk in toks:
        for e in T.match_place(tk, pu, set(bi)):
            lc[e] = lc.get(e, 0) + 1
    pl[i] = lc
for kind, pool, items, tmpl in (("action", pv, verbs, "Is there a person in this image that is {x}? Answer yes only if a person is clearly {x}."),
                                ("scene", pl, places, "Was this photo taken in or at a {x}? Answer yes only if the place is clearly a {x}.")):
    for k in range(200):
        want_yes = k < 100
        for _ in range(100000):
            x = items[int(r.integers(len(items)))]; i = int(r.integers(len(gp))); c = pool[i]
            if kind == "action" and not gl[i, pidx]:
                continue
            if want_yes and c.get(x, 0) >= 3:
                break
            if not want_yes and c.get(x, 0) == 0 and any(v >= 3 for v in c.values()):
                break
        else:
            raise RuntimeError(f"no {kind} sample for {x}")
        tasks.append({"kind": kind, "image_id": rel(gp[i]), "ref": "yes" if want_yes else "no", "question": tmpl.format(x=x)})
r.shuffle(tasks)
with open(out, "x") as f:
    for t in tasks:
        f.write(json.dumps(t) + "\n")
print(len(tasks), "validity tasks")
