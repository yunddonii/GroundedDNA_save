"""(2026-12-01, user order 4) Freeze the COCO detail conditions and the evaluation spec BEFORE any ranking is looked at.
Population: SR validation queries (1000) vs opt_train gallery (9000), train split only.
Condition types (atoms; evidence fixed here):
  OA  obj:<actor> (coco_instances via the setting1 labels) AND act:<verb> bound to that actor (model_visual judge, blind)
  OS  obj:<category> (coco_instances) AND scene:<place> (model_visual judge, blind)
Selection from the query's 5 HUMAN captions only (never training captions, never codes):
  OA: (actor, verb) such that >= 2 captions contain the verb (SR action lexicon minus a fixed light-verb list) with an actor noun of
      that category BEFORE it in the same caption, and the query carries the actor category label. One condition per query
      (highest caption count, ties lexical).
  OS: a category named in >= 2 captions and present in the query labels, and a place word (SR place lexicon minus fixed surface
      words) in >= 2 captions. One condition per query (highest counts, ties lexical).
Sample: rng 20261201, up to 150 OA and 100 OS queries. Judge questions are frozen in the spec.
Usage: build_conditions.py OUT_SPEC.json"""
import json, os, re, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR")); sys.path.insert(0, os.path.join(TD, "stageFGR"))
import sr_data as D, sr_text as T, sr_axes as AX  # noqa: E402
import fgr_core as C  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
CODES = os.path.join(TD, "stageSR/out/codes_attempt2_20261125")
LIGHT = {"having", "getting", "doing", "going", "coming", "making", "giving", "enjoying", "attempting", "approaching", "displaying",
         "overlooking", "trying", "taking", "using", "showing", "wearing", "looking", "waiting", "traveling", "working", "sticking",
         "putting", "reaching"}
SURFACE = {"carpet", "curb", "dirt", "floor", "grass", "ground", "pavement", "rain", "sky", "snow", "sun", "wall", "water", "sand", "track"}
ACTOR = {"person": {"man", "men", "woman", "women", "person", "people", "boy", "girl", "child", "children", "kid", "guy", "lady", "player",
                    "skier", "surfer", "skateboarder", "snowboarder", "rider", "baby", "couple", "adult", "teenager", "chef", "worker",
                    "officer", "batter", "catcher", "pitcher", "gentleman", "male", "female", "toddler", "biker", "cyclist", "crowd", "group"},
         "dog": {"dog", "puppy"}, "cat": {"cat", "kitten", "kitty"}, "horse": {"horse", "pony"}, "sheep": {"sheep", "lamb"},
         "cow": {"cow", "cattle", "bull", "calf"}, "elephant": {"elephant"}, "bear": {"bear"}, "zebra": {"zebra"}, "giraffe": {"giraffe"},
         "bird": {"bird", "duck", "seagull", "gull", "pigeon", "goose", "swan", "parrot", "owl"},
         "airplane": {"airplane", "plane", "jet", "airliner", "aircraft"}, "boat": {"boat", "ship", "sailboat", "canoe", "kayak"},
         "train": {"train"}, "bus": {"bus"}, "car": {"car"}, "truck": {"truck"}, "motorcycle": {"motorcycle", "motorbike"}}
ACTOR_TOK = {T.normalise(w): c for c, ws in ACTOR.items() for w in ws}


def cat_tokens(names):
    """category -> list of token tuples that name it (the category name, plus the actor synonyms)."""
    out = {}
    for n in names:
        toks = [tuple(T.normalise(t) for t in n.split())]
        if n in ACTOR:
            toks += [(T.normalise(w),) for w in ACTOR[n]]
        out[n] = sorted(set(toks))
    return out


def mentions(toks, tt):
    L = len(tt); return any(tuple(toks[i:i + L]) == tt for i in range(len(toks) - L + 1))


def main(out):
    assert not os.path.exists(out), out
    z = np.load(os.path.join(CODES, "CURRENT_coco_s42.npz")); qp = [str(x) for x in z["q_paths"]]; ql = z["q_labels"].astype(bool)
    names = D.coco_category_names_alphabetical(); act, uni, bi = AX.load_lexicons(os.path.join(TD, "stageSR"))
    act = sorted(set(act) - LIGHT); places_u = set(uni) - SURFACE; places_b = set(bi)
    caps = D.coco_captions(qp); ct = cat_tokens(names)
    oa, os_ = {}, {}
    for i, p in enumerate(qp):
        toks = [T.tokens(c) for c in caps[p]]
        cnt = {}
        for tk in toks:                                   # (actor, verb) with the actor noun before the verb in the SAME caption
            seen = set()
            for j, w in enumerate(tk):
                if w in act:
                    a = next((ACTOR_TOK[x] for x in tk[:j] if x in ACTOR_TOK), None)
                    if a is not None:
                        seen.add((a, w))
            for k in seen:
                cnt[k] = cnt.get(k, 0) + 1
        cand = sorted([(-c, a, v) for (a, v), c in cnt.items() if c >= 2 and ql[i, names.index(a)]])
        if cand:
            oa[p] = (cand[0][1], cand[0][2], -cand[0][0])
        ocnt = {n: sum(any(mentions(tk, tt) for tt in ct[n]) for tk in toks) for n in names if ql[i, names.index(n)]}
        pcnt = {}
        for tk in toks:
            for e in T.match_place(tk, places_u, places_b):
                pcnt[e] = pcnt.get(e, 0) + 1
        oc = sorted([(-c, n) for n, c in ocnt.items() if c >= 2]); pc = sorted([(-c, e) for e, c in pcnt.items() if c >= 2])
        if oc and pc:
            os_[p] = (oc[0][1], pc[0][1], -oc[0][0], -pc[0][0])
    r = np.random.default_rng(20261201)
    pick_oa = sorted(r.choice(sorted(oa), min(150, len(oa)), replace=False).tolist(), key=qp.index)
    pick_os = sorted(r.choice(sorted(os_), min(100, len(os_)), replace=False).tolist(), key=qp.index)
    conds = {}
    for k, p in enumerate(pick_oa):
        a, v, c = oa[p]
        conds[f"OA{k:03d}"] = {"type": "OA", "query_image": p.split("/images/", 1)[-1],
                               "atoms": [{"id": f"obj:{a}", "kind": "object", "evidence": "coco_instances", "label_index": names.index(a)},
                                         {"id": f"act:{v}", "kind": "action", "needs_binding": True, "roles": {"agent": a},
                                          "evidence": "model_visual_judgement",
                                          "question": f"Is there a {a} in this image that is {v}? Answer yes only if a {a} is clearly {v}."}],
                               "target_label_index": names.index(a), "selection": {"actor": a, "verb": v, "n_captions": c}}
    for k, p in enumerate(pick_os):
        o, s, co, cs = os_[p]
        conds[f"OS{k:03d}"] = {"type": "OS", "query_image": p.split("/images/", 1)[-1],
                               "atoms": [{"id": f"obj:{o}", "kind": "object", "evidence": "coco_instances", "label_index": names.index(o)},
                                         {"id": f"scene:{s}", "kind": "scene", "evidence": "model_visual_judgement",
                                          "question": f"Was this photo taken in or at a {s}? Answer yes only if the place is clearly a {s}."}],
                               "target_label_index": names.index(o), "selection": {"object": o, "place": s, "n_captions_object": co, "n_captions_place": cs}}
    rel = lambda x: x.split("/images/", 1)[-1]
    models = {}
    for arm, seeds in (("CURRENT", (42, 43, 44)), ("OFF", (42, 43, 44)), ("CPD", (42,))):
        for s in seeds:
            p = os.path.join(CODES, f"{arm}_coco_s{s}.npz"); models[f"{arm}_s{s}"] = {"codes": p, "codes_sha256": C.sha256_file(p),
                                                                                      "projection": "BIOG global-first", "seed": s}
    for f in sorted(os.listdir(os.path.join(HERE, "codes"))):
        if f.endswith(".npz"):
            p = os.path.join(HERE, "codes", f); models[f[:-4]] = {"codes": p, "codes_sha256": C.sha256_file(p),
                                                                 "projection": "global-first (same function as ours)", "seed": 42}
    spec = {"dataset": "coco", "split": "SR validation queries vs opt_train gallery (train split only; official / sealed lists never read)",
            "query_ids_sha256": C.id_hash([rel(x) for x in qp]), "gallery_ids_sha256": C.id_hash([rel(str(x)) for x in z["g_paths"]]),
            "truth_mode": "visual_detail", "conditions": conds,
            "rules": {"inclusion": "atom visible in the FULL image", "objects": "coco_instances (setting1 labels)",
                      "actions / scenes": "blind model visual judgement (Qwen2.5-VL-7B-Instruct, not the training-caption model; greedy; full image; no model / rank information)",
                      "unknown": "judge answers other than a clear yes / no", "binding": "the action question names the actor; yes -> binding_ok true"},
            "selection": {"source": "5 human COCO captions of the query + setting1 labels", "light_verbs_excluded": sorted(LIGHT),
                          "surface_words_excluded": sorted(SURFACE), "rng": 20261201, "n_OA_eligible": len(oa), "n_OS_eligible": len(os_)},
            "models": models, "distance": "nucleotide Hamming on the final 15-nt code",
            "tie_policy": {"kind": "fixed model-independent permutation", "seed": 20261201, "expected_over_ties": "reported only when the boundary tie group is fully judged"},
            "K": 10, "E2": {"mode": "reference_labels_target", "reference_labels": os.path.join(CODES, "CURRENT_coco_s42.npz"),
                            "reference_labels_sha256": C.sha256_file(os.path.join(CODES, "CURRENT_coco_s42.npz")),
                            "_note": "E2 is NA unless the whole restricted gallery is judged; E1 is the primary endpoint"},
            "aggregation": {"macro": "mean over conditions per type (OA, OS) and overall", "ci": "query-image cluster bootstrap, B 1000, seed 0",
                            "primary_pair": "CURRENT vs OFF per seed; baselines as references under the same projection"}}
    json.dump(spec, open(out, "x"), indent=1)
    print(f"OA eligible {len(oa)} picked {len(pick_oa)}; OS eligible {len(os_)} picked {len(pick_os)}; models {len(models)}")


if __name__ == "__main__":
    main(sys.argv[1])
