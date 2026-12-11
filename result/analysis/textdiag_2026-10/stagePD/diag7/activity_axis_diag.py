"""Activity / relation axis diagnosis (2026-10-20, user request; no training, CPU; labels not used).

For one dataset, the S2 v3 C_activity_or_relation captions (the field every slot-3 cache uses; s2cap caption file), measured with the A3
scorer's own verb rule (a3_v2.elements(.., "verb"): VERB_HINT words or "-ing" words longer than 5 letters; elements used by > 20 % of rows
define no pair):
 (1) form: words, rows with >= 1 verb element, rows with a relation preposition, top phrases;
 (2) verb elements: top elements, the share of "static" pose / placement words, rows left with no pair-defining element after max_df;
 (3) A3 pairs on the validation rows: activity pairs, share that also share a primary-object element (removed by the axis-exclusive rule),
     share whose two images have the same primary head noun;
 (4) redundancy with the primary object: NMI(activity element, primary head noun); hit rate of predicting a row's activity element by the
     most frequent element of its primary head noun (training rows) vs by the overall most frequent element;
 (5) object mentions: activity phrases naming the primary / secondary / scene head noun;
 (6) self-consistency on the 500 pilot images: verb-element Jaccard greedy (full v3 file) vs one sampled rerun (pilot v3 samp1), next to the
     same measure for the primary and scene axes (noun rule);
 (7) image predictability: one-vs-rest logistic AUC from cached visual_global, trained on opt rows, read on validation rows, 15 most
     frequent elements with >= 20 training positives, for activity (verb rule), primary and scene (noun rule);
 (8) caption-space position: same-image raw CLIP text cosine activity~primary / ~secondary / ~scene and primary~scene.
Usage: activity_axis_diag.py --dataset nus|flickr|coco --out OUT.json
"""
import argparse, collections, json, os, re, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0")):
    sys.path.insert(0, p)
import a3_v2 as A                                    # noqa: E402
import a3_v2_s2 as W                                 # noqa: E402
from validate_pilot import head_noun                 # noqa: E402

C = "/home/yschoi/gdna_cache_dense"
NAME = {"nus": "nuswide", "flickr": "flickr25k", "coco": "mscoco"}
PILOT = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD/diag6/pilot"
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
PREP = set("on in at near beside behind under over next with along across against between toward towards into onto above below around inside outside through by from".split())
STATIC = set("stand stands standing sit sits sitting lie lies lying rest rests resting lean leans leaning wait waits waiting pose poses posing "
             "park parks parked parking hang hangs hanging float floats floating placed positioned displayed perched sleeping sleep sleeps".split())


def verb_el(s):
    return set(A.elements(str(s), "verb"))


def noun_el(s):
    return set(W.elements_s2(str(s), "noun"))


def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return round(float(normalized_mutual_info_score(a, b)), 4)


def auc_probe(Xtr, Etr, Xte, Ete, k=15, min_pos=20):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    cnt = collections.Counter(e for s in Etr for e in s)
    cand = [e for e, c in cnt.most_common() if c >= min_pos][:k]
    sc = StandardScaler().fit(Xtr); Xa, Xb = sc.transform(Xtr), sc.transform(Xte); res = {}
    for e in cand:
        ytr = np.array([e in s for s in Etr], int); yte = np.array([e in s for s in Ete], int)
        if yte.sum() < 5 or yte.sum() == len(yte):
            continue
        clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xa, ytr)
        res[e] = round(float(roc_auc_score(yte, clf.predict_proba(Xb)[:, 1])), 4)
    return {"mean_auc": round(float(np.mean(list(res.values()))), 4) if res else None, "per_element": res}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(NAME)); ap.add_argument("--out", required=True)
    a = ap.parse_args(); nm = NAME[a.dataset]; cache = f"{C}/{nm}_clip_tokens_s1_s2cap"
    ids = json.load(open(os.path.join(cache, "image_ids.json")))
    opt = sorted(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    val = sorted(set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy"))) - set(opt))
    caps = {}
    for line in open(os.path.join(cache, "captions_s2v3.jsonl")):
        r = json.loads(line); caps[str(r["image_id"])] = r.get("codebook_texts") or {}
    T = lambda rows, ax: [((caps.get(str(ids[r])) or {}).get(ax, "") or "") for r in rows]
    act_v, act_t = T(val, AX[2]), T(opt, AX[2]); prim_v, prim_t = T(val, AX[0]), T(opt, AX[0])
    sec_v, scn_v = T(val, AX[1]), T(val, AX[3])
    Ev, Et = [verb_el(s) for s in act_v], [verb_el(s) for s in act_t]
    out = {"dataset": a.dataset, "n_val": len(val), "n_train": len(opt)}
    # (1) form
    words = lambda s: re.findall(r"[a-z]+", s.lower())
    out["form"] = {"median_words": float(np.median([len(words(s)) for s in act_v])),
                   "rows_with_verb_element": round(float(np.mean([bool(e) for e in Ev])), 4),
                   "rows_with_relation_preposition": round(float(np.mean([bool(set(words(s)) & PREP) for s in act_v])), 4),
                   "top_phrases": collections.Counter(s.strip().lower() for s in act_v).most_common(12),
                   "top_first_words": collections.Counter((words(s) or ["<none>"])[0] for s in act_v).most_common(12)}
    # (2) verb elements and max_df
    cnt = collections.Counter(e for s in Ev for e in s); N = len(val)
    kept = {w for w, c in cnt.items() if c / N <= 0.20}
    out["elements"] = {"top": [(w, c, round(c / N, 3)) for w, c in cnt.most_common(15)], "distinct": len(cnt),
                       "dropped_by_max_df": sorted(w for w in cnt if w not in kept),
                       "rows_static_element": round(float(np.mean([bool(e & STATIC) for e in Ev])), 4),
                       "rows_only_static_elements": round(float(np.mean([bool(e) and e <= STATIC for e in Ev])), 4),
                       "rows_no_pair_element_after_max_df": round(float(np.mean([not (e & kept) for e in Ev])), 4)}
    # (3) A3 pairs
    Pv = [noun_el(s) for s in prim_v]; cntp = collections.Counter(e for s in Pv for e in s); keptp = {w for w, c in cntp.items() if c / N <= 0.20}
    hp = [head_noun(s) for s in prim_v]
    na = nb = nc = 0
    for i in range(N):
        ai = Ev[i] & kept
        if not ai:
            continue
        for j in range(i + 1, N):
            if ai & Ev[j]:
                na += 1; nb += bool(Pv[i] & Pv[j] & keptp); nc += bool(hp[i] is not None and hp[i] == hp[j])
    out["pairs"] = {"activity_pairs": na, "share_also_sharing_primary_element": round(nb / max(na, 1), 4),
                    "share_same_primary_head": round(nc / max(na, 1), 4)}
    # (4) redundancy with the primary object
    top_el = lambda E: [sorted(e, key=lambda w: -cnt.get(w, 0))[0] if e else "<none>" for e in E]
    tv = top_el(Ev); hv = [h or "<none>" for h in hp]
    out["redundancy"] = {"nmi_top_activity_element_vs_primary_head": nmi(tv, hv)}
    by_head = collections.defaultdict(collections.Counter)
    for s, e in zip(prim_t, Et):
        for w in e:
            by_head[head_noun(s) or "<none>"][w] += 1
    overall = collections.Counter(w for e in Et for w in e).most_common(1)[0][0]
    hit_h = [bool(e) and (by_head[h].most_common(1)[0][0] if by_head[h] else overall) in e for h, e in zip(hv, Ev)]
    hit_o = [bool(e) and overall in e for e in Ev]
    out["redundancy"].update({"hit_by_primary_head": round(float(np.mean(hit_h)), 4), "hit_by_overall_top": round(float(np.mean(hit_o)), 4),
                              "overall_top_element": overall})
    # (5) object mentions
    def mentions(phr, other):
        h = head_noun(other)
        return h is not None and h in set(words(phr))
    out["mentions"] = {"primary_head_in_activity": round(float(np.mean([mentions(x, p) for x, p in zip(act_v, prim_v)])), 4),
                       "secondary_head_in_activity": round(float(np.mean([mentions(x, p) for x, p in zip(act_v, sec_v)])), 4),
                       "scene_head_in_activity": round(float(np.mean([mentions(x, p) for x, p in zip(act_v, scn_v)])), 4)}
    # (6) self-consistency on the pilot images
    pf = os.path.join(PILOT, f"{nm}_s2v3_pilot_samp1.shard0of1.jsonl")
    if os.path.exists(pf):
        samp = {json.loads(l)["image_id"]: json.loads(l)["codebook_texts"] for l in open(pf)}
        jac = lambda x, y: len(x & y) / len(x | y) if (x | y) else 1.0
        sc = {}
        for ax, rule in ((AX[2], verb_el), (AX[0], noun_el), (AX[3], noun_el), (AX[1], noun_el)):
            g = [rule((caps.get(i) or {}).get(ax, "")) for i in samp]; s_ = [rule(samp[i].get(ax, "")) for i in samp]
            sc[ax] = round(float(np.mean([jac(x, y) for x, y in zip(g, s_)])), 4)
        sc["activity_exact_phrase"] = round(float(np.mean([((caps.get(i) or {}).get(AX[2], "") or "").strip().lower() == (samp[i].get(AX[2], "") or "").strip().lower() for i in samp])), 4)
        out["self_consistency_pilot500"] = sc
    # (7) image predictability
    vg = np.load(os.path.join(cache, "visual_global.f16.npy"), mmap_mode="r")
    Xt, Xv = np.asarray(vg[opt], np.float32), np.asarray(vg[val], np.float32)
    out["probe_auc"] = {"activity": auc_probe(Xt, Et, Xv, Ev),
                        "primary": auc_probe(Xt, [noun_el(s) for s in prim_t], Xv, Pv),
                        "scene": auc_probe(Xt, [noun_el(s) for s in T(opt, AX[3])], Xv, [noun_el(s) for s in scn_v])}
    # (8) caption-space position
    tp = np.load(os.path.join(cache, "text_part.f16.npy"), mmap_mode="r")
    X = np.stack([np.asarray(tp[r][1:5], np.float32) for r in val]); X /= np.linalg.norm(X, axis=-1, keepdims=True).clip(1e-6)
    cos = lambda i, j: round(float((X[:, i] * X[:, j]).sum(-1).mean()), 4)
    out["caption_cosine"] = {"activity~primary": cos(2, 0), "activity~secondary": cos(2, 1), "activity~scene": cos(2, 3),
                             "primary~scene": cos(0, 3), "primary~secondary": cos(0, 1)}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("probe_auc",)}, default=str)[:3000])
    print("probe AUC:", {k: v["mean_auc"] for k, v in out["probe_auc"].items()})


if __name__ == "__main__":
    main()
