"""Stage AX7B: gates G1-G6 (stageV6/PREREGISTRATION.md addendum S, field mapping of PREREGISTRATION_AX7B.md) and the reported
readings for the v7b caption pilot, v7b vs v7 vs v6 on the same 500 opt_train rows per dataset. CPU only.

Reused unchanged (imported, never edited): stageV6/pilot_v6_eval.py (el_noun, el_state, pose_only, the addendum-O helpers el_list,
cv_auc, load_jsonl), stageS2/pilot_diagnostics.stats (image excess) and stageS2/validate_pilot.distinct (within-image cosine, axis
identification), stageAX7/ax7_analyse.py (unknown-phrase status, COCO human-caption readings). Per-slot whitening = the model's
formula (model_siglip2._whiten_slots): (x_m - mu_m) @ W_m, W_m = U_m diag((S_m + 1e-5)^-0.25) U_m^T on the cache's unnormalised
text features (text_whiten_*_perSlot_optTrain.npz; gamma 0.25 = the default used by every v6 cell), then L2 normalisation.
Element rules (as addendum S): main / setting = a3_v2_s2 noun elements; activity = a3_v2.content() minus colour and -ly words;
partner = its head noun (el_list, one item); G3 = noun elements on every field. Gate bars (AX7B): G4 partner Jaccard >= NUS .788,
Flickr .810, COCO .846; G5 partner AUC >= NUS .769, Flickr .767, COCO .795.
Usage: PYTHONDONTWRITEBYTECODE=1 python ax7b_analyse.py [--dry]
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(TD, "stageV6"))
import pilot_v6_eval as P  # noqa: E402  (adds stageS2 / stageS0 / stagePD diag5-6 / TD to sys.path)
from pilot_slot2_eval import el_list, cv_auc  # noqa: E402
from validate_pilot import distinct, head_noun  # noqa: E402
from pilot_diagnostics import stats  # noqa: E402
import ax7_analyse as A7  # noqa: E402
import ax_fieldstats as F  # noqa: E402  (stageAX, on sys.path via ax7_analyse)

DSL = {"mscoco": "coco", "nuswide": "nus", "flickr25k": "flickr"}
V7 = A7.V7
V6 = A7.V6
SHORT = A7.SHORT7
LEN = {"C_main_entity": (1, 6), "C_partner": (2, 6), "C_activity_state": (1, 4), "C_setting": (2, 6)}
G4_BAR = {"nus": .788, "flickr": .810, "coco": .846}
G5_BAR = {"nus": .769, "flickr": .767, "coco": .795}
PROMPT_SHA = "a8802f072522ea75e27aa7ec80e9f83426d0b113da101551016fc9b41c0ccf48"
S1 = "/home/yschoi/gdna_cache_dense/{}_clip_tokens_s1"
LINK = re.compile(r"^\s*(next to|in front of|on top of|close to|on the side of|out of|in the middle of)\s+", re.I)
HELPERS = ["stageV6/pilot_v6_eval.py", "stagePD/diag6/pilot_slot2_eval.py", "stageS2/validate_pilot.py",
           "stageS2/pilot_diagnostics.py", "stageS2/a3_v2_s2.py", "a3_v2.py", "stageAX7/ax7_analyse.py",
           "stageAX/ax_lex.py", "stageAX/ax_fieldstats.py"]


def r4(x):
    return None if x is None else round(float(x), 4)


def el_for(field):
    return {"C_main_entity": P.el_noun, "C_partner": el_list, "C_activity_state": P.el_state, "C_setting": P.el_noun}[field]


def el_partner_linkstripped(s):
    """DIAGNOSTIC ONLY (not the fixed rule): head noun after removing a leading multi-word link ('next to', 'in front of' ...)."""
    return el_list(LINK.sub("", str(s)))


def is_bad(t):
    t = str(t)
    return A7.is_empty(t) or bool(re.search(r"<[^>]*>", t))


# ------------------------------------------------------------------ gates (v7b)
def gates(ds, recs_g, recs_s, img, X):
    g = {r["image_id"]: r for r in recs_g}; s = {r["image_id"]: r for r in recs_s}
    tg = {f: [str(g[i]["codebook_texts"].get(f, "")) for i in img] for f in V7}
    ts = {f: [str(s[i]["codebook_texts"].get(f, "")) for i in img] for f in V7}
    n = len(img)
    out = {"G1": {}, "G2": {}, "G3": {}}
    any_prob = sum(bool(g[i].get("_problems")) or any(is_bad(g[i]["codebook_texts"].get(f, "")) for f in V7) for i in img) / n
    any_prob_s = sum(bool(s[i].get("_problems")) or any(is_bad(s[i]["codebook_texts"].get(f, "")) for f in V7) for i in img) / n
    for f in V7:
        lens = [len(t.split()) for t in tg[f]]; lo, hi = LEN[f]; med = float(np.median(lens))
        out["G1"][SHORT[f]] = {"rows_any_problem": r4(any_prob), "median_words": med, "range": [lo, hi],
                               "share_outside_range": r4(np.mean([not (lo <= x <= hi) for x in lens])),
                               "pass": any_prob <= .01 and lo <= med <= hi}
        ph = collections.Counter(t.strip().lower() for t in tg[f]); E = [el_for(f)(t) for t in tg[f]]
        ec = collections.Counter(x for S_ in E for x in S_)
        unk = {k: r4(sum(A7.unk_status(f, t) == k for t in tg[f]) / n) for k in ("exact", "deviation")}
        out["G2"][SHORT[f]] = {"top_phrase": ph.most_common(1)[0], "top_phrase_share": r4(ph.most_common(1)[0][1] / n),
                               "distinct_elements": len(ec), "top_elements": ec.most_common(6),
                               "unknown_phrase_share": unk, "pass": ph.most_common(1)[0][1] / n <= .30 and len(ec) >= 20}
    out["G1_sampled_run_rows_any_problem(info)"] = r4(any_prob_s)
    NE = {f: [P.el_noun(t) for t in tg[f]] for f in V7}
    for a in range(4):
        for b in range(a + 1, 4):
            fa, fb = V7[a], V7[b]
            sh = [bool(p & q) for p, q in zip(NE[fa], NE[fb])]
            shared = collections.Counter(w for p, q in zip(NE[fa], NE[fb]) for w in (p & q))
            ex = [(tg[fa][k], tg[fb][k]) for k in range(n) if sh[k]][:4]
            # diagnostic: same pair, rows where neither field is an unknown phrase
            keep = [not (A7.unk_status(fa, tg[fa][k]) or A7.unk_status(fb, tg[fb][k])) for k in range(n)]
            shk = [x for x, kk in zip(sh, keep) if kk]
            out["G3"][f"{SHORT[fa]}~{SHORT[fb]}"] = {"noun_shared_share": r4(np.mean(sh)), "top_shared": shared.most_common(5),
                                                     "examples": ex, "pass": float(np.mean(sh)) <= .10,
                                                     "diag_excl_unknown_rows": {"n": len(shk), "share": r4(np.mean(shk)) if shk else None}}
    Eg = [el_list(t) for t in tg["C_partner"]]; Es = [el_list(t) for t in ts["C_partner"]]
    jac = float(np.mean([len(x & y) / len(x | y) if (x | y) else 1.0 for x, y in zip(Eg, Es)]))
    auc = cv_auc(X, Eg)
    out["G4"] = {"partner_jaccard": r4(jac), "bar": G4_BAR[ds], "exact_phrase_agreement": r4(np.mean(
        [a.strip().lower() == b.strip().lower() for a, b in zip(tg["C_partner"], ts["C_partner"])])), "pass": jac >= G4_BAR[ds]}
    out["G5"] = {"partner_auc": auc["mean_auc"], "n_elements": auc["n_elements"], "bar": G5_BAR[ds],
                 "per_element": auc["per_element"], "pass": (auc["mean_auc"] or 0) >= G5_BAR[ds]}
    po = float(np.mean([P.pose_only(t) for t in tg["C_activity_state"]]))
    out["G6"] = {"pose_only_share": r4(po), "pass": po <= .50}
    # diagnostic: partner element with the multi-word link stripped (rule artifact check; NOT a gate)
    Dg = [el_partner_linkstripped(t) for t in tg["C_partner"]]; Ds = [el_partner_linkstripped(t) for t in ts["C_partner"]]
    dauc = cv_auc(X, Dg)
    out["diag_partner_linkstripped"] = {
        "rows_with_multiword_link": r4(np.mean([bool(LINK.match(t)) for t in tg["C_partner"]])),
        "head_noun_is_next": r4(np.mean([E_ == {"next"} for E_ in Eg])),
        "jaccard": r4(np.mean([len(x & y) / len(x | y) if (x | y) else 1.0 for x, y in zip(Dg, Ds)])),
        "auc": dauc["mean_auc"], "n_elements": dauc["n_elements"]}
    keep = [not (A7.unk_status("C_partner", x) or A7.unk_status("C_partner", y)) for x, y in zip(tg["C_partner"], ts["C_partner"])]
    jk = [len(x & y) / len(x | y) if (x | y) else 1.0 for x, y, k in zip(Eg, Es, keep) if k]
    out["diag_G4_rows_without_unknown_in_either_run"] = {"n": len(jk), "partner_jaccard": r4(np.mean(jk)) if jk else None}
    gp = {k: (v["pass"] if "pass" in v else all(x["pass"] for x in v.values())) for k, v in out.items() if k in
          ("G1", "G2", "G3", "G4", "G5", "G6")}
    out["gate_pass"] = gp; out["all_pass"] = all(gp.values())
    return out


def context_g236(fields, keys, rule_override=None):
    """G2 / G3 / G6 statistics for v6 or v7 on the same rows (context only, not gates)."""
    n = len(fields); res = {"G2_top_phrase_share": {}, "G3_noun_shared": {}}
    for k in keys:
        ph = collections.Counter(str(x[k]).strip().lower() for x in fields)
        res["G2_top_phrase_share"][k.replace("C_", "")] = r4(ph.most_common(1)[0][1] / n)
    NE = {k: [P.el_noun(str(x[k])) for x in fields] for k in keys}
    for a in range(4):
        for b in range(a + 1, 4):
            res["G3_noun_shared"][f"{keys[a].replace('C_', '')}~{keys[b].replace('C_', '')}"] = r4(np.mean(
                [bool(p & q) for p, q in zip(NE[keys[a]], NE[keys[b]])]))
    res["G6_pose_only"] = r4(np.mean([P.pose_only(str(x[keys[2]])) for x in fields]))
    return res


# ------------------------------------------------------------------ similarity readings
def encoder_raw():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    m = CLIPModel.from_pretrained(A7.CLIP_ID).eval(); tok = CLIPTokenizer.from_pretrained(A7.CLIP_ID)

    def enc(texts):
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                x = tok(texts[i:i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt")
                f = m.get_text_features(**x); f = getattr(f, "pooler_output", f)
                outs.append(f.float().numpy())
        return np.concatenate(outs).astype(np.float64)
    return enc


def unit(T):
    return T / np.linalg.norm(T, axis=-1, keepdims=True)


def masked_stats(T, M, rng):
    """pilot_diagnostics.stats with a defined-mask M [n,4]; identical to stats() when M is all True (asserted by the caller)."""
    n = len(T); pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    within = float(np.mean([(T[M[:, i] & M[:, j], i] * T[M[:, i] & M[:, j], j]).sum(-1).mean() for i, j in pairs]))
    a = rng.integers(0, n, 20000); b = rng.integers(0, n, 20000); k = a != b; a, b = a[k], b[k]
    cx = []
    for i, j in pairs:
        kk = M[a, i] & M[b, j]
        cx.append((T[a[kk], i] * T[b[kk], j]).sum(-1).mean())
    cross_x = float(np.mean(cx))
    cs = []
    for m in range(4):
        kk = M[a, m] & M[b, m]
        cs.append((T[a[kk], m] * T[b[kk], m]).sum(-1).mean())
    return {"within_image_cross_axis": round(within, 4), "cross_image_cross_axis": round(cross_x, 4),
            "cross_image_same_axis": round(float(np.mean(cs)), 4), "image_excess": round(within - cross_x, 4)}


def masked_axis_id(T, M):
    """validate_pilot.distinct axis identification with a defined-mask (half split; centroids from defined even rows)."""
    n = len(T); tr = np.arange(n) % 2 == 0
    cent = np.stack([T[tr & M[:, m], m].mean(0) for m in range(4)]); cent /= np.linalg.norm(cent, axis=-1, keepdims=True)
    pred = np.argmax(T[~tr] @ cent.T, axis=-1); ok = (pred == np.arange(4)[None, :]); Mt = M[~tr]
    return round(float(ok[Mt].mean()), 4)


def sim_block(Traw, M, Wst):
    """Raw and per-slot-whitened readings. Traw [n,4,D] unnormalised; M [n,4] defined; Wst (mu [5,D], W [5,D,D])."""
    mu, W = Wst
    Tw = np.stack([(Traw[:, m] - mu[m + 1]) @ W[m + 1] for m in range(4)], 1)
    out = {}
    for name, T in (("raw", unit(Traw)), ("whitened", unit(Tw))):
        st = masked_stats(T, M, np.random.default_rng(1234))
        if M.all():
            ref = stats(T, np.random.default_rng(1234)); w_, aid = distinct(T)
            assert ref == st, (ref, st); assert abs(w_ - st["within_image_cross_axis"]) < 1e-4
            assert abs(aid - masked_axis_id(T, M)) < 1e-9
        out[name] = {**st, "axis_id": masked_axis_id(T, M)}
    return out


def whitening(ds):
    root = A7.AC.CACHE[ds][0]
    fn = [f for f in os.listdir(root) if "perSlot" in f and f.endswith(".npz")]
    assert len(fn) == 1, fn
    b = np.load(os.path.join(root, fn[0])); meta = json.load(open(os.path.join(root, fn[0] + ".meta.json")))
    assert meta["leakage_free_fit"] and meta["per_slot"]
    mu = b["mu"].astype(np.float64); U = b["U"].astype(np.float64); S = b["S"].astype(np.float64)
    W = np.stack([U[m] @ np.diag((S[m] + 1e-5) ** (-0.25)) @ U[m].T for m in range(mu.shape[0])])
    return (mu, W), fn[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    outj = os.path.join(HERE, "out", "AX7B_RESULTS.json"); outm = os.path.join(HERE, "out", "AX7B_RESULTS.md")
    if not a.dry:
        for p in (outj, outm):
            if os.path.exists(p):
                raise SystemExit(f"REFUSE: {p} exists")
    enc = encoder_raw()
    res = {"helpers_sha256": {h: hashlib.sha256(open(os.path.join(TD, h), "rb").read()).hexdigest()[:16] for h in HELPERS}}
    for dsl, ds in DSL.items():
        d7b = os.path.join(HERE, "out", "pilot_v7b")
        g = A7.load_jsonl(os.path.join(d7b, f"{dsl}_axes_v7b_pilot.shard0of1.jsonl"))
        s = A7.load_jsonl(os.path.join(d7b, f"{dsl}_axes_v7b_pilot_samp1.shard0of1.jsonl"))
        v7 = A7.load_jsonl(os.path.join(HERE, "out", "pilot", f"{dsl}_axes_v7_pilot.shard0of1.jsonl"))
        img = sorted(r["image_id"] for r in g)
        assert len(img) == 500 and set(img) == {r["image_id"] for r in s} == {r["image_id"] for r in v7}, "row sets differ"
        assert {r["prompt_sha256"] for r in g + s} == {PROMPT_SHA}
        recs = sorted(g, key=lambda r: r["image_id"])
        rows, rowinfo = A7.pilot_rows_check(ds, recs)
        root, fn = A7.AC.CACHE[ds]
        v6m = {}
        with open(os.path.join(root, fn)) as f:
            for line in f:
                d = json.loads(line); v6m[d["image_id"]] = d["codebook_texts"]
        gm = {r["image_id"]: r for r in g}; v7m = {r["image_id"]: r for r in v7}
        f7b = [{k: str(gm[i]["codebook_texts"].get(k, "")) for k in V7} for i in img]
        f7 = [{k: str(v7m[i]["codebook_texts"].get(k, "")) for k in V7} for i in img]
        f6 = [v6m[i] for i in img]
        # visual_global (plain) for G5, S1 cache row mapping as pilot_v6_eval
        s1 = S1.format(dsl); ids = json.load(open(os.path.join(s1, "image_ids.json"))); rowmap = {str(x): k for k, x in enumerate(ids)}
        vg = np.load(os.path.join(s1, "visual_global.f16.npy"), mmap_mode="r")
        X = np.asarray(vg[[rowmap[i] for i in img]], dtype=np.float32)
        r = {"rows": rowinfo, "gates_v7b": gates(ds, g, s, img, X)}
        # context (not gates): G2 / G3 / G6 statistics of v6 and v7 on the same rows
        r["context_v6"] = context_g236(f6, V6[ds]); r["context_v7"] = context_g236(f7, V7)
        # similarity readings
        Wst, wfile = whitening(ds)
        T6 = enc([x[k] for x in f6 for k in V6[ds]]).reshape(500, 4, -1)
        T7 = enc([x[k] for x in f7 for k in V7]).reshape(500, 4, -1)
        T7b = enc([x[k] for x in f7b for k in V7]).reshape(500, 4, -1)
        tp = np.load(os.path.join(root, "text_part.f16.npy"), mmap_mode="r")
        cache6 = np.asarray(tp[rows, 1:5], dtype=np.float64)
        full = np.ones((500, 4), bool)
        M7 = np.array([[not A7.is_empty(x[k]) for k in V7] for x in f7]); filled7 = M7.all(1)
        M7b = np.array([[not A7.is_empty(x[k]) for k in V7] for x in f7b])
        sim = {"whitening_file": wfile, "encoder_check_v6_vs_cache_text_part(unnormalised)": {
            "max_abs_diff": r4(np.abs(T6 - cache6).max()), "mean_cos": r4((unit(T6) * unit(cache6)).sum(-1).mean())},
            "all_500_rows": {"v6": sim_block(T6, full, Wst), "v7b": sim_block(T7b, M7b, Wst),
                             "v7_post_hoc_empty_as_missing": sim_block(T7, M7, Wst)},
            f"v7_filled_rows(n={int(filled7.sum())})": {"v6": sim_block(T6[filled7], full[filled7], Wst),
                                                         "v7b": sim_block(T7b[filled7], M7b[filled7], Wst),
                                                         "v7_post_hoc": sim_block(T7[filled7], full[filled7], Wst)}}
        r["similarity"] = sim
        # unknown shares, plain backdrop, top-10 genericness
        def unk_tab(fields):
            return {SHORT[f]: {"exact": r4(np.mean([A7.unk_status(f, x[f]) == "exact" for x in fields])),
                               "deviation": r4(np.mean([A7.unk_status(f, x[f]) == "deviation" for x in fields])),
                               "empty": r4(np.mean([A7.is_empty(x[f]) for x in fields])),
                               "deviations": collections.Counter(A7.nrm(x[f]) for x in fields
                                                                 if A7.unk_status(f, x[f]) == "deviation").most_common(4)}
                    for f in V7}
        pb = lambda texts: r4(np.mean([A7.nrm(t) == "plain backdrop" for t in texts]))
        gen = {}
        for f7f, f6f in zip(V7, V6[ds]):
            gen[SHORT[f7f]] = {"v7b_top10": F.genericness([x[f7f] for x in f7b])["top10_share"],
                               "v7_top10": F.genericness([x[f7f] if x[f7f].strip() else "<empty>" for x in f7])["top10_share"],
                               "v6_top10": F.genericness([x[f6f] for x in f6])["top10_share"],
                               "v7b_top3": [(k, s_) for k, _, s_ in F.genericness([x[f7f] for x in f7b], top=3)["top"]]}
        r["unknown"] = {"v7b": unk_tab(f7b), "v7": unk_tab(f7)}
        r["plain_backdrop"] = {"v7b": pb([x["C_setting"] for x in f7b]), "v7": pb([x["C_setting"] for x in f7]),
                               "v6": pb([x[V6[ds][3]] for x in f6])}
        r["top10_genericness"] = gen
        if ds == "coco":
            r["coco_human_v7b_vs_v6"] = A7.reading5_coco(recs, f7b, f6)
            r["coco_human_v7_vs_v6(post hoc, as AX7)"] = A7.reading5_coco(recs, f7, f6)
        res[dsl] = r
    md = to_md(res)
    if a.dry:
        print(md); return
    with open(outj, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    with open(outm, "w") as f:
        f.write(md)
    print(md)


def to_md(res):
    md = ["# AX7B — v7b caption pilot: gates G1-G6 (addendum S rules, AX7B mapping) and readings, v7b vs v7 vs v6 on the same 500 "
          "opt_train rows per dataset\n",
          "Wording: support / mention values are proxies, not error rates; cosine and excess differences are descriptive; no cause is "
          "attributed without a controlled comparison. v7 readings are post hoc (labelled). Helper sha256 (first 16): "
          f"{res['helpers_sha256']}\n"]
    for ds, r in res.items():
        if ds == "helpers_sha256":
            continue
        G = r["gates_v7b"]
        md += [f"## {ds}", f"rows: {r['rows']}", "",
               f"**Gates (v7b)**: {G['gate_pass']} -> all pass: **{G['all_pass']}**",
               "- G1 " + "; ".join(f"{k}: problem {v['rows_any_problem']}, median {v['median_words']} in {v['range']}"
                                   for k, v in G["G1"].items()) + f" (sampled run problems {G['G1_sampled_run_rows_any_problem(info)']})",
               "- G2 " + "; ".join(f"{k}: top {v['top_phrase'][0]!r} {v['top_phrase_share']}, distinct {v['distinct_elements']}, "
                                   f"unknown {v['unknown_phrase_share']}" for k, v in G["G2"].items()),
               "- G3 " + "; ".join(f"{k} {v['noun_shared_share']}{'' if v['pass'] else ' FAIL'} {v['top_shared'][:2]}"
                                   for k, v in G["G3"].items()),
               "  - G3 diagnostic, rows without unknown phrases: " + "; ".join(
                   f"{k} {v['diag_excl_unknown_rows']['share']}" for k, v in G["G3"].items()),
               f"- G4 partner Jaccard {G['G4']['partner_jaccard']} vs bar {G['G4']['bar']} (exact phrase agreement "
               f"{G['G4']['exact_phrase_agreement']}); diagnostic, rows without the unknown phrase in either run: "
               f"{G['diag_G4_rows_without_unknown_in_either_run']}",
               f"- G5 partner AUC {G['G5']['partner_auc']} ({G['G5']['n_elements']} elements) vs bar {G['G5']['bar']}; "
               f"elements {list(G['G5']['per_element'].items())[:8]}",
               f"- G6 pose-only {G['G6']['pose_only_share']}",
               f"- diagnostic (not the fixed rule): partner head noun after stripping a multi-word link: {G['diag_partner_linkstripped']}",
               f"- context (same rows, not gates): v6 {r['context_v6']}", f"- context: v7 {r['context_v7']}", ""]
        sim = r["similarity"]
        md += [f"**Similarity** (CLIP ViT-B/16 text; whitened = per-slot v6 cache whitening {sim['whitening_file']}, gamma .25; encoder "
               f"check {sim['encoder_check_v6_vs_cache_text_part(unnormalised)']})",
               "| row set | version | raw within | raw excess | raw axis-id | whitened within | whitened excess | whitened axis-id |",
               "|---|---|---|---|---|---|---|---|"]
        for rs, blk in sim.items():
            if not isinstance(blk, dict) or rs.startswith("encoder") or rs == "whitening_file":
                continue
            for v, x in blk.items():
                md.append(f"| {rs} | {v} | {x['raw']['within_image_cross_axis']} | {x['raw']['image_excess']} | {x['raw']['axis_id']} | "
                          f"{x['whitened']['within_image_cross_axis']} | {x['whitened']['image_excess']} | {x['whitened']['axis_id']} |")
        md += ["", f"unknown (v7b): {r['unknown']['v7b']}", f"unknown (v7): {r['unknown']['v7']}",
               f"plain backdrop: {r['plain_backdrop']}", f"top-10 genericness: {r['top10_genericness']}"]
        if "coco_human_v7b_vs_v6" in r:
            for name in ("coco_human_v7b_vs_v6", "coco_human_v7_vs_v6(post hoc, as AX7)"):
                h = r[name]
                md += ["", f"### {name} (human captions of the same opt_train images, first five)"]
                for f, x in h["support(mention proxy, not an error rate)"].items():
                    md.append(f"- mention proxy {f}: new >=1 {x['v7']['in_ge1_human']} / >=2 {x['v7']['in_ge2_human']} "
                              f"(skipped unknown/empty {x['v7']['rows_excluded_unknown_or_empty']}); v6 >=1 {x['v6']['in_ge1_human']} "
                              f"/ >=2 {x['v6']['in_ge2_human']}")
                m = h["main_entity_vs_human"]; p = h["partner_vs_human_second"]
                md.append(f"- main: object class detected {m['v7']['has_object_class']} -> = consensus first "
                          f"{m['v7']['class==human_consensus_first']}; v6 primary detected {m['v6_primary']['has_object_class']} -> "
                          f"{m['v6_primary']['class==human_consensus_first']}")
                md.append(f"- partner: object class detected {p['v7']['has_object_class']} -> = human second (both exist) "
                          f"{p['v7']['class==human_consensus_second(when both exist)']}, named by >=1 human "
                          f"{p['v7']['class_named_by_ge1_human']}; v6 other detected {p['v6_other']['has_object_class']} -> "
                          f"{p['v6_other']['class==human_consensus_second(when both exist)']}, >=1 human "
                          f"{p['v6_other']['class_named_by_ge1_human']}; human second exists {h['human_consensus_second_exists']}")
                md.append(f"- main appearance: {h['appearance_words_in_main_entity']}")
                md.append(f"- setting object noun (noun count): {h['setting_with_object_noun(noun count, see note)']}; "
                          f"posture: {h['posture_in_activity']}")
        md.append("")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    main()
