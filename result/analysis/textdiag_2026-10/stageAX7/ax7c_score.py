"""Stage AX7C scorer — v7c caption pilot, MS-COCO. Implements stageAX7/PREREGISTRATION_AX7C.md (sha256 00809034...) exactly; written
before any v7c output exists. CPU only.

Runs (stageAX7/out/pilot_v7c/): old500 greedy (mscoco_axes_v7c_pilot.shard0of1.jsonl; the v6 / v7 / v7b rows, seed 20261202) -> paired
descriptive readings v6 / v7b / v7c (exploratory); fresh500 greedy + sampled seed 1 (..._pilot_fresh500[_samp1].shard0of1.jsonl; rows =
stageAX7/fresh500_coco_rows.json, sha256 3caad7bf...) -> the pre-registered screening verdict.

v7c-specific rules (fixed in the prereg):
- Partner element: strip the leading link phrase (LINK_MULTI first, then one single-word link / -ing verb, optionally followed by one
  preposition), then the head noun of the remaining noun phrase with the addendum-S rule for one-object fields (pilot_slot2_eval.el_list =
  validate_pilot.head_noun, fallback last content word). The unknown phrase "no other object clearly visible" (and unknown-like deviations,
  ax7_analyse.unk_status) is a separate state counted as coverage, never an element.
- G1 problems <= .01 (empty / none / kept "<...>" placeholder / generator _problems); median words in range (main 1-6, partner 2-6,
  activity 1-4, setting 2-6).
- G2 top-phrase share <= .30 (unknown phrases included) and >= 20 distinct elements, every field (main / setting = a3_v2_s2 noun elements;
  activity = a3_v2.content() minus colour and -ly words; partner = the rule above).
- G3 share of images on which two fields share a noun element <= .10, all 6 pairs (a3_v2_s2 noun rule on main / activity / setting; partner via
  the rule above). A lexical proxy.
- G4 (i) partner noun stability = element Jaccard over rows where both greedy and sampled give a partner noun (denominator stated), provisional
  screening bar .846 (historical reference line, not the same measurement as the old G4); (ii) unknown-state agreement over all rows (reported).
- G5 rows with a partner noun; elements with >= 20 positive AND >= 20 negative rows; 5-fold CV AUC from cached visual_global (plain) with the
  addendum-S cv_auc (its default cap of 15 elements kept and reported); < 5 such elements -> "not evaluable" (not pass). Provisional bar .795.
- G6 pose-only share of the activity field <= .50 (addendum-S pose_only).
Reported (no gate): partner unknown share; COCO human-caption readings (ax7_analyse.reading5_coco: partner class detection with conditional
denominators, main colour / clothing-hair, setting with an object noun, human-reading posture-only — separate from G6); image excess raw and with
the reused v6 per-slot whitening (sensitivity; ax7b_analyse.sim_block); top-10 genericness. Passing = a pilot quality condition only.
Usage: PYTHONDONTWRITEBYTECODE=1 python ax7c_score.py            (real run; refuses to overwrite out/AX7C_RESULTS.*)
       ... --dry --old500 F --fresh F --fresh_samp F --fresh_rows J   (code-path test on stand-in files; prints, writes nothing)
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
import ax7b_analyse as B  # noqa: E402  (imports pilot_v6_eval / addendum-O helpers / stageS2 / ax7_analyse unchanged)
from ax7b_analyse import P, A7, F, el_list, cv_auc  # noqa: E402

V7 = A7.V7
SHORT = A7.SHORT7
V6C = A7.V6["coco"]
PREREG_SHA = "008090347fb270882459804f0703ee31e29e9a61098c466986c09560fefd5399"
ROWS_SHA = "3caad7bf3de8cd0cb7522cad871dcf53d874d043bdb62c740b964f4c0f1744f8"
PROMPT_SHA_PREFIX = "cdf57b76"
G4_BAR, G5_BAR = .846, .795
LEN = {"C_main_entity": (1, 6), "C_partner": (2, 6), "C_activity_state": (1, 4), "C_setting": (2, 6)}
D7C = os.path.join(HERE, "out", "pilot_v7c")
DEF = {"old500": os.path.join(D7C, "mscoco_axes_v7c_pilot.shard0of1.jsonl"),
       "fresh": os.path.join(D7C, "mscoco_axes_v7c_pilot_fresh500.shard0of1.jsonl"),
       "fresh_samp": os.path.join(D7C, "mscoco_axes_v7c_pilot_fresh500_samp1.shard0of1.jsonl"),
       "fresh_rows": os.path.join(HERE, "fresh500_coco_rows.json"),
       "v7b": os.path.join(HERE, "out", "pilot_v7b", "mscoco_axes_v7b_pilot.shard0of1.jsonl")}
LINK_MULTI = ["next to", "in front of", "on top of", "close to", "on the side of", "in the middle of", "out of", "together with",
              "along with", "on the edge of", "at the edge of", "in the back of", "on the back of", "in the hands of",
              "sitting on", "standing on", "lying on", "leaning on", "leaning against", "sitting in", "standing in", "sitting at",
              "standing next to", "sitting next to", "playing with", "hanging from", "hanging on", "attached to", "tied to"]
LINK_ONE = set("""on with beside under underneath beneath behind near by at in over above against inside atop below along across
around toward towards onto into from among between holding riding carrying using wearing eating drinking pulling pushing towing
feeding chasing watching throwing catching hitting swinging""".split())
_MULTI_RE = re.compile(r"^(" + "|".join(re.escape(x) for x in sorted(LINK_MULTI, key=len, reverse=True)) + r")\b\s*", re.I)


def r4(x):
    return None if x is None else round(float(x), 4)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def strip_link(s):
    """Remove the leading link phrase: a LINK_MULTI phrase, else one LINK_ONE word or one -ing word, then (after a single word)
    one more LINK_ONE preposition if present ('sitting on' style pairs not in LINK_MULTI)."""
    t = re.sub(r"\s+", " ", str(s).strip().lower())
    m = _MULTI_RE.match(t)
    if m:
        return t[m.end():].strip()
    ws = t.split(" ")
    if ws and (ws[0] in LINK_ONE or (ws[0].endswith("ing") and len(ws[0]) > 4)):
        ws = ws[1:]
        if ws and ws[0] in LINK_ONE and not ws[0].endswith("ing"):
            ws = ws[1:]
    return " ".join(ws).strip()


def partner_state(s):
    """-> ('unknown' | 'noun' | 'empty' | 'no_noun', element set). unknown = exact phrase or unknown-like deviation (never an element)."""
    if A7.is_empty(s) or B.is_bad(s):
        return "empty", set()
    if A7.unk_status("C_partner", s):
        return "unknown", set()
    e = el_list(strip_link(s))
    return ("noun", e) if e else ("no_noun", set())


def field_elements(field, s):
    if field == "C_partner":
        return partner_state(s)[1]
    return {"C_main_entity": P.el_noun, "C_activity_state": P.el_state, "C_setting": P.el_noun}[field](s)


def noun_elements(field, s):            # G3: noun rule on every field, partner via the v7c rule
    return partner_state(s)[1] if field == "C_partner" else P.el_noun(s)


def load(path):
    recs = A7.load_jsonl(path)
    return {r["image_id"]: r for r in recs}


def texts(recmap, img):
    return [{k: str((recmap[i].get("codebook_texts") or {}).get(k, "")) for k in V7} for i in img]


def g1_g2_g3_g6(recmap, img):
    n = len(img); T = texts(recmap, img)
    prob = [bool(recmap[i].get("_problems")) or any(B.is_bad(x[f]) for f in V7) for i, x in zip(img, T)]
    out = {"G1": {"rows_any_problem": r4(np.mean(prob)), "fields": {}}, "G2": {}, "G3": {}}
    for f in V7:
        lens = [len(x[f].split()) for x in T]; lo, hi = LEN[f]; med = float(np.median(lens))
        out["G1"]["fields"][SHORT[f]] = {"median_words": med, "range": [lo, hi], "in_range": lo <= med <= hi,
                                         "share_outside_range": r4(np.mean([not (lo <= v <= hi) for v in lens]))}
        ph = collections.Counter(x[f].strip().lower() for x in T); E = [field_elements(f, x[f]) for x in T]
        ec = collections.Counter(e for S_ in E for e in S_)
        out["G2"][SHORT[f]] = {"top_phrase": ph.most_common(1)[0][0], "top_phrase_share": r4(ph.most_common(1)[0][1] / n),
                               "distinct_elements": len(ec), "top_elements": ec.most_common(8),
                               "pass": ph.most_common(1)[0][1] / n <= .30 and len(ec) >= 20}
    out["G1"]["pass"] = out["G1"]["rows_any_problem"] <= .01 and all(v["in_range"] for v in out["G1"]["fields"].values())
    NE = {f: [noun_elements(f, x[f]) for x in T] for f in V7}
    for a in range(4):
        for b in range(a + 1, 4):
            fa, fb = V7[a], V7[b]
            sh = [bool(p & q) for p, q in zip(NE[fa], NE[fb])]
            shared = collections.Counter(w for p, q in zip(NE[fa], NE[fb]) for w in (p & q))
            out["G3"][f"{SHORT[fa]}~{SHORT[fb]}"] = {"noun_shared_share": r4(np.mean(sh)), "top_shared": shared.most_common(5),
                                                     "examples": [(T[k][fa], T[k][fb]) for k in range(n) if sh[k]][:3],
                                                     "pass": float(np.mean(sh)) <= .10}
    po = float(np.mean([P.pose_only(x["C_activity_state"]) for x in T]))
    out["G6"] = {"pose_only_share": r4(po), "pass": po <= .50}
    st = collections.Counter(partner_state(x["C_partner"])[0] for x in T)
    out["partner_states"] = {k: r4(v / n) for k, v in st.most_common()}
    out["partner_link_words"] = collections.Counter((x["C_partner"].strip().lower().split(" ") or [""])[0] for x in T).most_common(8)
    return out


def g4(gmap, smap, img):
    G = [partner_state(gmap[i]["codebook_texts"].get("C_partner", "")) for i in img]
    S = [partner_state(smap[i]["codebook_texts"].get("C_partner", "")) for i in img]
    both = [(a[1], b[1]) for a, b in zip(G, S) if a[0] == "noun" and b[0] == "noun"]
    jac = float(np.mean([len(x & y) / len(x | y) for x, y in both])) if both else None
    agree = float(np.mean([(a[0] == "unknown") == (b[0] == "unknown") for a, b in zip(G, S)]))
    return {"i_noun_stability_jaccard": r4(jac), "i_denominator_rows_both_noun": len(both), "i_provisional_bar": G4_BAR,
            "ii_unknown_state_agreement_all_rows": r4(agree), "ii_n": len(img),
            "unknown_share_greedy": r4(np.mean([a[0] == "unknown" for a in G])), "unknown_share_sampled": r4(np.mean([b[0] == "unknown" for b in S])),
            "pass_i": (jac is not None and jac >= G4_BAR)}


def g5(gmap, img):
    s1 = B.S1.format("mscoco"); ids = json.load(open(os.path.join(s1, "image_ids.json"))); rowmap = {str(x): k for k, x in enumerate(ids)}
    vg = np.load(os.path.join(s1, "visual_global.f16.npy"), mmap_mode="r")
    st = [partner_state(gmap[i]["codebook_texts"].get("C_partner", "")) for i in img]
    keep = [k for k, s in enumerate(st) if s[0] == "noun"]
    X = np.asarray(vg[[rowmap[img[k]] for k in keep]], dtype=np.float32); E = [st[k][1] for k in keep]
    cnt = collections.Counter(e for S_ in E for e in S_)
    qual = [e for e, c in cnt.most_common() if 20 <= c <= len(E) - 20]
    res = {"rows_with_partner_noun": len(keep), "qualifying_elements": len(qual), "qualifying": qual[:20],
           "cap_15_applied": len(qual) > 15, "provisional_bar": G5_BAR}
    if len(qual) < 5:
        res.update({"mean_auc": None, "verdict": "not evaluable"})
        return res
    a = cv_auc(X, E, k=15, min_pos=20)
    assert a["n_elements"] == min(15, len(qual)), (a["n_elements"], len(qual))
    res.update({"mean_auc": a["mean_auc"], "n_elements": a["n_elements"], "per_element": a["per_element"],
                "verdict": "pass" if a["mean_auc"] >= G5_BAR else "fail"})
    return res


def genericness(fields, keys):
    return {k.replace("C_", ""): F.genericness([x[k] if x[k].strip() else "<empty>" for x in fields])["top10_share"] for k in keys}


def unknown_shares(fields):
    return {SHORT[f]: {"exact": r4(np.mean([A7.unk_status(f, x[f]) == "exact" for x in fields])),
                       "deviation": r4(np.mean([A7.unk_status(f, x[f]) == "deviation" for x in fields])),
                       "empty": r4(np.mean([A7.is_empty(x[f]) for x in fields]))} for f in V7}


def human(recs, fields_new, fields6, keep_v6):
    h = A7.reading5_coco(recs, fields_new, fields6)
    out = {"n_images": h["n_images"], "human_consensus_second_exists": h["human_consensus_second_exists"]}
    pick = lambda d, a, b: {("new" if k == a else "v6"): v for k, v in d.items() if k == a or (keep_v6 and k == b)}
    out["mention_proxy(not an error rate)"] = {f: pick(x, "v7", "v6") for f, x in h["support(mention proxy, not an error rate)"].items()}
    out["main_vs_human"] = pick(h["main_entity_vs_human"], "v7", "v6_primary")
    out["partner_class_detection_and_agreement"] = pick(h["partner_vs_human_second"], "v7", "v6_other")
    out["main_appearance"] = pick(h["appearance_words_in_main_entity"], "v7", "v6_primary")
    out["setting_with_object_noun(noun count)"] = pick(h["setting_with_object_noun(noun count, see note)"], "v7", "v6_scene")
    out["posture_human_reading(separate from G6)"] = pick(h["posture_in_activity"], "v7", "v6_action")
    return out


def similarity(enc, field_sets, Wst):
    out = {}
    for name, (fields, keys) in field_sets.items():
        T = enc([x[k] for x in fields for k in keys]).reshape(len(fields), 4, -1)
        M = np.array([[not A7.is_empty(x[k]) for k in keys] for x in fields])
        out[name] = B.sim_block(T, M, Wst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    for k in ("old500", "fresh", "fresh_samp", "fresh_rows"):
        ap.add_argument(f"--{k}", default=None)
    a = ap.parse_args()
    paths = {k: (getattr(a, k) or DEF[k]) for k in ("old500", "fresh", "fresh_samp", "fresh_rows")}
    if not a.dry and any(getattr(a, k) for k in ("old500", "fresh", "fresh_samp", "fresh_rows")):
        raise SystemExit("path overrides are for --dry only")
    outj = os.path.join(HERE, "out", "AX7C_RESULTS.json"); outm = os.path.join(HERE, "out", "AX7C_RESULTS.md")
    if not a.dry:
        for p in (outj, outm):
            if os.path.exists(p):
                raise SystemExit(f"REFUSE: {p} exists")
    prov = {"prereg_sha256": sha(os.path.join(HERE, "PREREGISTRATION_AX7C.md")), "scorer_sha256": sha(os.path.abspath(__file__)),
            "rows_file_sha256": sha(paths["fresh_rows"]), "prompt_v7c_sha256": sha(os.path.join(HERE, "prompt_v7c.txt")),
            "helpers_sha256": {h: sha(os.path.join(TD, h))[:16] for h in B.HELPERS + ["stageAX7/ax7b_analyse.py"]},
            "inputs": {k: (v, sha(v)[:16]) for k, v in paths.items() if os.path.exists(v)}, "dry_run": a.dry}
    if not a.dry:
        assert prov["prereg_sha256"] == PREREG_SHA, "prereg changed"
        assert prov["rows_file_sha256"] == ROWS_SHA, "fresh500 rows file changed"
        assert prov["prompt_v7c_sha256"].startswith(PROMPT_SHA_PREFIX), "prompt_v7c changed"
    old = load(paths["old500"]); fr = load(paths["fresh"]); frs = load(paths["fresh_samp"]); v7b = load(DEF["v7b"])
    rows_js = json.load(open(paths["fresh_rows"]))
    # ---- row checks
    img_old = sorted(old); recs_old = [old[i] for i in img_old]
    _, oldinfo = A7.pilot_rows_check("coco", recs_old)
    assert set(img_old) == set(v7b), "old500 rows != v7b rows"
    img_fr = sorted(fr)
    assert set(img_fr) == set(frs) == set(rows_js["image_ids"]) and len(img_fr) == 500, "fresh500 runs != rows file"
    root = A7.AC.CACHE["coco"][0]; ids = json.load(open(os.path.join(root, "image_ids.json")))
    ot = np.sort(np.load(os.path.join(root, "opt_train_rows.npy")))
    assert [ids[r] for r in rows_js["rows"]] == rows_js["image_ids"], "rows file ids != cache ids"
    assert set(rows_js["rows"]) <= set(ot.tolist()), "fresh500 rows outside opt_train"
    old_rows = sorted(np.random.default_rng(20261202).choice(ot, size=500, replace=False).tolist())
    rest = np.setdiff1d(ot, np.array(old_rows))
    redraw = sorted(np.random.default_rng(20261203).choice(rest, size=500, replace=False).tolist())
    frinfo = {"n_rows": 500, "disjoint_from_old500": not (set(rows_js["rows"]) & set(old_rows)),
              "rule_reproduces_rows_file": redraw == sorted(rows_js["rows"])}
    if not a.dry:
        assert frinfo["disjoint_from_old500"], "fresh500 overlaps old500"
        for rr in list(old.values()) + list(fr.values()) + list(frs.values()):
            assert rr.get("prompt_sha256", "").startswith(PROMPT_SHA_PREFIX), "a record has another prompt"
    recs_fr = sorted(fr.values(), key=lambda r: r["image_id"])
    v6m = {}
    with open(os.path.join(root, A7.AC.CACHE["coco"][1])) as f:
        for line in f:
            d = json.loads(line); v6m[d["image_id"]] = d["codebook_texts"]
    f7c_fr = texts(fr, img_fr); f7c_old = texts(old, img_old); f7b_old = texts(v7b, img_old); f6_old = [v6m[i] for i in img_old]
    f6_fr = [v6m[i] for i in img_fr]
    # ---- verdict: fresh500
    gv = g1_g2_g3_g6(fr, img_fr)
    gv["G1_sampled_run_rows_any_problem(info)"] = g1_g2_g3_g6(frs, img_fr)["G1"]["rows_any_problem"]
    gv["G4"] = g4(fr, frs, img_fr); gv["G5"] = g5(fr, img_fr)
    verdict = {"G1": "pass" if gv["G1"]["pass"] else "fail",
               "G2": "pass" if all(v["pass"] for v in gv["G2"].values()) else "fail",
               "G3": "pass" if all(v["pass"] for v in gv["G3"].values()) else "fail",
               "G4(i) provisional": "pass" if gv["G4"]["pass_i"] else "fail",
               "G5 provisional": gv["G5"]["verdict"], "G6": "pass" if gv["G6"]["pass"] else "fail"}
    verdict["all_pass"] = all(v == "pass" for v in verdict.values())
    enc = B.encoder_raw(); Wst, wfile = B.whitening("coco")
    res = {"provenance": prov, "old500_rows": oldinfo, "fresh500_rows": frinfo,
           "fresh500_verdict": verdict, "fresh500_gates": gv,
           "fresh500_readings": {"unknown_shares": unknown_shares(f7c_fr), "top10_genericness": genericness(f7c_fr, V7),
                                 "human_captions": human(recs_fr, f7c_fr, f6_fr, keep_v6=False),
                                 "similarity(whitening sensitivity: " + wfile + ")": similarity(enc, {"v7c": (f7c_fr, V7)}, Wst)},
           "old500_paired_readings(exploratory)": {
               "v7c_gate_statistics(descriptive, not the verdict)": g1_g2_g3_g6(old, img_old),
               "unknown_shares": {"v7c": unknown_shares(f7c_old), "v7b": unknown_shares(f7b_old)},
               "top10_genericness": {"v7c": genericness(f7c_old, V7), "v7b": genericness(f7b_old, V7), "v6": genericness(f6_old, V6C)},
               "human_captions": {"v7c_vs_v6": human(recs_old, f7c_old, f6_old, keep_v6=True),
                                  "v7b": human(recs_old, f7b_old, f6_old, keep_v6=False)},
               "similarity": similarity(enc, {"v6": (f6_old, V6C), "v7b": (f7b_old, V7), "v7c": (f7c_old, V7)}, Wst)}}
    md = to_md(res)
    if a.dry:
        print("DRY RUN on stand-in inputs - these numbers are NOT v7c results\n" + md)
        return
    with open(outj, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    with open(outm, "w") as f:
        f.write(md)
    print(md)


def to_md(res):
    pv = res["provenance"]; v = res["fresh500_verdict"]; g = res["fresh500_gates"]; rd = res["fresh500_readings"]
    od = res["old500_paired_readings(exploratory)"]
    md = ["# AX7C — v7c caption pilot, MS-COCO (PREREGISTRATION_AX7C.md)\n",
          f"prereg {pv['prereg_sha256'][:8]}, scorer {pv['scorer_sha256'][:8]}, rows file {pv['rows_file_sha256'][:8]}, prompt "
          f"{pv['prompt_v7c_sha256'][:8]}; dry run: {pv['dry_run']}",
          "Wording: passing = a pilot quality condition only (no retrieval / SR / collision claim); G4 / G5 bars are provisional screening bars "
          "taken from historical reference lines (not the same measurement as the old G4 / G5); G3 is a lexical proxy; mention values are "
          "proxies, not error rates; cosine / excess differences are descriptive.\n",
          f"rows: old500 {res['old500_rows']}; fresh500 {res['fresh500_rows']}", "",
          "## fresh500 — screening verdict", f"**{v}**", "",
          f"- G1: rows with a problem {g['G1']['rows_any_problem']} (sampled run {g['G1_sampled_run_rows_any_problem(info)']}); median words "
          + "; ".join(f"{k} {x['median_words']} in {x['range']}" for k, x in g["G1"]["fields"].items()),
          "- G2: " + "; ".join(f"{k} top {x['top_phrase']!r} {x['top_phrase_share']}, distinct {x['distinct_elements']}"
                               for k, x in g["G2"].items()),
          "- G3 (lexical proxy): " + "; ".join(f"{k} {x['noun_shared_share']}{'' if x['pass'] else ' FAIL'}" for k, x in g["G3"].items()),
          f"- G4 (i) noun stability {g['G4']['i_noun_stability_jaccard']} over {g['G4']['i_denominator_rows_both_noun']} rows where both runs "
          f"give a noun (provisional bar {g['G4']['i_provisional_bar']}); (ii) unknown-state agreement {g['G4']['ii_unknown_state_agreement_all_rows']} "
          f"over {g['G4']['ii_n']} rows; unknown share greedy {g['G4']['unknown_share_greedy']} / sampled {g['G4']['unknown_share_sampled']}",
          f"- G5: {g['G5']['verdict']}; mean AUC {g['G5'].get('mean_auc')} over {g['G5'].get('n_elements')} elements "
          f"({g['G5']['qualifying_elements']} qualify with >= 20 pos / >= 20 neg among {g['G5']['rows_with_partner_noun']} rows with a "
          f"partner noun; cap 15 applied: {g['G5']['cap_15_applied']}); provisional bar {g['G5']['provisional_bar']}; "
          f"per element {g['G5'].get('per_element')}",
          f"- G6: pose-only {g['G6']['pose_only_share']}",
          f"- partner states {g['partner_states']}; first words {g['partner_link_words']}", "",
          "### fresh500 readings (no gate)", f"- unknown shares: {rd['unknown_shares']}", f"- top-10 genericness: {rd['top10_genericness']}"]
    h = rd["human_captions"]
    md += [f"- human captions (first five, n {h['n_images']}; human second object exists {h['human_consensus_second_exists']}):",
           f"  - mention proxy: {h['mention_proxy(not an error rate)']}",
           f"  - main vs human: {h['main_vs_human']}", f"  - partner class detection and conditional agreement: "
           f"{h['partner_class_detection_and_agreement']}", f"  - main appearance: {h['main_appearance']}",
           f"  - setting with an object noun (noun count): {h['setting_with_object_noun(noun count)']}",
           f"  - posture, human-reading rule (separate from G6): {h['posture_human_reading(separate from G6)']}"]
    for k, x in rd.items():
        if k.startswith("similarity"):
            md.append(f"- {k}: " + "; ".join(f"{vv}: raw within {b['raw']['within_image_cross_axis']}, raw excess {b['raw']['image_excess']}, "
                                             f"whitened excess {b['whitened']['image_excess']}, axis-id raw {b['raw']['axis_id']} / "
                                             f"whitened {b['whitened']['axis_id']}" for vv, b in x.items()))
    md += ["", "## old500 — paired descriptive readings (exploratory; v6 / v7b / v7c on the same rows)"]
    gs = od["v7c_gate_statistics(descriptive, not the verdict)"]
    md += [f"- v7c gate statistics (descriptive): problems {gs['G1']['rows_any_problem']}; G2 top "
           + "; ".join(f"{k} {x['top_phrase_share']}" for k, x in gs["G2"].items()) + "; G3 "
           + "; ".join(f"{k} {x['noun_shared_share']}" for k, x in gs["G3"].items()) + f"; G6 {gs['G6']['pose_only_share']}; partner states "
           f"{gs['partner_states']}",
           f"- unknown shares: {od['unknown_shares']}", f"- top-10 genericness: {od['top10_genericness']}"]
    for name, hh in od["human_captions"].items():
        md += [f"- human captions {name}: partner {hh['partner_class_detection_and_agreement']}",
               f"  - main appearance {hh['main_appearance']}; setting object noun {hh['setting_with_object_noun(noun count)']}; posture "
               f"(human rule) {hh['posture_human_reading(separate from G6)']}", f"  - mention proxy {hh['mention_proxy(not an error rate)']}"]
    md += ["", "| version | raw within | raw excess | raw axis-id | whitened within | whitened excess | whitened axis-id |", "|---|---|---|---|---|---|---|"]
    for vv, b in od["similarity"].items():
        md.append(f"| {vv} | {b['raw']['within_image_cross_axis']} | {b['raw']['image_excess']} | {b['raw']['axis_id']} | "
                  f"{b['whitened']['within_image_cross_axis']} | {b['whitened']['image_excess']} | {b['whitened']['axis_id']} |")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    main()
