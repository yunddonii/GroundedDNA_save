"""Stage AX7: pre-registered readings 1-6 of the axes_v7 caption pilot (PREREGISTRATION_AX7.md), v7 vs the existing v6
captions of the SAME rows (COCO axes_v6r3a, NUS / Flickr axes_v6r1), plus the format gate and unknown-phrase compliance.

CPU only. Reading 3 loads the local CLIP ViT-B/16 text tower (HF snapshot openai/clip-vit-base-patch16, HF_HUB_OFFLINE=1,
CUDA hidden). Lexicon / rules / uncertainty coefficient: stageAX (ax_lex, ax_fieldstats), unchanged.
Field mapping v6 -> v7: primary_object -> main_entity; other_object (COCO) / condition (NUS, Flickr) -> partner (NUS / Flickr v6
slot 2 is a different content type); action -> activity_state; scene_type -> setting.
Readings are descriptive (no pass / fail) except the format gate (<= 1 % bad rows after the retry).
Usage: python ax7_analyse.py --pilot_dir out/pilot [--dry]   (--dry prints, writes nothing; real run refuses to overwrite)
"""
import argparse
import collections
import itertools
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageAX"))
sys.path.insert(0, os.path.join(TD, "stageSR"))
import ax_common as AC  # noqa: E402  (code npz guard, human-caption guard)
import ax_fieldstats as F  # noqa: E402
import ax_lex as L  # noqa: E402

DS = {"mscoco": "coco", "nuswide": "nus", "flickr25k": "flickr"}
V7 = ["C_main_entity", "C_partner", "C_activity_state", "C_setting"]
V6 = {"coco": ["C_primary_object", "C_other_object", "C_action", "C_scene_type"],
      "nus": ["C_primary_object", "C_condition", "C_action", "C_scene_type"],
      "flickr": ["C_primary_object", "C_condition", "C_action", "C_scene_type"]}
SHORT7 = {"C_main_entity": "main", "C_partner": "partner", "C_activity_state": "activity", "C_setting": "setting"}
UNK = {"C_main_entity": "no distinct main entity identifiable", "C_partner": "no other object clearly visible",
       "C_activity_state": "activity not identifiable", "C_setting": "setting not identifiable"}
UNK_LIKE = re.compile(r"identifiable|not (clearly )?visible|no (distinct|other|clear|visible)|unknown|unclear|cannot|can't",
                      re.I)
NONE = re.compile(r"^\s*(none|n/?a|null|nothing|not applicable)\s*\.?\s*$", re.I)
PROMPT_SHA = "50c1bb6541b6dbf7f35dbb646cc396bc01b2ad2ac824b0e1a129cc0f845a627c"
SEED, N_PILOT = 20261202, 500
CLIP_ID = "openai/clip-vit-base-patch16"
TMUX = os.path.join(TD, "stageV8", "r7_checks", "tmux")


def nrm(s):
    return re.sub(r"\s+", " ", str(s).lower().strip()).rstrip(".").strip()


def r3(x):
    return None if x is None else round(float(x), 3)


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def unk_status(field, text):
    """'exact' | 'deviation' (unknown-like but not the exact phrase, incl. another field's phrase) | None."""
    t = nrm(text)
    if t == UNK[field]:
        return "exact"
    if t in UNK.values() or UNK_LIKE.search(t):
        return "deviation"
    return None


def is_empty(text):
    return not str(text).strip() or bool(NONE.match(str(text)))


def skip(field, text):
    """Rows excluded from content readings of a field: unknown phrase (exact or deviation) or empty / none-like."""
    return is_empty(text) or unk_status(field, text) is not None


def v7_head(field, text):
    if is_empty(text):
        return "EMPTY"
    if unk_status(field, text):
        return "UNK"
    t = L.tag(text)
    toks = [x for x in t["tokens"] if L.is_content(x)]
    last = L.stem(toks[-1]) if toks else None
    if field in ("C_main_entity", "C_partner"):
        return t["objects"][0] if t["objects"] else (t["stuff"][0] if t["stuff"] else last)
    if field == "C_activity_state":
        return t["verbs"][0][0] if t["verbs"] else (L.stem(toks[0]) if toks else None)
    if nrm(text) == "plain backdrop":
        return "plain_backdrop"
    return t["place"][0] if t["place"] else (t["stuff"][-1] if t["stuff"] else last)


def pilot_rows_check(ds, recs):
    """Pilot image_ids must be opt_train rows of the v6 cache; with 500 rows they must equal the generator's draw."""
    root = AC.CACHE[ds][0]
    ids = json.load(open(os.path.join(root, "image_ids.json")))
    ot = np.sort(np.load(os.path.join(root, "opt_train_rows.npy")))
    pos = {iid: r for r, iid in enumerate(ids)}
    rows = [pos[r["image_id"]] for r in recs]
    assert set(rows) <= set(ot.tolist()), f"{ds}: pilot rows outside opt_train"
    out = {"n_rows": len(rows), "all_opt_train": True}
    if len(rows) == N_PILOT:
        exp = sorted(np.random.default_rng(SEED).choice(ot, size=N_PILOT, replace=False).tolist())
        assert sorted(rows) == exp, f"{ds}: pilot rows != generator draw"
        out["equals_generator_draw(seed 20261202)"] = True
    return rows, out


def format_gate(ds_long, recs):
    n = len(recs)
    ids = [r["image_id"] for r in recs]
    bad_rows = 0
    retried = sum(1 for r in recs if "retry" in r)
    flagged = sum(1 for r in recs if r.get("_problems"))
    for r in recs:
        ct = r.get("codebook_texts", {})
        if any(not str(ct.get(k, "")).strip() or NONE.match(str(ct.get(k, ""))) for k in V7):
            bad_rows += 1
    empty_by_field = {SHORT7[k]: sum(1 for r in recs if is_empty(r.get("codebook_texts", {}).get(k, ""))) for k in V7}
    sha = collections.Counter(r.get("prompt_sha256") for r in recs)
    ver = collections.Counter(r.get("prompt_version") for r in recs)
    return {"n_rows": n, "n_unique_ids": len(set(ids)), "rows_retried": retried,
            "retried_fixed": retried - flagged, "rows_flagged_problems_after_retry": flagged,
            "rows_missing_or_none_field(recheck)": bad_rows, "bad_share": r3(max(bad_rows, flagged) / n) if n else None,
            "gate_le_1pct": (max(bad_rows, flagged) / n <= 0.01) if n else None,
            "empty_or_none_by_field": empty_by_field,
            "prompt_sha_ok": set(sha) == {PROMPT_SHA}, "prompt_version": dict(ver)}


def reading1(fields7, fields6, ds):
    out = {}
    for f in V7:
        st = [unk_status(f, x[f]) for x in fields7]
        dev = collections.Counter(nrm(x[f]) for x, s in zip(fields7, st) if s == "deviation")
        out[SHORT7[f]] = {"empty_or_none": r3(sum(is_empty(x[f]) for x in fields7) / len(st)),
                          "unknown_exact": r3(st.count("exact") / len(st)),
                          "unknown_deviation": r3(st.count("deviation") / len(st)),
                          "deviations": dev.most_common(10)}
    s7 = [nrm(x["C_setting"]) for x in fields7]
    s6 = [nrm(x[V6[ds][3]]) for x in fields6]
    out["setting_plain_backdrop_v7"] = r3(sum(s == "plain backdrop" for s in s7) / len(s7))
    out["setting_contains_backdrop_v7"] = r3(sum("backdrop" in s for s in s7) / len(s7))
    out["scene_plain_backdrop_v6"] = r3(sum(s == "plain backdrop" for s in s6) / len(s6))
    out["scene_contains_backdrop_v6"] = r3(sum("backdrop" in s for s in s6) / len(s6))
    out["v6_note"] = "v6 prompts have no 'not identifiable' phrases; v6 none-like values are retried by the generator"
    return out


def reading2(fields7, fields6, ds, clean):
    out = {}
    for f7, f6 in zip(V7, V6[ds]):
        g7 = F.genericness([x[f7] if not is_empty(x[f7]) else "<empty>" for x in fields7], top=5)
        g7c = F.genericness([x[f7] for x, c in zip(fields7, clean) if c], top=1)
        g6c = F.genericness([x[f6] for x, c in zip(fields6, clean) if c], top=1)
        g6 = F.genericness([x[f6] for x in fields6], top=5)
        out[f"{SHORT7[f7]} (v6 {f6.replace('C_', '')})"] = {
            "v7_top1": g7["top1_share"], "v7_top10": g7["top10_share"], "v7_distinct": g7["n_distinct"],
            "v7_top": [(k, s) for k, _, s in g7["top"]],
            "v6_top1": g6["top1_share"], "v6_top10": g6["top10_share"], "v6_distinct": g6["n_distinct"],
            "v6_top": [(k, s) for k, _, s in g6["top"]],
            "clean_rows": {"n": g7c["n"], "v7_top1": g7c["top1_share"], "v7_top10": g7c["top10_share"],
                           "v6_top1": g6c["top1_share"], "v6_top10": g6c["top10_share"]}}
    return out


def clip_encoder():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    m = CLIPModel.from_pretrained(CLIP_ID).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_ID)
    assert m.config.projection_dim == 512

    def enc(texts):
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                x = tok(texts[i:i + 256], padding=True, truncation=True, max_length=77, return_tensors="pt")
                f = m.get_text_features(**x)
                f = getattr(f, "pooler_output", f)  # transformers 5.x returns an output object (pooler = projected)
                outs.append(torch.nn.functional.normalize(f.float(), dim=-1).numpy())
        return np.concatenate(outs)
    return enc


def reading3(enc, fields7, fields6, ds, unk_any, mask=None):
    if mask is not None:
        fields7 = [x for x, m in zip(fields7, mask) if m]
        fields6 = [x for x, m in zip(fields6, mask) if m]
        unk_any = [u for u, m in zip(unk_any, mask) if m]
    n = len(fields7)
    def per_image(fields, keys):
        texts = [x[k] for x in fields for k in keys]
        e = enc(texts).reshape(n, 4, -1)
        sims = {}
        for a, b in itertools.combinations(range(4), 2):
            sims[(a, b)] = (e[:, a] * e[:, b]).sum(-1)
        return np.mean(np.stack(list(sims.values()), 1), 1), sims
    m7, s7 = per_image(fields7, V7)
    m6, s6 = per_image(fields6, V6[ds])
    d = m7 - m6
    ci = 1.96 * d.std(ddof=1) / np.sqrt(n)
    out = {"v7_mean": r3(m7.mean()), "v6_mean": r3(m6.mean()), "paired_diff_v7_minus_v6": r3(d.mean()),
           "diff_95ci_normal": [r3(d.mean() - ci), r3(d.mean() + ci)], "diff_sd": r3(d.std(ddof=1)),
           "share_images_v7_lower": r3((d < 0).mean()), "n": n,
           "per_field_pair(v7 / v6)": {f"{SHORT7[V7[a]]}~{SHORT7[V7[b]]}": [r3(s7[(a, b)].mean()), r3(s6[(a, b)].mean())]
                                       for (a, b) in s7},
           "supplementary_excl_rows_with_any_v7_unknown": None}
    keep = ~np.asarray(unk_any)
    if keep.sum() >= 30:
        dk = d[keep]
        out["supplementary_excl_rows_with_any_v7_unknown"] = {
            "n": int(keep.sum()), "v7_mean": r3(m7[keep].mean()), "v6_mean": r3(m6[keep].mean()),
            "paired_diff": r3(dk.mean())}
    return out


def clip_cache_check(enc, ds, rows, fields6):
    """My CPU encoding of the v6 field texts vs the training cache's text_part (same rows, slots 1-4)."""
    root = AC.CACHE[ds][0]
    tp = np.load(os.path.join(root, "text_part.f16.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(root, "meta.json")))
    slots = meta["text_part_slot_map"][1:]
    assert slots == V6[ds], (slots, V6[ds])
    out = {}
    for j, f in enumerate(V6[ds], start=1):
        e = enc([x[f] for x in fields6])
        c = np.asarray(tp[rows, j], dtype=np.float32)
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
        cs = (e * c).sum(1)
        out[f] = {"mean": r3(cs.mean()), "min": r3(cs.min())}
    return out


def reading4(fields7, fields6, ds, mask=None):
    if mask is not None:
        fields7 = [x for x, m in zip(fields7, mask) if m]
        fields6 = [x for x, m in zip(fields6, mask) if m]
    h7 = {SHORT7[f]: [v7_head(f, x[f]) for x in fields7] for f in V7}
    v6vals = F.field_values(fields6, V6[ds])
    h6 = {k.replace("C_", "").replace(":head", ""): v for k, v in v6vals.items() if k.endswith(":head")}
    u7 = F.axis_dependency(h7, list(h7)); u6 = F.axis_dependency(h6, list(h6))
    def mean_diff(u):
        xs = [v["U_minus_shuffled"] for v in u.values() if v.get("U_minus_shuffled") is not None]
        return r3(np.mean(xs)) if xs else None
    return {"v7": u7, "v6": u6, "v7_mean_U_minus_shuffled(12 ordered pairs)": mean_diff(u7),
            "v6_mean_U_minus_shuffled(12 ordered pairs)": mean_diff(u6),
            "n": len(fields7),
            "note": "n <= 500: plug-in U is biased upward; compare U - shuffled. UNK phrases are one category, empty another."}


def reading5_coco(recs, fields7, fields6):
    z = AC.code_npz("coco")
    g = set(z["g_paths"].tolist()); q = set(z["q_paths"].tolist())
    paths = [os.path.join("/home/yschoi/GroundedDNA/dataset/MSCOCO", r["image_id"]) for r in recs]
    assert all(p in g for p in paths) and not any(p in q for p in paths), "COCO pilot rows must be opt_train g_paths"
    caps = AC.coco_human_captions(paths, list(q))
    hst, hobj, cfirst, csecond = [], [], [], []
    for p in paths:
        tl = [L.tag(c) for c in caps[p][:5]]
        sc = collections.Counter(); oc = collections.Counter()
        for t in tl:
            sc.update({L.stem(w) for w in t["tokens"] if L.is_content(w)}); oc.update(set(t["objects"]))
        hst.append(sc); hobj.append(oc)
        fc = collections.Counter(t["objects"][0] for t in tl if t["objects"])
        f = fc.most_common(1)[0][0] if fc and fc.most_common(1)[0][1] >= 2 else None
        cfirst.append(f)
        s2 = collections.Counter()
        for t in tl:
            nx = next((o for o in t["objects"] if o != f), None)
            if nx:
                s2[nx] += 1
        csecond.append(s2.most_common(1)[0][0] if f and s2 and s2.most_common(1)[0][1] >= 2 else None)
    n = len(paths)

    def support(texts, unk_mask):
        tot = s1 = s2 = 0
        for i, s in enumerate(texts):
            if unk_mask[i]:
                continue
            st = list(dict.fromkeys(L.stem(w) for w in L.tokenize(s) if L.is_content(w)))
            tot += len(st); s1 += sum(hst[i][x] >= 1 for x in st); s2 += sum(hst[i][x] >= 2 for x in st)
        return {"words": tot, "in_ge1_human": r3(s1 / tot) if tot else None, "in_ge2_human": r3(s2 / tot) if tot else None,
                "rows_excluded_unknown_or_empty": int(sum(unk_mask))}

    def share(xs):
        xs = list(xs)
        return {"share": r3(sum(xs) / len(xs)) if xs else None, "n": len(xs)}
    out = {"n_images": n, "support(mention proxy, not an error rate)": {}}
    for f7, f6 in zip(V7, V6["coco"]):
        um = [skip(f7, x[f7]) for x in fields7]
        out["support(mention proxy, not an error rate)"][SHORT7[f7]] = {
            "v7": support([x[f7] for x in fields7], um), "v6": support([x[f6] for x in fields6], [False] * n)}
    m7 = [None if skip("C_main_entity", x["C_main_entity"]) else F.head_class(x["C_main_entity"]) for x in fields7]
    m6 = [F.head_class(x["C_primary_object"]) for x in fields6]
    p7 = [None if skip("C_partner", x["C_partner"]) else F.head_class(x["C_partner"]) for x in fields7]
    p6 = [F.head_class(x["C_other_object"]) for x in fields6]
    out["main_entity_vs_human"] = {
        v: {"has_object_class": share(c is not None for c in m),
            "class==human_consensus_first": share(m[i] == cfirst[i] for i in range(n) if m[i] and cfirst[i]),
            "class_named_by_ge2_humans": share(hobj[i][m[i]] >= 2 for i in range(n) if m[i])}
        for v, m in (("v7", m7), ("v6_primary", m6))}
    out["partner_vs_human_second"] = {
        v: {"has_object_class": share(c is not None for c in p),
            "class==human_consensus_second(when both exist)": share(p[i] == csecond[i] for i in range(n)
                                                                    if p[i] and csecond[i]),
            "class_named_by_ge1_human": share(hobj[i][p[i]] >= 1 for i in range(n) if p[i]),
            "class_named_by_ge2_humans": share(hobj[i][p[i]] >= 2 for i in range(n) if p[i]),
            "supplementary_same_class_as_main": share(p[i] == mm[i] for i in range(n) if p[i] and mm[i])}
        for v, p, mm in (("v7", p7, m7), ("v6_other", p6, m6))}
    out["human_consensus_second_exists"] = r3(sum(s is not None for s in csecond) / n)

    def setting_obj(texts, field):
        rows = [s for s in texts if not (field and skip(field, s))]
        hit = hit_np = 0
        for s in rows:
            t = L.tag(s)
            hit += bool(t["objects"] or t["clothing"])
            hit_np += bool(any(sup not in ("structure", "plant") for sup in t["obj_super"]) or t["clothing"])
        return {"with_object_noun": r3(hit / len(rows)), "excl_structure_plant": r3(hit_np / len(rows)), "n": len(rows)}
    out["setting_with_object_noun(noun count, see note)"] = {
        "v7": setting_obj([x["C_setting"] for x in fields7], "C_setting"),
        "v6_scene": setting_obj([x["C_scene_type"] for x in fields6], None)}

    def appearance(texts, field):
        rows = [L.tag(s) for s in texts if not (field and skip(field, s))]
        k = len(rows)
        return {"colour": r3(sum(bool(t["colour"]) for t in rows) / k),
                "material": r3(sum(bool(t["material"]) for t in rows) / k),
                "size": r3(sum(bool(t["size"]) for t in rows) / k),
                "clothing_or_hair": r3(sum(bool(t["clothing"] or "hair" in t["body"]) for t in rows) / k),
                "any_appearance": r3(sum(bool(t["colour"] or t["material"] or t["size"] or t["clothing"]
                                              or "hair" in t["body"]) for t in rows) / k),
                "supplementary_age_gender_word": r3(sum(bool(t["agegender"]) for t in rows) / k), "n": k}
    out["appearance_words_in_main_entity"] = {"v7": appearance([x["C_main_entity"] for x in fields7], "C_main_entity"),
                                              "v6_primary": appearance([x["C_primary_object"] for x in fields6], None)}

    def posture(texts, field):
        rows = [L.tag(s) for s in texts if not (field and skip(field, s))]
        k = len(rows)
        only = sum(1 for t in rows if t["verbs"] and all(c == "posture" for _, c in t["verbs"]))
        first = sum(1 for t in rows if t["verbs"] and t["verbs"][0][1] == "posture")
        return {"posture_only": r3(only / k), "first_verb_posture": r3(first / k),
                "no_verb_by_rule": r3(sum(1 for t in rows if not t["verbs"]) / k), "n": k}
    out["posture_in_activity"] = {"v7": posture([x["C_activity_state"] for x in fields7], "C_activity_state"),
                                  "v6_action": posture([x["C_action"] for x in fields6], None)}
    return out


def reading6(ds_long):
    out = {}
    log = os.path.join(TMUX, f"ax7_{ds_long}_20261202.log")
    st = os.path.join(TMUX, f"ax7_{ds_long}_20261202.status")
    if os.path.exists(log):
        txt = open(log).read()
        prog = re.findall(r"\[(\d+)/(\d+)\] (\d+)s ([\d.]+) img/s retried=(\d+) still_bad=(\d+)", txt)
        if prog:
            a = prog[-1]
            out.update({"gen_loop_img_per_s": float(a[3]), "gen_loop_seconds": int(a[2]), "images": int(a[0]),
                        "log_retried": int(a[4]), "log_still_bad": int(a[5])})
        g = re.search(r"CUDA_VISIBLE_DEVICES=(\d+)", txt)
        out["gpu"] = g.group(1) if g else None
    if os.path.exists(st):
        s = dict(line.split("=", 1) for line in open(st).read().split() if "=" in line)
        out["rc"] = s.get("rc"); out["wall_seconds_incl_load"] = int(s["seconds"]) if "seconds" in s else None
        if out.get("images") and out.get("wall_seconds_incl_load"):
            out["wall_img_per_s"] = r3(out["images"] / out["wall_seconds_incl_load"])
    out["note"] = "3 jobs ran at the same time on GPUs 0 / 1 / 2 (one dataset each); batch 8, greedy, bf16"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot_dir", default=os.path.join(HERE, "out", "pilot"))
    ap.add_argument("--datasets", default="mscoco,nuswide,flickr25k")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    outj = os.path.join(HERE, "out", "AX7_RESULTS.json"); outm = os.path.join(HERE, "out", "AX7_RESULTS.md")
    if not a.dry:
        for p in (outj, outm):
            if os.path.exists(p):
                raise SystemExit(f"REFUSE: {p} exists")
    enc = clip_encoder()
    res = {}
    for ds_long in a.datasets.split(","):
        ds = DS[ds_long]
        recs = load_jsonl(os.path.join(a.pilot_dir, f"{ds_long}_axes_v7_pilot.shard0of1.jsonl"))
        recs = sorted(recs, key=lambda r: r["image_id"])
        rows, rowinfo = pilot_rows_check(ds, recs)
        gate = format_gate(ds_long, recs)
        fields7 = [{k: str(r["codebook_texts"].get(k, "")) for k in V7} for r in recs]
        root, fn = AC.CACHE[ds]
        v6 = {}
        with open(os.path.join(root, fn)) as f:
            for line in f:
                d = json.loads(line)
                v6[d["image_id"]] = d["codebook_texts"]
        fields6 = [v6[r["image_id"]] for r in recs]
        unk_any = [any(unk_status(f, x[f]) for f in V7) for x in fields7]
        clean = [not any(is_empty(x[f]) for f in V7) for x in fields7]
        r = {"rows": rowinfo, "format_gate": gate, "clean_rows(all 4 v7 fields non-empty)": int(sum(clean)),
             "reading1_unknown_and_backdrop": reading1(fields7, fields6, ds),
             "reading2_genericness": reading2(fields7, fields6, ds, clean),
             "reading3_clip_text_cosine(raw, mean of 6 field pairs)": reading3(enc, fields7, fields6, ds, unk_any, clean),
             "reading3_secondary_all_rows_empty_encoded_as_is": reading3(enc, fields7, fields6, ds, unk_any),
             "reading4_uncertainty_coefficient": reading4(fields7, fields6, ds),
             "reading4_clean_rows": reading4(fields7, fields6, ds, clean),
             "reading6_cost": reading6(ds_long)}
        if ds == "coco":
            r["reading5_coco_vs_human"] = reading5_coco(recs, fields7, fields6)
        r["share_rows_with_any_v7_unknown"] = r3(np.mean(unk_any))
        r["clip_check_v6_text_vs_cache_text_part"] = clip_cache_check(enc, ds, rows, fields6)
        res[ds_long] = r
    md = to_md(res)
    if a.dry:
        print(json.dumps(res, indent=1, default=str)[:6000]); print(md)
        return
    with open(outj, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    with open(outm, "w") as f:
        f.write(md)
    print(md)


def to_md(res):
    md = ["# AX7 pilot results — axes_v7 vs v6 on the same 500 opt_train rows per dataset (pre-registered readings 1-6)\n",
          "Readings are descriptive (no pass / fail) except the format gate. Support = mention proxy (the word appears in a human "
          "caption), not an error rate. Object nouns in the setting are noun counts, not errors.",
          "Empty-field treatment (decided after the gate failure was seen, not pre-registered): empty / none-like values are their "
          "own category in readings 1, 2, 4; reading 3 primary = rows with all four v7 fields non-empty ('clean'), paired with v6 "
          "on the same rows, secondary = all rows with '' encoded as is; reading 5 skips empty or unknown values per field.\n"]
    for ds, r in res.items():
        g = r["format_gate"]; r1 = r["reading1_unknown_and_backdrop"]
        c3 = r["reading3_clip_text_cosine(raw, mean of 6 field pairs)"]; a3 = r["reading3_secondary_all_rows_empty_encoded_as_is"]
        r4 = r["reading4_uncertainty_coefficient"]; r4c = r["reading4_clean_rows"]; c = r["reading6_cost"]
        md += [f"## {ds}", f"rows: {r['rows']}",
               f"**format gate**: n={g['n_rows']}, retried={g['rows_retried']} (fixed by retry {g['retried_fixed']}), bad after retry="
               f"{g['rows_flagged_problems_after_retry']} (recheck {g['rows_missing_or_none_field(recheck)']}), share {g['bad_share']} "
               f"-> gate <= 1 %: **{g['gate_le_1pct']}**; empty/none by field {g['empty_or_none_by_field']}; prompt sha ok "
               f"{g['prompt_sha_ok']}; clean rows {r['clean_rows(all 4 v7 fields non-empty)']}",
               "", "| field | empty/none | unknown exact phrase | unknown deviation | deviations (top) |", "|---|---|---|---|---|"]
        for f in ("main", "partner", "activity", "setting"):
            x = r1[f]
            md.append(f"| {f} | {x['empty_or_none']} | {x['unknown_exact']} | {x['unknown_deviation']} | {x['deviations'][:4]} |")
        md += [f"plain backdrop: v7 setting {r1['setting_plain_backdrop_v7']} (contains 'backdrop' {r1['setting_contains_backdrop_v7']}); "
               f"v6 scene {r1['scene_plain_backdrop_v6']} (contains {r1['scene_contains_backdrop_v6']}); rows with any v7 unknown "
               f"phrase {r['share_rows_with_any_v7_unknown']}", "",
               "| field (v6 field) | v7 top1 | v7 top10 | v6 top1 | v6 top10 | clean rows v7 / v6 top1, top10 | v7 top phrases | v6 top phrases |",
               "|---|---|---|---|---|---|---|---|"]
        for k, x in r["reading2_genericness"].items():
            cr = x["clean_rows"]
            md.append(f"| {k} | {x['v7_top1']} | {x['v7_top10']} | {x['v6_top1']} | {x['v6_top10']} | "
                      f"{cr['v7_top1']}, {cr['v7_top10']} / {cr['v6_top1']}, {cr['v6_top10']} (n {cr['n']}) | "
                      + "; ".join(f"{p} {s}" for p, s in x["v7_top"][:3]) + " | "
                      + "; ".join(f"{p} {s}" for p, s in x["v6_top"][:3]) + " |")
        md += ["", f"**CLIP text cosine** (raw ViT-B/16 text features, L2-normalised, mean of 6 field pairs per image)",
               f"- clean rows (n {c3['n']}): v7 {c3['v7_mean']} / v6 {c3['v6_mean']}; paired diff v7-v6 {c3['paired_diff_v7_minus_v6']} "
               f"(95 % CI {c3['diff_95ci_normal']}, SD {c3['diff_sd']}); share of images with v7 lower {c3['share_images_v7_lower']}",
               f"- per field pair (v7 / v6): {c3['per_field_pair(v7 / v6)']}",
               f"- clean rows without any v7 unknown phrase: {c3['supplementary_excl_rows_with_any_v7_unknown']}",
               f"- encoder check: v6 texts re-encoded here vs cache text_part (cosine): {r['clip_check_v6_text_vs_cache_text_part']}",
               f"- secondary, all rows with '' encoded as is (n {a3['n']}): v7 {a3['v7_mean']} / v6 {a3['v6_mean']}; diff "
               f"{a3['paired_diff_v7_minus_v6']} (95 % CI {a3['diff_95ci_normal']})", "",
               f"**uncertainty coefficient** (U - shuffled, mean over 12 ordered pairs): all rows v7 "
               f"{r4['v7_mean_U_minus_shuffled(12 ordered pairs)']} / v6 {r4['v6_mean_U_minus_shuffled(12 ordered pairs)']} "
               f"(n {r4['n']}); clean rows v7 {r4c['v7_mean_U_minus_shuffled(12 ordered pairs)']} / v6 "
               f"{r4c['v6_mean_U_minus_shuffled(12 ordered pairs)']} (n {r4c['n']})"]
        for (k7, v7), (k6, v6) in zip(r4["v7"].items(), r4["v6"].items()):
            md.append(f"- {k7}: {v7.get('U_minus_shuffled')} | v6 {k6}: {v6.get('U_minus_shuffled')}")
        if "reading5_coco_vs_human" in r:
            h = r["reading5_coco_vs_human"]
            md += ["", "### reading 5 (COCO; human captions of the same opt_train images, first five)"]
            for f, x in h["support(mention proxy, not an error rate)"].items():
                md.append(f"- support {f}: v7 >=1 {x['v7']['in_ge1_human']} / >=2 {x['v7']['in_ge2_human']} "
                          f"(rows skipped: unknown or empty {x['v7']['rows_excluded_unknown_or_empty']}); v6 >=1 "
                          f"{x['v6']['in_ge1_human']} / >=2 {x['v6']['in_ge2_human']}")
            for k in ("main_entity_vs_human", "partner_vs_human_second", "human_consensus_second_exists",
                      "setting_with_object_noun(noun count, see note)", "appearance_words_in_main_entity",
                      "posture_in_activity"):
                md.append(f"- {k}: {h[k]}")
        md += ["", f"**cost**: {c}", ""]
    return "\n".join(md) + "\n"

if __name__ == "__main__":
    main()
