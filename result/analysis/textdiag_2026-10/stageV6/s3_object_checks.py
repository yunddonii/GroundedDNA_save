"""Amendment S-3 extra checks (MS-COCO, CPU; COCO annotations evaluation-only): C1 (C_other_object) vs C2 (C_used_object) on the same 500 images.
Per prompt (greedy): named-category precision of the slot-2 object against the image's GT categories; share whose named category is a
held / used / ridden COCO category; share naming "person"; head-noun agreement greedy vs sampled. Between C1 and C2 (greedy): share of images
with the same slot-2 head noun; on the images where they differ, the share of C2 objects that are held / used / ridden categories and the share
of those images whose action field carries an interaction verb. Usage: s3_object_checks.py --dir DIR --out OUT.json
"""
import argparse, collections, json, os, re, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0"), os.path.join(TD, "stagePD", "diag5"), os.path.join(TD, "stagePD", "diag6")):
    sys.path.insert(0, p)
from pilot_slot2_eval import el_list, load_jsonl     # noqa: E402
from d7_pointing import name_patterns, match_names  # noqa: E402

DS = "/home/yschoi/GroundedDNA/dataset"
HELD = {"frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
        "cake", "laptop", "mouse", "remote", "keyboard", "cell phone", "book", "scissors", "teddy bear", "hair drier", "toothbrush", "umbrella",
        "handbag", "tie", "suitcase", "horse", "bicycle", "motorcycle", "elephant"}
INTER = re.compile(r"\b(hold|holding|ride|riding|eat|eating|carry|carrying|play|playing|throw|throwing|catch|catching|swing|swinging|use|using|cut|"
                   r"cutting|fly|flying|surf|surfing|ski|skiing|skate|skating|skateboarding|snowboarding|hit|hitting|kick|kicking|drink|drinking|talk|"
                   r"talking|type|typing|read|reading|feed|feeding|chop|chopping|serve|serving|bite|biting|brush|brushing|pull|pulling|push|pushing)\b")
FIELD = {"axes_v6r3a": "C_other_object", "axes_v6r3b": "C_used_object"}


def head(t):
    h = el_list(t); return next(iter(h)) if h else ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    inst = {sp: json.load(open(f"{DS}/MSCOCO/annotations/instances_{sp}2014.json")) for sp in ("train", "val")}
    cat = {c["id"]: c["name"] for c in inst["train"]["categories"]}; names = sorted(cat.values()); pats = name_patterns(names)
    fn2 = {im["file_name"]: (sp, im["id"]) for sp in ("train", "val") for im in inst[sp]["images"]}
    per = collections.defaultdict(set)
    for sp in ("train", "val"):
        for an in inst[sp]["annotations"]:
            per[(sp, an["image_id"])].add(cat[an["category_id"]])
    out, G = {}, {}
    for tag, f in FIELD.items():
        g = load_jsonl(os.path.join(a.dir, f"mscoco_{tag}_pilot.shard0of1.jsonl")); s = load_jsonl(os.path.join(a.dir, f"mscoco_{tag}_pilot_samp1.shard0of1.jsonl"))
        img = sorted(g); G[tag] = g
        T = [(g[i].get("codebook_texts") or {}).get(f, "") or "" for i in img]; Ts = [(s[i].get("codebook_texts") or {}).get(f, "") or "" for i in img]
        nm = [set(match_names(t.lower(), names, pats)) | ({"person"} if re.search(r"\bperson|people\b", t.lower()) else set()) for t in T]
        gt = [per[fn2[os.path.basename(i)]] for i in img]
        withn = [k for k in range(len(img)) if nm[k]]
        out[tag] = {"field": f, "named_category_share": round(len(withn) / len(img), 4),
                    "named_category_precision": round(sum(bool(nm[k] & gt[k]) for k in withn) / max(1, len(withn)), 4),
                    "held_used_ridden_share": round(sum(bool(nm[k] & HELD) for k in range(len(img))) / len(img), 4),
                    "person_share": round(sum("person" in nm[k] for k in range(len(img))) / len(img), 4),
                    "head_agreement_greedy_vs_sampled": round(sum(head(x) == head(y) for x, y in zip(T, Ts)) / len(img), 4),
                    "top": collections.Counter(head(t) for t in T).most_common(12)}
    ia, ib = G["axes_v6r3a"], G["axes_v6r3b"]; img = sorted(ia)
    ha = [head((ia[i].get("codebook_texts") or {}).get("C_other_object", "") or "") for i in img]
    hb = [head((ib[i].get("codebook_texts") or {}).get("C_used_object", "") or "") for i in img]
    diff = [k for k in range(len(img)) if ha[k] != hb[k]]
    tb = [(ib[img[k]].get("codebook_texts") or {}) for k in diff]
    held_b = [bool(set(match_names(c.get("C_used_object", "").lower(), names, pats)) & HELD) for c in tb]
    inter_b = [bool(INTER.search((c.get("C_action", "") or "").lower())) for c in tb]
    out["C1_vs_C2"] = {"same_head_share": round(1 - len(diff) / len(img), 4), "n_differ": len(diff),
                       "differ_C2_held_used_ridden_share": round(sum(held_b) / max(1, len(diff)), 4),
                       "differ_C2_action_interaction_verb_share": round(sum(inter_b) / max(1, len(diff)), 4),
                       "examples": [(img[k], ha[k], hb[k], (ib[img[k]].get("codebook_texts") or {}).get("C_action", "")) for k in diff[:12]]}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("top", "examples")} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
