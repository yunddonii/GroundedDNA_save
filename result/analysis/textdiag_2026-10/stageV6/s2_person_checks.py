"""Amendment S-2 extra checks (MS-COCO, CPU; COCO annotations evaluation-only): person primaries named by age group and sex.

For a pilot pair (greedy, sampled) with tag T: person primaries (a person word in C_primary_object); share naming an age-sex noun from the
fixed vocabulary (baby, boy, girl, young man, young woman, man, woman, elderly man, elderly woman) or a group phrase; share falling back to
"person"; share with an appearance clause ("with" / "in" / a colour word); COCO-GT precision of person primaries (the image has a person
annotation); head-term primary element (age-sex term if present, else the head noun): greedy-vs-sampled agreement and 5-fold CV AUC from
cached visual_global. Usage: s2_person_checks.py --dir DIR --tags axes_v6r1,axes_v6r2 --out OUT.json
"""
import argparse, collections, json, os, re, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0"), os.path.join(TD, "stagePD", "diag5"), os.path.join(TD, "stagePD", "diag6")):
    sys.path.insert(0, p)
from validate_pilot import head_noun                 # noqa: E402
from pilot_slot2_eval import cv_auc, load_jsonl      # noqa: E402

DS = "/home/yschoi/GroundedDNA/dataset"; S1 = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1"
AGESEX = ["young man", "young woman", "elderly man", "elderly woman", "baby", "boy", "girl", "man", "woman"]
GROUP = ["group of adults", "group of children"]
PERSON_RE = re.compile(r"\b(person|people|man|men|woman|women|boy|boys|girl|girls|baby|babies|child|children|kid|kids|adults?|toddler|teenager|"
                       r"player|skier|surfer|skateboarder|snowboarder|rider|lady|guy|crowd|couple|family)\b")
HUE = set("red orange yellow green blue purple pink brown black white gray grey beige tan cream ivory gold golden silver navy teal blond blonde".split())


def term(t):
    t = t.lower()
    for g in GROUP + AGESEX:
        if re.search(r"\b" + g + r"\b", t):
            return g
    return head_noun(t) or ""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--tags", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inst = {sp: json.load(open(f"{DS}/MSCOCO/annotations/instances_{sp}2014.json")) for sp in ("train", "val")}
    pid = [c["id"] for c in inst["train"]["categories"] if c["name"] == "person"][0]
    fn2 = {im["file_name"]: (sp, im["id"]) for sp in ("train", "val") for im in inst[sp]["images"]}
    has_person = collections.defaultdict(bool)
    for sp in ("train", "val"):
        for an in inst[sp]["annotations"]:
            if an["category_id"] == pid:
                has_person[(sp, an["image_id"])] = True
    ids = json.load(open(os.path.join(S1, "image_ids.json"))); row = {str(x): i for i, x in enumerate(ids)}
    vg = np.load(os.path.join(S1, "visual_global.f16.npy"), mmap_mode="r")
    out = {}
    for tag in a.tags.split(","):
        g = load_jsonl(os.path.join(a.dir, f"mscoco_{tag}_pilot.shard0of1.jsonl")); s = load_jsonl(os.path.join(a.dir, f"mscoco_{tag}_pilot_samp1.shard0of1.jsonl"))
        img = sorted(g); P = [g[i]["codebook_texts"]["C_primary_object"].lower() for i in img]; Ps = [s[i]["codebook_texts"]["C_primary_object"].lower() for i in img]
        isp = [bool(PERSON_RE.search(t)) for t in P]; idx = [k for k, v in enumerate(isp) if v]
        tp = [term(P[k]) for k in idx]
        gt = [has_person[fn2[os.path.basename(img[k])]] for k in idx]
        appear = [bool(re.search(r"\b(with|in)\b", P[k]) or any(w in HUE for w in re.findall(r"[a-z]+", P[k]))) for k in idx]
        T, Ts = [term(t) for t in P], [term(t) for t in Ps]
        X = np.asarray(vg[[row[i] for i in img]], dtype=np.float32)
        out[tag] = {"n": len(img), "person_primary_share": round(len(idx) / len(img), 4),
                    "agesex_or_group_share_of_person": round(float(np.mean([x in AGESEX or x in GROUP for x in tp])), 4) if idx else None,
                    "person_fallback_share_of_person": round(float(np.mean([x == "person" for x in tp])), 4) if idx else None,
                    "appearance_clause_share_of_person": round(float(np.mean(appear)), 4) if idx else None,
                    "gt_person_precision": round(float(np.mean(gt)), 4) if idx else None,
                    "person_terms": collections.Counter(tp).most_common(15),
                    "head_term_agreement_greedy_vs_sampled": round(float(np.mean([x == y for x, y in zip(T, Ts)])), 4),
                    "head_term_auc": cv_auc(X, [{x} if x else set() for x in T])}
        print(tag, json.dumps({k: v for k, v in out[tag].items() if k not in ("person_terms",)}, default=str)[:600])
        print("   terms:", out[tag]["person_terms"][:10])
    json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
