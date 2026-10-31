"""COCO other-things list clean-up, option (b) (user decision 2026-10-22; amendment S-2). Deterministic, no VLM.

For each row: split C_other_things on commas; an item's kind = its head noun (addendum-O list rule `el_list`); keep items in order, skipping
a kind already kept and a kind that is a noun element of C_primary_object (scorer noun rule) unless the kind is "person"; stop at 4 items.
If nothing is left, the first original item is kept (never an empty field). The raw text is kept in rec["raw_other_things"].
Usage: clean_coco_list.py IN.jsonl OUT.jsonl
"""
import json, os, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0"), os.path.join(TD, "stagePD", "diag5"), os.path.join(TD, "stagePD", "diag6")):
    sys.path.insert(0, p)
import a3_v2_s2 as W                                 # noqa: E402
from pilot_slot2_eval import el_list                 # noqa: E402

KEEP_EVEN_IF_PRIMARY = {"person"}
MAX_ITEMS = 4


def clean(primary, lst):
    pe = set(W.elements_s2(str(primary), "noun")); out, seen = [], set()
    items = [x.strip() for x in str(lst).split(",") if x.strip()]
    for it in items:
        h = el_list(it); h = next(iter(h)) if h else it.lower()
        if h in seen or (h in pe and h not in KEEP_EVEN_IF_PRIMARY):
            continue
        seen.add(h); out.append(it)
        if len(out) == MAX_ITEMS:
            break
    return ", ".join(out) if out else (items[0] if items else str(lst))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    n = changed = 0
    with open(dst, "w") as fo:
        for line in open(src):
            r = json.loads(line); c = r.get("codebook_texts") or {}
            if "C_other_things" in c:
                new = clean(c.get("C_primary_object", ""), c["C_other_things"])
                if new != c["C_other_things"]:
                    changed += 1; r["raw_other_things"] = c["C_other_things"]
                c["C_other_things"] = new
            r["list_cleanup"] = "S-2 option b"; fo.write(json.dumps(r) + "\n"); n += 1
    print(f"{src} -> {dst}: {n} rows, {changed} lists changed")


if __name__ == "__main__":
    main()
