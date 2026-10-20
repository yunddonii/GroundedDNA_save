"""A3 v2 for the COCO list-axis cells (addendum P, 2026-10-20): a3_v2_s2 with slot 2 = C_other_things.

Same tables as a3_v2_s2 except slot 2: C_other_things with the pre-registered list rule (addendum O) = the head noun
(validate_pilot.head_noun, then a3_v2.norm) of each comma-separated item. The reference text cache must store slot 2 =
C_other_things and slot 4 = C_scene_type (SLOT_MAP.json). Usage: the arguments of a3_v2.py.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_s2 as W  # noqa: E402
from validate_pilot import head_noun  # noqa: E402

SLOTS = ["C_global", "C_primary_object", "C_other_things", "C_activity_or_relation", "C_scene_type"]


def el_list(s):
    out = set()
    for it in str(s).split(","):
        it = it.strip()
        if not it:
            continue
        h = head_noun(it)
        if not h:
            ws = A.content(it); h = ws[-1] if ws else None
        if h:
            out.add(A.norm(h.lower()))
    return out


def elements_s2l(s, kind):
    if kind == "list":
        return el_list(s)
    return W.elements_s2(s, kind)


def main():
    argv = sys.argv
    if "--reference_text_cache" not in argv:
        raise SystemExit("--reference_text_cache (a dir with SLOT_MAP.json, slot 2 = C_other_things, slot 4 = C_scene_type) is required")
    ref = argv[argv.index("--reference_text_cache") + 1]
    m = json.load(open(os.path.join(ref, "SLOT_MAP.json")))
    if m["slots"][:5] != SLOTS:
        raise SystemExit(f"reference slot map {m['slots'][:5]} is not {SLOTS}")
    A.AXES = list(SLOTS)
    A.KIND = {"C_primary_object": "noun", "C_other_things": "list", "C_activity_or_relation": "verb", "C_scene_type": "noun"}
    A.elements = elements_s2l
    A.main()


if __name__ == "__main__":
    main()
