"""A3 v2 for the S2 cells (rules: stageS2/PREREGISTRATION.md, amendments 1-3).

The unchanged a3_v2 module with three tables replaced: slot 4 = C_scene_type (noun rule) instead of C_color_texture, and the
noun rule of the object and scene axes = the A3 noun-like words PLUS the phrase's head noun (amendment-2 head rule), so
short nouns (dog, bus, sky) and -ing nouns (building) define pairs in short phrases. The activity axis keeps the A3 verb
rule. The reference text cache must store slot 4 = C_scene_type (SLOT_MAP.json). Usage: the arguments of a3_v2.py.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
from validate_pilot import head_noun  # noqa: E402

SLOTS = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
_orig_elements = A.elements


def elements_s2(s, kind):
    e = _orig_elements(s, kind)
    if kind == "noun":
        h = head_noun(s)
        if h:
            e = set(e) | {h}
    return e


def main():
    argv = sys.argv
    if "--reference_text_cache" not in argv:
        raise SystemExit("--reference_text_cache (a dir with SLOT_MAP.json, slot 4 = C_scene_type) is required")
    ref = argv[argv.index("--reference_text_cache") + 1]
    m = json.load(open(os.path.join(ref, "SLOT_MAP.json")))
    if m["slots"][:5] != SLOTS:
        raise SystemExit(f"reference slot map {m['slots'][:5]} does not put C_scene_type in slot 4")
    A.AXES = list(SLOTS)
    A.KIND = {"C_primary_object": "noun", "C_secondary_object": "noun", "C_activity_or_relation": "verb", "C_scene_type": "noun"}
    A.elements = elements_s2
    A.main()


if __name__ == "__main__":
    main()
