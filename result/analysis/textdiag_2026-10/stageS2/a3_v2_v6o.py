"""A3 v2 for the axes_v6 MS-COCO caches (2026-10-22, C1 / C2 training): slot order [PLACEHOLDER_ZEROS, C_primary_object, <slot 2>,
C_action, C_scene_type], slot 2 = C_other_object (C1) or C_used_object (C2), read from the reference cache's SLOT_MAP.json.
Element rules: primary / scene = a3_v2_s2 noun rule + head noun; slot 2 = the list rule of a3_v2_s2l (head noun of each comma item; one
item here); action = the condition rule of a3_v2_s2c (content words minus colour and "-ly" words), as a3_v2_v6c. ACTION_KIND = "verb" and
C_other_things in slot 2 are accepted only for the equivalence check (stageV6/pc_scorers_v6o.sh), which shows that on relabelled addendum-P
COCO inputs this module reproduces a3_v2_s2l exactly. Usage: the arguments of a3_v2.py.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_s2 as W  # noqa: E402
import a3_v2_s2c as C  # noqa: E402
import a3_v2_s2l as Lm  # noqa: E402

SLOT2 = ("C_other_object", "C_used_object", "C_other_things")
ACTION_KIND = "cond"


def elements_v6o(s, kind):
    if kind == "list":
        return Lm.el_list(s)
    if kind == "cond":
        return C.elements_s2c(s, "cond")
    return W.elements_s2(s, kind)


def main():
    argv = sys.argv
    if "--reference_text_cache" not in argv:
        raise SystemExit("--reference_text_cache (a v6 COCO cache dir with SLOT_MAP.json) is required")
    ref = argv[argv.index("--reference_text_cache") + 1]
    m = json.load(open(os.path.join(ref, "SLOT_MAP.json")))["slots"][:5]
    if m[0] != "PLACEHOLDER_ZEROS" or m[1] != "C_primary_object" or m[2] not in SLOT2 or m[3] != "C_action" or m[4] != "C_scene_type":
        raise SystemExit(f"reference slot map {m} is not [PLACEHOLDER_ZEROS, C_primary_object, {'|'.join(SLOT2)}, C_action, C_scene_type]")
    A.AXES = list(m)
    A.KIND = {"C_primary_object": "noun", m[2]: "list", "C_action": ACTION_KIND, "C_scene_type": "noun"}
    A.elements = elements_v6o
    A.main()


if __name__ == "__main__":
    main()
