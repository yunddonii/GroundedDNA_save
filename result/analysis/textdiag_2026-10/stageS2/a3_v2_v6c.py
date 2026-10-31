"""A3 v2 for the axes_v6 caches of NUS-WIDE / Flickr25K (stageV6 training addendum, 2026-10-22).

Slot order of the v6 caches: [PLACEHOLDER_ZEROS, C_primary_object, C_condition, C_action, C_scene_type] (no global caption). Element
rules = the axes_v6 pilot rules: primary and scene = a3_v2_s2 noun rule + head noun; condition and action = a3_v2.content() words minus
colour words and words ending in "ly" (the addendum-O condition rule; the action field is noun-free, so the verb rule would miss state
words such as moored / reflected / lit). ACTION_KIND can be set to "verb" only by the equivalence check (stageV6/pc_scorers_v6.py), which
shows that with the old rule and relabelled inputs this module reproduces a3_v2_s2c exactly. Usage: the arguments of a3_v2.py.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_s2c as C  # noqa: E402

SLOTS = ["PLACEHOLDER_ZEROS", "C_primary_object", "C_condition", "C_action", "C_scene_type"]
ACTION_KIND = "cond"


def main():
    argv = sys.argv
    if "--reference_text_cache" not in argv:
        raise SystemExit("--reference_text_cache (a v6 cache dir with SLOT_MAP.json) is required")
    ref = argv[argv.index("--reference_text_cache") + 1]
    m = json.load(open(os.path.join(ref, "SLOT_MAP.json")))
    if m["slots"][:5] != SLOTS:
        raise SystemExit(f"reference slot map {m['slots'][:5]} is not {SLOTS}")
    A.AXES = list(SLOTS)
    A.KIND = {"C_primary_object": "noun", "C_condition": "cond", "C_action": ACTION_KIND, "C_scene_type": "noun"}
    A.elements = C.elements_s2c
    A.main()


if __name__ == "__main__":
    main()
