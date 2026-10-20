"""A3 v2 with slot 4 read as the SCENE axis (S2-0 scoring; rules in stageS2r/PREREGISTRATION.md).

Imports the unchanged a3_v2 module and replaces only its two axis tables: slot 4 = C_scene_type with the noun rule
(as for the object axes) instead of C_color_texture with the colour rule. Everything else -- rows, captions, bootstrap,
codeword/codon readings, calibration -- is a3_v2's own code. The reference text cache must store slot 4 = C_scene_type
(SLOT_MAP.json written by build_scene4_cache.py), so the caption-cosine rule and the oracle calibration read the same
field as the lexical rule. Slots 1-3 are scored exactly as by a3_v2 (positive control: identical slot 1-3 R values).
Usage: the same arguments as a3_v2.py; --reference_text_cache is required.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD)
import a3_v2 as A  # noqa: E402

SLOTS = ["C_global", "C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]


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
    A.main()


if __name__ == "__main__":
    main()
