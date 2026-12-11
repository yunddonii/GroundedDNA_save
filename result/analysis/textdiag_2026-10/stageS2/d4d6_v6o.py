"""d4d6 for the axes_v6 COCO cells (2026-10-22): d4d6_train_vs_deploy.py with the a3_v2_v6o tables. The slot-2 field is read from the RUN's
caption cache SLOT_MAP.json (args.txt siglip2_feature_cache_dir) before d4d6 is imported. Usage: the arguments of d4d6_train_vs_deploy.py."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_v6o as V6  # noqa: E402
rd = sys.argv[sys.argv.index("--result_dir") + 1]
import re  # noqa: E402
cache = [re.sub(r"^siglip2_feature_cache_dir-+", "", l).strip() for l in open(os.path.join(rd, "args.txt")) if l.startswith("siglip2_feature_cache_dir-")][0]
slots = json.load(open(os.path.join(cache, "SLOT_MAP.json")))["slots"][:5]
assert slots[2] in V6.SLOT2 and slots[3] == "C_action", slots
A.AXES = list(slots)
A.KIND = {"C_primary_object": "noun", slots[2]: "list", "C_action": V6.ACTION_KIND, "C_scene_type": "noun"}
A.elements = V6.elements_v6o
import d4d6_train_vs_deploy as D  # noqa: E402
assert D.AXES[2] == slots[2] and D.elements is V6.elements_v6o
if __name__ == "__main__":
    D.main()
