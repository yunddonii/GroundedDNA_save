"""d4d6 for the axes_v6 cells (2026-10-22): d4d6_train_vs_deploy.py with the v6 tables of a3_v2_v6c (slot order PLACEHOLDER_ZEROS / primary /
condition / action / scene). The a3_v2 tables are replaced BEFORE d4d6 is imported. Usage: the arguments of d4d6_train_vs_deploy.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_s2c as S2  # noqa: E402
import a3_v2_v6c as V6  # noqa: E402
A.AXES = list(V6.SLOTS)
A.KIND = {"C_primary_object": "noun", "C_condition": "cond", "C_action": V6.ACTION_KIND, "C_scene_type": "noun"}
A.elements = S2.elements_s2c
import d4d6_train_vs_deploy as D  # noqa: E402
assert D.AXES[3] == "C_action" and D.elements is S2.elements_s2c
if __name__ == "__main__":
    D.main()
