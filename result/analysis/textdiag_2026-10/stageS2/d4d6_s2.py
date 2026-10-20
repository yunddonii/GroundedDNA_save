"""d4d6 for the S2 cells: the unchanged d4d6_train_vs_deploy with the A3 tables of a3_v2_s2 (slot 4 = scene, head-noun rule).
The a3_v2 module attributes are replaced BEFORE d4d6 is imported, so its `from a3_v2 import AXES, KIND, elements` binds the S2
versions. Usage: the arguments of d4d6_train_vs_deploy.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_s2 as S2  # noqa: E402
A.AXES = list(S2.SLOTS)
A.KIND = {"C_primary_object": "noun", "C_secondary_object": "noun", "C_activity_or_relation": "verb", "C_scene_type": "noun"}
A.elements = S2.elements_s2
import d4d6_train_vs_deploy as D  # noqa: E402
assert D.AXES[-1] == "C_scene_type" and D.elements is S2.elements_s2
if __name__ == "__main__":
    D.main()
