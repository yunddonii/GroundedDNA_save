"""d4d6 for the addendum-P cells: d4d6_s2.py with slot 2 = C_other_things (rule "list", stageS2/a3_v2_s2l.py). The a3_v2 tables are replaced
BEFORE d4d6 is imported. Usage: the arguments of d4d6_train_vs_deploy.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE)
import a3_v2 as A  # noqa: E402
import a3_v2_s2l as S2  # noqa: E402
A.AXES = list(S2.SLOTS)
A.KIND = {"C_primary_object": "noun", "C_other_things": "list", "C_activity_or_relation": "verb", "C_scene_type": "noun"}
A.elements = S2.elements_s2l
import d4d6_train_vs_deploy as D  # noqa: E402
assert D.AXES[2] == "C_other_things" and D.elements is S2.elements_s2l
if __name__ == "__main__":
    D.main()
