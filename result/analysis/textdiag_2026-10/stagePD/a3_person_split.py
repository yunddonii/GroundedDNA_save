"""A3 v2 (S2 axes) with the object-axis noun rule split by person words. --mode noperson: person words never define a pair;
--mode personly: only person words define a pair. Everything else is the unchanged scorer. Read-only, CPU."""
import sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, TD); sys.path.insert(0, TD + "/stageS2")
mode = sys.argv.pop(sys.argv.index("--mode") + 1); sys.argv.remove("--mode")
import a3_v2_s2 as M2
PERSON = set("man woman person people child children girl boy player men women kid lady guy skier surfer skateboarder baby crowd "
             "couple rider snowboarder batter catcher pitcher worker chef tourist family student soldier adult teenager".split())
_e = M2.elements_s2
def el(s, kind):
    e = _e(s, kind)
    if kind != "noun":
        return e
    if mode == "all":
        return e
    return {w for w in e if w not in PERSON} if mode == "noperson" else {w for w in e if w in PERSON}
M2.elements_s2 = el
M2.main()
