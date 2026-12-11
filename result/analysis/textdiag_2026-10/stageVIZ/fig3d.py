"""(2026-12-03, supervision groundeddna-d9) fig3-style figures for ALL nine NDB methods, one figure per method and dataset (COCO, NUS), in
alphabetical method order fixed before rendering: rows CURRENT, <method>-B2 (binary rerun), <method>-Q4 (15 x 4). Same queries / tie
permutation as fig3 (RNG replay inside fig3c.main). No official-test numbers. Usage: fig3d.py OUTDIR"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig3c as C  # noqa: E402
ORDER = ["bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc_paper"]


def main(out):
    os.makedirs(out, exist_ok=False); rec = {}
    for m in ORDER:
        C.B2 = {"coco": [(C.ndb(f"{m}_mscoco"), f"{m}-B2", None), (C.ndb(f"{m}_q4_mscoco"), f"{m}-Q4", None)],
                "nus": [(C.ndb(f"{m}_nuswide"), f"{m}-B2", None), (C.ndb(f"{m}_q4_nuswide"), f"{m}-Q4", None)]}
        C.main(os.path.join(out, m)); rec[m] = json.load(open(os.path.join(out, m, "fig3c_record.json")))["gates"]
    json.dump({"order": ORDER, "gates": rec}, open(os.path.join(out, "fig3d_index.json"), "x"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
