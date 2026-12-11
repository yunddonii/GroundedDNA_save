"""(2026-12-01, user order item 5) Flickr label-column identity against the OFFICIAL MIRFLICKR-25K concept annotations v0.80.
For each of the 24 columns of setting1/database.txt (23,000 rows; test.txt is not read), find the official annotation file
(potential or _r1) with the highest exact row agreement. Compares the best file with sr_data.FLICKR_COLUMNS (empirical order).
Usage: official_cols_check.py OUT.json   (refuses to overwrite)"""
import hashlib, json, os, re, sys
import numpy as np
ANN = "/home/yschoi/gdna_downloads/mirflickr25k_annotations_20261201/extracted"
DB = "/home/yschoi/GroundedDNA/dataset/Flickr25k/setting1/database.txt"
EMP = ["people", "plant_life", "car", "portrait", "female", "indoor", "night", "baby", "structures", "clouds",
       "tree", "flower", "transport", "animals", "water", "dog", "sunset", "male", "food", "sea", "lake",
       "river", "sky", "bird"]   # copied from stageSR/sr_data.py FLICKR_COLUMNS


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    rows = [l.split() for l in open(DB)]
    ids = np.array([int(re.search(r"im(\d+)\.jpg", r[0]).group(1)) for r in rows])
    Y = np.array([[int(x) for x in r[1:]] for r in rows], dtype=bool)
    assert len(set(ids.tolist())) == len(ids) and Y.shape[1] == 24
    files = sorted(f[:-4] for f in os.listdir(ANN) if f.endswith(".txt") and f != "README.txt")
    A = {}
    for f in files:
        s = set(int(x) for x in open(os.path.join(ANN, f + ".txt")).read().split())
        A[f] = np.isin(ids, list(s))
    cols = []
    for c in range(24):
        sc = sorted(((int((Y[:, c] == A[f]).sum()), f) for f in files), reverse=True)
        cols.append({"column": c, "n_pos": int(Y[:, c].sum()), "best_file": sc[0][1], "agree_rows": sc[0][0],
                     "mismatch_rows": len(ids) - sc[0][0], "second_file": sc[1][1], "second_agree_rows": sc[1][0],
                     "empirical_name": EMP[c], "equal_to_empirical": sc[0][1] == EMP[c]})
    rec = {"n_rows": len(ids), "database_txt_sha256": sha(DB), "annotation_dir": ANN,
           "annotation_files_sha256": {f: sha(os.path.join(ANN, f + ".txt")) for f in files},
           "columns": cols,
           "pass": all(x["mismatch_rows"] == 0 and x["equal_to_empirical"] for x in cols)}
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    for x in cols:
        print(f"{x['column']:2d} {x['empirical_name']:11s} -> {x['best_file']:11s} mismatches {x['mismatch_rows']}")
    print("PASS" if rec["pass"] else "FAIL")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
