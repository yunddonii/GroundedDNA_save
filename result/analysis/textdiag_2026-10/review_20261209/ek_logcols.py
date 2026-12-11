# Read-only: arm - BU0 deltas of log.csv columns that both arms compute with the same formula (post-hoc, descriptive).
import csv, glob, json, math, sys
R = "/home/yschoi/GroundedDNA/result/"
DS = {"coco": ("mscoco", "td1_coco_V6c1fK64apG0PSLT10W15", 44), "nus": ("nuswide", "td1_nus_V6fK64apG0PS", 9),
      "flickr": ("flickr25k", "td1_flickr_V6fK64apG0PS", 9)}
COLS = sys.argv[2].split(",")
arm = sys.argv[1]
def one(pat):
    m = glob.glob(R + "*" + pat + "+bs+64+e+60+*")
    assert len(m) == 1, (pat, m)
    return m[0]
def rows(d):
    with open(d + "/log.csv") as f:
        return {int(r["epoch"]): r for r in csv.DictReader(f)}
out = {}
for ds, (dn, pre, P) in DS.items():
    for ep_name, ep in (("P", P), ("L", 59)):
        for c in COLS:
            ds_ = []
            for s in (42, 43, 44):
                a = rows(one(f"{dn}_setting1_{pre}{arm}_N59_s{s}"))[ep][c]
                b = rows(one(f"{dn}_setting1_{pre}BU0_N59_s{s}"))[ep][c]
                ds_.append((float(a), float(b)))
            d = [a - b for a, b in ds_]
            assert all(math.isfinite(x) for x in d), (ds, ep, c)
            out.setdefault(c, []).append((ds, ep_name, sum(b for _, b in ds_) / 3, sum(a for a, _ in ds_) / 3, d))
for c, L in out.items():
    print("==", c)
    for ds, e, bm, am, d in L:
        n_up = sum(x > 0 for x in d); n_dn = sum(x < 0 for x in d)
        print(f"{ds:6s} {e} BU0 {bm:.4f} arm {am:.4f} d {'/'.join(f'{x:+.4f}' for x in d)} mean {sum(d)/3:+.4f} up{n_up} down{n_dn}")
