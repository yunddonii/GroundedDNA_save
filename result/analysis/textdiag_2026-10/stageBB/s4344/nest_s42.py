"""Nesting gate of the s4344 long runs (seed 42): the new stop-59 runs must equal the 11-27 VB2D0 / 11-25 FZ stop-44 runs on log.csv
rows of epochs 0..44 (the compared columns = every column of the old file) and on every tensor of epoch_ckpt/e004..e044.
Usage: nest_s42.py OUT.json   (exit 1 if any check fails)"""
import csv, json, sys, glob, torch
R = "/home/yschoi/GroundedDNA/result"
PAIRS = {"VB2D0": ("261127+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15VB2D0_N44_s42", "VB2D0L_N59_s42"),
         "FZ": ("261125+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15FZ_N44_s42", "FZL_N59_s42")}
out = {"pass": True}
for arm, (old, newtag) in PAIRS.items():
    o = glob.glob(f"{R}/{old}+*")[0]; n = glob.glob(f"{R}/*{newtag}+*")[0]
    ro = list(csv.DictReader(open(o + "/log.csv"))); rn = list(csv.DictReader(open(n + "/log.csv")))
    cols = list(ro[0].keys()); bad_rows = [i for i in range(45) if any(ro[i][c] != rn[i].get(c) for c in cols)]
    t = {}
    for e in range(4, 45, 5):
        a = torch.load(f"{o}/epoch_ckpt/e{e:03d}/model_state_dict.pth", map_location="cpu", weights_only=False)
        b = torch.load(f"{n}/epoch_ckpt/e{e:03d}/model_state_dict.pth", map_location="cpu", weights_only=False)
        t[f"e{e:03d}"] = set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    ok = not bad_rows and len(ro) >= 45 and all(t.values())
    out[arm] = {"old": o, "new": n, "rows_compared": 45, "columns": len(cols), "differing_rows": bad_rows, "tensors_equal": t, "pass": ok}
    out["pass"] &= ok
json.dump(out, open(sys.argv[1], "x"), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if out["pass"] else 1)
