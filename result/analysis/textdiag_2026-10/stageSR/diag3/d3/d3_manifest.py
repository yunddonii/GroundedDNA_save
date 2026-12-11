"""D3 manifest builder (preparation; reads only run records: args.txt and each epoch checkpoint's runtime sidecar).

The nine stage-BB seed-42 runs (FZ / VB2 / VTB2 x Flickr / NUS / COCO; stageBB/out/<arm>/run/cells.txt, every cell rc 0).
Rows: every saved epoch checkpoint of each run; role "endpoint" for the fixed endpoint (epoch == stop_after_epoch: e009 for
Flickr / NUS, e044 for COCO), "trajectory" for the others. The checkpoint sha256 is the run's OWN runtime-sidecar record
(written at save time); the checkpoint bytes are not read here. Order: FZ first (the negative control fails first).

Usage: d3_manifest.py --out d3_manifest.json   (refuses to overwrite)
"""
import argparse
import hashlib
import json
import os
import re
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
STAGEBB_OUT = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/out"
RUNS = [  # (arm, dataset, run directory name)
    ("FZ", "flickr25k", "261125+flickr25k_setting1_td1_flickr_V6fK64apG0PSFZ_N9_s42+bs+64+e+60+proj_lr+0.001"),
    ("FZ", "nuswide", "261125+nuswide_setting1_td1_nus_V6fK64apG0PSFZ_N9_s42+bs+64+e+60+proj_lr+0.001"),
    ("FZ", "mscoco", "261125+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15FZ_N44_s42+bs+64+e+60+proj_lr+0.001"),
    ("VB2", "flickr25k", "261125+flickr25k_setting1_td1_flickr_V6fK64apG0PSVB2_N9_s42+bs+64+e+60+proj_lr+0.001"),
    ("VB2", "nuswide", "261125+nuswide_setting1_td1_nus_V6fK64apG0PSVB2_N9_s42+bs+64+e+60+proj_lr+0.001"),
    ("VB2", "mscoco", "261125+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15VB2_N44_s42+bs+64+e+60+proj_lr+0.001"),
    ("VTB2", "flickr25k", "261125+flickr25k_setting1_td1_flickr_V6fK64apG0PSVTB2_N9_s42+bs+64+e+60+proj_lr+0.001"),
    ("VTB2", "nuswide", "261125+nuswide_setting1_td1_nus_V6fK64apG0PSVTB2_N9_s42+bs+64+e+60+proj_lr+0.001"),
    ("VTB2", "mscoco", "261125+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15VTB2_N44_s42+bs+64+e+60+proj_lr+0.001"),
]
EXPECTED_ENDPOINT = {"flickr25k": 9, "nuswide": 9, "mscoco": 44}
ARGS_LINE = re.compile(r"^([A-Za-z0-9_]+)-+(.*)$")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def args_of(path):
    out = {}
    for line in open(path):
        m = ARGS_LINE.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def cell_rc(arm, tag):
    """rc recorded in stageBB/out/<arm>/run/cells.txt for this run tag (must be 0)."""
    p = os.path.join(STAGEBB_OUT, arm, "run", "cells.txt")
    for line in open(p):
        rc, _, t = line.strip().partition("|")
        if t == tag:
            return int(rc), sha(p)
    raise SystemExit(f"[d3-manifest] {tag} not in {p}")


def build():
    rows = []
    for arm, ds, name in RUNS:
        run = os.path.join(RESULT, name)
        tag = name.split("_setting1_")[1].split("+bs+")[0]
        rc, cells_sha = cell_rc(arm, tag)
        if rc != 0:
            raise SystemExit(f"[d3-manifest] {tag}: cells.txt rc {rc}")
        a = args_of(os.path.join(run, "args.txt"))
        stop = int(a["stop_after_epoch"])
        if stop != EXPECTED_ENDPOINT[ds]:
            raise SystemExit(f"[d3-manifest] {tag}: stop_after_epoch {stop} != fixed endpoint {EXPECTED_ENDPOINT[ds]}")
        eps = sorted(int(e[1:]) for e in os.listdir(os.path.join(run, "epoch_ckpt")) if re.fullmatch(r"e\d{3}", e))
        if stop not in eps:
            raise SystemExit(f"[d3-manifest] {tag}: no endpoint checkpoint e{stop:03d}")
        for e in eps:
            d = os.path.join(run, "epoch_ckpt", f"e{e:03d}")
            rt_p = os.path.join(d, "model_state_dict.pth.runtime.json")
            rt = json.load(open(rt_p))
            if int(rt["checkpoint_epoch_zero_based"]) != e:
                raise SystemExit(f"[d3-manifest] {rt_p}: epoch {rt['checkpoint_epoch_zero_based']} != {e}")
            # the epoch directory's own args.txt copy (written with the checkpoint) is the one bound to this row
            ap = os.path.join(d, "args.txt")
            rows.append({"arm": arm, "dataset": ds, "epoch": e, "role": "endpoint" if e == stop else "trajectory",
                         "run_tag": tag, "run_dir": run, "cells_txt_sha256": cells_sha,
                         "ckpt_path": os.path.join(d, "model_state_dict.pth"),
                         "ckpt_sha256_record": rt["checkpoint_sha256"], "ckpt_size_bytes": os.path.getsize(os.path.join(d, "model_state_dict.pth")),
                         "runtime_path": rt_p, "runtime_sha256": sha(rt_p), "args_path": ap, "args_sha256": sha(ap),
                         "cache_dir": a["siglip2_feature_cache_dir"]})
    return {"schema": "d3_manifest/1",
            "note": "stage-BB seed-42 FZ/VB2/VTB2 runs; checkpoint sha256 = each run's own runtime-sidecar record; "
                    "endpoint = stop_after_epoch (e009 Flickr/NUS, e044 COCO); trajectory = the other saved epochs (secondary)",
            "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[d3-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out, "w") as f:
        json.dump(m, f, indent=1)
    n_end = sum(r["role"] == "endpoint" for r in m["rows"])
    print(f"[d3-manifest] {len(m['rows'])} rows ({n_end} endpoints) -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
