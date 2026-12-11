"""(2026-11-30) CPD refit checks (training records only; reads no official data). Usage: check_cpdrf.py smoke|cells OUT_DIR
Per cell: exactly one run dir under /home/yschoi/GroundedDNA/result; rc 0 in OUT/cells.txt; the cell log has the trainer's
'[p0-stage2] OFFICIAL TEST ISOLATED' line; args.txt (dash-padded) has routing_plan_detach_pool True, use_gumbel_softmax False,
hash_target_mode siglip_cos, num_semantic_parts 5, val_split_ratio 0.0, selection_mode refit, the expected stop_after_epoch and
random_seed; log.csv has epochs 0..stop, every train_* value finite; model_state_dict.pth exists; cells: epoch_ckpt/e{stop:03d} exists.
Writes OUT/<mode>_ok.json (exclusive) only when every check passes."""
import csv, glob, json, math, os, re, sys
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"
C = "td1_coco_V6c1fK64apG0PSLT10W15CPDRF"; N = "td1_nus_V6fK64apG0PSCPDRF"; F = "td1_flickr_V6fK64apG0PSCPDRF"


def args_txt(p):
    d = {}
    for ln in open(p):
        m = re.match(r"^(\S+?)-{2,}(\S.*)$", ln.rstrip("\n"))
        if m:
            d[m.group(1)] = m.group(2)
    return d


def one(tag, stop, seed, out, endpoint):
    r = {"tag": tag}; dirs = glob.glob(os.path.join(R, f"*_{tag}{SUF}"))
    r["one_dir"] = len(dirs) == 1
    if not r["one_dir"]:
        r["ok"] = False; return r
    d = dirs[0]; r["dir"] = d
    rc = [ln.strip().split("|", 1)[0] for ln in open(os.path.join(out, "cells.txt")) if ln.strip().endswith("|" + tag)]
    r["rc0"] = rc == ["0"]
    r["isolated"] = "[p0-stage2] OFFICIAL TEST ISOLATED" in open(os.path.join(out, tag + ".log"), errors="replace").read()
    a = args_txt(os.path.join(d, "args.txt"))
    want = {"routing_plan_detach_pool": "True", "use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos", "num_semantic_parts": "5",
            "val_split_ratio": "0.0", "selection_mode": "refit", "stop_after_epoch": str(stop), "random_seed": str(seed)}
    r["args_bad"] = {k: a.get(k) for k, v in want.items() if a.get(k) != v}
    rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    r["epochs"] = [int(float(x["epoch"])) for x in rows]
    r["epochs_ok"] = r["epochs"] == list(range(stop + 1))
    vals = [x[k] for x in rows for k in x if k.startswith("train_") and x[k] not in ("", None)]
    r["finite"] = bool(vals) and all(math.isfinite(float(v)) for v in vals)
    r["final_weights"] = os.path.isfile(os.path.join(d, "model_state_dict.pth"))
    r["endpoint"] = (not endpoint) or os.path.isdir(os.path.join(d, "epoch_ckpt", f"e{stop:03d}"))
    r["ok"] = all([r["rc0"], r["isolated"], not r["args_bad"], r["epochs_ok"], r["finite"], r["final_weights"], r["endpoint"]])
    return r


def main():
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "smoke":
        spec = [(f"{C}_smoke1_s42", 1, 42, False)]
    else:
        spec = [(f"{C}_N44_s{s}", 44, s, True) for s in (42, 43, 44)] + [(f"{x}_N9_s{s}", 9, s, True) for x in (N, F) for s in (42, 43, 44)]
    res = [one(t, st, sd, out, ep) for t, st, sd, ep in spec]
    for r in res:
        print(("PASS " if r["ok"] else "FAIL ") + json.dumps({k: v for k, v in r.items() if k not in ("epochs",)}))
    ok = all(r["ok"] for r in res)
    if ok:
        with open(os.path.join(out, f"{mode}_ok.json"), "x") as f:
            json.dump({"mode": mode, "cells": res}, f, indent=1)
    print(f"{mode}: {sum(r['ok'] for r in res)}/{len(res)} pass")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
