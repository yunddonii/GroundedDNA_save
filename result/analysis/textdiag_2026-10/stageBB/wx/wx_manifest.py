"""(v3, 2026-11-27, supervision fa18c088 W2b: + the train list dataset_dir/<dataset>/<setting>/train.txt that WD.build_trainset reads,
 as train_list + sha and in the read set; v2 kept in v2_preserved/)
(v2, 2026-11-27, supervision 78e8d221 X2: + config.pt, the full cache read set, n_opt_rows)
WX manifest: the six entries of wx_diag.py with byte identities. CTRL_<ds> first (positive control), then VTB2_<ds>.
Every checkpoint sha is computed from the BYTES and must equal the run's runtime sidecar (else refused); epoch from the sidecar must be
the fixed endpoint (COCO 44, NUS 9, Flickr 9). Text arrays and opt_train rows come from the run's _pfx10t cache (CTRL: the VB2 run's
_pfx10 cache + "t", as E-T2 side B); the whitening npz is the run's own args.text_whiten_npz.
Usage: wx_manifest.py --out wx_manifest.json   (refuses to overwrite)"""
import argparse
import hashlib
import json
import os
import re
import sys

R = "/home/yschoi/GroundedDNA/result"
HERE = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/wx"
SUF = "+bs+64+e+60+proj_lr+0.001"
RUNS = [("CTRL", "coco", "td1_coco_V6c1fK64apG0PSLT10W15VB2_N44_s42", 44), ("CTRL", "nus", "td1_nus_V6fK64apG0PSVB2_N9_s42", 9),
        ("CTRL", "flickr", "td1_flickr_V6fK64apG0PSVB2_N9_s42", 9), ("VTB2", "coco", "td1_coco_V6c1fK64apG0PSLT10W15VTB2_N44_s42", 44),
        ("VTB2", "nus", "td1_nus_V6fK64apG0PSVTB2_N9_s42", 9), ("VTB2", "flickr", "td1_flickr_V6fK64apG0PSVTB2_N9_s42", 9)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def args_val(d, key):
    for line in open(os.path.join(d, "args.txt")):
        m = re.match(r"^([A-Za-z0-9_]+)-{2,}(.*)$", line.rstrip("\n"))
        if m and m.group(1) == key:
            return m.group(2)
    raise SystemExit(f"[wx-manifest] {key} not in {d}/args.txt")


def run_dir(tag, result=R):
    pat = re.compile(r"^\d{6}\+[a-z0-9]+_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(x for x in os.listdir(result) if pat.match(x))
    if len(m) != 1:
        raise SystemExit(f"[wx-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def entry(kind, ds, tag, ep, result=R, out_dir=os.path.join(HERE, "out")):
    d = run_dir(tag, result)
    ck = os.path.join(d, "model_state_dict.pth")
    rt = json.load(open(ck + ".runtime.json"))
    cs = sha(ck)
    if rt.get("checkpoint_sha256") != cs:
        raise SystemExit(f"[wx-manifest] {tag}: runtime sidecar sha != checkpoint bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[wx-manifest] {tag}: epoch {rt.get('checkpoint_epoch_zero_based')} != {ep}")
    cache = args_val(d, "siglip2_feature_cache_dir").rstrip("/")
    if kind == "CTRL":
        assert cache.endswith("_pfx10"), cache
        cache = cache + "t"
    assert cache.endswith("_pfx10t"), cache
    e = {"name": f"{kind}_{ds}", "kind": kind, "dataset": ds, "tag": tag, "epoch": ep, "run_dir": d, "checkpoint": ck,
         "checkpoint_sha256": cs, "runtime": ck + ".runtime.json", "args": os.path.join(d, "args.txt"),
         "config": os.path.join(d, "config.pt"), "cache": cache,
         "whiten_npz": args_val(d, "text_whiten_npz"), "text_part": os.path.join(cache, "text_part.f16.npy"),
         "text_prefix_l10": os.path.join(cache, "text_prefix_l10.f16.npy"), "text_prefix_mask": os.path.join(cache, "text_prefix_mask.bool.npy"),
         "text_prefix_eos": os.path.join(cache, "text_prefix_eos.i16.npy"), "opt_rows": os.path.join(cache, "opt_train_rows.npy"),
         "out": os.path.join(out_dir, f"WX_{kind}_{ds}.json")}
    e["train_list"] = os.path.join(args_val(d, "dataset_dir"), args_val(d, "dataset"), args_val(d, "setting"), "train.txt")   # (v3 W2b)
    for k in ("runtime", "args", "config", "whiten_npz", "text_part", "text_prefix_l10", "text_prefix_mask", "text_prefix_eos", "opt_rows",
              "train_list"):
        e[f"{k}_sha256"] = sha(e[k])
    # (v2, supervision 78e8d221 X2) the whole read set of Part A / Part B: every regular file of the cache the model and the training
    # dataset read (incl. the paired visual prefixes / globals the gradient forward consumes) + the caption cache path from args
    files = sorted(os.path.join(cache, f) for f in os.listdir(cache) if os.path.isfile(os.path.join(cache, f)))
    q = args_val(d, "qwen_text_cache_path")
    if os.path.isfile(q):
        files.append(q)
    files.append(e["train_list"])                                     # (v3 W2b) read in file order by load_dataset
    e["read_set"] = {f: _memo_sha(f) for f in files}
    import numpy as np
    e["n_opt_rows"] = int(len(np.load(e["opt_rows"])))
    return e


_MEMO = {}


def _memo_sha(p):
    if p not in _MEMO:
        _MEMO[p] = sha(p)
    return _MEMO[p]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[wx-manifest] {a.out} exists; refusing", file=sys.stderr)
        return 1
    m = {"schema": "wx_manifest/1", "entries": [entry(*r) for r in RUNS]}
    json.dump(m, open(a.out, "x"), indent=1)
    print(f"[wx-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
