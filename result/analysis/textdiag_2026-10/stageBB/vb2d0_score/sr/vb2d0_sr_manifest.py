"""VB2D0 SR manifest builder (2026-11-27; contract VB2D0_SCORING_PRENOTE_20261127.md 144c1653). Adapted from stageSR/tcrtsr/tcrtsr_manifest.py:
every checkpoint sha is computed from the file's BYTES and must equal the run's runtime sidecar (sha, epoch, run / checkpoint).

Entries, in run order (fixed endpoints only: COCO e044, NUS e009, Flickr e009; seed 42):
  CTRL_coco_s42_e044   CURRENT coco s42 epoch_ckpt/e044: positive control, its attempt-2 SR code f44f7eb0 must be reproduced bitwise
  then for coco, nus, flickr:  FZ, VB2 (the 11-25 cells; comparators), VB2D0 (the 11-27 cells)
    reference kind "mideval_gate": the D-a mideval output of the SAME epoch checkpoint (stageBB/out/<arm>/mideval, or
    stageBB/d0/out/VB2D0/mideval for VB2D0): its result_dir must be the entry's epoch dir and its epoch the endpoint; the extraction's
    legacy mAP@R must equal its eval_mAP_at_R (the V4 cross-check, here for the suffix path, which SR has not extracted before).
Output codes: out/codes/<ds>/<ARM>_<ds>_s42.npz.
Usage: vb2d0_sr_manifest.py --out vb2d0_sr_manifest.json   (refuses to overwrite)"""
import argparse
import hashlib
import json
import os
import re
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
BB = os.path.join(TD, "stageBB")
HERE = os.path.join(BB, "vb2d0_score", "sr")
OUT_CODES = os.path.join(HERE, "out", "codes")
SUF = "+bs+64+e+60+proj_lr+0.001"
CTRL_RUN = "261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42" + SUF
CTRL_CODE = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125", "CURRENT_coco_s42.npz")
CTRL_SIDE = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125", "CURRENT_coco_s42.json")
CTRL_CODE_SHA = "f44f7eb00acfeb600e9d68bce7c58fcba9f289e15dfa9c1f2db42bf4591cdd98"
DS = {"coco": dict(seg="mscoco", tag="td1_coco_V6c1fK64apG0PSLT10W15{arm}_N44_s42", ep=44, grp="coco_T10W15", nq=1000, ng=9000, tmo=7200),
      "nus": dict(seg="nuswide", tag="td1_nus_V6fK64apG0PS{arm}_N9_s42", ep=9, grp="nus_base", nq=1050, ng=9450, tmo=7200),
      "flickr": dict(seg="flickr25k", tag="td1_flickr_V6fK64apG0PS{arm}_N9_s42", ep=9, grp="flickr25k_base", nq=500, ng=4500, tmo=3600)}
ARMS = ("FZ", "VB2", "VB2D0")
MIDEVAL = {"FZ": os.path.join(BB, "out", "FZ", "mideval"), "VB2": os.path.join(BB, "out", "VB2", "mideval"),
           "VB2D0": os.path.join(BB, "d0", "out", "VB2D0", "mideval")}
CTRL_N = (1000, 9000)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_rel(path):
    parts = os.path.normpath(str(path)).split(os.sep)
    for i, x in enumerate(parts):
        if re.search(r"\+(mscoco|nuswide|flickr25k)_setting1_", x):
            return "/".join(parts[i:])
    raise SystemExit(f"[vb2d0-sr-manifest] no run folder in {path}")


def run_dir(seg, tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+" + re.escape(seg) + r"_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[vb2d0-sr-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def entry(name, arm, ds, ep, rdir, nq, ng, tmo, out_npz):
    epd = os.path.join(rdir, "epoch_ckpt", f"e{ep:03d}")
    ck = os.path.join(epd, "model_state_dict.pth")
    rt_p = ck + ".runtime.json"
    rt = json.load(open(rt_p))
    ck_sha = sha(ck)                                              # from the BYTES
    if rt.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[vb2d0-sr-manifest] {name}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[vb2d0-sr-manifest] {name}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[vb2d0-sr-manifest] {name}: runtime record names another run / checkpoint")
    return {"name": name, "arm": arm, "dataset": ds, "seed": 42, "epoch": ep, "run_dir": rdir, "epoch_dir": epd, "checkpoint": ck,
            "checkpoint_sha256": ck_sha, "runtime": rt_p, "runtime_sha256": sha(rt_p), "args": os.path.join(epd, "args.txt"),
            "args_sha256": sha(os.path.join(epd, "args.txt")), "config": os.path.join(rdir, "config.pt"),
            "config_sha256": sha(os.path.join(rdir, "config.pt")), "recorded_checkpoint_path": rt.get("checkpoint_path"),
            "n_query": nq, "n_gallery": ng, "timeout_s": tmo, "threads": 8, "out_npz": out_npz}


def mideval_ref(arm, ds, e):
    p = os.path.join(MIDEVAL[arm], f"{DS[ds]['grp']}_s42.json")
    j = json.load(open(p))
    if os.path.normpath(str(j.get("result_dir"))) != os.path.normpath(e["epoch_dir"]):
        raise SystemExit(f"[vb2d0-sr-manifest] {e['name']}: mideval result_dir is not the entry's epoch dir")
    if j.get("epoch") != e["epoch"]:
        raise SystemExit(f"[vb2d0-sr-manifest] {e['name']}: mideval epoch {j.get('epoch')} != {e['epoch']}")
    v = j.get("eval_mAP_at_R")
    if not isinstance(v, float):
        raise SystemExit(f"[vb2d0-sr-manifest] {e['name']}: mideval eval_mAP_at_R missing")
    return {"kind": "mideval_gate", "mideval": p, "mideval_sha256": sha(p), "eval_mAP_at_R": v}


def build(result=RESULT, out_codes=OUT_CODES):
    e = entry("CTRL_coco_s42_e044", "CTRL", "coco", 44, os.path.join(result, CTRL_RUN), *CTRL_N, 7200,
              os.path.join(out_codes, "coco", "CTRL_coco_s42.npz"))
    side = json.load(open(CTRL_SIDE))
    if sha(CTRL_CODE) != CTRL_CODE_SHA or side.get("npz_sha256") != CTRL_CODE_SHA:
        raise SystemExit("[vb2d0-sr-manifest] CTRL attempt-2 code file / sidecar identity mismatch")
    if side["checkpoint_sha256"] != e["checkpoint_sha256"]:
        raise SystemExit("[vb2d0-sr-manifest] CTRL checkpoint differs from the attempt-2 extraction's")
    e["reference"] = {"kind": "attempt2_code_gate", "code": CTRL_CODE, "code_sha256": CTRL_CODE_SHA, "sidecar": CTRL_SIDE,
                      "sidecar_sha256": sha(CTRL_SIDE), "legacy_mAP_at_R": side["legacy_mAP_at_R"],
                      "checkpoint_sha256": side["checkpoint_sha256"]}
    entries = [e]
    for ds, d in DS.items():
        for arm in ARMS:
            x = entry(f"{arm}_{ds}_s42_e{d['ep']:03d}", arm, ds, d["ep"], run_dir(d["seg"], d["tag"].format(arm=arm), result),
                      d["nq"], d["ng"], d["tmo"], os.path.join(out_codes, ds, f"{arm}_{ds}_s42.npz"))
            x["reference"] = mideval_ref(arm, ds, x)
            entries.append(x)
    return {"schema": "vb2d0_sr_manifest/1", "datasets": list(DS), "endpoints": {k: v["ep"] for k, v in DS.items()},
            "contrasts": {"primary": "VB2D0 - VB2", "secondary": "VB2D0 - FZ"}, "flickr": "provisional (reported, excluded from reading)",
            "contract": "stageBB/d0/VB2D0_SCORING_PRENOTE_20261127.md 144c1653", "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[vb2d0-sr-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out, "x") as f:
        json.dump(m, f, indent=1)
    print(f"[vb2d0-sr-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
