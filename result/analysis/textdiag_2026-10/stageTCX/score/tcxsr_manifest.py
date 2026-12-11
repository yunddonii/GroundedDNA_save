"""TCX SR manifest builder (PREREGISTRATION_TCX.md §4 + AMEND1). Adapted from stageSR/tcrtsr/tcrtsr_manifest.py; dataset-aware.
Every checkpoint sha is computed from the file's BYTES; the run's runtime sidecar must name the same sha, epoch and run / checkpoint.

Entries, in run order (63):
  for each dataset in (coco, nus, flickr):
    CTRL_<ds>_s42_e<P>   the 11-24 CPD s42 run, epoch_ckpt/e<P> (positive control: its attempt-2 SR code must be reproduced bitwise
                          and its legacy mAP@R must equal the attempt-2 sidecar's)
    then for each endpoint of that dataset in the fixed order P, L (e059), early (COCO e019, e004; NUS / Flickr e004):
      BASE_<ds>_s<seed>_e<ep> = run td1_<ds>_<recipe>CPDXB_N59_s<seed>, epoch_ckpt/e<ep>
      TC_<ds>_s<seed>_e<ep>   = run td1_<ds>_<recipe>CPDXT_N59_s<seed>, epoch_ckpt/e<ep>
Output codes: out/codes/<ds>/e<ep>/<ARM>_<ds>_s<seed>.npz.
Usage: tcxsr_manifest.py --out tcxsr_manifest.json   (refuses to overwrite)"""
import argparse
import hashlib
import json
import os
import re
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CODES = os.path.join(HERE, "out", "codes")
A2 = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125")
SUF = "+bs+64+e+60+proj_lr+0.001"
SEEDS = (42, 43, 44)
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}
EPOCHS = {"coco": (44, 59, 19, 4), "nus": (9, 59, 4), "flickr": (9, 59, 4)}      # P, L, early (fixed order)
ARMS = (("BASE", "XB"), ("TC", "XT"))
N_POP = {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}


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
    raise SystemExit(f"[tcxsr-manifest] no run folder in {path}")


def run_dir(ds, tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[tcxsr-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def entry(ds, arm, seed, ep, rdir, out_codes=OUT_CODES, name=None):
    epd = os.path.join(rdir, "epoch_ckpt", f"e{ep:03d}")
    ck = os.path.join(epd, "model_state_dict.pth")
    rt_p = ck + ".runtime.json"
    rt = json.load(open(rt_p))
    ck_sha = sha(ck)
    if rt.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[tcxsr-manifest] {ds} {arm} s{seed} e{ep}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[tcxsr-manifest] {ds} {arm} s{seed} e{ep}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[tcxsr-manifest] {ds} {arm} s{seed} e{ep}: runtime record names another run / checkpoint")
    nq, ng = N_POP[ds]
    return {"dataset": ds, "arm": arm, "seed": seed, "epoch": ep, "name": name or f"{arm}_{ds}_s{seed}_e{ep:03d}", "run_dir": rdir,
            "epoch_dir": epd, "checkpoint": ck, "checkpoint_sha256": ck_sha, "runtime": rt_p, "runtime_sha256": sha(rt_p),
            "args": os.path.join(epd, "args.txt"), "args_sha256": sha(os.path.join(epd, "args.txt")),
            "config": os.path.join(rdir, "config.pt"), "config_sha256": sha(os.path.join(rdir, "config.pt")),
            "recorded_checkpoint_path": rt.get("checkpoint_path"), "timeout_s": 7200, "threads": 8, "n_query": nq, "n_gallery": ng,
            "role": ("primary" if ep == PRIMARY[ds] else ("long" if ep == 59 else "early")),
            "out_npz": os.path.join(out_codes, ds, f"e{ep:03d}", f"{arm}_{ds}_s{seed}.npz")}


def build(result=RESULT, out_codes=OUT_CODES, a2=A2):
    entries = []
    for ds in ("coco", "nus", "flickr"):
        code, side_p = os.path.join(a2, f"CPD_{ds}_s42.npz"), os.path.join(a2, f"CPD_{ds}_s42.json")
        side = json.load(open(side_p))
        ref_rd = os.path.join(result, f"261124+{DSNAME[ds]}_setting1_td1_{ds}_{RECIPE[ds]}CPD_N{PRIMARY[ds]}_s42{SUF}")
        e = entry(ds, "CTRL", 42, PRIMARY[ds], ref_rd, out_codes, name=f"CTRL_{ds}_s42_e{PRIMARY[ds]:03d}")
        if side.get("npz_sha256") != sha(code) or side["checkpoint_sha256"] != e["checkpoint_sha256"]:
            raise SystemExit(f"[tcxsr-manifest] {ds} CTRL: attempt-2 code / sidecar / checkpoint identity mismatch")
        e["reference"] = {"kind": "attempt2_code_gate", "code": code, "code_sha256": sha(code), "sidecar": side_p,
                          "sidecar_sha256": sha(side_p), "legacy_mAP_at_R": side["legacy_mAP_at_R"], "checkpoint_sha256": side["checkpoint_sha256"]}
        entries.append(e)
        dirs = {(a, s): run_dir(ds, f"td1_{ds}_{RECIPE[ds]}CPD{tag}_N59_s{s}", result) for a, tag in ARMS for s in SEEDS}
        for ep in EPOCHS[ds]:
            for s in SEEDS:
                for a, _ in ARMS:
                    x = entry(ds, a, s, ep, dirs[(a, s)], out_codes)
                    x["reference"] = {"kind": "new_run", "note": "TCX 2026-11-28 run on the current source"}
                    entries.append(x)
    assert len(entries) == 63, len(entries)
    return {"schema": "tcxsr_manifest/1", "epochs": {k: list(v) for k, v in EPOCHS.items()}, "primary": PRIMARY,
            "purpose": "SR scoring of TCX: TC (centered tau) vs BASE (CPD), 3 datasets x 3 seeds, primary + e059 + early endpoints, "
                       "one CPD s42 positive control per dataset first", "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcxsr-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out + ".tmp", "w") as f:
        json.dump(m, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"[tcxsr-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
