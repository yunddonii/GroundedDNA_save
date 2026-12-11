"""BI SR manifest builder (PREREGISTRATION_BI.md; adapted from stageT2CT/score/t2sr_manifest.py: same entry record, same identity rules).
Every checkpoint sha is computed from the file's BYTES; the run's runtime sidecar must name the same sha, epoch and run / checkpoint.

Entries, in run order (54 = 3 datasets x 2 endpoints x 3 arms x 3 seeds):
  for each dataset (coco, nus, flickr), for each endpoint in the fixed order P, L (e059):
    CURB_<ds>_s<s>_e<ep>    s = 42, 43, 44  reference stored_code_gate = the T2CT scoring's CURB code of the same run / endpoint
                                            (arrays bitwise, legacy mAP@R within 1e-9); a failure stops the (dataset, endpoint) stream
    BU0_<ds>_s<s>_e<ep>     s = 42, 43, 44  reference new_run (stageLRM BU0 run, args codon_input_mix top1)
    BU0TKE_<ds>_s<s>_e<ep>  s = 42, 43, 44  reference new_run (stageEK BU0TKE run, args codon_input_mix top1)
Output codes: out/codes/<ds>/e<ep>/<ARM>_<ds>_s<seed>.npz. Families scored separately: F1 = BU0 vs CURB, F2 = BU0TKE vs BU0.
Usage: bi_manifest.py --out bi_manifest.json   (refuses to overwrite)"""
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
T2CODES = os.path.join(TD, "stageT2CT", "score", "out", "codes")
SUF = "+bs+64+e+60+proj_lr+0.001"
SEEDS = (42, 43, 44)
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}
EPOCHS = {"coco": (44, 59), "nus": (9, 59), "flickr": (9, 59)}      # P, L (fixed order)
ARMS = (("CURB", "CURB", "top1"), ("BU0", "BU0", "top1"), ("BU0TKE", "BU0TKE", "top1"))
FAMILIES = {"F1": ("BU0", "CURB"), "F2": ("BU0TKE", "BU0")}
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
    raise SystemExit(f"[bi-manifest] no run folder in {path}")


def run_dir(ds, tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[bi-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def arg_value(p, key):
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m and m.group(1) == key:
            return line.rstrip("\n")[len(key):].lstrip("-")
    return None


def entry(ds, arm, seed, ep, rdir, out_codes=OUT_CODES, mix=None):
    epd = os.path.join(rdir, "epoch_ckpt", f"e{ep:03d}")
    ck = os.path.join(epd, "model_state_dict.pth")
    rt_p = ck + ".runtime.json"
    rt = json.load(open(rt_p))
    ck_sha = sha(ck)
    if rt.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[bi-manifest] {ds} {arm} s{seed} e{ep}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[bi-manifest] {ds} {arm} s{seed} e{ep}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[bi-manifest] {ds} {arm} s{seed} e{ep}: runtime record names another run / checkpoint")
    args = os.path.join(epd, "args.txt")
    got = arg_value(args, "codon_input_mix")
    if got != mix:
        raise SystemExit(f"[bi-manifest] {ds} {arm} s{seed} e{ep}: args codon_input_mix {got!r}, expected {mix!r}")
    nq, ng = N_POP[ds]
    return {"dataset": ds, "arm": arm, "seed": seed, "epoch": ep, "name": f"{arm}_{ds}_s{seed}_e{ep:03d}", "run_dir": rdir,
            "epoch_dir": epd, "checkpoint": ck, "checkpoint_sha256": ck_sha, "runtime": rt_p, "runtime_sha256": sha(rt_p),
            "args": args, "args_sha256": sha(args), "mix_expected": mix,
            "config": os.path.join(rdir, "config.pt"), "config_sha256": sha(os.path.join(rdir, "config.pt")),
            "recorded_checkpoint_path": rt.get("checkpoint_path"), "timeout_s": 7200, "threads": 8, "n_query": nq, "n_gallery": ng,
            "role": ("primary" if ep == PRIMARY[ds] else "long"),
            "out_npz": os.path.join(out_codes, ds, f"e{ep:03d}", f"{arm}_{ds}_s{seed}.npz")}


def stored_ref(code, side_p, ck_sha, what):
    side = json.load(open(side_p))
    if side.get("npz_sha256") != sha(code) or side.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[bi-manifest] {what}: stored code / sidecar / checkpoint identity mismatch")
    return {"kind": "stored_code_gate", "code": code, "code_sha256": sha(code), "sidecar": side_p, "sidecar_sha256": sha(side_p),
            "legacy_mAP_at_R": side["legacy_mAP_at_R"], "checkpoint_sha256": side["checkpoint_sha256"],
            "source": "T2CT scoring 2026-11-30 (CURB code, bridge)"}


def build(result=RESULT, out_codes=OUT_CODES, t2codes=T2CODES):
    entries = []
    for ds in ("coco", "nus", "flickr"):
        dirs = {(a, s): run_dir(ds, f"td1_{ds}_{RECIPE[ds]}{tag}_N59_s{s}", result) for a, tag, _ in ARMS for s in SEEDS}
        for ep in EPOCHS[ds]:
            for a, _, mix in ARMS:
                for s in SEEDS:
                    x = entry(ds, a, s, ep, dirs[(a, s)], out_codes, mix=mix)
                    if a == "CURB":
                        c = os.path.join(t2codes, ds, f"e{ep:03d}", f"CURB_{ds}_s{s}.npz")
                        x["reference"] = stored_ref(c, os.path.splitext(c)[0] + ".json", x["checkpoint_sha256"], f"{ds} CURB s{s} e{ep}")
                    else:
                        x["reference"] = {"kind": "new_run", "note": f"{a} run, first SR extraction"}
                    entries.append(x)
    assert len(entries) == 54, len(entries)
    return {"schema": "bi_manifest/1", "epochs": {k: list(v) for k, v in EPOCHS.items()}, "primary": PRIMARY, "families": FAMILIES,
            "purpose": "SR scoring of CURRENT-BU0: F1 BU0 vs CURB and F2 BU0TKE vs BU0 (never pooled), 3 datasets x 3 seeds, P + e059; "
                       "CURB gated against the T2CT codes (bridge) before BU0 / BU0TKE in each (dataset, endpoint) stream",
            "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[bi-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out + ".tmp", "x") as f:
        json.dump(m, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"[bi-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
