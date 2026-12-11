"""TCRTSR manifest builder: SR scoring of the TCRT runs (B26 / TC26 x seeds 42 / 43 / 44, trained 2026-11-27 on the current source).
Adapted from stageSR/tcsr/tcsr_manifest.py. The one rule that failed TCSR is reversed: every checkpoint sha is computed from the
file's BYTES now; the run's runtime sidecar must name the same sha, the same epoch and the same run / checkpoint (else refused).

Entries, in run order:
  CTRL_s42_e044   CURRENT coco s42 epoch_ckpt/e044 (positive control; its attempt-2 SR code f44f7eb0 must be reproduced bitwise)
  then for epoch 44 (primary endpoint), 19, 4 (fixed sensitivity epochs, declared before any score):
    BASE_s<seed>_e<ep>  = run td1_coco_V6c1fK64apG0PSB26_N44_s<seed>,  epoch_ckpt/e<ep>
    TC_s<seed>_e<ep>    = run td1_coco_V6c1fK64apG0PSTC26_N44_s<seed>, epoch_ckpt/e<ep>
Output codes: out/codes/e<ep>/<ARM>_coco_s<seed>.npz (BASE / TC labels so the TCSR table logic is reused unchanged).
Usage: tcrtsr_manifest.py --out tcrtsr_manifest.json   (refuses to overwrite)"""
import argparse
import hashlib
import json
import os
import re
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr"
OUT_CODES = os.path.join(HERE, "out", "codes")
SUF = "+bs+64+e+60+proj_lr+0.001"
CTRL_RUN = "261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42" + SUF
CTRL_CODE = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125", "CURRENT_coco_s42.npz")
CTRL_SIDE = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125", "CURRENT_coco_s42.json")
CTRL_CODE_SHA = "f44f7eb00acfeb600e9d68bce7c58fcba9f289e15dfa9c1f2db42bf4591cdd98"
EPOCHS = (44, 19, 4)
SEEDS = (42, 43, 44)
ARMS = (("BASE", "B26"), ("TC", "TC26"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_rel(path):
    parts = os.path.normpath(str(path)).split(os.sep)
    for i, x in enumerate(parts):
        if "+mscoco_setting1_" in x:
            return "/".join(parts[i:])
    raise SystemExit(f"[tcrtsr-manifest] no run folder in {path}")


def run_dir(tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+mscoco_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[tcrtsr-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def entry(arm, seed, ep, rdir, out_codes=OUT_CODES):
    epd = os.path.join(rdir, "epoch_ckpt", f"e{ep:03d}")
    ck = os.path.join(epd, "model_state_dict.pth")
    rt_p = ck + ".runtime.json"
    rt = json.load(open(rt_p))
    ck_sha = sha(ck)                                              # from the BYTES (the TCSR lesson)
    if rt.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[tcrtsr-manifest] {arm} s{seed} e{ep}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[tcrtsr-manifest] {arm} s{seed} e{ep}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[tcrtsr-manifest] {arm} s{seed} e{ep}: runtime record names another run / checkpoint")
    return {"arm": arm, "dataset": "coco", "seed": seed, "epoch": ep, "name": f"{arm}_s{seed}_e{ep:03d}", "run_dir": rdir,
            "epoch_dir": epd, "checkpoint": ck, "checkpoint_sha256": ck_sha, "runtime": rt_p, "runtime_sha256": sha(rt_p),
            "args": os.path.join(epd, "args.txt"), "args_sha256": sha(os.path.join(epd, "args.txt")),
            "config": os.path.join(rdir, "config.pt"), "config_sha256": sha(os.path.join(rdir, "config.pt")),
            "recorded_checkpoint_path": rt.get("checkpoint_path"), "timeout_s": 7200, "threads": 8,
            "out_npz": os.path.join(out_codes, f"e{ep:03d}", f"{arm}_coco_s{seed}.npz")}


def build(result=RESULT, out_codes=OUT_CODES):
    e = entry("CTRL", 42, 44, os.path.join(result, CTRL_RUN), out_codes)
    side = json.load(open(CTRL_SIDE))
    if sha(CTRL_CODE) != CTRL_CODE_SHA or side.get("npz_sha256") != CTRL_CODE_SHA:
        raise SystemExit("[tcrtsr-manifest] CTRL attempt-2 code file / sidecar identity mismatch")
    if side["checkpoint_sha256"] != e["checkpoint_sha256"]:
        raise SystemExit("[tcrtsr-manifest] CTRL checkpoint differs from the attempt-2 extraction's")
    e["reference"] = {"kind": "attempt2_code_gate", "code": CTRL_CODE, "code_sha256": CTRL_CODE_SHA, "sidecar": CTRL_SIDE,
                      "sidecar_sha256": sha(CTRL_SIDE), "legacy_mAP_at_R": side["legacy_mAP_at_R"],
                      "checkpoint_sha256": side["checkpoint_sha256"]}
    entries = [e]
    dirs = {(a, s): run_dir(f"td1_coco_V6c1fK64apG0PS{tag}_N44_s{s}", result) for a, tag in ARMS for s in SEEDS}
    for ep in EPOCHS:
        for s in SEEDS:
            for a, _ in ARMS:
                x = entry(a, s, ep, dirs[(a, s)], out_codes)
                x["reference"] = {"kind": "new_run", "note": "TCRT 2026-11-27 run on the current source"}
                entries.append(x)
    return {"schema": "tcrtsr_manifest/1", "dataset": "coco", "epochs": list(EPOCHS), "primary_epoch": 44,
            "purpose": "SR scoring of TCRT: TC26 vs B26 (same current source), 3 seeds, e044 primary + e019 / e004 sensitivity, "
                       "CURRENT s42 positive control first", "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcrtsr-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out, "w") as f:
        json.dump(m, f, indent=1)
    print(f"[tcrtsr-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
