"""TCSR manifest builder (preparation; reads only run records, the attempt-2 records and the base BIOG mid-eval records).

TCSR = SR scoring, without training, of the existing COCO checkpoints of
  TC   (261028 ...V6c1fK64apG0PSTC_N44_s42/43/44, final checkpoint, epoch 44; = base + --cibhash_dynamic_tau_space centered)
  BASE (261022 ...V6c1fK64apG0PS_N44_s42/43/44, epoch_ckpt/e044, the matched v6 base of TC)
plus one POSITIVE-CONTROL re-extraction CTRL = CURRENT coco s42 e044, whose attempt-2 SR code file (f44f7eb0) must be
reproduced bitwise by the current tree. Entry order: CTRL first, then BASE / TC alternating by seed.
References:
  CTRL  attempt-2 code file + its extraction sidecar (legacy mAP@R) -- a GATE.
  BASE  the 10-30 stored BIOG offline mid-eval record. It predates the last edits of the BIOG wrapper (10-31 01:44) and the
        projection (10-30 22:33), so it is compared and REPORTED, not a gate.
  TC    no stored BIOG record (TC was scored on 10-28, before BIOG) -> historical comparison NA.
Usage: tcsr_manifest.py --out tcsr_manifest.json   (refuses to overwrite)
"""
import argparse
import hashlib
import json
import os
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CODES = os.path.join(HERE, "out", "codes")
CTRL_RUN = "261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42+bs+64+e+60+proj_lr+0.001"
CTRL_CODE = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125", "CURRENT_coco_s42.npz")
CTRL_SIDE = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125", "CURRENT_coco_s42.json")
CTRL_CODE_SHA = "f44f7eb00acfeb600e9d68bce7c58fcba9f289e15dfa9c1f2db42bf4591cdd98"
BASE_REF = os.path.join(TD, "stageRA", "postbio", "mideval", "coco_base_s{seed}_BIOG.json")
RUNS = [("CTRL", 42, CTRL_RUN, "epoch_ckpt/e044")]
for s in (42, 43, 44):
    RUNS.append(("BASE", s, f"261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s{s}+bs+64+e+60+proj_lr+0.001", "epoch_ckpt/e044"))
    RUNS.append(("TC", s, f"261028+mscoco_setting1_td1_coco_V6c1fK64apG0PSTC_N44_s{s}+bs+64+e+60+proj_lr+0.001", ""))


def run_rel(path):
    """'<run folder>/<sub path>' of a checkpoint / result path. Runs were trained under /home/yschoi/gdna_textdiag/result and
    later moved to /home/yschoi/GroundedDNA/result, so the records' absolute prefixes differ; the sha binding is the identity."""
    parts = os.path.normpath(str(path)).split(os.sep)
    for i, x in enumerate(parts):
        if "+mscoco_setting1_" in x:
            return "/".join(parts[i:])
    raise SystemExit(f"[tcsr-manifest] no run folder in {path}")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build():
    entries = []
    for arm, seed, run, sub in RUNS:
        run_dir = os.path.join(RESULT, run)
        epd = os.path.join(run_dir, sub) if sub else run_dir
        ck = os.path.join(epd, "model_state_dict.pth")
        rt_p = ck + ".runtime.json"
        rt = json.load(open(rt_p))
        if int(rt["checkpoint_epoch_zero_based"]) != 44:
            raise SystemExit(f"[tcsr-manifest] {arm} s{seed}: runtime epoch {rt['checkpoint_epoch_zero_based']} != 44")
        if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
            raise SystemExit(f"[tcsr-manifest] {arm} s{seed}: runtime record names another run / checkpoint")
        e = {"arm": arm, "dataset": "coco", "seed": seed, "name": f"{arm}_s{seed}", "run_dir": run_dir, "epoch_dir": epd,
             "checkpoint": ck, "checkpoint_sha256": rt["checkpoint_sha256"], "runtime": rt_p, "runtime_sha256": sha(rt_p),
             "args": os.path.join(epd, "args.txt"), "args_sha256": sha(os.path.join(epd, "args.txt")),
             "config": os.path.join(run_dir, "config.pt"), "config_sha256": sha(os.path.join(run_dir, "config.pt")),
             "recorded_checkpoint_path": rt.get("checkpoint_path"), "epoch": 44, "timeout_s": 7200, "threads": 8,
             "out_npz": os.path.join(OUT_CODES, f"{arm}_coco_s{seed}.npz")}
        if arm == "CTRL":
            side = json.load(open(CTRL_SIDE))
            if sha(CTRL_CODE) != CTRL_CODE_SHA or side.get("npz_sha256") != CTRL_CODE_SHA:
                raise SystemExit("[tcsr-manifest] CTRL attempt-2 code file / sidecar identity mismatch")
            e["reference"] = {"kind": "attempt2_code_gate", "code": CTRL_CODE, "code_sha256": CTRL_CODE_SHA,
                              "sidecar": CTRL_SIDE, "sidecar_sha256": sha(CTRL_SIDE),
                              "legacy_mAP_at_R": side["legacy_mAP_at_R"], "checkpoint_sha256": side["checkpoint_sha256"]}
            if side["checkpoint_sha256"] != e["checkpoint_sha256"]:
                raise SystemExit("[tcsr-manifest] CTRL checkpoint differs from the attempt-2 extraction's")
        elif arm == "BASE":
            p = BASE_REF.format(seed=seed)
            r = json.load(open(p))
            if run_rel(r["result_dir"]) != run_rel(epd) or int(r["epoch"]) != 44:
                raise SystemExit(f"[tcsr-manifest] BASE s{seed}: stored record result_dir/epoch differ")
            e["reference"] = {"kind": "historical_BIOG_report_only", "record": p, "record_sha256": sha(p),
                              "eval_mAP_at_R": r["eval_mAP_at_R"], "n_val": r["n_val"], "n_db": r["n_db"], "epoch": r["epoch"],
                              "note": "record 10-30 21:37-21:41 predates the BIOG wrapper (10-31 01:44) and projection "
                                      "(10-30 22:33) edits; compared and reported, not a gate"}
        else:
            e["reference"] = {"kind": "none", "note": "no stored BIOG record (TC scored 10-28, before BIOG); historical NA"}
        entries.append(e)
    return {"schema": "tcsr_manifest/1", "dataset": "coco",
            "purpose": "SR scoring without training: TC vs matched v6 base (3 seeds) + CURRENT s42 positive control",
            "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[tcsr-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out, "w") as f:
        json.dump(m, f, indent=1)
    print(f"[tcsr-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
