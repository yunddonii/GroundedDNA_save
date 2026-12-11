"""TE SR manifest builder (PREREGISTRATION_TE.md sections 2.2 / 5; derived from stageTF/sr/tf_sr_manifest.py, diff kept in
te_sr_manifest_vs_tf.diff: same entry record, same identity rules, same record schema "tf_sr_manifest/1" so that the stage-TF checker
stageTF/sr/tf_sr_check.py is reused byte-identically). Every checkpoint sha is computed from the file's BYTES; the run's runtime sidecar
must name the same sha, epoch and run / checkpoint; the entry's args.txt window must be the arm's window (gen_te.py WINDOW / ARM_WINDOW,
imported, single source) and full_range must be False (BU0: absent allowed).

Entries, in run order (90 = 3 datasets x 2 endpoints x 5 arms x 3 seeds):
  for each dataset (coco, nus, flickr), for each endpoint in the fixed order P, L (e059):
    BU0_<ds>_s<s>_e<ep>       s = 42, 43, 44  reference stored_code_gate = the stage-TW SR BU0 code of the same run / endpoint (bridge);
                                              arrays bitwise, legacy mAP@R within 1e-9; a failure stops the (dataset, endpoint) stream
    BU0TE{AD,AU,BD,BU}_<ds>_s<s>_e<ep>        reference new_run (stage-TE one-end run, args codon_input_mix top1)
Output codes: out/codes/<ds>/e<ep>/<ARM>_<ds>_s<seed>.npz (under stageTE/sr). Scoring: one v2.2 call per (dataset, endpoint, seed) with
the five codes and baseline BU0 (families AD / AU / BD / BU = that arm vs BU0, read from the same output).
Module globals G / ARMS / WINDOW / OUT_CODES are read at call time, so the precheck can replay build() on the stage-TF arms.
Usage: te_sr_manifest.py --out te_sr_manifest.json   (refuses to overwrite)"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CODES = os.path.join(HERE, "out", "codes")
TWCODES = os.path.join(TD, "stageTW", "sr", "out", "codes")
SUF = "+bs+64+e+60+proj_lr+0.001"
SEEDS = (42, 43, 44)
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}
EPOCHS = {"coco": (44, 59), "nus": (9, 59), "flickr": (9, 59)}      # P, L (fixed order)
_spec = importlib.util.spec_from_file_location("gen_te_for_te_sr", os.path.join(os.path.dirname(HERE), "gen_te.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
ARMS = (("BU0", "BU0", "top1"),) + tuple((a, a, "top1") for a in G.ARMS)
FAMILIES = {"AD": ("BU0TEAD", "BU0"), "AU": ("BU0TEAU", "BU0"), "BD": ("BU0TEBD", "BU0"), "BU": ("BU0TEBU", "BU0")}
N_ENTRIES = 90
WINDOW = {"BU0": dict(G.WINDOW), **{a: dict(G.ARM_WINDOW[a]) for a in G.ARMS}}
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
    raise SystemExit(f"[te-sr-manifest] no run folder in {path}")


def run_dir(ds, tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[te-sr-manifest] {tag}: {len(m)} run dirs")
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
        raise SystemExit(f"[te-sr-manifest] {ds} {arm} s{seed} e{ep}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[te-sr-manifest] {ds} {arm} s{seed} e{ep}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[te-sr-manifest] {ds} {arm} s{seed} e{ep}: runtime record names another run / checkpoint")
    args = os.path.join(epd, "args.txt")
    got = arg_value(args, "codon_input_mix")
    if got != mix:
        raise SystemExit(f"[te-sr-manifest] {ds} {arm} s{seed} e{ep}: args codon_input_mix {got!r}, expected {mix!r}")
    win = (arg_value(args, "routing_adaptive_topp_min"), arg_value(args, "routing_adaptive_topp_max"))
    fr = arg_value(args, "routing_adaptive_topp_full_range")     # BU0 (12-05) predates the TR flag: absent there = parser default False
    if win != tuple(WINDOW[arm][ds]) or not (fr == "False" or (arm == "BU0" and fr is None)):
        raise SystemExit(f"[te-sr-manifest] {ds} {arm} s{seed} e{ep}: args window {win} / full_range {fr!r}, expected {WINDOW[arm][ds]} / False (BU0: absent allowed)")
    nq, ng = N_POP[ds]
    return {"dataset": ds, "arm": arm, "seed": seed, "epoch": ep, "name": f"{arm}_{ds}_s{seed}_e{ep:03d}", "run_dir": rdir,
            "epoch_dir": epd, "checkpoint": ck, "checkpoint_sha256": ck_sha, "runtime": rt_p, "runtime_sha256": sha(rt_p),
            "args": args, "args_sha256": sha(args), "mix_expected": mix, "window_expected": list(WINDOW[arm][ds]),
            "config": os.path.join(rdir, "config.pt"), "config_sha256": sha(os.path.join(rdir, "config.pt")),
            "recorded_checkpoint_path": rt.get("checkpoint_path"), "timeout_s": 7200, "threads": 8, "n_query": nq, "n_gallery": ng,
            "role": ("primary" if ep == PRIMARY[ds] else "long"),
            "out_npz": os.path.join(out_codes, ds, f"e{ep:03d}", f"{arm}_{ds}_s{seed}.npz")}


def stored_ref(code, side_p, ck_sha, what):
    side = json.load(open(side_p))
    if side.get("npz_sha256") != sha(code) or side.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[te-sr-manifest] {what}: stored code / sidecar / checkpoint identity mismatch")
    return {"kind": "stored_code_gate", "code": code, "code_sha256": sha(code), "sidecar": side_p, "sidecar_sha256": sha(side_p),
            "legacy_mAP_at_R": side["legacy_mAP_at_R"], "checkpoint_sha256": side["checkpoint_sha256"],
            "source": "stage-TW SR scoring 2026-12-10 (BU0 code; bridged bitwise to the stageBI stored code there)"}


def build(result=RESULT, out_codes=OUT_CODES, twcodes=TWCODES):
    entries = []
    for ds in ("coco", "nus", "flickr"):
        dirs = {(a, s): run_dir(ds, f"td1_{ds}_{RECIPE[ds]}{tag}_N59_s{s}", result) for a, tag, _ in ARMS for s in SEEDS}
        for ep in EPOCHS[ds]:
            for a, _, mix in ARMS:
                for s in SEEDS:
                    x = entry(ds, a, s, ep, dirs[(a, s)], out_codes, mix=mix)
                    if a == "BU0":
                        c = os.path.join(twcodes, ds, f"e{ep:03d}", f"BU0_{ds}_s{s}.npz")
                        x["reference"] = stored_ref(c, os.path.splitext(c)[0] + ".json", x["checkpoint_sha256"], f"{ds} BU0 s{s} e{ep}")
                    else:
                        x["reference"] = {"kind": "new_run", "note": f"{a} run, first SR extraction"}
                    entries.append(x)
    assert len(entries) == 3 * 2 * len(ARMS) * len(SEEDS), len(entries)
    return {"schema": "tf_sr_manifest/1", "stage": "TE", "epochs": {k: list(v) for k, v in EPOCHS.items()}, "primary": PRIMARY,
            "families": FAMILIES, "windows": WINDOW,
            "purpose": "SR v2.2 scoring of the TE one-end window arms: AD / AU / BD / BU (BU0TE*) vs BU0, 3 datasets x 3 seeds, P + e059 "
                       "(never pooled); BU0 gated against the stage-TW stored codes (bridge) before the arms in each (dataset, endpoint) stream",
            "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[te-sr-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    if len(m["entries"]) != N_ENTRIES:
        print(f"[te-sr-manifest] {len(m['entries'])} entries, expected {N_ENTRIES}", file=sys.stderr)
        return 1
    with open(a.out + ".tmp", "x") as f:
        json.dump(m, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"[te-sr-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
