"""T2CT SR manifest builder (PREREGISTRATION_T2CT 74d5679a §3 G-reuse + §4; adapted from stageTCX/score/tcxsr_manifest.py: same entry
record, same identity rules). Every checkpoint sha is computed from the file's BYTES; the run's runtime sidecar must name the same sha,
epoch and run / checkpoint. Built only after both T2 runs ended (it hashes their checkpoints); refuses a missing run.

Entries, in run order (126 = 50 COCO + 38 NUS + 38 Flickr):
  for each dataset (coco, nus, flickr):
    CTRLCUR_<ds>_s42_e<P>  the old CURRENT s42 run (the G-nest reference), epoch_ckpt/e<P>: its attempt-2 SR code must be reproduced
                           bitwise and its legacy mAP@R must equal the attempt-2 sidecar's (positive control, gate)
    CTRLCPD_<ds>_s42_e<P>  the 11-24 CPD s42 run, the same gate against its attempt-2 code
    then for each endpoint in the fixed order P, L (e059), early (COCO e019, e004; NUS / Flickr e004), for s in 42 / 43 / 44:
      CURB_<ds>_s<s>   CUR-B run (11-29)        reference new_run; at P a REPORT-ONLY comparison with the attempt-2 CURRENT s<s> code
                                                 (G-nest found the e<P> tensors bit-identical; never a gate)
      CURT2_<ds>_s<s>  CUR-T2 run (11-30)       reference new_run; args codon_input_mix must be top2_weighted
      CPDB_<ds>_s<s>   TCX BASE XB run (11-28)  reference stored_code_gate = the G-reuse bridge: arrays bitwise = the TCX scoring's
                                                 code of the same run / endpoint and legacy mAP@R = its sidecar (gate; a failure stops)
      CPDT2_<ds>_s<s>  CPD-T2 run (11-30)       reference new_run; args codon_input_mix must be top2_weighted
Output codes: out/codes/<ds>/e<ep>/<ARM>_<ds>_s<seed>.npz. The two families are scored separately: CURT2 vs CURB, CPDT2 vs CPDB.
Usage: t2sr_manifest.py --out t2sr_manifest.json   (refuses to overwrite)"""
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
GREUSE = os.path.join(TD, "stageT2CT", "manifests", "GREUSE_MANIFEST.json")
GREUSE_SHA = "18f533c4d7b8e9a38bf6218e3869997939f04d395cc78ee4465383f80a3e6ff1"
SUF = "+bs+64+e+60+proj_lr+0.001"
SEEDS = (42, 43, 44)
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}
EPOCHS = {"coco": (44, 59, 19, 4), "nus": (9, 59, 4), "flickr": (9, 59, 4)}      # P, L, early (fixed order)
ARMS = (("CURB", "CURB", "top1"), ("CURT2", "CURT2", "top2_weighted"), ("CPDB", "CPDXB", None), ("CPDT2", "CPDT2", "top2_weighted"))
FAMILIES = {"CUR": ("CURT2", "CURB"), "CPD": ("CPDT2", "CPDB")}
N_POP = {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}
OLD_CURRENT = {"coco": "261031", "nus": "261022", "flickr": "261022"}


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
    raise SystemExit(f"[t2sr-manifest] no run folder in {path}")


def run_dir(ds, tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[t2sr-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def arg_value(p, key):
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m and m.group(1) == key:
            return line.rstrip("\n")[len(key):].lstrip("-")
    return None


def entry(ds, arm, seed, ep, rdir, out_codes=OUT_CODES, name=None, mix=None):
    epd = os.path.join(rdir, "epoch_ckpt", f"e{ep:03d}")
    ck = os.path.join(epd, "model_state_dict.pth")
    rt_p = ck + ".runtime.json"
    rt = json.load(open(rt_p))
    ck_sha = sha(ck)
    if rt.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[t2sr-manifest] {ds} {arm} s{seed} e{ep}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[t2sr-manifest] {ds} {arm} s{seed} e{ep}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[t2sr-manifest] {ds} {arm} s{seed} e{ep}: runtime record names another run / checkpoint")
    args = os.path.join(epd, "args.txt")
    got = arg_value(args, "codon_input_mix")
    if got != mix:
        raise SystemExit(f"[t2sr-manifest] {ds} {arm} s{seed} e{ep}: args codon_input_mix {got!r}, expected {mix!r}")
    nq, ng = N_POP[ds]
    return {"dataset": ds, "arm": arm, "seed": seed, "epoch": ep, "name": name or f"{arm}_{ds}_s{seed}_e{ep:03d}", "run_dir": rdir,
            "epoch_dir": epd, "checkpoint": ck, "checkpoint_sha256": ck_sha, "runtime": rt_p, "runtime_sha256": sha(rt_p),
            "args": args, "args_sha256": sha(args), "mix_expected": mix,
            "config": os.path.join(rdir, "config.pt"), "config_sha256": sha(os.path.join(rdir, "config.pt")),
            "recorded_checkpoint_path": rt.get("checkpoint_path"), "timeout_s": 7200, "threads": 8, "n_query": nq, "n_gallery": ng,
            "role": ("primary" if ep == PRIMARY[ds] else ("long" if ep == 59 else "early")),
            "out_npz": os.path.join(out_codes, ds, f"e{ep:03d}", f"{arm}_{ds}_s{seed}.npz")}


def stored_ref(kind, code, side_p, ck_sha, what):
    side = json.load(open(side_p))
    if side.get("npz_sha256") != sha(code) or side.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[t2sr-manifest] {what}: stored code / sidecar / checkpoint identity mismatch")
    return {"kind": kind, "code": code, "code_sha256": sha(code), "sidecar": side_p, "sidecar_sha256": sha(side_p),
            "legacy_mAP_at_R": side["legacy_mAP_at_R"], "checkpoint_sha256": side["checkpoint_sha256"]}


def build(result=RESULT, out_codes=OUT_CODES, a2=A2, greuse=GREUSE, greuse_sha=GREUSE_SHA):
    if sha(greuse) != greuse_sha:
        raise SystemExit("[t2sr-manifest] GREUSE_MANIFEST.json is not the recorded file")
    G = {(e["dataset"], e["seed"]): e for e in json.load(open(greuse))["entries"]}
    entries = []
    for ds in ("coco", "nus", "flickr"):
        P = PRIMARY[ds]
        for nm, kind_run, code_stem in (("CTRLCUR", f"{OLD_CURRENT[ds]}+{DSNAME[ds]}_setting1_td1_{ds}_{RECIPE[ds]}_N{P}_s42{SUF}", "CURRENT"),
                                        ("CTRLCPD", f"261124+{DSNAME[ds]}_setting1_td1_{ds}_{RECIPE[ds]}CPD_N{P}_s42{SUF}", "CPD")):
            e = entry(ds, nm, 42, P, os.path.join(result, kind_run), out_codes, name=f"{nm}_{ds}_s42_e{P:03d}", mix=None)   # old args: no key
            e["reference"] = stored_ref("attempt2_code_gate", os.path.join(a2, f"{code_stem}_{ds}_s42.npz"),
                                        os.path.join(a2, f"{code_stem}_{ds}_s42.json"), e["checkpoint_sha256"], f"{ds} {nm}")
            entries.append(e)
        dirs = {(a, s): run_dir(ds, f"td1_{ds}_{RECIPE[ds]}{tag}_N59_s{s}", result) for a, tag, _ in ARMS for s in SEEDS}
        for ep in EPOCHS[ds]:
            for s in SEEDS:
                for a, _, mix in ARMS:
                    x = entry(ds, a, s, ep, dirs[(a, s)], out_codes, mix=mix)
                    if a == "CPDB":
                        g = G[(ds, s)]
                        assert g["run"] == dirs[(a, s)], (ds, s, g["run"])
                        c = g["tcx_sr_codes"][f"e{ep:03d}"]
                        if sha(c["path"]) != c["sha256"]:
                            raise SystemExit(f"[t2sr-manifest] {ds} CPDB s{s} e{ep}: TCX code changed since the G-reuse manifest")
                        x["reference"] = stored_ref("stored_code_gate", c["path"], os.path.splitext(c["path"])[0] + ".json",
                                                    x["checkpoint_sha256"], f"{ds} CPDB s{s} e{ep}")
                        x["reference"]["source"] = "TCX scoring 2026-11-29 (G-reuse bridge)"
                    else:
                        x["reference"] = {"kind": "new_run", "note": f"{a} run on the applied source"}
                        if a == "CURB" and ep == P:
                            code = os.path.join(a2, f"CURRENT_{ds}_s{s}.npz")
                            x["report_compare"] = {"code": code, "code_sha256": sha(code),
                                                   "note": "report only: G-nest found e<P> tensors bit-identical to the old CURRENT run"}
                    entries.append(x)
    assert len(entries) == 126, len(entries)
    return {"schema": "t2sr_manifest/1", "epochs": {k: list(v) for k, v in EPOCHS.items()}, "primary": PRIMARY, "families": FAMILIES,
            "greuse": [greuse, greuse_sha],
            "purpose": "SR scoring of T2CT: CURT2 vs CURB and CPDT2 vs CPDB (never pooled), 3 datasets x 3 seeds, P + e059 + early "
                       "endpoints; CURRENT s42 and CPD s42 positive controls per dataset first; CPDB gated against the TCX codes",
            "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[t2sr-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out + ".tmp", "x") as f:
        json.dump(m, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"[t2sr-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
