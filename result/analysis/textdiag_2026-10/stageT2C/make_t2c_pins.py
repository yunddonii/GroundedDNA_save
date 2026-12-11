"""T2C manifest and PIN builder. Records only: no checkpoint is loaded, no feature array is read (bytes are hashed).
  make_t2c_pins.py manifest   -> stageT2C/t2c_manifest.json once (refuses to overwrite; tmp -> rename)
  make_t2c_pins.py pins       -> stageT2C/PINS_T2C.txt once; requires run_t2c.sh's MAN_SHA = the manifest sha
Manifest: six entries <BASE>_<ds> (BASE CURRENT / CPD, ds coco / nus / flickr) from the SR attempt-2 sidecars
(stageSR/out/codes_attempt2_20261125/<BASE>_<ds>_s42.json): result_dir, checkpoint bytes sha (must equal the sidecar), args.txt,
runtime sidecar, the config.pt the unchanged args_txt_sign helper selects (stageMAQ.maq_config_bind), the codes npz / json, the stored score
json (<ds>_all_vs_CURRENT_s42.json, model <BASE>_s42) and the V4 stored legacy mAP@R (pre-registration constants; must equal the sidecar).
PIN: every line of stageMAQ/PINS_MAQ.txt re-hashed now and required to be unchanged (the SR / MAQ / model / data closure used by MAQ run2),
+ per entry: checkpoint, args.txt, runtime sidecar, selected config.pt, the helper, codes npz / json, stored score json,
+ stageT2C own files (sources, runner, tests, battery, pre-registration, manifest)."""
import hashlib
import json
import os
import re
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
T = os.path.join(TD, "stageT2C")
MAQ = os.path.join(TD, "stageMAQ")
CODES = os.path.join(TD, "stageSR", "out", "codes_attempt2_20261125")
SCORES = os.path.join(TD, "stageSR", "out", "score_attempt2_20261125")
V4 = {("CURRENT", "coco"): 0.6260096562198882, ("CURRENT", "nus"): 0.6928502035916433, ("CURRENT", "flickr"): 0.7424796972008032,
      ("CPD", "coco"): 0.6170924794051378, ("CPD", "nus"): 0.7011678143560872, ("CPD", "flickr"): 0.7482097352210001}
EXPECT = {"coco": (1000, 9000, 44), "nus": (1050, 9450, 9), "flickr": (500, 4500, 9)}
OWN_FILES = ("PREREGISTRATION_T2C.md", "PREREGISTRATION_T2C_AMEND1.md", "MUTANT_EXPECT_T2C.json", "t2c_rules.py", "t2c_extract.py", "t2c_score.py", "t2c_verdict.py", "t2c_static_check.py",
             "run_t2c.sh", "make_t2c_pins.py", "run_t2c_mutants.py", "t2c_manifest.json", "tests/test_t2c.py")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_manifest():
    sys.path.insert(0, MAQ)
    import maq_config_bind as CB
    ent = {}
    for base in ("CURRENT", "CPD"):
        for ds in ("coco", "nus", "flickr"):
            js = os.path.join(CODES, f"{base}_{ds}_s42.json")
            npz = os.path.join(CODES, f"{base}_{ds}_s42.npz")
            side = json.load(open(js))
            rd = side["result_dir"]
            ck = os.path.join(rd, "model_state_dict.pth")
            ck_sha = sha(ck)
            if ck_sha != side["checkpoint_sha256"]:
                raise SystemExit(f"{base}_{ds}: checkpoint bytes differ from the attempt-2 sidecar")
            if sha(npz) != side["npz_sha256"]:
                raise SystemExit(f"{base}_{ds}: codes npz bytes differ from the sidecar")
            nq, ng, ep = EXPECT[ds]
            if (side["n_query"], side["n_gallery"], side["epoch"]) != (nq, ng, ep):
                raise SystemExit(f"{base}_{ds}: counts / epoch {side['n_query']}/{side['n_gallery']}/{side['epoch']} != {EXPECT[ds]}")
            if abs(side["legacy_mAP_at_R"] - V4[(base, ds)]) > 1e-12:
                raise SystemExit(f"{base}_{ds}: sidecar legacy {side['legacy_mAP_at_R']!r} != pre-registered {V4[(base, ds)]!r}")
            cfg = CB.selected(os.path.join(rd, "args.txt"))
            if cfg is None:
                raise SystemExit(f"{base}_{ds}: no config.pt selected")
            cfg = os.path.realpath(cfg)
            rt = ck + ".runtime.json"
            sc = os.path.join(SCORES, f"{ds}_all_vs_CURRENT_s42.json")
            if f"{base}_s42" not in json.load(open(sc))["models"]:
                raise SystemExit(f"{base}_{ds}: stored score json lacks {base}_s42")
            ent[f"{base}_{ds}"] = {
                "base": base, "dataset": ds, "result_dir": rd, "checkpoint": ck, "checkpoint_sha256": ck_sha, "epoch": ep,
                "n_query": nq, "n_gallery": ng, "args_txt": os.path.join(rd, "args.txt"), "args_txt_sha256": sha(os.path.join(rd, "args.txt")),
                "runtime_json": rt if os.path.isfile(rt) else None, "runtime_json_sha256": sha(rt) if os.path.isfile(rt) else None,
                "config_pt": cfg, "config_pt_sha256": sha(cfg),
                "config_pt_rule": "args_txt_sign.find_config_pt: endpoint dir first; run root only for epoch_ckpt/eNNN",
                "sr_codes": npz, "sr_codes_sha256": sha(npz), "sr_codes_json": js, "sr_codes_json_sha256": sha(js),
                "sr_score": sc, "sr_score_sha256": sha(sc), "stored_model": f"{base}_s42", "legacy_mAP_at_R": V4[(base, ds)]}
    # flat layout: entry names at the top level (stageMAQ/maq_preflight_check.py indexes manifest[name]); metadata keys start with "_"
    return {"_preregistration": os.path.join(T, "PREREGISTRATION_T2C.md"),
            "_preregistration_sha256": sha(os.path.join(T, "PREREGISTRATION_T2C.md")),
            "_order": ["CURRENT_coco", "CURRENT_nus", "CURRENT_flickr", "CPD_coco", "CPD_nus", "CPD_flickr"],
            "_helper": CB.HELPER, "_helper_sha256": sha(CB.HELPER), **ent}


def main(argv):
    if len(argv) != 2 or argv[1] not in ("manifest", "pins"):
        print(__doc__)
        return 2
    man_p, pin_p = os.path.join(T, "t2c_manifest.json"), os.path.join(T, "PINS_T2C.txt")
    if argv[1] == "manifest":
        if os.path.exists(man_p):
            print("t2c_manifest.json exists; refusing")
            return 1
        man = build_manifest()
        tmp = man_p + ".tmp"
        json.dump(man, open(tmp, "w"), indent=1)
        os.replace(tmp, man_p)
        print(man_p, sha(man_p))
        return 0
    if os.path.exists(pin_p):
        print("PINS_T2C.txt exists; refusing")
        return 1
    ms = sha(man_p)
    runner = open(os.path.join(T, "run_t2c.sh")).read()
    mm = re.search(r"^MAN_SHA=([0-9a-f]{64})$", runner, re.M)
    if not mm or mm.group(1) != ms:
        print(f"run_t2c.sh MAN_SHA does not equal the manifest sha {ms}; refusing")
        return 1
    rec = {}
    for line in open(os.path.join(MAQ, "PINS_MAQ.txt")):
        if line.strip():
            h, p = line.rstrip("\n").split("  ", 1)
            if not os.path.isfile(p) or sha(p) != h:
                print(f"changed since PINS_MAQ: {p}")
                return 1
            rec[p] = h
    man = json.load(open(man_p))
    for name, e in man.items():
        if name.startswith("_"):
            continue
        for k in ("checkpoint", "args_txt", "runtime_json", "config_pt", "sr_codes", "sr_codes_json", "sr_score"):
            if e.get(k):
                rec[e[k]] = sha(e[k])
    rec[man["_helper"]] = sha(man["_helper"])
    for f in OWN_FILES:
        p = os.path.join(T, f)
        rec[p] = sha(p)
    tmp = pin_p + ".tmp"
    with open(tmp, "w") as f:
        for p in sorted(rec):
            f.write(f"{rec[p]}  {p}\n")
    os.replace(tmp, pin_p)
    print(pin_p, sha(pin_p), len(rec), "lines")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
