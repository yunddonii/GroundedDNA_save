"""Equivalence check for SR contract v2.2 (stageSR/sr_contract_v22.py, sr_score_v22.py). CPU, stored validation codes only.

No official split file is read: sr_axes.build_axes asserts that the train split does not overlap D.official_paths(ds), which reads
setting1 test.txt / database.txt. In THIS process only, D.official_paths is replaced by a stub returning an empty set, so the real
build_axes body runs on train.txt alone. (The stub only removes that one overlap assertion; the deployed v2.2 entry keeps it.)

C1 scorer files are the ones of the tested Q2 path (sha256 = q2_flickr_rescore.json scorer_sha256).
C2 v2.1 state: real build_axes + score_model reproduce the 6 stored stage-TW Flickr score files exactly (models + bootstrap).
C3 apply(): state v2.1 -> v2.2; every module value read for COCO / NUS is unchanged.
C4 v2.2 Flickr: on the same 6 stored pairs, every model / bootstrap key shared with the Q2 adapter output is equal; the only extra keys
   are the "ambiguous" rows; the output differs from the stored v2.1 file (negative control).
C5 apply() is idempotent and refuses an unexpected module state.
C6 sr_score_v22.py end to end in --compat mode (train split only): exit 0, legacy mAP@R equals the stored TW value, sidecar written and
   bound to the output sha256.
Usage: check_v22.py OUT_DIR
"""
import copy
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SR = os.path.join(TD, "stageSR")
sys.path.insert(0, SR)
import sr_data as D          # noqa: E402
import sr_axes as AX         # noqa: E402
import sr_metrics as SM      # noqa: E402
import sr_score as S         # noqa: E402
import sr_contract_v22 as C  # noqa: E402

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
Q2 = os.path.join(TD, "stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json")
STORED = os.path.join(TD, "stageTW/sr/out/score/F3/flickr")
TWSR = os.path.join(TD, "stageTW/sr/TW_SR_RESULTS_20261210.json")
EPS, SEEDS = ("e009", "e059"), (42, 43, 44)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jround(x):
    return json.loads(json.dumps(x))


def deep_eq(a, b, path="", diffs=None):
    if diffs is None:
        diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}")
        for k in set(a) & set(b):
            deep_eq(a[k], b[k], f"{path}/{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            deep_eq(x, y, f"{path}[{i}]", diffs)
    elif isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        pass
    elif type(a) is not type(b) or a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")
    return diffs


def strip_ambiguous(x):
    """Drop every dict key that names the ambiguous axis (recursively); return (stripped, dropped keys)."""
    dropped = []

    def rec(o, path):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if "ambiguous" in k:
                    dropped.append(f"{path}/{k}")
                    continue
                out[k] = rec(v, f"{path}/{k}")
            return out
        if isinstance(o, list):
            return [rec(v, f"{path}[{i}]") for i, v in enumerate(o)]
        return o
    return rec(x, ""), dropped


def score_pair(stored):
    axes = AX.build_axes("flickr", with_captions=False)
    names = list(stored["models"])
    base = [k[len("bootstrap_vs_"):] for k in stored if k.startswith("bootstrap_vs_")]
    assert len(base) == 1, base
    base = base[0]
    loaded = {}
    for n in names:
        p = stored["inputs"][n]["path"]
        assert sha(p) == stored["inputs"][n]["sha256"], f"code file changed: {p}"
        loaded[n] = dict(np.load(p))
    S.check_same_population(loaded, axes["_paths"], D.DS_ROOT["flickr"])
    models, perq = {}, {}
    for n in names:
        models[n], perq[n] = S.score_model("flickr", axes, loaded[n], None)
    boot = {n: {k: SM.paired_bootstrap(perq[n][k], perq[base][k], n_boot=1000, seed=0) for k in perq[n]} for n in perq if n != base}
    return jround(models), jround(boot), base


def coco_nus_snapshot():
    return copy.deepcopy({"GROUPS.nus": D.GROUPS["nus"], "GRADED.coco": AX.GRADED_AXES["coco"], "GRADED.nus": AX.GRADED_AXES["nus"],
                          "coco_prov": "coco" in AX.PROVISIONAL, "nus_prov": "nus" in AX.PROVISIONAL, "NUS_COLUMNS": D.NUS_COLUMNS,
                          "GROUPS.keys": sorted(D.GROUPS)})


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=False)
    rec = {"checks": {}}
    q2 = json.load(open(Q2))
    rec["inputs"] = {"q2": {"path": Q2, "sha256": sha(Q2)}, "tw_sr": {"path": TWSR, "sha256": sha(TWSR)}}
    real_official = D.official_paths
    D.official_paths = lambda ds: set()  # stub, this process only (see module docstring)
    # C1
    cur = {"sr_score": sha(S.__file__), "sr_axes": sha(AX.__file__), "sr_metrics": sha(SM.__file__), "sr_data": sha(D.__file__)}
    want = {k: q2["scorer_sha256"][k] for k in cur}
    rec["checks"]["C1_scorer_is_q2_path"] = {"pass": cur == want, "current": cur, "q2": want,
                                             "sr_contract_v22": sha(C.__file__), "sr_score_v22": sha(os.path.join(SR, "sr_score_v22.py"))}
    # C2
    assert C.state() == "v2.1", C.state()
    c2 = {}
    for ep in EPS:
        for s in SEEDS:
            sp = os.path.join(STORED, ep, f"flickr_BU0TW_vs_BU0_s{s}.json")
            st = json.load(open(sp))
            m, b, base = score_pair(st)
            d = deep_eq(m, st["models"]) + deep_eq(b, st[f"bootstrap_vs_{base}"])
            c2[f"{ep}_s{s}"] = {"stored_sha256": sha(sp), "equal": not d, "first_diffs": d[:5]}
            print(f"[C2] {ep} s{s} equal={not d}", flush=True)
    rec["checks"]["C2_v21_reproduces_stored"] = {"pass": all(v["equal"] for v in c2.values()), "cells": c2}
    # C3
    before = coco_nus_snapshot()
    v = C.apply()
    after = coco_nus_snapshot()
    rec["checks"]["C3_apply_coco_nus_unchanged"] = {"pass": v == "v2.2" and C.state() == "v2.2" and not deep_eq(before, after),
                                                   "state": C.state(), "diffs": deep_eq(before, after)}
    # C4
    c4 = {}
    for ep in EPS:
        for s in SEEDS:
            st = json.load(open(os.path.join(STORED, ep, f"flickr_BU0TW_vs_BU0_s{s}.json")))
            m, b, base = score_pair(st)
            R = q2["results"][f"{ep}_s{s}"]
            ms, mdrop = strip_ambiguous(m)
            bs, bdrop = strip_ambiguous(b)
            dm = deep_eq(ms, R["models"])
            db = deep_eq(bs, R[f"bootstrap_vs_{base}"])
            differs_from_v21 = bool(deep_eq(m, st["models"]))
            prov_false = all(not m[n]["provisional"] for n in m)
            graded = all(m[n]["A"]["graded"]["axes"] == ["object", "condition", "scene"] for n in m)
            c4[f"{ep}_s{s}"] = {"models_equal_q2_on_shared_keys": not dm, "bootstrap_equal_q2_on_shared_keys": not db,
                                "extra_keys_models": len(mdrop), "extra_keys_bootstrap": len(bdrop),
                                "extra_keys_all_ambiguous": all("ambiguous" in k for k in mdrop + bdrop),
                                "differs_from_stored_v21": differs_from_v21, "provisional_false": prov_false, "graded_three_axes": graded,
                                "first_diffs": (dm + db)[:5]}
            print(f"[C4] {ep} s{s} q2_equal={not dm and not db} extra={len(mdrop)}+{len(bdrop)} differs_v21={differs_from_v21}", flush=True)
    rec["checks"]["C4_v22_equals_q2_adapter"] = {
        "pass": all(x["models_equal_q2_on_shared_keys"] and x["bootstrap_equal_q2_on_shared_keys"] and x["extra_keys_all_ambiguous"]
                    and x["extra_keys_models"] > 0 and x["differs_from_stored_v21"] and x["provisional_false"] and x["graded_three_axes"]
                    for x in c4.values()), "cells": c4}
    # C5
    idem = C.apply() == "v2.2" and C.state() == "v2.2"
    saved = list(AX.GRADED_AXES["flickr"])
    AX.GRADED_AXES["flickr"] = ["object"]
    try:
        C.apply()
        refused = False
    except RuntimeError:
        refused = True
    AX.GRADED_AXES["flickr"] = saved
    rec["checks"]["C5_apply_idempotent_and_refuses"] = {"pass": idem and refused and C.state() == "v2.2", "idempotent": idem,
                                                        "refuses_unknown_state": refused}
    D.official_paths = real_official
    # C6 (separate process: the real entry point, --compat reads only the train split)
    tw = json.load(open(TWSR))
    expect = tw["legacy"]["BU0|flickr_e009"][0]
    st = json.load(open(os.path.join(STORED, "e009", "flickr_BU0TW_vs_BU0_s42.json")))
    code = st["inputs"]["BU0_s42"]["path"]
    out = os.path.join(out_dir, "c6_compat_BU0_flickr_e009_s42.json")
    p = subprocess.run(["env", "-u", "PYTHONPATH", "OMP_NUM_THREADS=8", PY, "-I", "-B", os.path.join(SR, "sr_score_v22.py"),
                        "--dataset", "flickr", "--codes", f"BU0_s42={code}", "--out", out, "--compat", "--expect", repr(expect)],
                       capture_output=True, text=True, timeout=1800)
    side_p = out + ".contract.json"
    side = json.load(open(side_p)) if os.path.exists(side_p) else None
    res = json.load(open(out)) if os.path.exists(out) else None
    ok6 = (p.returncode == 0 and res is not None and res["compat"]["pass"] is True and side is not None
           and side["sr_contract"] == "v2.2" and side["contract_state"] == "v2.2" and side["output_sha256"] == sha(out))
    rec["checks"]["C6_entry_point_compat"] = {"pass": ok6, "rc": p.returncode, "expect": expect,
                                             "compat": None if res is None else res["compat"], "sidecar": side,
                                             "stdout_tail": p.stdout[-400:], "stderr_tail": p.stderr[-400:]}
    rec["all_pass"] = all(c["pass"] for c in rec["checks"].values())
    with open(os.path.join(out_dir, "check_v22.json"), "x") as f:
        json.dump(rec, f, indent=1, allow_nan=False)
    print("ALL_PASS" if rec["all_pass"] else "FAIL", {k: v["pass"] for k, v in rec["checks"].items()}, flush=True)
    sys.exit(0 if rec["all_pass"] else 1)


if __name__ == "__main__":
    main()
