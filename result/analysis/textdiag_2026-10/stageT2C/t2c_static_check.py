"""T2C static check of the REAL manifest entries (no model, no forward, no checkpoint load; bytes are hashed). For every entry: the files
exist and match their recorded sha256, the unchanged args_txt_sign helper selects the declared config.pt with the declared sha, the SR
attempt-2 codes have the expected shapes / counts, their rows / paths agree with the annotation order (sr_score.check_internal) and both
label sides equal the annotation, the stored score json holds the model and every key the scorer's K1 gates read, and the stored legacy
mAP@R equals the pre-registered value. Also: run_t2c.sh MAN_SHA = the manifest sha, the manifest order, the runner environment line.
Usage: t2c_static_check.py --out OUT.json     exit 0 all ok, 1 a check failed (OUT still written)"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
T = os.path.join(TD, "stageT2C")
SR = os.path.join(TD, "stageSR")
MAQ = os.path.join(TD, "stageMAQ")
ORDER = ["CURRENT_coco", "CURRENT_nus", "CURRENT_flickr", "CPD_coco", "CPD_nus", "CPD_flickr"]
ENV_LINE = ("export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 "
            "MKL_NUM_THREADS=8 PYTHONHASHSEED=0")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_entry(name, e, AX, D, SS, SM, CB, OWN):
    r = {}
    for k in ("checkpoint", "args_txt", "config_pt", "sr_codes", "sr_codes_json", "sr_score"):
        r[f"{k} sha"] = os.path.isfile(e[k]) and sha(e[k]) == e[f"{k}_sha256" if k != "checkpoint" else "checkpoint_sha256"]
    r["runtime sidecar sha"] = e["runtime_json"] is None or (os.path.isfile(e["runtime_json"]) and sha(e["runtime_json"]) == e["runtime_json_sha256"])
    try:
        CB.check(e["result_dir"], e["config_pt"], e["config_pt_sha256"])
        r["config.pt binding"] = True
    except Exception as ex:  # noqa: BLE001
        r["config.pt binding"] = f"refused: {ex}"
    side = json.load(open(e["sr_codes_json"]))
    r["sidecar checkpoint / result_dir / epoch / counts"] = (
        side["checkpoint_sha256"] == e["checkpoint_sha256"] and os.path.realpath(side["result_dir"]) == os.path.realpath(e["result_dir"])
        and side["epoch"] == e["epoch"] and side["n_query"] == e["n_query"] and side["n_gallery"] == e["n_gallery"])
    r["sidecar legacy = pre-registered"] = abs(side["legacy_mAP_at_R"] - e["legacy_mAP_at_R"]) <= 1e-12
    z = dict(np.load(e["sr_codes"]))
    r["codes shapes"] = (z["q_dna"].shape == (e["n_query"], 15) and z["g_dna"].shape == (e["n_gallery"], 15)
                         and z["q_labels"].shape[0] == e["n_query"] and z["g_labels"].shape[0] == e["n_gallery"])
    axes = AX.build_axes(e["dataset"])
    q, g = SS.check_internal(z, axes["_paths"], D.DS_ROOT[e["dataset"]], name)
    r["population internal"] = True
    r["query labels = annotation"] = bool(np.array_equal(z["q_labels"].astype(np.int8), axes["_labels"][q]))
    r["gallery labels = annotation"] = bool(np.array_equal(z["g_labels"].astype(np.int8), axes["_labels"][g]))
    st = json.load(open(e["sr_score"]))["models"].get(e["stored_model"])
    names = [n for n in axes if not n.startswith("_")]
    r["stored model present"] = st is not None
    if st is not None:
        r["stored A axes"] = all(n in st["A"] and "ap" in st["A"][n] for n in names)
        r["stored B own / other slots"] = all(f"slot{k}/{ax}" in st["B"] for ax in OWN[e["dataset"]] for k in range(1, 5))
        r["stored pairs own slots"] = all(f"slot{m}/{ax}" in st["pairs"] for ax, m in OWN[e["dataset"]].items())
        d = SM.hamming(z["q_dna"], z["g_dna"])
        rel = SM.legacy_label_relevance(z["q_labels"], z["g_labels"])
        leg = float(np.mean([SM.legacy_ap_at_r(d[i], rel[i], SS.R_CUT) for i in range(d.shape[0])]))
        r["legacy mAP@R recomputed from stored codes = pre-registered"] = abs(leg - e["legacy_mAP_at_R"]) <= 1e-9
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    sys.path.insert(0, SR)
    sys.path.insert(0, MAQ)
    sys.path.insert(0, T)
    import sr_axes as AX
    import sr_data as D
    import sr_metrics as SM
    import sr_score as SS
    import maq_config_bind as CB
    import t2c_score as TS
    man_p = os.path.join(T, "t2c_manifest.json")
    man = json.load(open(man_p))
    res = {"manifest": [man_p, sha(man_p)], "global": {}, "entries": {}}
    runner = open(os.path.join(T, "run_t2c.sh")).read()
    mm = re.search(r"^MAN_SHA=([0-9a-f]{64})$", runner, re.M)
    res["global"]["runner MAN_SHA = manifest sha"] = bool(mm) and mm.group(1) == sha(man_p)
    res["global"]["manifest order"] = man.get("_order") == ORDER and [k for k in man if not k.startswith("_")] == ORDER
    res["global"]["runner entry order"] = f'ALL="{" ".join(ORDER)}"' in runner and 'ENTRIES="CURRENT_coco"' in runner
    res["global"]["runner environment line"] = ENV_LINE in runner
    res["global"]["pre-registration sha"] = sha(man["_preregistration"]) == man["_preregistration_sha256"]
    for name in ORDER:
        try:
            res["entries"][name] = check_entry(name, man[name], AX, D, SS, SM, CB, TS.OWN)
        except Exception as ex:  # noqa: BLE001
            res["entries"][name] = {"error": repr(ex)}
    flat = list(res["global"].values()) + [v for r in res["entries"].values() for v in r.values()]
    res["pass"] = all(v is True for v in flat)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"pass": res["pass"], "failed": {n: [k for k, v in r.items() if v is not True] for n, r in res["entries"].items()},
                      "global_failed": [k for k, v in res["global"].items() if v is not True]}))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
