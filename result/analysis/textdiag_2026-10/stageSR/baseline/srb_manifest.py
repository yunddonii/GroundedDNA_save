"""Build the SRB-s42 manifest from RECORDS only: no checkpoint is opened and no feature array is read.

Records used (all on /home): the D6 provenance (docs/paper_draft/tables/d6_validation_selected_30bit/provenance.json,
read only), the P0s1 / P0refit directory names and file listings under params_baseline_d6, the SR cache's small index /
metadata files (image_ids.json, opt_train_rows.npy, train_all_rows.npy, meta.json), the 2026-11-09 OH audit json (the only
prior checkpoint sha256 record that is readable now), and the CURRENT s42 code file's hash / shapes.
The D6 selection logs and p0_selection_only.json live on /data and return I/O errors (2026-11-25), so checkpoint hashes
other than OH e199 are "pending" (hashed at extraction, with nothing earlier to compare) and the selection metric values
are cited from the 2026-11-25 inventory (discussion memo a1) and marked unverifiable now.
Usage: srb_manifest.py --out MANIFEST.json
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srb_common as C  # noqa: E402

CITED_VAL = {"cibhash": (.6006, .6257), "cimon": (.5668, .5743), "mls3rduh": (.5228, .5275), "greedyhash": (.4676, .4710),
             "bihalf": (.5828, .5873), "oh": (.6212, .6237), "sdc_paper": (.6112, .6317), "hhch": (.3906, .3899),
             "crovca": (.6444, .6581)}


def p0s1_dir(method, root=None):
    root = root or C.PARAMS_ROOT
    u0, leaf, _, _ = C.NAMES[method]
    hits = sorted(glob.glob(os.path.join(root, f"u0_{u0}_mscoco_30b_seed42", "attempt_001", "*",
                                         f"{leaf}_mscoco_30b_P0s1_seed42_*")))
    if len(hits) != 1:
        raise C.SRBError(f"{method}: expected one P0s1 directory, found {len(hits)}")
    return hits[0]


def refit_epoch(method, root=None):
    root = root or C.PARAMS_ROOT
    u0, leaf, _, _ = C.NAMES[method]
    hits = sorted(glob.glob(os.path.join(root, f"u0_{u0}_mscoco_30b_seed42", "attempt_001", "*",
                                         f"{leaf}_mscoco_30b_P0refit_seed42_*_e*")))
    if len(hits) != 1:
        raise C.SRBError(f"{method}: expected one P0refit directory name, found {len(hits)}")
    m = re.search(r"_e(\d+)$", hits[0])
    return int(m.group(1)), os.path.basename(hits[0])


def saved_epochs(d):
    eps = sorted(int(m.group(1)) for f in os.listdir(d) for m in [re.fullmatch(r"epoch_(\d+)\.pth", f)] if m)
    if not eps:
        raise C.SRBError(f"no epoch checkpoints in {d}")
    return eps


def provenance_estar(prov):
    out = {}
    for c in prov["cells"]:
        m = re.fullmatch(r"u0_(.+)_mscoco_30b_seed42", c["cell"])
        if m:
            out[m.group(1)] = {"estar": int(c["estar"]), "candidates": c.get("candidates")}
    return out


def build(root=None, prov_path=None, oh_audit_path=None, sub_cache=None, template=None):
    prov_path = prov_path or C.PROVENANCE
    prov = C.load_json(prov_path)
    pe = provenance_estar(prov)
    oh_audit = C.load_json(oh_audit_path or C.OH_OLD_AUDIT)
    methods = {}
    for method, est in C.ESTAR.items():
        d = p0s1_dir(method, root)
        eps = saved_epochs(d)
        r_ep, r_name = refit_epoch(method, root)
        pcell = C.NAMES[method][2]
        if pcell not in pe:
            raise C.SRBError(f"{method}: not in the provenance record")
        checks = {"constant": est, "provenance_estar": pe[pcell]["estar"], "refit_dir_suffix": r_ep}
        if len(set(checks.values())) != 1:
            raise C.SRBError(f"{method}: E* records disagree {checks}")
        if est not in eps:
            raise C.SRBError(f"{method}: E* {est} not saved")
        last = eps[-1]

        def entry(ep):
            path = os.path.join(d, f"epoch_{ep:03d}.pth")
            C.guard_checkpoint(path)
            rec = "pending"
            if method == "oh" and ep == 199:
                if os.path.realpath(oh_audit["checkpoint"]) != os.path.realpath(path):
                    raise C.SRBError("OH audit checkpoint path differs")
                rec = oh_audit["checkpoint_sha256"]
            return {"status": "listed", "epoch": ep, "path": path, "recorded_sha256": rec,
                    "recorded_sha256_meaning": ("earlier record (2026-11-09 OH audit)" if rec != "pending" else
                                                "none: the sha256 observed at extraction is NEW, not a historical identity")}
        e_entry = entry(est)
        if len(eps) == 1:
            f_entry = {"status": "NA", "reason": f"only epoch_{eps[0]:03d} saved"}
        elif last == est:
            f_entry = {"status": "same_as_estar", "epoch": last}
        else:
            f_entry = entry(last)
        val = CITED_VAL[method]
        methods[method] = {
            "p0s1_dir": d, "saved_epochs": eps, "estar": e_entry, "final": f_entry,
            "final_definition": "last saved epoch file; whether it is the protocol's final epoch is read from the "
                                "checkpoint config (max_epoch) at extraction and recorded in the sidecar",
            "selection": {"rule": "D6 P0s1: max validation raw 15-base Hamming mAP@R over the saved candidates",
                          "estar_checks": checks,
                          "estar_checks_note": "three records agree; they are NOT three independent proofs (the constant was "
                                               "transcribed from the inventory; the provenance cell and the refit directory "
                                               "name both come from the same D6 selection)",
                          "refit_dir": r_name,
                          "candidates": pe[pcell]["candidates"],
                          "config_method_aliases": list(C.NAMES[method][3]),
                          "cited_val_raw15_map_at_r": val[0], "cited_val_binary_map_at_r": val[1],
                          "cited_from": "discussion_v11 memo a1 (2026-11-25 inventory); the source logs are on /data and "
                                        "unreadable now -> unverifiable at this time"}}
    sub_cache = sub_cache or C.SUB_CACHE
    meta = C.load_json(os.path.join(sub_cache, "meta.json"))
    opt_rows = np.load(C.guard_path(os.path.join(sub_cache, "opt_train_rows.npy"), "opt_train_rows"))
    all_rows = np.load(C.guard_path(os.path.join(sub_cache, "train_all_rows.npy"), "train_all_rows"))
    if set(opt_rows.tolist()) - set(all_rows.tolist()):
        raise C.SRBError("opt_train rows outside train_all")
    template = template or C.CURRENT_CODES
    tz = np.load(C.guard_path(template, "template"))
    man = {
        "label": C.LABEL, "dataset": "mscoco", "bits": C.N_BITS, "seed": 42,
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "methods": methods,
        "substitute_features": {
            "path": os.path.join(sub_cache, "visual_global.f16.npy"), "sha256": "pending (hashed at extraction)",
            "image_ids": os.path.join(sub_cache, "image_ids.json"),
            "image_ids_sha256": C.sha(os.path.join(sub_cache, "image_ids.json")),
            "opt_train_rows": os.path.join(sub_cache, "opt_train_rows.npy"), "opt_train_rows_sha256": C.sha_rows(opt_rows),
            "train_all_rows": os.path.join(sub_cache, "train_all_rows.npy"), "train_all_rows_sha256": C.sha_rows(all_rows),
            "n_opt_train": int(len(opt_rows)), "n_validation": int(len(set(all_rows.tolist()) - set(opt_rows.tolist()))),
            "meta": os.path.join(sub_cache, "meta.json"), "meta_sha256": C.sha(os.path.join(sub_cache, "meta.json")),
            "declared_identity": C.meta_identity(meta),
            "backbone": meta.get("backbone"), "hf_provenance": meta.get("hf_provenance"),
            "canonical_transform": meta.get("canonical_transform"),
            "image_normalize_mean": meta.get("image_normalize_mean"), "image_normalize_std": meta.get("image_normalize_std"),
            "dtype": f"{meta.get('dtype')} on disk -> float32 into the head", "source_cache": meta.get("source_cache"),
            "row_mapping": "population path (canonical, train.txt-relative) -> image_ids.json index"},
        "original_features": {
            "path": C.ORIG_CACHE, "status": "unreadable (/data I/O errors since 2026-11-23)",
            "closeness_record": {k: oh_audit.get(k) for k in ("current_oh_global_feature_cos_min",
                                                               "current_oh_global_feature_cos_mean",
                                                               "current_oh_global_feature_max_abs")},
            "closeness_record_source": {"path": oh_audit_path or C.OH_OLD_AUDIT, "sha256": C.sha(oh_audit_path or C.OH_OLD_AUDIT)},
            "note": "input-feature closeness; it does not bound head outputs or bits"},
        "template": {"path": template, "sha256": C.sha(template),
                     "n_query": int(tz["q_rows"].shape[0]), "n_gallery": int(tz["g_rows"].shape[0]),
                     "role": "population (rows, paths, labels) copied into every baseline code file"},
        "current_selection_history": "CURRENT s42 COCO endpoint e044 (N44), fixed in Phase 3 by validation on the same "
                                     "carved validation rows; its selection bias is NOT assumed equal to or cancelling "
                                     "the baselines' E* selection",
        "provenance_record": {"path": prov_path, "sha256": C.sha(prov_path)},
        "forbidden_fragments": list(C.FORBIDDEN_FRAGMENTS),
        "tool_sha256": {"srb_manifest": C.sha(os.path.abspath(__file__)), "srb_common": C.sha(C.__file__)},
    }
    n_listed = sum(1 for m in methods.values() for r in ("estar", "final") if m[r].get("status") == "listed")
    man["n_listed_checkpoints"] = n_listed
    return man


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise C.SRBError(f"{a.out} exists")
    man = build()
    with open(a.out + ".tmp", "w") as f:
        json.dump(man, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({"n_listed_checkpoints": man["n_listed_checkpoints"], "out": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
