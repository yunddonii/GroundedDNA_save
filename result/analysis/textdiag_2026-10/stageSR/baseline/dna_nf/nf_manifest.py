"""Build the NF manifest (NUS-WIDE + Flickr25k, seed 42, 30 bit) from records, plus the bytes of every listed checkpoint
(hashed) and its config (read with torch.load; no forward). Also lists the COCO control entry (cibhash E*, already
extracted and audited in SRB extract14) and our own code files with their expected identities.

E* per method = the P0refit directory suffix _e<E*>, which must equal provenance.json cells[].estar (two records of the
same D6 selection, not independent proofs). Only the P0s1 (opt_train-only) epoch_<E*>.pth is listed; P0refit is never
opened. final = last saved P0s1 epoch file (last-saved; NA when only one file; same_as_estar when equal).
Usage: nf_manifest.py --out MANIFEST.json
"""
import argparse
import glob
import io
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nf_common as N  # noqa: E402
C = N.C
D = N.D


def p0_dirs(method, ds, root=None):
    root = root or C.PARAMS_ROOT
    u0, leaf, _, _ = C.NAMES[method]
    base = os.path.join(root, f"u0_{u0}_{N.PARAMS_DS[ds]}_30b_seed42", "attempt_001", "*")
    s1 = sorted(glob.glob(os.path.join(base, f"{leaf}_{N.PARAMS_DS[ds]}_30b_P0s1_seed42_*")))
    rf = sorted(glob.glob(os.path.join(base, f"{leaf}_{N.PARAMS_DS[ds]}_30b_P0refit_seed42_*_e*")))
    rf = [r for r in rf if not r.endswith("_dnaeval")]
    if len(s1) != 1:
        raise C.SRBError(f"{method}/{ds}: expected one P0s1 directory, found {len(s1)}")
    if len(rf) != 1:
        raise C.SRBError(f"{method}/{ds}: expected one P0refit directory NAME, found {len(rf)}")
    m = re.search(r"_e(\d+)$", rf[0])
    return s1[0], int(m.group(1)), os.path.basename(rf[0])        # the refit directory is never opened, only named


def saved_epochs(d):
    eps = sorted(int(m.group(1)) for f in os.listdir(d) for m in [re.fullmatch(r"epoch_(\d{3})\.pth", f)] if m)
    if not eps:
        raise C.SRBError(f"no epoch checkpoints in {d}")
    return eps


def provenance_estar(prov, ds):
    out = {}
    for c in prov["cells"]:
        m = re.fullmatch(rf"u0_(.+)_{N.PARAMS_DS[ds]}_30b_seed42", c["cell"])
        if m:
            out[m.group(1)] = int(c["estar"])                    # only estar is read from the cell
    return out


def read_ckpt(path, ds, method, loader=None):
    p = N.guard_checkpoint(path, ds)
    raw, h = C.read_observed(p, "checkpoint")
    if loader is None:
        import torch
        loader = lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)   # noqa: E731
    cfg = N.check_config(loader(raw).get("config", {}), method, ds)
    return h, len(raw), cfg


def build(root=None, prov_path=None, loader=None, datasets=N.DATASETS):
    prov_path = prov_path or C.PROVENANCE
    prov = C.load_json(prov_path)
    out = {"label": N.LABEL, "bits": C.N_BITS, "seed": 42, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "comparison_rule": "baselines as 4-base DNA (pack, packbio) with nucleotide Hamming; bits = labelled control",
           "datasets": {}, "notes": []}
    for ds in datasets:
        pe = provenance_estar(prov, ds)
        methods = {}
        for method in C.NAMES:
            pcell = C.NAMES[method][2]
            d, r_ep, r_name = p0_dirs(method, ds, root)
            eps = saved_epochs(d)
            if pcell not in pe:
                raise C.SRBError(f"{method}/{ds}: not in the provenance record")
            checks = {"provenance_estar": pe[pcell], "refit_dir_suffix": r_ep}
            if len(set(checks.values())) != 1:
                raise C.SRBError(f"{method}/{ds}: E* records disagree {checks}")
            est = r_ep
            if est not in eps:
                raise C.SRBError(f"{method}/{ds}: E* {est} is not a saved P0s1 epoch")

            def entry(ep):
                path = os.path.join(d, f"epoch_{ep:03d}.pth")
                h, size, cfg = read_ckpt(path, ds, method, loader)
                return {"status": "listed", "epoch": ep, "path": path, "sha256": h, "bytes": size, "config": cfg,
                        "protocol_last_epoch": (cfg["max_epoch"] - 1 if isinstance(cfg.get("max_epoch"), int) else None)}
            last = eps[-1]
            e_entry = entry(est)
            if len(eps) == 1:
                f_entry = {"status": "NA", "reason": f"only epoch_{eps[0]:03d} saved"}
            elif last == est:
                f_entry = {"status": "same_as_estar", "epoch": last}
            else:
                f_entry = entry(last)
                f_entry["role_note"] = "last-saved P0s1 epoch file"
            methods[method] = {"p0s1_dir": d, "saved_epochs": eps, "estar": e_entry, "final": f_entry,
                               "estar_checks": checks, "refit_dir_name_only": r_name}
        cache = D.CACHE[ds]
        meta_p = os.path.join(cache, "meta.json")
        meta = C.load_json(meta_p)
        ident = N.check_identity(meta, ds)
        opt_rows = np.load(C.guard_path(os.path.join(cache, "opt_train_rows.npy"), "opt_train_rows"))
        all_rows = np.load(C.guard_path(os.path.join(cache, "train_all_rows.npy"), "train_all_rows"))
        feat_p = os.path.join(cache, "visual_global.f16.npy")
        template = os.path.join(N.SR_CODES, f"CURRENT_{ds}_s42.npz")
        tz = np.load(C.guard_path(template, "template"))
        ours = {}
        for name, npz, side in ((f"CURRENT_{ds}_s42", os.path.join(N.SR_CODES, f"CURRENT_{ds}_s42.npz"),
                                 os.path.join(N.SR_CODES, f"CURRENT_{ds}_s42.json")),
                                (f"CPD_{ds}_s42", os.path.join(N.SR_CODES, f"CPD_{ds}_s42.npz"),
                                 os.path.join(N.SR_CODES, f"CPD_{ds}_s42.json")),
                                (f"TC_{ds}_s42_e009", os.path.join(N.TCX_CODES, ds, "e009", f"TC_{ds}_s42.npz"),
                                 os.path.join(N.TCX_CODES, ds, "e009", f"TC_{ds}_s42.json"))):
            sj = C.load_json(side)
            got = C.sha(npz)
            if got != sj.get("npz_sha256"):
                raise C.SRBError(f"{name}: npz sha {got} != its sidecar record {sj.get('npz_sha256')}")
            stored = N.V4_STORED.get(name)
            if name.startswith("TC_"):
                v = C.load_json(os.path.join(N.TCX_VERIFY, ds, "e009", f"TC_{ds}_s42_e009_verify.json"))
                stored = v["values"]["legacy_in_extraction"]
            if stored is None or abs(float(sj["legacy_mAP_at_R"]) - float(stored)) > 1e-12:
                raise C.SRBError(f"{name}: sidecar legacy {sj.get('legacy_mAP_at_R')} != stored record {stored}")
            ours[name] = {"path": npz, "sha256": got, "sidecar": side, "sidecar_sha256": C.sha(side),
                          "stored_legacy_mAP_at_R": float(stored), "epoch": sj.get("epoch")}
        counts = {"estar_listed": sum(m["estar"].get("status") == "listed" for m in methods.values()),
                  "final_listed": sorted(k for k, m in methods.items() if m["final"].get("status") == "listed"),
                  "final_same_as_estar": sorted(k for k, m in methods.items() if m["final"].get("status") == "same_as_estar"),
                  "final_NA": sorted(k for k, m in methods.items() if m["final"].get("status") == "NA")}
        counts["listed"] = counts["estar_listed"] + len(counts["final_listed"])
        out["datasets"][ds] = {
            "methods": methods,
            "expected_counts": counts,
            "n_listed": sum(1 for m in methods.values() for r in ("estar", "final") if m[r].get("status") == "listed"),
            "substitute_features": {"path": feat_p, "sha256": C.sha(feat_p), "meta": meta_p, "meta_sha256": C.sha(meta_p),
                                    "declared_identity": ident,
                                    "image_ids": os.path.join(cache, "image_ids.json"),
                                    "image_ids_sha256": C.sha(os.path.join(cache, "image_ids.json")),
                                    "opt_train_rows": os.path.join(cache, "opt_train_rows.npy"),
                                    "opt_train_rows_sha256": C.sha_rows(opt_rows),
                                    "train_all_rows": os.path.join(cache, "train_all_rows.npy"),
                                    "train_all_rows_sha256": C.sha_rows(all_rows), "n_train_split": int(D.N_TRAIN[ds]),
                                    "opt_train_rows_file_sha256": C.sha(os.path.join(cache, "opt_train_rows.npy")),
                                    "train_all_rows_file_sha256": C.sha(os.path.join(cache, "train_all_rows.npy")),
                                    "train_txt": os.path.join(D.SETTING1[ds], "train.txt"),
                                    "train_txt_sha256": C.sha(os.path.join(D.SETTING1[ds], "train.txt"))},
            "original_features": {"path": N.ORIG_CACHE[ds], "status": "see static check (read-only probe)"},
            "template": {"path": template, "sha256": C.sha(template), "n_query": int(tz["q_rows"].shape[0]),
                         "n_gallery": int(tz["g_rows"].shape[0])},
            "ours": ours,
        }
        if tuple(out["datasets"][ds]["template"][k] for k in ("n_query", "n_gallery")) != N.POP_SIZE[ds]:
            raise C.SRBError(f"{ds}: template population size differs from {N.POP_SIZE[ds]}")
    # COCO control (fail-closed first gate): the audited extract14 CIBHash rows (E* and last-saved final), re-extracted and
    # re-scored with the NF tools; arrays must equal extract14 bitwise and scores must equal SRB_s42.json / SRB_DNA_s42.json.
    x14 = os.path.join(N.BASE_DIR, "out_s42", "extract14")
    sub = C.D.CACHE["coco"]
    srb_json = os.path.join(N.BASE_DIR, "out_s42", "score", "SRB_s42.json")
    dna_json = os.path.join(N.BASE_DIR, "dna", "out_20261129", "SRB_DNA_s42.json")
    rows = {}
    tmpl = None
    for role in ("estar", "final"):
        side = C.load_json(os.path.join(x14, f"cibhash_{role}.json"))
        if side.get("method") != "cibhash" or side.get("role") != role:
            raise C.SRBError(f"control sidecar cibhash_{role} identity mismatch")
        rows[f"cibhash_{role}"] = {"method": "cibhash", "role": role, "epoch": side["epoch"], "path": side["checkpoint"],
                                   "sha256": side["checkpoint_sha256"],
                                   "expected_npz": os.path.join(x14, f"cibhash_{role}.npz"), "expected_npz_sha256": side["npz_sha256"],
                                   "expected_sidecar_sha256": C.sha(os.path.join(x14, f"cibhash_{role}.json"))}
        if tmpl is None:
            tmpl = (side["template"], side["template_sha256"], side["features"], side["features_sha256"], side["meta_sha256"],
                    side["image_ids_sha256"])
        elif tmpl != (side["template"], side["template_sha256"], side["features"], side["features_sha256"], side["meta_sha256"],
                      side["image_ids_sha256"]):
            raise C.SRBError("control rows disagree on template / feature identity")
    dj = C.load_json(dna_json)
    ours_c = {}
    for n, stored in (("CURRENT_s42", 0.6260096562198882), ("CPD_s42", 0.6170924794051378), ("TC_s42_e044", 0.6126406110087396)):
        rec = dj["inputs"][n]
        if C.sha(rec["path"]) != rec["sha256"]:
            raise C.SRBError(f"control own input {n} sha differs from the SRB-DNA record")
        ours_c[n] = {"path": rec["path"], "sha256": rec["sha256"], "stored_legacy_mAP_at_R": stored}
    out["control"] = {"dataset": "coco", "rows": rows, "ours": ours_c,
                      "template": tmpl[0], "template_sha256": tmpl[1],
                      "substitute_features": {"path": tmpl[2], "sha256": tmpl[3], "meta": os.path.join(sub, "meta.json"),
                                              "meta_sha256": tmpl[4], "image_ids": os.path.join(sub, "image_ids.json"),
                                              "image_ids_sha256": tmpl[5],
                                              "opt_train_rows": os.path.join(sub, "opt_train_rows.npy"),
                                              "train_all_rows": os.path.join(sub, "train_all_rows.npy"),
                                              "opt_train_rows_file_sha256": C.sha(os.path.join(sub, "opt_train_rows.npy")),
                                              "train_all_rows_file_sha256": C.sha(os.path.join(sub, "train_all_rows.npy"))},
                      "expected_values": {"srb_bits": {"path": srb_json, "sha256": C.sha(srb_json)},
                                          "srb_dna": {"path": dna_json, "sha256": C.sha(dna_json)}},
                      "gate": ("extraction: q_z, g_z, bits, rows, cache rows, labels, paths equal extract14 bitwise; scoring: every "
                               "AP / label mAP@R / unique value of CURRENT, CPD, TC and cibhash E* / final (bits, pack, packbio) "
                               "equal SRB_DNA_s42.json exactly, and bits A-layer AP equal SRB_s42.json exactly"),
                      "policy": "fail-closed: the NUS / Flickr steps start only after every control step passes; no override"}
    out["row_rules"] = {"listed": "extracted and scored once",
                        "same_as_estar": "not extracted, not scored (the E* row already represents it); marked like the COCO SRB manifest",
                        "NA": "only one epoch file saved; no final row"}
    out["population_rule"] = ("fixed SR population: carved validation queries vs opt_train gallery of the train split; the "
                              "official test split is never used for selection, control or gate")
    out["provenance_record"] = {"path": prov_path, "sha256": C.sha(prov_path), "fields_read": ["cells[].cell", "cells[].estar"]}
    out["forbidden_fragments"] = list(C.FORBIDDEN_FRAGMENTS)
    out["tool_sha256"] = {"nf_manifest": C.sha(os.path.abspath(__file__)), "nf_common": C.sha(N.__file__),
                          "srb_common": C.sha(C.__file__)}
    out["n_listed_total"] = sum(v["n_listed"] for v in out["datasets"].values())
    return out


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
    print(json.dumps({"n_listed_total": man["n_listed_total"],
                      **{ds: man["datasets"][ds]["n_listed"] for ds in man["datasets"]}, "out": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
