"""V4 three-way check for one extraction (follow-up audit 2026-11-25): the stored offline_mideval value, the legacy value
computed during extraction (sr_codes.py sidecar) and the SR --compat value must all agree within 1e-9, on the same
query / gallery sizes and epoch, with the BIOG wrapper recorded. Exit 0 = pass, 1 = fail. Writes --out.
Usage: v4_check.py --manifest extract_manifest.json --index I --sidecar OUT.json --compat COMPAT.json --out V4.json
"""
import argparse
import json
import sys

TOL = 1e-9


def check(entry, side, comp, pinned=None):
    v_store = entry.get("stored_mAP_at_R")
    v_leg = side.get("legacy_mAP_at_R")
    v_cmp = comp.get("compat", {}).get("legacy_mAP_at_R")
    items = {
        "stored_present": v_store is not None,
        "wrapper_mode_BIOG": side.get("wrapper", {}).get("mode") == "BIOG",
        "n_query_equal": side.get("n_query") == entry.get("stored_n_val"),
        "n_gallery_equal": side.get("n_gallery") == entry.get("stored_n_db"),
        "checkpoint_sha_equal": side.get("checkpoint_sha256") == entry.get("checkpoint_sha256"),
        "device_cpu": side.get("device") == "cpu",
        "result_dir_equal": side.get("result_dir") == entry.get("epoch_dir"),
        "epoch_equal": side.get("epoch") is not None and side.get("epoch") == (entry.get("stored_record") or {}).get("epoch"),
    }
    imp = side.get("imported_sources") or {}
    unpinned = sorted(p for p, h in imp.items() if (pinned or {}).get(p) != h)
    items["imported_sources_recorded"] = bool(imp)
    items["imported_sources_pinned"] = pinned is not None and not unpinned
    vals = {"stored": v_store, "legacy_in_extraction": v_leg, "sr_compat": v_cmp}
    if all(v is not None for v in vals.values()):
        items["stored_vs_legacy"] = abs(v_store - v_leg) <= TOL
        items["legacy_vs_compat"] = abs(v_leg - v_cmp) <= TOL
        items["stored_vs_compat"] = abs(v_store - v_cmp) <= TOL
    else:
        items["all_three_present"] = False
    return {"values": vals, "items": items, "pass": all(items.values()), "tol": TOL, "unpinned_imports": unpinned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--compat", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    entry = man["entries"][a.index]
    pinned = json.load(open(man["pins"]["path"]))["sources"]
    res = check(entry, json.load(open(a.sidecar)), json.load(open(a.compat)), pinned)
    res.update(arm=entry["arm"], dataset=entry["dataset"], seed=entry["seed"])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
