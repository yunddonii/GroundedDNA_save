"""RO seed-expansion scoring checks (no model code). Copy of stageRO/score/ro_check.py (a8e53d4c; diff ro_seed_check_vs_ro_check.diff) with
three changes: (1) schema ro_seed_manifest/1; (2) static: an arm's own base is looked up by (dataset, SEED, epoch, base), so an arm can
never be paired with another seed's base; (3) a new command `template MANIFEST_TEMPLATE` for the pre-training template
(ro_seed_manifest_template/1): every base entry passes entry_check (bytes = manifest = runtime sidecar, flags, stored T2CT reference
files unchanged, outputs absent) and every pending arm entry names an earlier base entry of the same dataset / seed / endpoint with the
rule's flags and diff rule; no PIN is needed for it. Original header follows.
RO / TSOT scoring checks (no model code). Copy of stageT2CT/score/t2sr_check.py with four changes (diff: ro_check_vs_t2sr_check.diff):
(1) schema ro_manifest/1;
(2) one stored-code reference kind, base_repro_gate (the existing-base reproduction control): its stored code, sidecar, compat record
    and T2CT verify record are identity-checked and pinned, and verify GATES arrays bitwise equal to the stored code and the new legacy
    mAP@R within 1e-9 of the stored compat value. The old kinds attempt2_code_gate / stored_code_gate and report_compare are gone;
(3) entry / static: every key of the entry's flags_expected must have exactly that args.txt value (None = key absent), replacing the
    single codon_input_mix rule; an arm entry's full args diff vs its own base's args.txt (same epoch) is recomputed from the files and
    must equal the manifest record and the rule (added keys = the new keys, nothing removed, changes only in run-identity keys and, for
    TSOT, routing_sparse_ot_gamma_per_eps); the own base args file must be pinned;
(4) static also refuses a manifest whose arm entries name an own base that is not an earlier base entry of the same dataset / endpoint.
Original header follows.
T2CT SR checks (no model code). Copy of stageTCX/score/tcxsr_check.py with four changes (diff: t2sr_check_vs_tcxsr.diff): ...
  static MANIFEST MANIFEST_SHA PINS_TXT     all entries, before extraction 1. Exit 0 ok, 1 refused.
  entry  MANIFEST MANIFEST_SHA I            before extraction I (same identity items for entry I). Exit 0 ok, 1 refused.
  verify MANIFEST MANIFEST_SHA I SIDECAR COMPAT PINS_JSON OUT
    every entry (GATE): wrapper mode BIOG, device cpu, same run / epoch dir, checkpoint sha, epoch == entry epoch,
      n_query / n_gallery = the entry's, legacy mAP@R (extraction) == compat (scorer) within 1e-9, imported sources all pinned;
    base entries (GATE): every array equals the T2CT stored code (bitwise) and the legacy value equals the stored compat value;
    arm entries: no stored reference (report "new run").
"""
import sys
sys.dont_write_bytecode = True     # the runner starts this tool with -I, which ignores PYTHONDONTWRITEBYTECODE
import hashlib
import io
import json
import os
import re

import numpy as np

TOL = 1e-9
SCHEMA = "ro_seed_manifest/1"
TEMPLATE_SCHEMA = "ro_seed_manifest_template/1"
STORED = ("base_repro_gate",)
NEW_KEYS = ("free_router_readout", "free_router_readout_rank", "routing_sparse_ot_teacher_only")
RUN_ID_KEYS = ("tag", "date", "save_log_path", "save_result_path", "save_model_state_path")


class ROCheckError(RuntimeError):
    pass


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
    return None


def load_manifest(path, expected_sha):
    if sha(path) != expected_sha:
        raise ROCheckError("manifest sha256 differs from the fixed value")
    m = json.load(open(path))
    if m.get("schema") != SCHEMA or not m.get("entries"):
        raise ROCheckError("manifest schema / entries invalid")
    return m


def entry_epoch(e):
    ep = e.get("epoch")
    if not isinstance(ep, int) or isinstance(ep, bool) or ep < 0:
        raise ROCheckError(f"{e.get('name')}: invalid epoch {ep!r}")
    return ep


def args_map(p):
    d = {}
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m:
            if m.group(1) in d:
                raise ROCheckError(f"{p}: duplicate args key {m.group(1)}")
            d[m.group(1)] = line.rstrip("\n")[len(m.group(1)):].lstrip("-")
    return d


def diff_rule(e):
    """(added, allowed changed, required changed) for an arm entry, from the entry's own base / arm type (not from the manifest record)."""
    added = set(NEW_KEYS) | ({"codon_input_mix"} if e.get("base") == "CPDXB" else set())
    allowed = set(RUN_ID_KEYS) | ({"routing_sparse_ot_gamma_per_eps"} if e.get("arm_type") == "TSOT" else set())
    required = {"routing_sparse_ot_gamma_per_eps"} if e.get("arm_type") == "TSOT" else set()
    return sorted(added), allowed, required


def flags_problems(e):
    bad = []
    fx = e.get("flags_expected")
    if not isinstance(fx, dict) or not fx:
        return ["flags_expected missing"]
    for k in NEW_KEYS:
        if k not in fx:
            bad.append(f"flags_expected lacks {k}")
    a = args_map(e["args"])
    for k, v in sorted(fx.items()):
        if a.get(k) != v:
            bad.append(f"args {k} is {a.get(k)!r}, expected {v!r}")
    if e.get("arm_type") == "BASE":
        if any(fx.get(k) is not None for k in NEW_KEYS):
            bad.append("a base entry must expect the new keys absent")
    elif e.get("arm_type") in ("RO", "TSOT"):
        d = e.get("args_diff") or {}
        bp = d.get("base_args")
        if not bp or sha(bp) != d.get("base_args_sha256"):
            bad.append("own base args.txt missing or changed")
        else:
            b = args_map(bp)
            got = {"added": sorted(set(a) - set(b)), "removed": sorted(set(b) - set(a)),
                   "changed": sorted(k for k in set(a) & set(b) if a[k] != b[k])}
            for k in ("added", "removed", "changed"):
                if got[k] != d.get(k):
                    bad.append(f"args diff vs own base: {k} {got[k]} != manifest {d.get(k)}")
            added, allowed, required = diff_rule(e)
            if got["added"] != added:
                bad.append(f"added keys {got['added']} != rule {added}")
            if got["removed"]:
                bad.append(f"removed keys {got['removed']}")
            if not set(got["changed"]) <= allowed:
                bad.append(f"changed keys outside the rule: {sorted(set(got['changed']) - allowed)}")
            if not required <= set(got["changed"]):
                bad.append(f"required changed keys missing: {sorted(required - set(got['changed']))}")
    else:
        bad.append(f"unknown arm_type {e.get('arm_type')!r}")
    return bad


def entry_check(e):
    bad = []
    ep = entry_epoch(e)
    if sha(e["checkpoint"]) != e["checkpoint_sha256"]:
        bad.append("checkpoint bytes differ from the manifest record")
    rt = json.load(open(e["runtime"]))
    if sha(e["runtime"]) != e["runtime_sha256"]:
        bad.append("runtime sidecar changed")
    if rt.get("checkpoint_sha256") != e["checkpoint_sha256"]:
        bad.append("runtime record differs from the manifest")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        bad.append(f"runtime epoch is not {ep}")
    for k in ("args", "config"):
        if sha(e[k]) != e[f"{k}_sha256"]:
            bad.append(f"{k} changed")
    bad += flags_problems(e)
    ref = e.get("reference") or {}
    if ref.get("kind") in STORED:
        for k in ("code", "sidecar", "compat", "t2ct_verify"):
            if not ref.get(k) or sha(ref[k]) != ref.get(f"{k}_sha256"):
                bad.append(f"stored reference ({ref.get('kind')}) {k} changed")
        if e.get("arm_type") != "BASE":
            bad.append("a stored base reference on a non-base entry")
    elif ref.get("kind") == "new_run":
        if e.get("arm_type") not in ("RO", "TSOT"):
            bad.append("a new_run reference on a base entry")
    else:
        bad.append(f"unknown reference kind {ref.get('kind')!r}")
    if os.path.exists(e["out_npz"]):
        bad.append("output npz exists")
    if os.path.exists(e.get("mech_out", "")):
        bad.append("mechanism output exists")
    return bad


def pins_txt(path):
    d = {}
    for line in open(path):
        line = line.rstrip("\n")
        if line:
            h, p = line.split("  ", 1)
            if p in d and d[p] != h:
                raise ROCheckError(f"two different PIN hashes for {p}")
            d[p] = h
    return d


def static_check(m, pins):
    """Every entry, before any extraction: manifest == file == runtime sidecar == PIN, plus entry_check. Returns {name: [problems]}."""
    out = {}
    seen = {}
    bases = {}
    for e in m["entries"]:
        bad = []
        try:
            bad += entry_check(e)
        except (OSError, ValueError, KeyError, ROCheckError) as ex:
            bad.append(f"entry check error: {type(ex).__name__}: {ex}")
        for path_k, sha_k in (("checkpoint", "checkpoint_sha256"), ("runtime", "runtime_sha256"), ("args", "args_sha256"),
                              ("config", "config_sha256")):
            p = e.get(path_k)
            if p not in pins:
                bad.append(f"{path_k} not pinned")
            elif pins[p] != e.get(sha_k):
                bad.append(f"{path_k}: PIN sha differs from the manifest")
            if p in seen and seen[p] != e.get(sha_k):
                bad.append(f"{path_k}: another entry expects a different sha for the same path")
            seen.setdefault(p, e.get(sha_k))
        ref = e.get("reference") or {}
        if ref.get("kind") in STORED:
            for path_k in ("code", "sidecar", "compat", "t2ct_verify"):
                if pins.get(ref.get(path_k)) != ref.get(f"{path_k}_sha256"):
                    bad.append(f"stored reference {path_k}: PIN sha differs from the manifest")
            bases[(e.get("dataset"), e.get("seed"), e.get("epoch"), e.get("arm"))] = e.get("name")
        elif ref.get("kind") == "new_run":
            d = e.get("args_diff") or {}
            if pins.get(d.get("base_args")) != d.get("base_args_sha256"):
                bad.append("own base args: PIN sha differs from the manifest")
            if bases.get((e.get("dataset"), e.get("seed"), e.get("epoch"), e.get("base"))) != ref.get("own_base"):
                bad.append("own base is not an earlier base entry of the same dataset / seed / endpoint")
        out[e["name"]] = bad
    names = [e["name"] for e in m["entries"]]
    if len(set(names)) != len(names):
        out["_manifest"] = ["duplicate entry names"]
    outs = [e["out_npz"] for e in m["entries"]] + [e.get("mech_out") for e in m["entries"]]
    if len(set(outs)) != len(outs):
        out.setdefault("_manifest", []).append("duplicate output paths")
    return out


def template_check(m):
    """Pre-training template: base entries fully checked (entry_check), pending arm entries well-formed. Returns {name: [problems]}."""
    out, bases = {}, {}
    if m.get("schema") != TEMPLATE_SCHEMA:
        return {"_manifest": [f"schema {m.get('schema')!r} is not {TEMPLATE_SCHEMA}"]}
    for e in m["entries"]:
        bad = []
        if e.get("arm_type") != "BASE" or (e.get("reference") or {}).get("kind") not in STORED:
            bad.append("a template entry must be a base reproduction control")
        try:
            bad += entry_check(e)
        except (OSError, ValueError, KeyError, ROCheckError) as ex:
            bad.append(f"entry check error: {type(ex).__name__}: {ex}")
        bases[(e.get("dataset"), e.get("seed"), e.get("epoch"), e.get("arm"))] = e.get("name")
        out[e["name"]] = bad
    for p in m.get("pending_arm_entries") or []:
        bad = []
        if bases.get((p.get("dataset"), p.get("seed"), p.get("epoch"), p.get("base"))) != p.get("own_base"):
            bad.append("own base is not a base entry of the same dataset / seed / endpoint")
        added, allowed, required = diff_rule(p)
        r = p.get("args_diff_rule") or {}
        if r.get("added") != added or set(r.get("allowed_changed") or []) != allowed or set(r.get("required_changed") or []) != required:
            bad.append("args diff rule differs from the checker's rule")
        fx = p.get("flags_expected") or {}
        if fx.get("free_router_readout") != "per_slot_lowrank" or fx.get("free_router_readout_rank") != "192" \
                or fx.get("routing_sparse_ot_teacher_only") != "False" or fx.get("routing_plan_detach_pool") != "True":
            bad.append("pending arm flags are not the CPD + RO flags")
        out["pending:" + p["name"]] = bad
    if len(out) != 24:
        out.setdefault("_manifest", []).append(f"{len(out)} records, expected 12 base + 12 pending")
    return out


def npz_arrays(path):
    with open(path, "rb") as f:
        raw = f.read()
    return dict(np.load(io.BytesIO(raw), allow_pickle=False))


def arrays_equal(a, b):
    if set(a) != set(b):
        return False, f"keys differ: {sorted(set(a) ^ set(b))}"
    for k in sorted(a):
        if a[k].dtype != b[k].dtype or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k]):
            return False, f"array {k} differs"
    return True, "all arrays equal"


def verify(e, side, comp, pinned, new_arrays=None, ref_arrays=None):
    ep = entry_epoch(e)
    v_leg = side.get("legacy_mAP_at_R")
    v_cmp = (comp.get("compat") or {}).get("legacy_mAP_at_R")
    gate = {
        "wrapper_mode_BIOG": (side.get("wrapper") or {}).get("mode") == "BIOG",
        "device_cpu": side.get("device") == "cpu",
        "same_run_epoch_dir": run_rel(side.get("result_dir", "")) is not None and run_rel(side.get("result_dir", "")) == run_rel(e["epoch_dir"]),
        "checkpoint_sha_equal": side.get("checkpoint_sha256") == e["checkpoint_sha256"],
        "epoch_equal": side.get("epoch") == ep,
        "n_query_equal_entry": side.get("n_query") == e["n_query"],
        "n_gallery_equal_entry": side.get("n_gallery") == e["n_gallery"],
        "dataset_equal_entry": str(side.get("dataset", "")).lower().startswith({"coco": "ms", "nus": "nus", "flickr": "flickr"}[e["dataset"]]),
        "legacy_vs_compat": v_leg is not None and v_cmp is not None and abs(v_leg - v_cmp) <= TOL,
    }
    imp = side.get("imported_sources") or {}
    unpinned = sorted(p for p, h in imp.items() if pinned.get(p) != h)
    gate["imported_sources_recorded"] = bool(imp)
    gate["imported_sources_pinned"] = not unpinned
    report = {}
    ref = e.get("reference") or {}
    if ref.get("kind") in STORED:
        ok, why = arrays_equal(new_arrays or {}, ref_arrays or {}) if new_arrays is not None and ref_arrays is not None else (False, "arrays not given")
        gate["stored_arrays_equal"] = ok
        gate["stored_legacy_equal"] = v_leg is not None and abs(v_leg - ref["legacy_mAP_at_R"]) <= TOL
        report["stored_kind"] = ref["kind"]
        report["stored_arrays"] = why
    elif ref.get("kind") == "new_run":
        report["historical"] = "new run (no stored reference)"
    else:
        gate["known_reference_kind"] = False
    return {"name": e["name"], "epoch": ep, "values": {"legacy_in_extraction": v_leg, "sr_compat": v_cmp}, "gate": gate,
            "report": report, "unpinned_imports": unpinned, "pass": all(gate.values()), "tol": TOL}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        cmd = argv[0]
        if cmd == "static":
            man, msha, pins_p = argv[1], argv[2], argv[3]
            m = load_manifest(man, msha)
            res = static_check(m, pins_txt(pins_p))
            bad = {k: v for k, v in res.items() if v}
            for k, v in res.items():
                print(f"[ro-check] static {k}: {'ok' if not v else 'REFUSED ' + str(v)}")
            if bad:
                print(f"[ro-check] static: {len(bad)} of {len(res)} entries refused; nothing may run", file=sys.stderr)
                return 1
            print(f"[ro-check] static: all {len(res)} entries ok")
            return 0
        if cmd == "template":
            res = template_check(json.load(open(argv[1])))
            bad = {k: v for k, v in res.items() if v}
            for k, v in res.items():
                print(f"[ro-check] template {k}: {'ok' if not v else 'REFUSED ' + str(v)}")
            print(f"[ro-check] template: {len(res) - len(bad)} of {len(res)} ok", file=sys.stderr if bad else sys.stdout)
            return 1 if bad else 0
        if cmd == "entry":
            man, msha, i = argv[1], argv[2], int(argv[3])
            e = load_manifest(man, msha)["entries"][i]
            bad = entry_check(e)
            if bad:
                print(f"[ro-check] {e['name']}: refused: {bad}", file=sys.stderr)
                return 1
            print(f"[ro-check] {e['name']}: identity ok")
            return 0
        if cmd == "verify":
            man, msha, i, side_p, comp_p, pins_p, out = argv[1], argv[2], int(argv[3]), argv[4], argv[5], argv[6], argv[7]
            e = load_manifest(man, msha)["entries"][i]
            pinned = json.load(open(pins_p))["sources"]
            new_a = ref_a = None
            if (e.get("reference") or {}).get("kind") in STORED:
                new_a = npz_arrays(e["out_npz"])
                ref_a = npz_arrays(e["reference"]["code"])
            res = verify(e, json.load(open(side_p)), json.load(open(comp_p)), pinned, new_a, ref_a)
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
            print(json.dumps({"name": res["name"], "pass": res["pass"], "report": res["report"]}))
            return 0 if res["pass"] else 1
        raise ROCheckError(f"unknown command {cmd!r}")
    except (ROCheckError, OSError, ValueError, KeyError, IndexError) as ex:
        print(f"[ro-check] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
