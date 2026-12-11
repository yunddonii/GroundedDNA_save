"""stageWD/run_production.py -- sequential production launcher for the W gradient diagnosis (plan v2 2.1-2.5; audit follow-up W2).

  CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 python run_production.py --pins PINS_WD.json --out_dir OUT --timeout_s 900 [--dry_run]

Before anything runs (pre-flight; any failure -> rc 2, nothing started, nothing written under OUT):
  * this file, every pinned stageWD tool and shared-tree source file match PINS (sha256);
  * the manifest and the three batch files match PINS; every fidelity comparison output named in PINS matches its sha, says
    pass, and names the pinned wdiag.py;
  * the manifest's (arm, dataset, epoch) set equals PINS expected_items; every item is present, its model / args sha256 equal the
    manifest's, and its runtime sidecar epoch equals the item's epoch;
  * OUT does not exist (an existing output is never overwritten).
Run (not with --dry_run): OUT is created; checkpoints run one at a time in manifest order, each as ONE subprocess
  `timeout --kill-after=60 <timeout_s> python wdiag.py measure --production ...` (8 fixed batches); the item's hashes are checked
  again right before its run; the output must then parse without NaN / Inf, hold 8 batches, name the item's model sha256 and the
  pinned wdiag.py. The first nonzero rc or failed output check stops the launcher (rc 1); later items stay "not_run". No retry.
  OUT/summary.json says "running" until the end, then "complete" (rc 0), "stopped_at_failure" (rc 1) or "interrupted" (rc 130).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"


class Refused(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _reject_constant(x):
    raise ValueError(f"non-finite number in JSON: {x}")


def write_summary(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(tmp, path)


def item_key(it):
    return f"{it['arm']}_{it['dataset']}_e{int(it['epoch']):03d}"


def check_item(it):
    d = it["ckpt_dir"]
    m, t, rj = (os.path.join(d, "model_state_dict.pth"), os.path.join(d, "args.txt"),
                os.path.join(d, "model_state_dict.pth.runtime.json"))
    if it.get("status") != "present":
        raise Refused(f"{item_key(it)}: manifest status {it.get('status')}")
    for p in (m, t, rj):
        if not os.path.isfile(p):
            raise Refused(f"{item_key(it)}: missing {p}")
    if sha256(m) != it["model_sha256"] or sha256(t) != it["args_sha256"]:
        raise Refused(f"{item_key(it)}: checkpoint or args.txt sha256 differs from the manifest")
    ep = json.load(open(rj)).get("checkpoint_epoch_zero_based")
    if int(ep) != int(it["epoch"]):
        raise Refused(f"{item_key(it)}: runtime epoch {ep} != manifest epoch {it['epoch']}")


def preflight(pins_path):
    pins = json.load(open(pins_path))
    roots = pins["source_paths"]
    me = os.path.abspath(__file__)
    if pins["sources"].get("stageWD/run_production.py") != sha256(me):
        raise Refused("run_production.py differs from the pinned sha256")
    for k, v in pins["sources"].items():
        pre = k.split("/", 1)[0] + "/"
        p = os.path.join(roots[pre], k[len(pre):])
        if not os.path.isfile(p) or sha256(p) != v:
            raise Refused(f"pinned source changed or missing: {k}")
    man_p = pins["manifest"]["path"]
    if sha256(man_p) != pins["manifest"]["sha256"]:
        raise Refused("manifest sha256 differs from PINS")
    for ds, b in pins["batches"].items():
        if sha256(b["path"]) != b["sha256"]:
            raise Refused(f"batch file {ds} sha256 differs from PINS")
    wd_sha = pins["sources"]["stageWD/wdiag.py"]
    for p, v in pins["fidelity_outputs"].items():
        if sha256(p) != v:
            raise Refused(f"fidelity output changed: {p}")
        r = json.load(open(p), parse_constant=_reject_constant)
        if r.get("pass") is not True or r.get("tool_sha256") != wd_sha or r.get("args_diffs") or r.get("rows_in_opt_train") is not True:
            raise Refused(f"fidelity output does not certify the pinned wdiag.py: {p}")
    man = json.load(open(man_p))
    items = man["items"]
    keys = sorted([it["arm"], it["dataset"], int(it["epoch"])] for it in items)
    if keys != sorted([list(x) for x in pins["expected_items"]]) or len(keys) != len(set(map(tuple, keys))):
        raise Refused("manifest items differ from PINS expected_items")
    for it in items:
        check_item(it)
        if it["dataset"] not in pins["batches"]:
            raise Refused(f"{item_key(it)}: no pinned batch file for {it['dataset']}")
    return pins, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--timeout_s", type=int, required=True); ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "" or os.environ.get("GDNA_NUM_SEMANTIC_PARTS") != "5":
        print("REFUSED: run with CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5", flush=True)
        return 2
    out_dir = os.path.abspath(a.out_dir)
    try:
        if os.path.lexists(out_dir):
            raise Refused(f"output directory exists, never overwritten: {out_dir}")
        if not (60 <= a.timeout_s <= 7200):
            raise Refused(f"timeout_s {a.timeout_s} outside [60, 7200]")
        pins, items = preflight(a.pins)
    except Refused as e:
        print(f"REFUSED (pre-flight): {e}", flush=True)
        return 2
    plan = []
    for it in items:
        out = os.path.join(out_dir, item_key(it) + ".json")
        cmd = ["timeout", "--kill-after=60", str(a.timeout_s), PY, os.path.join(HERE, "wdiag.py"), "measure", "--production",
               "--ckpt_dir", it["ckpt_dir"], "--epoch", str(int(it["epoch"])), "--batches", pins["batches"][it["dataset"]]["path"],
               "--out", out]
        plan.append((it, out, cmd))
    print(f"pre-flight OK: {len(plan)} checkpoints x 8 batches, timeout {a.timeout_s} s each, out {out_dir}", flush=True)
    if a.dry_run:
        for it, out, cmd in plan:
            print("DRY-RUN would run:", " ".join(cmd), flush=True)
        print("DRY-RUN: nothing executed, nothing written", flush=True)
        return 0
    os.makedirs(out_dir)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", GDNA_NUM_SEMANTIC_PARTS="5", OMP_NUM_THREADS="8", PYTHONHASHSEED="0")
    summ_p = os.path.join(out_dir, "summary.json")
    summ = {"status": "running", "launcher_sha256": sha256(os.path.abspath(__file__)), "pins": os.path.abspath(a.pins),
            "pins_sha256": sha256(a.pins), "timeout_s": a.timeout_s, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "items": [{"key": item_key(it), "ckpt_dir": it["ckpt_dir"], "status": "not_run", "rc": None} for it, _, _ in plan]}
    write_summary(summ_p, summ)
    rc_final = 0
    try:
        for i, (it, out, cmd) in enumerate(plan):
            rec = summ["items"][i]
            try:
                check_item(it)
                if os.path.lexists(out):
                    raise Refused(f"output exists: {out}")
            except Refused as e:
                rec.update(status="refused_before_run", detail=str(e)); rc_final = 1
                break
            t0 = time.time()
            rec.update(status="running", cmd=" ".join(cmd)); write_summary(summ_p, summ)
            with open(os.path.join(out_dir, item_key(it) + ".log"), "w") as lg:
                rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env, cwd=HERE).returncode
            rec.update(rc=rc, seconds=round(time.time() - t0, 1))
            if rc != 0:
                rec["status"] = "failed"; rc_final = 1
                break
            try:
                r = json.load(open(out), parse_constant=_reject_constant)
                assert r.get("production") is True and len(r["batches"]) == 8
                assert r["model_sha256"] == it["model_sha256"] and r["tool_sha256"] == pins["sources"]["stageWD/wdiag.py"]
                rec.update(status="ok", out=out, out_sha256=sha256(out))
            except Exception as e:      # noqa: BLE001
                rec.update(status="output_check_failed", detail=repr(e)); rc_final = 1
                break
            finally:
                write_summary(summ_p, summ)
            print(f"[{i + 1}/{len(plan)}] {item_key(it)} ok ({rec['seconds']} s)", flush=True)
    except KeyboardInterrupt:
        summ["status"] = "interrupted"; summ["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        write_summary(summ_p, summ)
        return 130
    summ["status"] = "complete" if rc_final == 0 else "stopped_at_failure"
    summ["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    write_summary(summ_p, summ)
    print(f"launcher {summ['status']}: " + ", ".join(f"{r['key']}={r['status']}" for r in summ["items"]), flush=True)
    return rc_final


if __name__ == "__main__":
    sys.exit(main())
