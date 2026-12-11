"""Identity checks of run_sr_extract.sh (follow-up audit 2026-11-25 section 3, S3 / S4). Reads and hashes files only.

  sr_preflight.py preflight MANIFEST LAUNCHER   -> structural manifest check, pins (shared sources, SR tools, data, the
                                                   launcher itself, this helper), stored V4 reference records, outputs
                                                   absent, disk. Prints every problem; exit 0 ok / 1 fail.
  sr_preflight.py entry MANIFEST I LAUNCHER     -> right before extraction I: pins again, then the checkpoint, args.txt,
                                                   runtime sidecar and run config.pt hashes of entry I, outputs absent.
A matching V4 value never substitutes for these checks. Pins come from the manifest's "pins" record (path + sha256).
"""
import hashlib
import json
import os
import sys

EXPECTED = {("CPD", d, 42) for d in ("coco", "nus", "flickr")} | \
           {(a, d, s) for a in ("CURRENT", "OFF") for d in ("coco", "nus", "flickr") for s in (42, 43, 44)}
MIN_FREE = 22 * 1024 ** 3


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha_or_none(path):
    try:
        return sha(path)
    except OSError:
        return None


def outputs_of(e):
    stem = os.path.splitext(e["out_npz"])[0]
    return [e["out_npz"], stem + ".json", stem + ".log", stem + "_compat.json", stem + "_v4.json"]


def structural(man):
    """Do not trust count fields: the real entries must be exactly the 21 (arm, dataset, seed) of the contract."""
    bad = []
    ents = man.get("entries")
    if not isinstance(ents, list):
        return ["manifest has no entry list"]
    if len(ents) != len(EXPECTED):
        bad.append(f"entry count {len(ents)} != {len(EXPECTED)}")
    keys = [(e.get("arm"), e.get("dataset"), e.get("seed")) for e in ents]
    dup = sorted({k for k in keys if keys.count(k) > 1}, key=str)
    if dup:
        bad.append(f"duplicate entry {dup}")
    if set(keys) != EXPECTED:
        bad.append(f"arm-dataset-seed set differs: missing {sorted(EXPECTED - set(keys), key=str)}, "
                   f"unexpected {sorted(set(keys) - EXPECTED, key=str)}")
    outs = [e.get("out_npz") for e in ents]
    if len(set(outs)) != len(outs):
        bad.append("duplicate output path")
    for e in ents:
        if "problem" in e:
            bad.append(f"entry problem {e.get('arm')} {e.get('dataset')} {e.get('seed')}: {e['problem']}")
        for k in ("checkpoint", "checkpoint_sha256", "args_sha256", "runtime_sha256", "config_sha256", "run_dir",
                  "epoch_dir", "stored_record", "stored_record_sha256", "stored_mAP_at_R", "out_npz"):
            if e.get(k) in (None, ""):
                bad.append(f"entry {e.get('arm')} {e.get('dataset')} {e.get('seed')} lacks {k}")
    return bad


def verify_pins(man, launcher):
    bad = []
    rec = man.get("pins") or {}
    p = rec.get("path")
    if not p or _sha_or_none(p) != rec.get("sha256"):
        return [f"pins file missing or changed: {p}"]
    pins = json.load(open(p))
    for path, h in sorted(pins.get("sources", {}).items()) + sorted(pins.get("data", {}).items()):
        if _sha_or_none(path) != h:
            bad.append(f"pinned file changed or missing: {path}")
    if _sha_or_none(launcher) != pins.get("launcher_sha256"):
        bad.append(f"launcher hash differs from the pin: {launcher}")
    if _sha_or_none(os.path.abspath(__file__)) != pins.get("helper_sha256"):
        bad.append("preflight helper hash differs from the pin")
    return bad


def verify_stored(man):
    bad = []
    for e in man.get("entries", []):
        r = (e.get("stored_record") or {}).get("path")
        if not r or _sha_or_none(r) != e.get("stored_record_sha256"):
            bad.append(f"stored reference record changed or missing: {r}")
    return bad


def outputs_absent(entries):
    return [f"output exists: {f}" for e in entries for f in outputs_of(e) if os.path.exists(f)]


def entry_inputs(e):
    bad = []
    ck = e["checkpoint"]
    for path, key, label in ((ck, "checkpoint_sha256", "checkpoint"),
                             (os.path.join(e["epoch_dir"], "args.txt"), "args_sha256", "args.txt"),
                             (ck + ".runtime.json", "runtime_sha256", "runtime sidecar"),
                             (os.path.join(e["run_dir"], "config.pt"), "config_sha256", "run config.pt")):
        if _sha_or_none(path) != e.get(key):
            bad.append(f"{label} hash mismatch: {path}")
    return bad


def main():
    mode, man_path = sys.argv[1], sys.argv[2]
    man = json.load(open(man_path))
    if mode == "preflight":
        launcher = sys.argv[3]
        bad = structural(man)
        bad += verify_pins(man, launcher)
        bad += verify_stored(man)
        bad += outputs_absent(man.get("entries", []))
        st = os.statvfs(os.path.dirname(os.path.abspath(man_path)))
        if st.f_bavail * st.f_frsize < MIN_FREE:
            bad.append("less than 22 GB free")
        print("[sr-extract] pre-check " + ("FAIL: " + " | ".join(bad) if bad else "ok"), flush=True)
        sys.exit(1 if bad else 0)
    if mode == "entry":
        i, launcher = int(sys.argv[3]), sys.argv[4]
        e = man["entries"][i]
        bad = verify_pins(man, launcher) + entry_inputs(e) + outputs_absent([e])
        print("[sr-extract] entry check " + ("FAIL: " + " | ".join(bad) if bad else "ok"), flush=True)
        sys.exit(1 if bad else 0)
    sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
