"""(2026-12-03, NOT package) Record the one edit of the frozen copy gdna_native_off_dev: scripts/train_native_dna_baseline.py gains a
default-off --stop_before_test. Checks that every OTHER copied file still equals COPY_MANIFEST.json, that the edited file differs from
the gdna_native_dev trainer only by added lines (no removed or changed line), and writes EDIT_RECORD.json + the unified diff
(exclusive create).    python -I record_off_dev_edit.py
"""
import difflib
import hashlib
import json
import os
import sys
import time

OFF = "/home/yschoi/gdna_native_off_dev"
DEV = "/home/yschoi/gdna_native_dev"
REL = "scripts/train_native_dna_baseline.py"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    man = json.load(open(os.path.join(OFF, "COPY_MANIFEST.json")))
    others = [e for e in man["files"] if e["rel"] != REL]
    bad = [e["rel"] for e in others if sha(os.path.join(OFF, e["rel"])) != e["sha256"]]
    if bad or len(others) != 20:
        sys.exit(f"unedited files changed: {bad}")
    a = open(os.path.join(DEV, REL)).read().splitlines(keepends=True)
    b = open(os.path.join(OFF, REL)).read().splitlines(keepends=True)
    diff = list(difflib.unified_diff(a, b, fromfile=os.path.join(DEV, REL), tofile=os.path.join(OFF, REL), n=2))
    removed = [l for l in diff if l.startswith("-") and not l.startswith("---")]
    added = [l for l in diff if l.startswith("+") and not l.startswith("+++")]
    if removed or not added:
        sys.exit(f"edit must only add lines: removed={len(removed)} added={len(added)}")
    dpath = os.path.join(OFF, "TRAINER_STOP_FLAG.diff")
    with open(dpath, "x") as f:
        f.writelines(diff)
    rec = {"created": time.strftime("%F %T %Z"), "edited": os.path.join(OFF, REL), "edited_sha256": sha(os.path.join(OFF, REL)),
           "original": os.path.join(DEV, REL), "original_sha256": sha(os.path.join(DEV, REL)),
           "diff": dpath, "diff_sha256": sha(dpath), "lines_added": len(added), "lines_removed": 0,
           "copy_manifest_sha256": sha(os.path.join(OFF, "COPY_MANIFEST.json")), "unedited_files_verified": len(others),
           "behaviour": ("--stop_before_test (argparse default SUPPRESS: absent from vars(args), config.json and the checkpoint config "
                         "when not given). Given: after the training loop of a run without a validation split, return 0 before "
                         "_make_dataset(args, 'test'); --weights with the flag raises. Flag off: no code path changes.")}
    with open(os.path.join(OFF, "EDIT_RECORD.json"), "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
