"""(2026-12-03, NOT package) Build the frozen copy /home/yschoi/gdna_native_off_dev the same way as /home/yschoi/gdna_native_dev:
the same 21 named code files (gdna_native_dev/COPY_MANIFEST.json), copied (not linked) from /home/yschoi/GroundedDNA. Each copied file
must hash to the gdna_native_dev COPY_MANIFEST sha256 AND to the gdna_native_dev copy (so both trees start byte-identical); any
difference refuses. Writes COPY_MANIFEST.json (exclusive). The ONE later edit (scripts/train_native_dna_baseline.py, default-off
--stop_before_test) is made afterwards and recorded by record_off_dev_edit.py, never here.

    python -I make_off_dev.py
"""
import hashlib
import json
import os
import shutil
import sys
import time

SRC_ROOT = "/home/yschoi/GroundedDNA"
DEV = "/home/yschoi/gdna_native_dev"
OFF = "/home/yschoi/gdna_native_off_dev"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if os.path.exists(OFF):
        sys.exit(f"{OFF} exists; refusing")
    dev_manifest = json.load(open(os.path.join(DEV, "COPY_MANIFEST.json")))
    plan = []
    for e in dev_manifest["files"]:
        src = os.path.join(SRC_ROOT, e["rel"])
        if os.path.islink(src) or not os.path.isfile(src):
            sys.exit(f"source is not a regular file: {src}")
        s, d = sha(src), sha(os.path.join(DEV, e["rel"]))
        if not (s == d == e["sha256"]):
            sys.exit(f"{e['rel']}: source {s[:12]} dev {d[:12]} manifest {e['sha256'][:12]} differ; refusing")
        plan.append((e, src))
    os.makedirs(OFF)
    files = []
    for e, src in plan:
        dst = os.path.join(OFF, e["rel"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        got = sha(dst)
        if got != e["sha256"]:
            sys.exit(f"copy mismatch {dst}")
        files.append({"rel": e["rel"], "source": src, "sha256": got, "bytes": os.path.getsize(dst), "copy": dst,
                      "gdna_native_dev_sha256": e["sha256"], "exec_20260911_sha256": e.get("exec_20260911_sha256")})
    man = {"created": time.strftime("%F %T %Z"), "source_root": SRC_ROOT, "built_like": DEV + "/COPY_MANIFEST.json",
           "rule": ("the same 21 named code files as gdna_native_dev, copied (not linked) from GroundedDNA; every copy equals the "
                    "gdna_native_dev copy byte for byte at build time; exactly one file is edited afterwards "
                    "(scripts/train_native_dna_baseline.py, default-off --stop_before_test; see EDIT_RECORD.json)"),
           "n_files": len(files), "files": files}
    with open(os.path.join(OFF, "COPY_MANIFEST.json"), "x") as f:
        json.dump(man, f, indent=1)
    print(OFF, len(files), "files", sha(os.path.join(OFF, "COPY_MANIFEST.json")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
