"""TCX smoke evidence manifest (supervision 'TCX v2 기술 검토' item 2, for the cells package). After the canonical smoke ends, hashes
the complete smoke record ONCE; before the cells start, --verify proves the record is still the same bytes. Reads files only.

  smoke_evidence.py build  OUT.json     (refuses if OUT exists; exit 0 written, 1 a required file is missing, 2 refused)
  smoke_evidence.py verify MANIFEST.json --sha SHA256   (exit 0 every file has the recorded sha and the manifest has SHA, 1 otherwise)

Files: out/smoke/{smoke_ok.json, tau_evidence.json, nest_smoke.json, harness_e004.pt, cells.txt, times.txt, times_tau.txt,
times_nest.txt, PINS_at_smoke.txt, PINS_at_smoke.sha256, harness.log, tau_evidence.log, nest_smoke.log, <tau tag>.log, <nest tag>.log};
the tmux log and status of tcx_smoke_20261128; for each smoke run dir: args.txt, log.csv, model_state_dict.pth (+ runtime sidecar) and
every epoch_ckpt/eXXX/model_state_dict.pth (+ sidecar). Records the PINS_TCX.txt sha at build time.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tcx as G  # noqa: E402

ST = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux"
SM = os.path.join(HERE, "out", "smoke")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files():
    tags = G.smoke_tags()
    fs = [os.path.join(SM, f) for f in ("smoke_ok.json", "tau_evidence.json", "nest_smoke.json", "harness_e004.pt", "cells.txt", "times.txt",
                                        "times_tau.txt", "times_nest.txt", "PINS_at_smoke.txt", "PINS_at_smoke.sha256", "harness.log",
                                        "tau_evidence.log", "nest_smoke.log")]
    fs += [os.path.join(SM, t + ".log") for t in tags.values()]
    fs += [os.path.join(ST, "tcx_smoke_20261128.log"), os.path.join(ST, "tcx_smoke_20261128.status")]
    so = json.load(open(os.path.join(SM, "smoke_ok.json")))
    for k in ("tau", "nest"):
        d = so["run_dirs"][k]
        fs += [os.path.join(d, "args.txt"), os.path.join(d, "log.csv"), os.path.join(d, "model_state_dict.pth"),
               os.path.join(d, "model_state_dict.pth.runtime.json")]
        ed = os.path.join(d, "epoch_ckpt")
        for e in sorted(os.listdir(ed)):
            fs += [os.path.join(ed, e, "model_state_dict.pth"), os.path.join(ed, e, "model_state_dict.pth.runtime.json")]
    return fs


def build(out):
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    fs = files()
    miss = [f for f in fs if not os.path.isfile(f)]
    if miss:
        print("missing:", miss)
        return 1
    man = {"files": {f: sha(f) for f in fs}, "pins_tcx_sha256": sha(os.path.join(HERE, "PINS_TCX.txt")), "tags": G.smoke_tags()}
    with open(out + ".tmp", "w") as fh:
        json.dump(man, fh, indent=1)
    os.rename(out + ".tmp", out)
    print(f"{out}: {len(fs)} files; manifest sha256 {sha(out)}")
    return 0


def verify(man_p, want):
    if sha(man_p) != want:
        print("manifest sha differs from the recorded value")
        return 1
    man = json.load(open(man_p))
    bad = [f for f, h in man["files"].items() if not os.path.isfile(f) or sha(f) != h]
    if bad:
        print("changed or missing since the evidence manifest:", bad[:10])
        return 1
    print(f"evidence manifest OK ({len(man['files'])} files)")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "build":
        sys.exit(build(a[1]))
    if len(a) == 4 and a[0] == "verify" and a[2] == "--sha":
        sys.exit(verify(a[1], a[3]))
    print(__doc__)
    sys.exit(2)
