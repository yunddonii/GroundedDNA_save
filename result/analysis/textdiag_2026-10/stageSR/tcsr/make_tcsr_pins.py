"""Builds PINS_TCSR.txt (sha256sum format, all entries) and PINS_TCSR.json ({"sources": {path: sha}, "data": {...}}; the
"sources" map is what tcsr_check verify compares each extraction's recorded imported sources against). Refuses to overwrite.
Sources = the attempt-2 traced extraction sources (PINS_SR_attempt2_20261125.json "sources", re-hashed now: the shared tree
has changed since, e.g. the 11-25 D-b default-off application) + the B0 v2 run's actual imported sources + the SR tools the
runner calls + the BIOG wrapper / projection + this stage's own files. Data = the attempt-2 "data" files + every manifest
entry's checkpoint / args / runtime / config + the CTRL attempt-2 code / sidecar + the BASE stored records + the manifest.
Reports which attempt-2 entries changed hash since 11-25 (expected for shared sources; a changed DATA file is refused).
Usage: make_tcsr_pins.py
"""
import hashlib
import json
import os
import sys

T = os.path.dirname(os.path.abspath(__file__))
S = os.path.dirname(T)
TD = os.path.dirname(S)
A2 = os.path.join(S, "PINS_SR_attempt2_20261125.json")
B0OUT = os.path.join(S, "diag3", "b0", "out_b0_s42", "B0_CURRENT_s42.json")
OWN = ["tcsr_manifest.py", "tcsr_manifest.json", "tcsr_check.py", "tcsr_table.py", "run_tcsr.sh", "make_tcsr_pins.py",
       "tests/test_tcsr.py", "tests/fake_runner_check.sh", "run_tcsr_mutants.py"]
SR_TOOLS = ["sr_codes.py", "sr_score.py", "sr_metrics.py", "sr_axes.py", "sr_data.py", "sr_text.py", "v4_check.py",
            "lexicon_action.txt", "lexicon_place.txt"]
WRAP = [os.path.join(TD, "stageRA", "postbio_score.py"), os.path.join(TD, "stageRA", "slot_aware_projection.py")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    txt, js = os.path.join(T, "PINS_TCSR.txt"), os.path.join(T, "PINS_TCSR.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[tcsr-pins] PINS_TCSR exists; refusing to overwrite", file=sys.stderr)
        return 1
    a2 = json.load(open(A2))
    src = {}
    changed_src, changed_data = [], []
    for p, h in a2["sources"].items():
        if not os.path.isfile(p):
            print(f"[tcsr-pins] attempt-2 source missing: {p}", file=sys.stderr)
            return 1
        src[p] = sha(p)
        if src[p] != h:
            changed_src.append(os.path.relpath(p, "/home/yschoi"))
    b0 = json.load(open(B0OUT))
    for p in list(b0["imported_tree_sources"]) + [b0["configuration_binding"]["sign_helper"]["path"]]:
        src.setdefault(p, sha(p))
    for f in SR_TOOLS:
        src.setdefault(os.path.join(S, f), sha(os.path.join(S, f)))
    for p in WRAP:
        src.setdefault(p, sha(p))
    data = {}
    for p, h in a2["data"].items():
        if not os.path.isfile(p):
            print(f"[tcsr-pins] attempt-2 data file missing: {p}", file=sys.stderr)
            return 1
        data[p] = sha(p)
        if data[p] != h:
            changed_data.append(p)
    if changed_data:
        print(f"[tcsr-pins] attempt-2 DATA changed since 11-25 (refused): {changed_data}", file=sys.stderr)
        return 1
    man = json.load(open(os.path.join(T, "tcsr_manifest.json")))
    for e in man["entries"]:
        for k in ("checkpoint", "args", "runtime", "config"):
            data.setdefault(e[k], sha(e[k]))
        ref = e["reference"]
        if ref["kind"] == "attempt2_code_gate":
            data.setdefault(ref["code"], sha(ref["code"]))
            data.setdefault(ref["sidecar"], sha(ref["sidecar"]))
        elif ref["kind"] == "historical_BIOG_report_only":
            data.setdefault(ref["record"], sha(ref["record"]))
    own = {os.path.join(T, f): sha(os.path.join(T, f)) for f in OWN}
    # (v2, supervision TCSR §1) the JSON is the checker's import allowlist: complete it FIRST, then pin its bytes in the TXT
    # (no self-hash loop: the JSON does not name the TXT)
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own,
           "attempt2_pins": A2, "attempt2_pins_sha256": sha(A2), "b0_import_record": B0OUT,
           "attempt2_sources_changed_since_1125": changed_src, "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "w") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[tcsr-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + PINS_TCSR.json); "
          f"attempt-2 sources changed since 11-25: {changed_src}")
    print(f"[tcsr-pins] PINS_TCSR.txt {sha(txt)}  PINS_TCSR.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
