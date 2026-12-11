"""Builds PINS_TCRTSR.json first, then PINS_TCRTSR.txt (sha256sum format) that also pins the JSON. Refuses to overwrite.
Adapted from stageSR/tcsr/make_tcsr_pins.py v2 (b244edc6): same JSON-then-TXT binding, no self-hash loop.
  sources ("sources" map = the import allowlist tcrtsr_check verify compares each extraction against): every source of
           stageSR/tcsr/PINS_TCSR.json "sources" (the set the 11-26 TCSR CTRL / BASE extractions passed with), re-hashed now;
           any whose hash changed since PINS_TCSR is listed (and a changed one must be reviewed before any run)
  data:    the attempt-2 data files of PINS_SR_attempt2_20261125.json (re-hashed; a change is refused) + every manifest entry's checkpoint /
           runtime / args / config (the hash is computed from the BYTES and must equal the manifest's record, else refused) +
           the CTRL attempt-2 code / sidecar + the manifest itself
  own:     this stage's files
Usage: make_tcrtsr_pins.py"""
import hashlib
import json
import os
import sys

T = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr"
TCSR_J = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/PINS_TCSR.json"
TCSR_J_SHA = "19152a8e7742c2244840658f7546cad5c2cc1cbc322778c6831e7b091c871d0a"
A2 = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/PINS_SR_attempt2_20261125.json"
OWN = ["tcrtsr_check.py", "tcrtsr_manifest.py", "tcrtsr_manifest.json", "tcrtsr_table.py", "run_tcrtsr.sh", "make_tcrtsr_pins.py",
       "tests/test_tcrtsr.py", "tests/fake_runner_check.sh", "run_tcrtsr_mutants.py"]
TCSR_TABLE = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/tcsr_table.py"   # imported by tcrtsr_table


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    txt, js = os.path.join(T, "PINS_TCRTSR.txt"), os.path.join(T, "PINS_TCRTSR.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[tcrtsr-pins] PINS_TCRTSR exists; refusing to overwrite", file=sys.stderr)
        return 1
    if sha(TCSR_J) != TCSR_J_SHA:
        print("[tcrtsr-pins] PINS_TCSR.json changed", file=sys.stderr)
        return 1
    base = json.load(open(TCSR_J))
    src, changed = {}, []
    for p, h in base["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
    src.setdefault(TCSR_TABLE, sha(TCSR_TABLE))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():               # the SR population / caption / label files (unchanged since 11-25: refused otherwise)
        data[p] = sha(p)
        if data[p] != h:
            print(f"[tcrtsr-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(T, "tcrtsr_manifest.json")
    man = json.load(open(man_p))
    bad = []
    for e in man["entries"]:
        for k in ("checkpoint", "runtime", "args", "config"):
            h = sha(e[k])
            if h != e[f"{k}_sha256"]:
                bad.append(f"{e['name']} {k}")
            if data.get(e[k], h) != h:
                bad.append(f"{e[k]}: two hashes")
            data[e[k]] = h
        ref = e["reference"]
        if ref["kind"] == "attempt2_code_gate":
            for k in ("code", "sidecar"):
                h = sha(ref[k])
                if h != ref[f"{k}_sha256"]:
                    bad.append(f"CTRL {k}")
                data[ref[k]] = h
    if bad:
        print(f"[tcrtsr-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    data[man_p] = sha(man_p)
    own = {os.path.join(T, f): sha(os.path.join(T, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "tcsr_pins_json": TCSR_J,
           "tcsr_pins_json_sha256": TCSR_J_SHA, "sources_changed_since_tcsr_pins": changed, "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "w") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[tcrtsr-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"sources changed since PINS_TCSR: {changed}")
    print(f"[tcrtsr-pins] PINS_TCRTSR.txt {sha(txt)}  PINS_TCRTSR.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
