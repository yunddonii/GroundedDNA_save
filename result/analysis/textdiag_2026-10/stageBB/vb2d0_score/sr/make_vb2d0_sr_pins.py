"""Builds PINS_VB2D0_SR.json first, then PINS_VB2D0_SR.txt (sha256sum format) that also pins the JSON. Refuses to overwrite.
Adapted from stageSR/tcrtsr/make_tcrtsr_pins.py (same JSON-then-TXT binding, no self-hash loop), with one addition: the suffix path.
  sources  ("sources" = the import allowlist vb2d0_sr_check verify compares each extraction against): every source of
           stageSR/tcrtsr/PINS_TCRTSR.json "sources" (the set the TCRTSR extractions passed with) UNION every .py entry of
           stageBB/PINS_BB_VTB2.txt (the traced trainer / model / scorer set of the current tree, incl. dna_utils/clip_suffix_identity.py
           that a suffix-model extraction imports), all re-hashed now; a PINS_BB_VTB2 .py entry that changed is refused; a TCRTSR
           source that changed is listed; + tcsr_table.py (imported by the table)
  data     the attempt-2 SR data files (PINS_SR_attempt2_20261125.json "data", refused if changed) + every non-.py entry of
           PINS_BB_VTB2 (the _pfx10 prefix caches, snapshot identity files; refused if changed) + every manifest entry's checkpoint /
           runtime / args / config (bytes must equal the manifest record) + the CTRL attempt-2 code / sidecar + each mideval reference
           + the manifest itself + (supervision 9947109a §3) the accepted G1V16 evidence: g1v16_ok.json and the g1v16_vb2 tmux status,
           each at its full fixed sha (refused if changed); its scope is the Flickr s42 epochs 0-1 smoke only
  own      this stage's files
Usage: make_vb2d0_sr_pins.py"""
import hashlib
import json
import os
import sys

T = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/sr"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
TCRTSR_J = os.path.join(TD, "stageSR", "tcrtsr", "PINS_TCRTSR.json")
TCRTSR_J_SHA = "823295ba"                                   # first 8 of the reviewed PINS_TCRTSR.json (checked as a prefix)
VTB2 = os.path.join(TD, "stageBB", "PINS_BB_VTB2.txt")
VTB2_SHA = "8e753b8d"                                       # first 8 of the reviewed 193-line PINS_BB_VTB2.txt
A2 = os.path.join(TD, "stageSR", "PINS_SR_attempt2_20261125.json")
TCSR_TABLE = os.path.join(TD, "stageSR", "tcsr", "tcsr_table.py")
G1V16_EVIDENCE = {os.path.join(TD, "stageBB", "out", "G1V16_smoke", "vb2", "g1v16_ok.json"):
                  "bd76fdd00f9b8c3a1765f7ee32328ff2745c2a38a8fc29903a8c3e4221833c79",
                  os.path.join(TD, "stageV8", "r7_checks", "tmux", "g1v16_vb2.status"):
                  "5f38b39f4f8add9ba8c803cd58caf6cc50bfedc594f9fa63dc957c8151c6da17"}
OWN = ["vb2d0_sr_check.py", "vb2d0_sr_manifest.py", "vb2d0_sr_manifest.json", "vb2d0_sr_table.py", "run_vb2d0_sr.sh",
       "make_vb2d0_sr_pins.py", "tests/test_vb2d0_sr.py", "tests/fake_runner_check.sh"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    txt, js = os.path.join(T, "PINS_VB2D0_SR.txt"), os.path.join(T, "PINS_VB2D0_SR.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[vb2d0-sr-pins] PINS_VB2D0_SR exists; refusing to overwrite", file=sys.stderr)
        return 1
    if not sha(TCRTSR_J).startswith(TCRTSR_J_SHA) or not sha(VTB2).startswith(VTB2_SHA):
        print("[vb2d0-sr-pins] PINS_TCRTSR.json or PINS_BB_VTB2.txt is not the reviewed file", file=sys.stderr)
        return 1
    src, changed, bad = {}, [], []
    for p, h in json.load(open(TCRTSR_J))["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
    data = {}
    for line in open(VTB2):
        h, p = line.rstrip("\n").split("  ", 1)
        cur = sha(p)
        if cur != h:
            bad.append(f"PINS_BB_VTB2 entry changed: {p}")
        (src if p.endswith(".py") else data)[p] = cur
    src.setdefault(TCSR_TABLE, sha(TCSR_TABLE))
    for p, h in json.load(open(A2))["data"].items():
        data[p] = sha(p)
        if data[p] != h:
            bad.append(f"attempt-2 data changed since 11-25: {p}")
    man_p = os.path.join(T, "vb2d0_sr_manifest.json")
    man = json.load(open(man_p))
    for e in man["entries"]:
        for k in ("checkpoint", "runtime", "args", "config"):
            h = sha(e[k])
            if h != e[f"{k}_sha256"]:
                bad.append(f"{e['name']} {k}: bytes differ from the manifest")
            if data.get(e[k], h) != h:
                bad.append(f"{e[k]}: two hashes")
            data[e[k]] = h
        ref = e["reference"]
        refs = (("code", "code_sha256"), ("sidecar", "sidecar_sha256")) if ref["kind"] == "attempt2_code_gate" else (("mideval", "mideval_sha256"),)
        for k, hk in refs:
            h = sha(ref[k])
            if h != ref[hk]:
                bad.append(f"{e['name']} reference {k} changed")
            data[ref[k]] = h
    if bad:
        print(f"[vb2d0-sr-pins] refused: {bad[:10]}", file=sys.stderr)
        return 1
    for p, h in G1V16_EVIDENCE.items():
        if not os.path.isfile(p) or sha(p) != h:
            print(f"[vb2d0-sr-pins] refused: G1V16 evidence changed or missing: {p}", file=sys.stderr)
            return 1
        data[p] = h
    data[man_p] = sha(man_p)
    own = {os.path.join(T, f): sha(os.path.join(T, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "tcrtsr_pins_json": TCRTSR_J,
           "pins_bb_vtb2": VTB2, "g1v16_evidence": G1V16_EVIDENCE, "g1v16_scope": "Flickr s42 epochs 0-1 only; not COCO / NUS / the full horizon",
           "sources_changed_since_tcrtsr_pins": changed, "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "w") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[vb2d0-sr-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"TCRTSR sources changed since its pins: {changed}")
    print(f"[vb2d0-sr-pins] PINS_VB2D0_SR.txt {sha(txt)}  PINS_VB2D0_SR.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
