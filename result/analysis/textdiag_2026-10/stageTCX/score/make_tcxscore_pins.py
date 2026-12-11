"""(TCX scoring; adapted from stageSR/tcrtsr/make_tcrtsr_pins.py: sources = the TCRTSR import allowlist re-hashed, + collision_decomp /
u2_usage / tcsr_table; own = stageTCX/score files) Builds PINS_TCXSCORE.json first, then PINS_TCXSCORE.txt (sha256sum format) that also pins the JSON. Refuses to overwrite.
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

T = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score"
TCSR_J = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrtsr/PINS_TCRTSR.json"
TCSR_J_SHA = None   # recorded at build time
A2 = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/PINS_SR_attempt2_20261125.json"
OWN = ["tcxsr_check.py", "tcxsr_manifest.py", "tcxsr_manifest.json", "tcx_table.py", "tcx_verdict.py", "run_tcxscore.sh", "make_tcxscore_pins.py",
       "tests/test_tcxscore.py", "tcx_output_cap.py", "run_tcxscore_mutants.py"]
EXTRA_SRC = ["/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRA/collision_decomp.py",
             "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV7/u2_usage.py"]
TCSR_TABLE = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/tcsr_table.py"   # imported by tcrtsr_table


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    txt, js = os.path.join(T, "PINS_TCXSCORE.txt"), os.path.join(T, "PINS_TCXSCORE.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[tcxscore-pins] PINS_TCXSCORE exists; refusing to overwrite", file=sys.stderr)
        return 1
    base = json.load(open(TCSR_J))
    src, changed = {}, []
    for p, h in base["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
    src.setdefault(TCSR_TABLE, sha(TCSR_TABLE))
    for p in EXTRA_SRC:
        src.setdefault(p, sha(p))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():               # the SR population / caption / label files (unchanged since 11-25: refused otherwise)
        data[p] = sha(p)
        if data[p] != h:
            print(f"[tcxscore-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(T, "tcxsr_manifest.json")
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
        print(f"[tcxscore-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    # (S1) the cache files the D-a scorers read (u2_usage: opt_train_rows.npy etc.), as in PINS_TCX: every file except visual_tokens*.f16.npy
    CD = "/home/yschoi/gdna_cache_dense"
    for c in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"):
        for f in sorted(os.listdir(os.path.join(CD, c))):
            if not (f.startswith("visual_tokens") and f.endswith(".f16.npy")):
                data.setdefault(os.path.join(CD, c, f), sha(os.path.join(CD, c, f)))
    data[man_p] = sha(man_p)
    own = {os.path.join(T, f): sha(os.path.join(T, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "tcsr_pins_json": TCSR_J,
           "tcsr_pins_json_sha256": sha(TCSR_J), "sources_changed_since_tcsr_pins": changed, "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "w") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[tcxscore-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"sources changed since PINS_TCSR: {changed}")
    print(f"[tcxscore-pins] PINS_TCXSCORE.txt {sha(txt)}  PINS_TCXSCORE.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
