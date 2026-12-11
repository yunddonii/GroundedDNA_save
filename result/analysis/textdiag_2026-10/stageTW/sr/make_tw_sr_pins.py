"""(TW SR; derived from stageBI/make_bi_pins.py: same JSON-then-TXT binding) Builds PINS_TWSR.json first, then PINS_TWSR.txt (sha256sum
format) that also pins the JSON. Runs AFTER the BU0TW cells and tw_sr_manifest.py (the manifest needs the new checkpoints). Refuses to
overwrite.
  sources ("sources" map = the import allowlist tw_sr_check verify compares each extraction against): every source of
           stageBI/PINS_BI.json "sources", RE-HASHED NOW. A source whose hash changed since PINS_BI must be pinned in
           stageTR/PINS_TR.txt with exactly its current bytes (the frozen TR tree = the TR flag change, default off; TW changes no
           source); any other change is refused. + the tools the runner calls (same list as BI).
  data:    the attempt-2 data files of PINS_SR_attempt2_20261125.json (re-hashed; a change is refused) + every manifest entry's checkpoint /
           runtime / args / config (hashed from the BYTES; must equal the manifest's record, else refused) + every stored BU0 code /
           sidecar (bridge; also pinned in PINS_TW before the run) + the D-a cache files = the FIXED 48 PINS_BI.json "data" paths of the
           three cache directories (16 each; re-hashed, must equal the PINS_BI record, no conflict; the directories are never listed, so
           no new file is admitted -- 12-10 correction TW-SR-FIXED-CACHE-ADMISSION) + the manifest itself;
           the JSON records manifest_sha256 (the runner reads it from there)
  own:     this sub-stage's files and PREREGISTRATION_TW.md
Usage: make_tw_sr_pins.py"""
import hashlib
import json
import os
import sys

B = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTW/sr"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
BIJ = f"{TD}/stageBI/PINS_BI.json"
A2 = f"{TD}/stageSR/PINS_SR_attempt2_20261125.json"
TRPINS = f"{TD}/stageTR/PINS_TR.txt"
OWN = ["../PREREGISTRATION_TW.md", "tw_sr_manifest.py", "tw_sr_check.py", "tw_sr_check_vs_bi.diff", "run_tw_sr.sh", "run_tw_sr_vs_bi.diff",
       "make_tw_sr_pins.py", "tw_sr_results.py"]
CD = "/home/yschoi/gdna_cache_dense"
CDIRS = tuple(os.path.join(CD, c) for c in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"))
N_PER_DIR = 16
TOOLS = [f"{TD}/stageSR/tcsr/tcsr_table.py", f"{TD}/stageRA/collision_decomp.py", f"{TD}/stageV7/u2_usage.py", f"{TD}/stageT2C/t2c_score.py",
         f"{TD}/stageTCX/score/tcx_output_cap.py", f"{TD}/stageT2CT/score/t2_near.py", f"{TD}/stageT2CT/score/t2_table.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pins_txt(path):
    d = {}
    for ln in open(path):
        if ln.strip():
            h, p = ln.rstrip("\n").split("  ", 1)
            d[p] = h
    return d


def fixed_cache_data(base, data):
    """(12-10 correction TW-SR-FIXED-CACHE-ADMISSION) The D-a cache files are the FIXED list of PINS_BI.json "data" paths inside the three
    cache directories (48 = 16 per directory), never a listing of the directory. Each path is re-hashed now and must equal its PINS_BI
    record; a path already in `data` with another hash is a conflict. Returns ({path: hash}, [refusals]); nothing new is admitted."""
    per = {d: {p: h for p, h in base["data"].items() if os.path.dirname(p) == d} for d in CDIRS}
    bad = [f"{d}: {len(v)} PINS_BI paths, expected {N_PER_DIR}" for d, v in per.items() if len(v) != N_PER_DIR]
    out = {}
    for d in CDIRS:
        for p, h in sorted(per[d].items()):
            cur = sha(p)
            if cur != h:
                bad.append(f"{p}: hash {cur[:12]} differs from PINS_BI {h[:12]}")
            elif data.get(p, h) != h:
                bad.append(f"{p}: conflicts with an existing data entry")
            else:
                out[p] = h
    return out, bad


def main():
    txt, js = os.path.join(B, "PINS_TWSR.txt"), os.path.join(B, "PINS_TWSR.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[tw-sr-pins] PINS_TWSR exists; refusing to overwrite", file=sys.stderr)
        return 1
    tk = pins_txt(TRPINS)
    base = json.load(open(BIJ))
    src, changed, bad_src = {}, [], []
    for p, h in base["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
            if tk.get(p) != src[p]:
                bad_src.append(p)
    if bad_src:
        print(f"[tw-sr-pins] sources changed since PINS_BI and not equal to their PINS_TR record (refused): {bad_src}", file=sys.stderr)
        return 1
    for p in TOOLS:
        src.setdefault(p, sha(p))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():
        data[p] = sha(p)
        if data[p] != h:
            print(f"[tw-sr-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(B, "tw_sr_manifest.json")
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
        if ref["kind"] == "stored_code_gate":
            for k in ("code", "sidecar"):
                h = sha(ref[k])
                if h != ref[f"{k}_sha256"]:
                    bad.append(f"{e['name']} stored {k}")
                data[ref[k]] = h
    if bad:
        print(f"[tw-sr-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    fixed, bad = fixed_cache_data(base, data)
    if bad:
        print(f"[tw-sr-pins] fixed cache admission refused: {bad}", file=sys.stderr)
        return 1
    data.update(fixed)
    data[man_p] = sha(man_p)
    own = {os.path.normpath(os.path.join(B, f)): sha(os.path.join(B, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "bi_pins_json": BIJ,
           "bi_pins_json_sha256": sha(BIJ), "sources_changed_since_bi_pins": changed,
           "changed_sources_equal_to_pins_tr": True, "pins_tr": [TRPINS, sha(TRPINS)], "manifest": man_p, "manifest_sha256": sha(man_p),
           "fixed_cache_paths_from_bi": len(fixed), "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "x") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "x") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[tw-sr-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"sources changed since PINS_BI (all equal to PINS_TR): {changed}")
    print(f"[tw-sr-pins] PINS_TWSR.txt {sha(txt)}  PINS_TWSR.json {sha(js)}  manifest {rec['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
