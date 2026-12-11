"""(BI; adapted from stageT2CT/score/make_t2score_pins.py: same JSON-then-TXT binding, no self-hash loop) Builds PINS_BI.json first, then
PINS_BI.txt (sha256sum format) that also pins the JSON. Refuses to overwrite.
  sources ("sources" map = the import allowlist bi_check verify compares each extraction against): every source of
           stageT2CT/score/PINS_T2SCORE.json "sources", RE-HASHED NOW. A source whose hash changed since PINS_T2SCORE must be pinned in
           stageTK/PINS_TK.txt with exactly its current bytes (the frozen TK tree = the EK + TK source changes, flags default off); any
           other change is refused. + the tools the runner calls (tcsr_table, collision_decomp, u2_usage, t2c_score, tcx_output_cap,
           and stageT2CT/score t2_near.py / t2_table.py, used unchanged).
  data:    the attempt-2 data files of PINS_SR_attempt2_20261125.json (re-hashed; a change is refused) + every manifest entry's checkpoint /
           runtime / args / config (hashed from the BYTES; must equal the manifest's record, else refused) + every stored CURB code /
           sidecar (bridge) + the cache files the D-a scorers read (all except visual_tokens*.f16.npy) + the manifest itself
  own:     this stage's files (the runner must already carry the filled manifest sha)
Usage: make_bi_pins.py"""
import hashlib
import json
import os
import sys

B = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBI"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
T2J = f"{TD}/stageT2CT/score/PINS_T2SCORE.json"
A2 = f"{TD}/stageSR/PINS_SR_attempt2_20261125.json"
TKPINS = f"{TD}/stageTK/PINS_TK.txt"
OWN = ["PREREGISTRATION_BI.md", "bi_manifest.py", "bi_manifest.json", "bi_check.py", "bi_check_vs_t2sr.diff", "run_bi.sh", "make_bi_pins.py"]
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


def main():
    txt, js = os.path.join(B, "PINS_BI.txt"), os.path.join(B, "PINS_BI.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[bi-pins] PINS_BI exists; refusing to overwrite", file=sys.stderr)
        return 1
    if "@MAN_SHA@" in open(os.path.join(B, "run_bi.sh")).read():
        print("[bi-pins] runner manifest sha placeholder not filled", file=sys.stderr)
        return 1
    tk = pins_txt(TKPINS)
    base = json.load(open(T2J))
    src, changed, bad_src = {}, [], []
    for p, h in base["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
            if tk.get(p) != src[p]:
                bad_src.append(p)
    if bad_src:
        print(f"[bi-pins] sources changed since PINS_T2SCORE and not equal to their PINS_TK record (refused): {bad_src}", file=sys.stderr)
        return 1
    for p in TOOLS:
        src.setdefault(p, sha(p))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():
        data[p] = sha(p)
        if data[p] != h:
            print(f"[bi-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(B, "bi_manifest.json")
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
        print(f"[bi-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    CD = "/home/yschoi/gdna_cache_dense"
    for c in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"):
        for f in sorted(os.listdir(os.path.join(CD, c))):
            if not (f.startswith("visual_tokens") and f.endswith(".f16.npy")):
                data.setdefault(os.path.join(CD, c, f), sha(os.path.join(CD, c, f)))
    data[man_p] = sha(man_p)
    own = {os.path.join(B, f): sha(os.path.join(B, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "t2score_pins_json": T2J,
           "t2score_pins_json_sha256": sha(T2J), "sources_changed_since_t2score_pins": changed,
           "changed_sources_equal_to_pins_tk": True, "pins_tk": [TKPINS, sha(TKPINS)], "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "x") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "x") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[bi-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"sources changed since PINS_T2SCORE (all equal to PINS_TK): {changed}")
    print(f"[bi-pins] PINS_BI.txt {sha(txt)}  PINS_BI.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
