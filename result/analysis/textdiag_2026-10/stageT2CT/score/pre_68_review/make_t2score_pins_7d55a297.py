"""(T2CT scoring; adapted from stageTCX/score/make_tcxscore_pins.py: same JSON-then-TXT binding, no self-hash loop) Builds PINS_T2SCORE.json
first, then PINS_T2SCORE.txt (sha256sum format) that also pins the JSON. Refuses to overwrite.
  sources ("sources" map = the import allowlist t2sr_check verify compares each extraction against): every source of
           stageSR/tcrtsr/PINS_TCRTSR.json "sources", RE-HASHED NOW on the applied tree. Files whose hash changed since PINS_TCRTSR are listed
           (expected: the files the 11-29 T2CT source application changed -- POST_APPLY_SHA256.txt); a changed file that is NOT in that
           applied set is refused. + the table / D-a / near / cap tools the runner calls (tcsr_table, collision_decomp, u2_usage, t2c_score,
           tcx_output_cap).
  data:    the attempt-2 data files of PINS_SR_attempt2_20261125.json (re-hashed; a change is refused) + every manifest entry's checkpoint /
           runtime / args / config (hashed from the BYTES; must equal the manifest's record, else refused) + every stored reference code /
           sidecar (CTRL attempt-2 and the CPDB TCX codes) and report-only code + the G-reuse manifest + the cache files the D-a scorers read
           (all except visual_tokens*.f16.npy) + the manifest itself
  own:     this stage's files (the runner must already carry the filled manifest sha)
Usage: make_t2score_pins.py"""
import hashlib
import json
import os
import sys

T = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/score"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
TCSR_J = f"{TD}/stageSR/tcrtsr/PINS_TCRTSR.json"
A2 = f"{TD}/stageSR/PINS_SR_attempt2_20261125.json"
APPLIED = "/home/yschoi/gdna_bb_dev/t2ct_20261129/POST_APPLY_SHA256.txt"
APPLIED_TREE = "/home/yschoi/gdna_textdiag"
OWN = ["t2sr_check.py", "t2sr_check_vs_tcxsr.diff", "t2sr_manifest.py", "t2sr_manifest.json", "t2_near.py", "t2_table.py", "t2_table_vs_tcx.diff",
       "t2_verdict.py", "t2_verdict_vs_tcx.diff", "run_t2score.sh", "make_t2score_pins.py", "tests/test_t2score.py", "run_t2score_mutants.py",
       "mutants_t2score_run1.json", "run_t2score_mutants_run1.py.txt", "mutants_t2score_run2.json", "run_t2score_pre_family_guard.sh.txt",
       "stopped_t2score_mutants_run2_20261130.cmd", "stopped_t2score_mutants_run2_20261130.log", "stopped_t2score_mutants_run2_20261130.status",
       "stopped_t2score_mutants_run2_20261130.NOTE.txt"]
TOOLS = [f"{TD}/stageSR/tcsr/tcsr_table.py", f"{TD}/stageRA/collision_decomp.py", f"{TD}/stageV7/u2_usage.py", f"{TD}/stageT2C/t2c_score.py",
         f"{TD}/stageTCX/score/tcx_output_cap.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    txt, js = os.path.join(T, "PINS_T2SCORE.txt"), os.path.join(T, "PINS_T2SCORE.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[t2score-pins] PINS_T2SCORE exists; refusing to overwrite", file=sys.stderr)
        return 1
    if "@MAN_SHA@" in open(os.path.join(T, "run_t2score.sh")).read():
        print("[t2score-pins] runner manifest sha placeholder not filled", file=sys.stderr)
        return 1
    applied = {os.path.join(APPLIED_TREE, ln.split(None, 1)[1].strip()) for ln in open(APPLIED) if ln.strip()}
    base = json.load(open(TCSR_J))
    src, changed = {}, []
    for p, h in base["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
    unexpected = sorted(p for p in changed if os.path.realpath(p) not in {os.path.realpath(x) for x in applied})
    if unexpected:
        print(f"[t2score-pins] sources changed since PINS_TCRTSR outside the applied T2CT set (refused): {unexpected}", file=sys.stderr)
        return 1
    for p in TOOLS:
        src.setdefault(p, sha(p))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():
        data[p] = sha(p)
        if data[p] != h:
            print(f"[t2score-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(T, "t2sr_manifest.json")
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
        if ref["kind"] in ("attempt2_code_gate", "stored_code_gate"):
            for k in ("code", "sidecar"):
                h = sha(ref[k])
                if h != ref[f"{k}_sha256"]:
                    bad.append(f"{e['name']} stored {k}")
                data[ref[k]] = h
        rc = e.get("report_compare")
        if rc is not None:
            h = sha(rc["code"])
            if h != rc["code_sha256"]:
                bad.append(f"{e['name']} report code")
            data[rc["code"]] = h
    if bad:
        print(f"[t2score-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    g, gsha = man["greuse"]
    if sha(g) != gsha:
        print("[t2score-pins] G-reuse manifest changed", file=sys.stderr)
        return 1
    data[g] = gsha
    CD = "/home/yschoi/gdna_cache_dense"
    for c in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"):
        for f in sorted(os.listdir(os.path.join(CD, c))):
            if not (f.startswith("visual_tokens") and f.endswith(".f16.npy")):
                data.setdefault(os.path.join(CD, c, f), sha(os.path.join(CD, c, f)))
    data[man_p] = sha(man_p)
    own = {os.path.join(T, f): sha(os.path.join(T, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "tcrtsr_pins_json": TCSR_J,
           "tcrtsr_pins_json_sha256": sha(TCSR_J), "sources_changed_since_tcrtsr_pins": changed,
           "changed_sources_all_in_the_applied_set": True, "applied_record": [APPLIED, sha(APPLIED)],
           "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "x") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "x") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[t2score-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"sources changed since PINS_TCRTSR (all in the applied set): {changed}")
    print(f"[t2score-pins] PINS_T2SCORE.txt {sha(txt)}  PINS_T2SCORE.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
