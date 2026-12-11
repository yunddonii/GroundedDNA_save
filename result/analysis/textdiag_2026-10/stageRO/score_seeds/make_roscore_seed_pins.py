"""(CPD + RO seed-expansion scoring; copy of stageRO/score/make_roscore_pins.py e4d80343, diff
make_roscore_seed_pins_vs_make_roscore_pins.diff: seed package paths and own files; it also pins the s42 verdict the 3-seed summary reads
(stageRO/score/out/RO_VERDICT_CPDXB.json, bytes only), the seed training lineage records (RO_SEED_CMD_MANIFEST.json,
SEED_EXEC_MANIFEST.json, the 6 cmd files) and REFUSES while ro_seed_summary.BINDING_SUMMARY is
"UNDESIGNATED" (the summary rule must be designated before the scoring can start).
(f6 correction 2, 2026-12-03) Before anything is pinned it runs the ONE shared completion check (seeds/seed_completion.py verify on
seeds/completion/SEED_COMPLETION.json): the record must be COMPLETE, written by that checker, every bound sha unchanged and the check
recomputed now COMPLETE; otherwise it refuses and writes nothing (training NOT ESTABLISHED). It then pins the record, its evidence
(the stored launch plan, the exec / cmd manifests, each planned lane's status and tmux cmd / status) and the checker, and writes a
"completion" section into PINS_ROSCORE_SEEDS.json that run_roscore_seeds.sh re-verifies at entry. The old "every lanes/*.status that
happens to exist" pinning is gone. Original header follows.)
(RO / TSOT scoring; adapted from stageT2CT/score/make_t2score_pins.py: same JSON-then-TXT binding, no self-hash loop; diff in
make_roscore_pins_vs_make_t2score_pins.diff) Builds PINS_ROSCORE.json first, then PINS_ROSCORE.txt (sha256sum format) that also pins the
JSON. Refuses to overwrite.
  sources ("sources" map = the import allowlist ro_check verify compares each extraction against): every source of
           stageT2CT/score/PINS_T2SCORE.json "sources", RE-HASHED NOW on the applied tree. A file whose hash changed since PINS_T2SCORE must
           be in the RO / TSOT application record stageRO/pre_apply_20261203/POST_APPLY.txt (its own bytes fixed) with its current bytes =
           the approved sha, and its pre-application copy in stageRO/pre_apply_20261203/ must have exactly the PINS_T2SCORE sha (the chain
           T2CT -> RO application is unbroken); any other change, or any file of the applied set whose bytes differ, is refused.
           + the tools this package adds to the scoring path (stageCS/cs_score.py, stageNUS/nus_diag.py, stageCOL/col_ties.py, the stageAT
           basis at_t1t2.py) and the launcher stageT2CT/tmux_local_run.sh.
  data:    the attempt-2 data files of PINS_SR_attempt2_20261125.json (re-hashed; a change is refused) + every manifest entry's checkpoint /
           runtime / args / config (hashed from the BYTES; must equal the manifest's record, else refused) + every base reproduction
           reference (T2CT stored code, sidecar, compat and verify record) + the T2CT manifest + the Stage CS caption embeddings and their
           sidecar + the cache files the extraction and mechanism tool read (all except visual_tokens*.f16.npy, as T2CT) + the manifest
  own:     this stage's files (the runner must already carry the filled manifest sha)
Usage: make_roscore_pins.py"""
import hashlib
import importlib.util
import json
import os
import sys

R = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score_seeds"
SEEDS_DIR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds"
V42 = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score/out/RO_VERDICT_CPDXB.json"
SC_PATH = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds/seed_completion.py"   # the shared check
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
T2_PINS_J = f"{TD}/stageT2CT/score/PINS_T2SCORE.json"
T2_PINS_J_SHA = "f89d11c0326d75c05a6bd171f9046d9e71059de6ea402b3abc051c2ed89c38e9"
A2 = f"{TD}/stageSR/PINS_SR_attempt2_20261125.json"
APPLIED = f"{TD}/stageRO/pre_apply_20261203/POST_APPLY.txt"
APPLIED_SHA = "b1a15365245a01d3500dcfde789aae35c980ce8df747d210cb8ee549142bf383"
PRE_APPLY = f"{TD}/stageRO/pre_apply_20261203"
APPLIED_TREE = "/home/yschoi/gdna_textdiag"
EMB = f"{TD}/stageCS/out/caption_emb_mpnet.npz"
OWN = ["ro_seed_manifest.py", "ro_seed_manifest.json", "RO_SEED_MANIFEST_TEMPLATE.json", "ro_seed_check.py", "ro_primary.py", "ro_mech.py",
       "ro_seed_table.py", "ro_seed_verdict.py", "ro_seed_summary.py", "t2_near.py", "run_roscore_seeds.sh", "make_roscore_seed_pins.py",
       "ro_seed_manifest_vs_ro_manifest.diff", "ro_seed_check_vs_ro_check.diff", "ro_seed_table_vs_ro_table.diff",
       "ro_seed_verdict_vs_ro_verdict.diff", "run_roscore_seeds_vs_run_roscore.diff", "make_roscore_seed_pins_vs_make_roscore_pins.diff",
       "ro_primary_vs_ro_primary.diff", "ro_mech_vs_ro_mech.diff", "t2_near_vs_t2_near.diff",
       "closure/roscore_seed_tool_closure.py", "closure/roscore_seed_tool_closure_vs_roscore_tool_closure.diff", "tests/test_roscore_seeds.py"]
OWN_DIRS = ["verification"]          # every regular file in it at PIN time (smoke / wiring / mutant scripts and records)
TOOLS = [f"{TD}/stageCS/cs_score.py", f"{TD}/stageNUS/nus_diag.py", f"{TD}/stageCOL/col_ties.py", f"{TD}/stageAT/at_t1t2.py",
         f"{TD}/stageT2CT/tmux_local_run.sh"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_completion():
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("roseed_seed_completion", SC_PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def completion_section(seeds_dir=None):
    """(f6) the shared completion check before the PIN. Returns the PIN's "completion" section {record: [path, sha], evidence: {path:
    sha}, checker: [path, sha]}; raises ValueError (training NOT ESTABLISHED) when seed_completion.verify refuses."""
    SC = load_completion()
    seeds_dir = seeds_dir or SEEDS_DIR
    rec_p = SC.record_path(seeds_dir)
    bad = SC.verify(rec_p, seeds_dir)
    if bad:
        raise ValueError(f"seed_completion verify refused: {bad}")
    ev = json.load(open(rec_p))["evidence"]
    return {"record": [rec_p, sha(rec_p)], "evidence": dict(ev), "checker": [SC_PATH, sha(SC_PATH)]}


def applied_map(path=APPLIED, tree=APPLIED_TREE):
    """POST_APPLY.txt ('<rel path> <sha> expect <sha> OK' per line) -> {canonical absolute path: approved sha}; refuses a line whose
    two shas differ or that is not OK."""
    m = {}
    for ln in open(path):
        if not ln.strip():
            continue
        f = ln.split()
        if len(f) != 5 or f[2] != "expect" or f[4] != "OK" or f[1] != f[3]:
            raise ValueError(f"POST_APPLY line not '<file> <sha> expect <sha> OK' with equal shas: {ln!r}")
        m[os.path.realpath(os.path.join(tree, f[0]))] = f[1]
    return m


def applied_problems(now, base, amap, pre_dir=PRE_APPLY, tree=APPLIED_TREE):
    """now = {source path: current sha}; base = {source path: PINS_T2SCORE sha}; amap = approved {canonical path: sha}.
    Returns [(path, reason)]: a changed path outside the approved set; a path of the approved set whose current bytes differ from the
    approved sha; a changed path whose pre-application copy is missing or does not have the PINS_T2SCORE sha."""
    bad = []
    for p in sorted(now):
        rp = os.path.realpath(p)
        changed = now[p] != base.get(p)
        if changed and rp not in amap:
            bad.append((p, "changed since PINS_T2SCORE and not in the RO / TSOT applied set"))
        elif rp in amap and now[p] != amap[rp]:
            bad.append((p, "in the applied set but its current bytes differ from the approved sha"))
        elif changed:
            pre = os.path.join(pre_dir, os.path.relpath(rp, tree))
            if not os.path.isfile(pre) or sha(pre) != base.get(p):
                bad.append((p, "pre-application copy missing or not the PINS_T2SCORE bytes (chain broken)"))
    for rp in amap:
        if not any(os.path.realpath(p) == rp for p in now):
            bad.append((rp, "applied file not among the pinned sources"))
    return bad


def main():
    txt, js = os.path.join(R, "PINS_ROSCORE_SEEDS.txt"), os.path.join(R, "PINS_ROSCORE_SEEDS.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[roscore-pins] PINS_ROSCORE_SEEDS exists; refusing to overwrite", file=sys.stderr)
        return 1
    import ast
    rule = [n.value.value for n in ast.parse(open(os.path.join(R, "ro_seed_summary.py")).read()).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "BINDING_SUMMARY"]
    if rule != [rule[0]] or rule[0] not in ("PERSEED", "3of3", "2of3"):
        print(f"[roscore-pins] the 3-seed summary rule is not designated ({rule}); refusing", file=sys.stderr)
        return 1
    try:
        comp = completion_section()
    except (OSError, ValueError, KeyError) as ex:
        print(f"[roscore-pins] training completion NOT ESTABLISHED; refusing (nothing written): {ex}", file=sys.stderr)
        return 1
    if not os.path.isfile(V42):
        print("[roscore-pins] the s42 verdict does not exist; refusing", file=sys.stderr)
        return 1
    if "@MAN_SHA@" in open(os.path.join(R, "run_roscore_seeds.sh")).read():
        print("[roscore-pins] runner manifest sha placeholder not filled", file=sys.stderr)
        return 1
    if sha(APPLIED) != APPLIED_SHA or sha(T2_PINS_J) != T2_PINS_J_SHA:
        print("[roscore-pins] POST_APPLY or PINS_T2SCORE.json is not the recorded file (refused)", file=sys.stderr)
        return 1
    amap = applied_map()
    base = json.load(open(T2_PINS_J))["sources"]
    src = {p: sha(p) for p in base}
    changed = sorted(p for p in src if src[p] != base[p])
    probs = applied_problems(src, base, amap)
    if probs:
        print(f"[roscore-pins] applied-source check refused: {probs}", file=sys.stderr)
        return 1
    for p in TOOLS:
        src.setdefault(p, sha(p))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():
        data[p] = sha(p)
        if data[p] != h:
            print(f"[roscore-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(R, "ro_seed_manifest.json")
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
        if ref["kind"] == "base_repro_gate":
            for k in ("code", "sidecar", "compat", "t2ct_verify"):
                h = sha(ref[k])
                if h != ref[f"{k}_sha256"]:
                    bad.append(f"{e['name']} stored {k}")
                data[ref[k]] = h
        else:
            d = e["args_diff"]
            if sha(d["base_args"]) != d["base_args_sha256"] or data.get(d["base_args"], d["base_args_sha256"]) != d["base_args_sha256"]:
                bad.append(f"{e['name']} own base args")
            data[d["base_args"]] = d["base_args_sha256"]
    if bad:
        print(f"[roscore-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    t2m, t2m_sha = man["t2ct_manifest"]
    if sha(t2m) != t2m_sha:
        print("[roscore-pins] T2CT manifest changed", file=sys.stderr)
        return 1
    data[t2m] = t2m_sha
    data[EMB] = sha(EMB)
    data[EMB + ".json"] = sha(EMB + ".json")
    CD = "/home/yschoi/gdna_cache_dense"
    for c in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"):
        for f in sorted(os.listdir(os.path.join(CD, c))):
            if not (f.startswith("visual_tokens") and f.endswith(".f16.npy")) and os.path.isfile(os.path.join(CD, c, f)):
                data.setdefault(os.path.join(CD, c, f), sha(os.path.join(CD, c, f)))
    data[man_p] = sha(man_p)
    data[V42] = sha(V42)                                   # the s42 verdict the 3-seed summary reads (bytes only)
    cm = os.path.join(SEEDS_DIR, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
    data[cm] = sha(cm)
    data[os.path.join(SEEDS_DIR, "SEED_EXEC_MANIFEST.json")] = sha(os.path.join(SEEDS_DIR, "SEED_EXEC_MANIFEST.json"))
    for e in json.load(open(cm))["entries"]:
        if sha(e["cmd"]["path"]) != e["cmd"]["sha256"]:
            print(f"[roscore-pins] seed cmd changed: {e['cmd']['path']}", file=sys.stderr)
            return 1
        data[e["cmd"]["path"]] = e["cmd"]["sha256"]
    for p, h in [tuple(comp["record"]), tuple(comp["checker"])] + sorted(comp["evidence"].items()):   # (f6) completion binding
        if sha(p) != h or data.get(p, h) != h:
            print(f"[roscore-pins] completion evidence changed while pinning: {p}", file=sys.stderr)
            return 1
        data[p] = h
    own = {os.path.join(R, f): sha(os.path.join(R, f)) for f in OWN}
    for d in OWN_DIRS:
        for root, _, fs in os.walk(os.path.join(R, d)):
            for f in sorted(fs):
                own[os.path.join(root, f)] = sha(os.path.join(root, f))
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": dict(sorted(own.items())),
           "t2score_pins_json": T2_PINS_J, "t2score_pins_json_sha256": sha(T2_PINS_J), "sources_changed_since_t2score_pins": changed,
           "changed_sources_all_in_the_applied_set": True, "applied_record": [APPLIED, sha(APPLIED)],
           "applied_sources_equal_to_the_approved_sha": sorted(p for p in src if os.path.realpath(p) in amap),
           "n_sources": len(src), "n_data": len(data), "n_own": len(own), "completion": comp}
    with open(js + ".tmp", "x") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "x") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[roscore-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON); "
          f"sources changed since PINS_T2SCORE (all in the applied set): {changed}")
    print(f"[roscore-pins] PINS_ROSCORE_SEEDS.txt {sha(txt)}  PINS_ROSCORE_SEEDS.json {sha(js)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
