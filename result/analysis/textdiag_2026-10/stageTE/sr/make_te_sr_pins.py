"""(TE SR; derived from stageTF/sr/make_tf_sr_pins.py: same JSON-then-TXT binding, diff kept in make_te_sr_pins_vs_tf.diff) Builds
PINS_TESR.json first, then PINS_TESR.txt (sha256sum format) that also pins the JSON. Runs AFTER the TE cells and te_sr_manifest.py (the
manifest needs the new checkpoints). Refuses to overwrite. Changes vs TF: paths / names; the reused stage-TF tools tf_sr_check.py and
tf_pairs.py are pinned as sources; the stage-TF results JSON (stored S / D reference points of the response curve) is pinned as data.
  sources ("sources" map = the import allowlist tf_sr_check verify / contract compare against): every source of stageTW/sr/PINS_TWSR.json
           "sources", RE-HASHED NOW; ANY change since PINS_TWSR is refused (stage TE changes no source) + the SR v2.2 files (entry
           sr_score_v22.py, adapter sr_axes_v22.py, contract module sr_contract_v22.py, sandbox run_sandboxed.sh) + the tools the runner calls.
  data:    the attempt-2 data files of PINS_SR_attempt2_20261125.json (re-hashed; a change is refused) + every manifest entry's checkpoint /
           runtime / args / config (hashed from the BYTES; must equal the manifest's record, else refused) + every stored stage-TW BU0 code /
           sidecar (bridge) + the D-a cache files = the FIXED 48 PINS_BI.json "data" paths of the three cache directories (re-hashed, must
           equal the PINS_BI record; directories never listed) + the stage-TW reference inputs of tf_results.py (TW_SR_RESULTS, Q2 rescore,
           TABLE_TW, PROBE_TW) + the v2.2 train-admission evidence files + the manifest itself; the JSON records manifest_sha256 (the runner
           reads it from there)
  own:     this sub-stage's files, its prechecks and PREREGISTRATION_TE.md
Usage: make_te_sr_pins.py"""
import hashlib
import json
import os
import sys

B = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTE/sr"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
BIJ = f"{TD}/stageBI/PINS_BI.json"
TWJ = f"{TD}/stageTW/sr/PINS_TWSR.json"
A2 = f"{TD}/stageSR/PINS_SR_attempt2_20261125.json"
OWN = ["../PREREGISTRATION_TE.md", "te_sr_manifest.py", "te_sr_manifest_vs_tf.diff", "run_te_sr.sh", "run_te_sr_vs_tf.diff",
       "make_te_sr_pins.py", "make_te_sr_pins_vs_tf.diff", "te_results.py", "te_results_vs_tf.diff",
       "precheck/precheck_te_sr.py", "precheck/precheck_te_sr.out"]
CD = "/home/yschoi/gdna_cache_dense"
CDIRS = tuple(os.path.join(CD, c) for c in ("mscoco_clip_tokens_s1_v6c1f", "nuswide_clip_tokens_s1_v6f", "flickr25k_clip_tokens_s1_v6f"))
N_PER_DIR = 16
TOOLS = [f"{TD}/stageSR/{f}" for f in ("sr_score_v22.py", "sr_axes_v22.py", "sr_contract_v22.py", "v22_check/run_sandboxed.sh", "sr_score.py",
                                       "sr_axes.py", "sr_data.py", "sr_metrics.py", "sr_codes.py")] + \
        [f"{TD}/stageRA/postbio_score.py", f"{TD}/stageRA/collision_decomp.py", f"{TD}/stageV7/u2_usage.py", f"{TD}/stageTCX/score/tcx_output_cap.py",
         f"{TD}/stageTF/sr/tf_sr_check.py", f"{TD}/stageTF/sr/tf_pairs.py"]
REFDATA = [f"{TD}/stageTW/sr/TW_SR_RESULTS_20261210.json", f"{TD}/stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json",
           f"{TD}/stageTW/out/table/TABLE_TW.json", f"{TD}/stageTW/out/probe_table/PROBE_TW.json",
           f"{TD}/stageTW/sr/PINS_TWSR.txt", f"{TD}/stageTW/sr/run_tw_sr.log", f"{TD}/stageTF/sr/TF_RESULTS_20261211.json"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fixed_cache_data(base, data):
    """The D-a cache files are the FIXED list of PINS_BI.json "data" paths inside the three cache directories (48 = 16 per directory),
    never a listing of the directory. Each path is re-hashed now and must equal its PINS_BI record; a path already in `data` with another
    hash is a conflict. Returns ({path: hash}, [refusals]); nothing new is admitted."""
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
    txt, js = os.path.join(B, "PINS_TESR.txt"), os.path.join(B, "PINS_TESR.json")
    if os.path.exists(txt) or os.path.exists(js):
        print("[te-sr-pins] PINS_TESR exists; refusing to overwrite", file=sys.stderr)
        return 1
    tw = json.load(open(TWJ))
    src, changed = {}, []
    for p, h in tw["sources"].items():
        src[p] = sha(p)
        if src[p] != h:
            changed.append(p)
    if changed:
        print(f"[te-sr-pins] sources changed since PINS_TWSR (refused; stage TE changes no source): {changed}", file=sys.stderr)
        return 1
    for p in TOOLS:
        src.setdefault(p, sha(p))
    data = {}
    a2 = json.load(open(A2))
    for p, h in a2["data"].items():
        data[p] = sha(p)
        if data[p] != h:
            print(f"[te-sr-pins] attempt-2 data changed since 11-25 (refused): {p}", file=sys.stderr)
            return 1
    man_p = os.path.join(B, "te_sr_manifest.json")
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
        print(f"[te-sr-pins] bytes differ from the manifest: {bad}", file=sys.stderr)
        return 1
    fixed, bad = fixed_cache_data(json.load(open(BIJ)), data)
    if bad:
        print(f"[te-sr-pins] fixed cache admission refused: {bad}", file=sys.stderr)
        return 1
    data.update(fixed)
    for p in REFDATA:
        h = sha(p)
        if data.get(p, h) != h:
            print(f"[te-sr-pins] {p}: two hashes", file=sys.stderr)
            return 1
        data[p] = h
    data[man_p] = sha(man_p)
    own = {os.path.normpath(os.path.join(B, f)): sha(os.path.join(B, f)) for f in OWN}
    rec = {"sources": dict(sorted(src.items())), "data": dict(sorted(data.items())), "own": own, "twsr_pins_json": TWJ,
           "twsr_pins_json_sha256": sha(TWJ), "sources_changed_since_twsr_pins": changed, "manifest": man_p, "manifest_sha256": sha(man_p),
           "fixed_cache_paths_from_bi": len(fixed), "n_sources": len(src), "n_data": len(data)}
    with open(js + ".tmp", "x") as f:
        json.dump(rec, f, indent=1)
    os.replace(js + ".tmp", js)
    allp = dict(sorted({**src, **data, **own, js: sha(js)}.items()))
    with open(txt + ".tmp", "x") as f:
        for p, h in allp.items():
            f.write(f"{h}  {p}\n")
    os.replace(txt + ".tmp", txt)
    print(f"[te-sr-pins] {len(allp)} entries ({len(src)} sources, {len(data)} data, {len(own)} own, + JSON)")
    print(f"[te-sr-pins] PINS_TESR.txt {sha(txt)}  PINS_TESR.json {sha(js)}  manifest {rec['manifest_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
