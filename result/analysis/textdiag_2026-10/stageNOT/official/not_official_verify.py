"""(2026-12-03, NOT official stage) Manifest, entry gate and phase gates (pattern: stageROT/official/rot_verify.py, stageCPDT/cpdt_verify.py).

  manifest  --train-root ROOT --out MAN.json     RELEASED SEQUENCE ONLY (hashes stored official codes / records). Binds:
            the 18 endpoint records of the NOT training run (bee2018, bee2021 x MSCOCO, NUSWIDE, Flickr25k x seeds 42, 43, 44): exactly one
            record per cell (file <run_tag>.json; a missing or duplicate cell refuses), not a smoke, its checkpoint file hashing to the
            record's sha (an unbound / changed checkpoint refuses), epoch = the stage-1 E*; the training run's run.status (run done rc=0,
            manifest end OK) and cells.jsonl (18 rows, rc 0); the reference code sets + stored records used by the replay gate; the three
            11-09 records the table reads; PINS_NOT.txt. Refuses if the output root exists.
  entry     MAN.json SHA                         manifest sha = SHA and every bound file rehashes to its sha (exit 3 otherwise).
  preflight MAN.json SHA                         entry + the output root absent + 18 endpoints, one per cell, each bound (exit 3).
  features | encode | gf | score  MAN.json SHA   phase gates on the output root; write <phase>_ok.json there (exit 3 on failure).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
METHODS = ("bee2018", "bee2021")
DATASETS = ("MSCOCO", "NUSWIDE", "Flickr25k")
SEEDS = (42, 43, 44)
OUT_ROOT = os.path.join(HERE, "out", "official")
PINS = os.path.join(HERE, "PINS_NOT.txt")
_NUS = "261029+nuswide_setting1_td1_nus_V6fK64apG0PSRF_N9_s42+bs+64+e+60+proj_lr+0.001__e009"
_FLK = "261029+flickr25k_setting1_td1_flickr_V6fK64apG0PSRF_N9_s42+bs+64+e+60+proj_lr+0.001__e009"
_COC = "261130+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15CPDRF_N44_s42+bs+64+e+60+proj_lr+0.001__e044"
REFERENCES = {   # the stored code set the replay gate re-scores; its ids / labels are the reference population
    "NUSWIDE": {"dir": f"{TD}/stageT/codes_refit_nf/nus/{_NUS}", "record": f"{TD}/stageT/out/terminal_compare_nus.json",
                "arm": "ours_on", "n_query": 2100, "n_db": 193734, "what": "CURRENT text-ON s42 e009, the 11-09 record's own arrays"},
    "Flickr25k": {"dir": f"{TD}/stageT/codes_refit_nf/flickr/{_FLK}", "record": f"{TD}/stageT/out/terminal_compare_flickr.json",
                  "arm": "ours_on", "n_query": 2000, "n_db": 23000, "what": "CURRENT text-ON s42 e009, the 11-09 record's own arrays"},
    "MSCOCO": {"dir": f"{TD}/stageCPDT/out/official/codes/mscoco/{_COC}", "record": f"{TD}/stageCPDT/out/official/compare/compare_mscoco.json",
               "arm": "ours_on", "n_query": 5000, "n_db": 107218,
               "what": "CPD s42 e044 (CPDT 11-30 record, same scorer); the 11-09 COCO arrays are on /data (unreadable, missing)"},
}
STORED_1109 = {"MSCOCO": f"{TD}/stageT/out/terminal_compare_coco.json", "NUSWIDE": f"{TD}/stageT/out/terminal_compare_nus.json",
               "Flickr25k": f"{TD}/stageT/out/terminal_compare_flickr.json"}
LABEL = {"bee2018": "DNA24-15 (bee2018, paper-based reimplementation on cached CLIP features, 15 nt)",
         "bee2021": "PRIMO-15 (bee2021, frozen 80-nt predictor length-transfer adaptation, 15 nt)"}


class GateError(Exception):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(m, d, s):
    return f"{m}_{d.lower()}_s{s}"


def collect_endpoints(train_root):
    files = sorted(glob.glob(os.path.join(train_root, "endpoints", "*.json")))
    seen, eps = {}, {d: [] for d in DATASETS}
    for p in files:
        r = json.load(open(p))
        key = (r.get("method"), r.get("dataset"), r.get("seed"))
        if key in seen:
            raise GateError(f"duplicate endpoint for {key}: {seen[key]} and {p}")
        seen[key] = p
        if key[0] not in METHODS or key[1] not in DATASETS or key[2] not in SEEDS:
            raise GateError(f"unexpected endpoint {key} in {p}")
        if os.path.basename(p) != tag(*key) + ".json" or r.get("run_tag") != tag(*key):
            raise GateError(f"endpoint file / run_tag mismatch {p}")
        if r.get("is_smoke") is not False or r.get("smoke_horizon") is not None:
            raise GateError(f"smoke endpoint {p}")
        ck = r["checkpoint"]["path"]
        if not os.path.isfile(ck) or sha(ck) != r["checkpoint"]["sha256"]:
            raise GateError(f"unbound checkpoint sha for {key}: {ck}")
        if int(r["epoch"]) != int(r["effective_args"]["epochs"]) - 1:
            raise GateError(f"endpoint epoch is not the refit's last epoch for {key}")
        eps[key[1]].append({"method": key[0], "dataset": key[1], "seed": key[2], "run_tag": r["run_tag"], "label": LABEL[key[0]],
                            "epoch": int(r["epoch"]), "record": os.path.realpath(p), "record_sha256": sha(p),
                            "checkpoint": os.path.realpath(ck), "checkpoint_sha256": r["checkpoint"]["sha256"]})
    missing = [tag(m, d, s) for m in METHODS for d in DATASETS for s in SEEDS if (m, d, s) not in seen]
    if missing:
        raise GateError(f"missing endpoints: {missing}")
    for d in DATASETS:
        eps[d].sort(key=lambda e: (e["method"], e["seed"]))
    return eps


def train_run_ok(train_root):
    st = open(os.path.join(train_root, "logs", "run.status")).read()
    if "run done rc=0" not in st or "exec_manifest_end=OK" not in st:
        raise GateError("training run did not end rc=0 with the end manifest check OK")
    rows = [json.loads(x) for x in open(os.path.join(train_root, "records", "cells.jsonl")).read().splitlines() if x.strip()]
    cells = sorted(r["cell"] for r in rows)
    if len(rows) != 18 or len(set(cells)) != 18 or any(r["rc"] != 0 for r in rows):
        raise GateError(f"cells.jsonl: {len(rows)} rows, {len(set(cells))} distinct, rc {[r['rc'] for r in rows]}")


def record_values(ref):
    rec = json.load(open(ref["record"]))
    hits = [r for r in rec[ref["arm"]] if os.path.basename(str(r["dir"]).rstrip("/")) == os.path.basename(ref["dir"])]
    if len(hits) != 1 or hits[0].get("status") != "ok":
        raise GateError(f"stored record {ref['record']}: {len(hits)} entries for {os.path.basename(ref['dir'])}")
    h = hits[0]
    return {k: h[k] for k in ("mAP_at_R", "db_N", "db_U_over_N", "db_pair_collision")}


def build(train_root, out, out_root=OUT_ROOT, references=None, stored=None, pins=PINS):
    references = REFERENCES if references is None else references
    stored = STORED_1109 if stored is None else stored
    if os.path.exists(out):
        raise GateError(f"{out} exists")
    if os.path.exists(out_root):
        raise GateError(f"output root {out_root} exists")
    train_run_ok(train_root)
    eps = collect_endpoints(train_root)
    files = {}
    for d in DATASETS:
        for e in eps[d]:
            files[e["record"]] = e["record_sha256"]; files[e["checkpoint"]] = e["checkpoint_sha256"]
    refs = {}
    for d, ref in references.items():
        r = dict(ref); r["files"] = {n: sha(os.path.join(ref["dir"], n)) for n in ("extract_query.npz", "extract_db.npz")}
        r["record_values"] = record_values(ref); r["record_sha256"] = sha(ref["record"]); refs[d] = r
        for n, h in r["files"].items():
            files[os.path.join(ref["dir"], n)] = h
        files[ref["record"]] = r["record_sha256"]
    for p in stored.values():
        files[p] = sha(p)
    for p in (os.path.join(train_root, "logs", "run.status"), os.path.join(train_root, "records", "cells.jsonl"), pins):
        files[os.path.realpath(p)] = sha(p)
    man = {"created": time.strftime("%F %T %Z"), "tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)),
           "train_root": os.path.realpath(train_root), "out_root": out_root, "pins": {"path": pins, "sha256": sha(pins)},
           "endpoints": eps, "references": refs, "stored_1109": {d: {"path": p, "sha256": sha(p)} for d, p in stored.items()},
           "files": files}
    with open(out, "x") as f:
        json.dump(man, f, indent=1)
    return sha(out)


def entry(man_path, want):
    if sha(man_path) != want:
        raise GateError("manifest sha differs")
    man = json.load(open(man_path))
    bad = [p for p, h in man["files"].items() if not os.path.isfile(p) or sha(p) != h]
    if bad:
        raise GateError(f"bound files changed or missing: {bad}")
    return man


def preflight(man_path, want):
    man = entry(man_path, want)
    if os.path.exists(man["out_root"]):
        raise GateError(f"output root {man['out_root']} exists")
    keys = [(e["method"], e["dataset"], e["seed"]) for d in DATASETS for e in man["endpoints"][d]]
    if sorted(keys) != sorted((m, d, s) for m in METHODS for d in DATASETS for s in SEEDS) or len(set(keys)) != 18:
        raise GateError("manifest endpoints are not exactly the 18 cells")
    for d in DATASETS:
        for e in man["endpoints"][d]:
            if man["files"].get(e["checkpoint"]) != e["checkpoint_sha256"] or man["files"].get(e["record"]) != e["record_sha256"]:
                raise GateError(f"endpoint {e['run_tag']} not bound in files")
            if json.load(open(e["record"]))["checkpoint"]["sha256"] != e["checkpoint_sha256"]:
                raise GateError(f"endpoint {e['run_tag']}: record checkpoint sha differs")
    return man


def _ok(off, phase, body):
    p = os.path.join(off, f"{phase}_ok.json")
    with open(p, "x") as f:
        json.dump(dict(body, phase=phase, created=time.strftime("%F %T %Z")), f, indent=1)


def phase(name, man_path, want):
    import numpy as np
    man = entry(man_path, want); off = man["out_root"]; body = {}
    if name == "features":
        for d in DATASETS:
            fd = os.path.join(off, "features", d); meta = json.load(open(os.path.join(fd, "meta.json")))
            ids = json.load(open(os.path.join(fd, "image_ids.json"))); vg = np.load(os.path.join(fd, "visual_global.f16.npy"), mmap_mode="r")
            pc = json.load(open(meta["pc"]["path"])); ref = man["references"][d]
            if not (pc.get("pass") is True and pc.get("dataset") == d and sha(meta["pc"]["path"]) == meta["pc"]["sha256"]):
                raise GateError(f"features {d}: positive control not passed")
            if (meta["n_query"], meta["n_database"]) != (ref["n_query"], ref["n_db"]):
                raise GateError(f"features {d}: N {(meta['n_query'], meta['n_database'])} != {(ref['n_query'], ref['n_db'])}")
            if not (len(ids) == len(set(ids)) == meta["N"] == vg.shape[0] and vg.shape[1] == 512 and vg.dtype == np.float16):
                raise GateError(f"features {d}: ids / rows / dtype")
            if not np.isfinite(np.asarray(vg, dtype=np.float32)).all():
                raise GateError(f"features {d}: non-finite values")
            body[d] = {"N": meta["N"], "meta_sha256": sha(os.path.join(fd, "meta.json"))}
    elif name in ("encode", "gf"):
        for d in DATASETS:
            rep = json.load(open(os.path.join(off, "codes", d, "encode_report.json")))
            got = {r["run_tag"]: r for r in rep["endpoints"]}
            for e in man["endpoints"][d]:
                r = got.get(e["run_tag"])
                if r is None or r["checkpoint_sha256_loaded"] != e["checkpoint_sha256"]:
                    raise GateError(f"{name} {e['run_tag']}: missing or loaded another checkpoint")
                cd = os.path.join(off, "codes", d, e["run_tag"])
                if any(sha(os.path.join(cd, n)) != h for n, h in r["files"].items()):
                    raise GateError(f"{name} {e['run_tag']}: code files changed")
                if (r["n_query"], r["n_db"]) != (man["references"][d]["n_query"], man["references"][d]["n_db"]):
                    raise GateError(f"{name} {e['run_tag']}: N")
                if name == "gf":
                    side = json.load(open(os.path.join(cd, "raw_gf.json")))
                    if side["source_sha256"] != sha(os.path.join(cd, "raw.npz")) or not os.path.isfile(os.path.join(cd, "raw_gf.npz")):
                        raise GateError(f"gf {e['run_tag']}: apply_gf output does not bind raw.npz")
            if len(got) != len(man["endpoints"][d]):
                raise GateError(f"{name} {d}: extra endpoints in the report")
            body[d] = {"endpoints": len(got)}
    elif name == "score":
        for d in DATASETS:
            s = json.load(open(os.path.join(off, "score", f"score_{d}.json")))
            tags = sorted(r["run_tag"] for r in s["rows"])
            if not (s["all_ok"] and s["replay"]["ok"] and tags == sorted(e["run_tag"] for e in man["endpoints"][d])):
                raise GateError(f"score {d}: rows / replay not ok")
            body[d] = {"replay_abs_diff": s["replay"]["abs_diff"], "rows": len(tags)}
    else:
        raise GateError(f"unknown phase {name}")
    _ok(off, name, body)
    return body


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("manifest", "entry", "preflight", "features", "encode", "gf", "score"))
    ap.add_argument("man", nargs="?"); ap.add_argument("sha", nargs="?")
    ap.add_argument("--train-root"); ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "manifest":
            print(f"manifest sha256 {build(a.train_root, a.out)}")
        elif a.cmd == "entry":
            entry(a.man, a.sha)
        elif a.cmd == "preflight":
            preflight(a.man, a.sha); print("preflight OK")
        else:
            print(json.dumps(phase(a.cmd, a.man, a.sha)))
    except (GateError, FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        print(f"[not-verify] {a.cmd} REFUSED: {type(e).__name__}: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
