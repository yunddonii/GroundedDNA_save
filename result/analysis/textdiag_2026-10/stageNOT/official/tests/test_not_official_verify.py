"""(2026-12-03, NOT official) Tests of not_official_verify.py on SYNTHETIC fixtures only (fake checkpoints, fake reference codes and
records under tmp; no official list, code or record is opened). Covers: missing / duplicate endpoint, unbound checkpoint sha, smoke
endpoint, existing output, changed bound file, training run not rc 0, reference record without the entry, failed feature PC, wrong N.
Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> official/tests/test_not_official_verify.py
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import not_official_verify as V  # noqa: E402

E = {"bee2018": 44, "bee2021": 99}


def _w(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f)


def make_train_root(root):
    rows = []
    for m in V.METHODS:
        for d in V.DATASETS:
            for s in V.SEEDS:
                t = V.tag(m, d, s); ck = os.path.join(root, "cells", t, "refit", f"epoch_{E[m]:03d}.pth")
                os.makedirs(os.path.dirname(ck)); open(ck, "wb").write(os.urandom(256))
                _w(os.path.join(root, "endpoints", t + ".json"),
                   {"method": m, "dataset": d, "seed": s, "run_tag": t, "is_smoke": False, "smoke_horizon": None, "epoch": E[m],
                    "checkpoint": {"path": ck, "sha256": V.sha(ck)}, "effective_args": {"epochs": E[m] + 1}})
                rows.append({"cell": f"{m}:{d}:{s}", "rc": 0})
    os.makedirs(os.path.join(root, "logs")); os.makedirs(os.path.join(root, "records"))
    open(os.path.join(root, "logs", "run.status"), "w").write("x exec_manifest_end=OK\nx run done rc=0\n")
    open(os.path.join(root, "records", "cells.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))


def make_refs(root):
    refs, stored = {}, {}
    for d, (nq, nd) in {"MSCOCO": (5, 9), "NUSWIDE": (4, 7), "Flickr25k": (3, 6)}.items():
        rd = os.path.join(root, "refs", d, f"ref_{d}_s42__e009"); os.makedirs(rd)
        for n, k in (("extract_query.npz", nq), ("extract_db.npz", nd)):
            np.savez(os.path.join(rd, n), base_indices=np.zeros((k, 15), np.int64))
        rec = os.path.join(root, "refs", d, "record.json")
        _w(rec, {"ours_on": [{"dir": rd + "/", "status": "ok", "mAP_at_R": 0.5, "db_N": nd, "db_U_over_N": 0.1, "db_pair_collision": 0.01}],
                 "ours_off": [], "baselines": {}})
        refs[d] = {"dir": rd, "record": rec, "arm": "ours_on", "n_query": nq, "n_db": nd, "what": "fixture"}
        stored[d] = rec
    pins = os.path.join(root, "PINS.txt"); open(pins, "w").write("pins\n")
    return refs, stored, pins


@pytest.fixture()
def fx(tmp_path):
    tr = str(tmp_path / "train"); make_train_root(tr)
    refs, stored, pins = make_refs(str(tmp_path))
    return {"train": tr, "refs": refs, "stored": stored, "pins": pins, "out_root": str(tmp_path / "out" / "official"),
            "man": str(tmp_path / "man.json")}


def build(fx, **kw):
    a = dict(out_root=fx["out_root"], references=fx["refs"], stored=fx["stored"], pins=fx["pins"]); a.update(kw)
    return V.build(fx["train"], fx["man"], **a)


def test_positive_manifest_entry_preflight(fx):
    s = build(fx)
    man = V.preflight(fx["man"], s)
    assert sum(len(man["endpoints"][d]) for d in V.DATASETS) == 18
    assert man["references"]["MSCOCO"]["record_values"]["db_N"] == 9
    assert all(e["label"].startswith(("DNA24-15", "PRIMO-15")) for d in V.DATASETS for e in man["endpoints"][d])


def test_missing_endpoint(fx):
    os.remove(os.path.join(fx["train"], "endpoints", "bee2021_nuswide_s44.json"))
    with pytest.raises(V.GateError, match="missing endpoints.*bee2021_nuswide_s44"):
        build(fx)


@pytest.mark.parametrize("name,msg", [("bee2018_mscoco_s43_copy.json", "duplicate endpoint"),     # sorts after the real record
                                      ("aaa_copy.json", "endpoint file / run_tag mismatch")])     # sorts before it
def test_duplicate_endpoint(fx, name, msg):
    src = os.path.join(fx["train"], "endpoints", "bee2018_mscoco_s43.json")
    open(os.path.join(fx["train"], "endpoints", name), "w").write(open(src).read())
    with pytest.raises(V.GateError, match=msg):
        build(fx)


def test_unbound_checkpoint_sha(fx):
    r = json.load(open(os.path.join(fx["train"], "endpoints", "bee2021_flickr25k_s42.json")))
    open(r["checkpoint"]["path"], "ab").write(b"x")
    with pytest.raises(V.GateError, match="unbound checkpoint sha"):
        build(fx)


def test_smoke_endpoint(fx):
    p = os.path.join(fx["train"], "endpoints", "bee2018_flickr25k_s44.json"); r = json.load(open(p)); r["is_smoke"] = True; _w(p, r)
    with pytest.raises(V.GateError, match="smoke endpoint"):
        build(fx)


def test_epoch_not_last(fx):
    p = os.path.join(fx["train"], "endpoints", "bee2018_flickr25k_s44.json"); r = json.load(open(p)); r["effective_args"]["epochs"] = 99; _w(p, r)
    with pytest.raises(V.GateError, match="last epoch"):
        build(fx)


def test_existing_output_root_and_manifest(fx):
    os.makedirs(fx["out_root"])
    with pytest.raises(V.GateError, match="output root"):
        build(fx)
    os.rmdir(fx["out_root"])
    open(fx["man"], "w").write("{}")
    with pytest.raises(V.GateError, match="exists"):
        build(fx)


def test_preflight_refuses_existing_output(fx):
    s = build(fx); os.makedirs(fx["out_root"])
    with pytest.raises(V.GateError, match="output root"):
        V.preflight(fx["man"], s)


def test_entry_refuses_changed_file_and_wrong_sha(fx):
    s = build(fx)
    with pytest.raises(V.GateError, match="manifest sha differs"):
        V.entry(fx["man"], "0" * 64)
    np.savez(os.path.join(fx["refs"]["NUSWIDE"]["dir"], "extract_db.npz"), base_indices=np.ones((7, 15), np.int64))
    with pytest.raises(V.GateError, match="bound files changed"):
        V.entry(fx["man"], s)


def test_training_run_not_ok(fx):
    open(os.path.join(fx["train"], "logs", "run.status"), "w").write("run done rc=11\n")
    with pytest.raises(V.GateError, match="training run"):
        build(fx)


def test_cells_jsonl_nonzero(fx):
    p = os.path.join(fx["train"], "records", "cells.jsonl"); rows = open(p).read().splitlines()
    rows[3] = json.dumps(dict(json.loads(rows[3]), rc=124)); open(p, "w").write("\n".join(rows) + "\n")
    with pytest.raises(V.GateError, match="cells.jsonl"):
        build(fx)


def test_reference_record_without_entry(fx):
    _w(fx["refs"]["Flickr25k"]["record"], {"ours_on": [], "ours_off": [], "baselines": {}})
    with pytest.raises(V.GateError, match="stored record"):
        build(fx)


def _features(fx, d, n_q, n_db, pc_pass=True):
    off = fx["out_root"]; fd = os.path.join(off, "features", d); os.makedirs(fd)
    pc = os.path.join(off, "pc", f"pc_{d}.json"); _w(pc, {"mode": "pc", "dataset": d, "pass": pc_pass})
    ids = [f"images/{i}.jpg" for i in range(n_q + n_db)]
    _w(os.path.join(fd, "image_ids.json"), ids); np.save(os.path.join(fd, "visual_global.f16.npy"), np.zeros((len(ids), 512), np.float16))
    _w(os.path.join(fd, "meta.json"), {"N": len(ids), "n_query": n_q, "n_database": n_db, "pc": {"path": pc, "sha256": V.sha(pc)}})


@pytest.mark.parametrize("bad", ["pc", "n"])
def test_features_gate(fx, bad):
    s = build(fx)
    for d in V.DATASETS:
        r = fx["refs"][d]
        _features(fx, d, r["n_query"], r["n_db"] + (1 if bad == "n" and d == "NUSWIDE" else 0), pc_pass=not (bad == "pc" and d == "MSCOCO"))
    with pytest.raises(V.GateError, match="positive control" if bad == "pc" else "N"):
        V.phase("features", fx["man"], s)
    assert not os.path.exists(os.path.join(fx["out_root"], "features_ok.json"))


def test_features_gate_positive(fx):
    s = build(fx)
    for d in V.DATASETS:
        _features(fx, d, fx["refs"][d]["n_query"], fx["refs"][d]["n_db"])
    V.phase("features", fx["man"], s)
    assert os.path.isfile(os.path.join(fx["out_root"], "features_ok.json"))
    with pytest.raises(FileExistsError):
        V.phase("features", fx["man"], s)


def test_main_exit_codes(fx):
    assert V.main(["entry", fx["man"], "0" * 64]) == 3


def test_unexpected_endpoint(fx):
    src = os.path.join(fx["train"], "endpoints", "bee2018_mscoco_s43.json"); r = json.load(open(src)); r["method"] = "bee2019"
    _w(os.path.join(fx["train"], "endpoints", "bee2019_mscoco_s43.json"), r)
    with pytest.raises(V.GateError, match="unexpected endpoint"):
        build(fx)


def _reseal(fx, edit):
    m = json.load(open(fx["man"])); edit(m); _w(fx["man"], m); return V.sha(fx["man"])


def test_preflight_endpoint_set_and_binding(fx):
    build(fx)
    s = _reseal(fx, lambda m: m["endpoints"]["NUSWIDE"].pop())
    with pytest.raises(V.GateError, match="exactly the 18"):
        V.preflight(fx["man"], s)


def test_preflight_unbound_endpoint(fx):
    build(fx)
    s = _reseal(fx, lambda m: m["files"].pop(m["endpoints"]["MSCOCO"][0]["checkpoint"]))
    with pytest.raises(V.GateError, match="not bound"):
        V.preflight(fx["man"], s)


def test_preflight_record_checkpoint_sha(fx):
    build(fx)
    m = json.load(open(fx["man"])); e = m["endpoints"]["Flickr25k"][2]; r = json.load(open(e["record"]))
    r["checkpoint"]["sha256"] = "1" * 64; _w(e["record"], r)
    def edit(mm):
        ee = mm["endpoints"]["Flickr25k"][2]; ee["record_sha256"] = V.sha(ee["record"]); mm["files"][ee["record"]] = ee["record_sha256"]
    s = _reseal(fx, edit)
    with pytest.raises(V.GateError, match="record checkpoint sha differs"):
        V.preflight(fx["man"], s)


@pytest.mark.parametrize("bad", ["dup", "nan"])
def test_features_gate_rows(fx, bad):
    s = build(fx)
    for d in V.DATASETS:
        _features(fx, d, fx["refs"][d]["n_query"], fx["refs"][d]["n_db"])
    fd = os.path.join(fx["out_root"], "features", "Flickr25k")
    if bad == "dup":
        ids = json.load(open(os.path.join(fd, "image_ids.json"))); ids[1] = ids[0]; _w(os.path.join(fd, "image_ids.json"), ids)
    else:
        vg = np.zeros((9, 512), np.float16); vg[2, 3] = np.nan; np.save(os.path.join(fd, "visual_global.f16.npy"), vg)
    with pytest.raises(V.GateError, match="ids / rows" if bad == "dup" else "non-finite"):
        V.phase("features", fx["man"], s)


def _codes(fx, man):
    off = fx["out_root"]
    for d in V.DATASETS:
        rep = {"endpoints": []}
        for e in man["endpoints"][d]:
            cd = os.path.join(off, "codes", d, e["run_tag"]); os.makedirs(cd)
            for n in ("raw.npz", "extract_query.npz", "extract_db.npz"):
                open(os.path.join(cd, n), "wb").write(os.urandom(64))
            open(os.path.join(cd, "raw_gf.npz"), "wb").write(b"gf")
            _w(os.path.join(cd, "raw_gf.json"), {"source_sha256": V.sha(os.path.join(cd, "raw.npz"))})
            rep["endpoints"].append({"run_tag": e["run_tag"], "checkpoint_sha256_loaded": e["checkpoint_sha256"],
                                     "n_query": man["references"][d]["n_query"], "n_db": man["references"][d]["n_db"],
                                     "files": {n: V.sha(os.path.join(cd, n)) for n in ("raw.npz", "extract_query.npz", "extract_db.npz")}})
        _w(os.path.join(off, "codes", d, "encode_report.json"), rep)


@pytest.mark.parametrize("bad", [None, "ckpt", "file", "n", "extra", "gfsrc"])
def test_encode_and_gf_gates(fx, bad):
    s = build(fx); man = json.load(open(fx["man"])); _codes(fx, man)
    d = "MSCOCO"; rp = os.path.join(fx["out_root"], "codes", d, "encode_report.json"); rep = json.load(open(rp))
    e0 = rep["endpoints"][0]; cd = os.path.join(fx["out_root"], "codes", d, e0["run_tag"])
    if bad == "ckpt":
        e0["checkpoint_sha256_loaded"] = "2" * 64
    elif bad == "file":
        open(os.path.join(cd, "raw.npz"), "ab").write(b"x")
    elif bad == "n":
        e0["n_db"] += 1
    elif bad == "extra":
        rep["endpoints"].append(dict(e0, run_tag="bee2018_mscoco_s99"))
    elif bad == "gfsrc":
        _w(os.path.join(cd, "raw_gf.json"), {"source_sha256": "3" * 64})
    _w(rp, rep)
    phases = ("encode", "gf")
    if bad is None:
        for ph in phases:
            V.phase(ph, fx["man"], s)
        return
    if bad == "gfsrc":
        V.phase("encode", fx["man"], s)
        with pytest.raises(V.GateError, match="does not bind raw.npz"):
            V.phase("gf", fx["man"], s)
        return
    with pytest.raises(V.GateError):
        V.phase("encode", fx["man"], s)


@pytest.mark.parametrize("bad", [None, "rows", "replay", "tags"])
def test_score_gate(fx, bad):
    s = build(fx); man = json.load(open(fx["man"]))
    for d in V.DATASETS:
        rows = [{"run_tag": e["run_tag"]} for e in man["endpoints"][d]]
        if bad == "tags" and d == "NUSWIDE":
            rows = rows[:-1]
        _w(os.path.join(fx["out_root"], "score", f"score_{d}.json"),
           {"all_ok": not (bad == "rows" and d == "Flickr25k"), "replay": {"ok": not (bad == "replay" and d == "MSCOCO"), "abs_diff": {}},
            "rows": rows})
    if bad is None:
        V.phase("score", fx["man"], s)
    else:
        with pytest.raises(V.GateError, match="rows / replay not ok"):
            V.phase("score", fx["man"], s)


def test_unknown_phase(fx):
    s = build(fx)
    with pytest.raises(V.GateError, match="unknown phase"):
        V.phase("bogus", fx["man"], s)


def test_features_gate_pc_record_changed(fx):
    s = build(fx)
    for d in V.DATASETS:
        _features(fx, d, fx["refs"][d]["n_query"], fx["refs"][d]["n_db"])
    open(os.path.join(fx["out_root"], "pc", "pc_NUSWIDE.json"), "a").write(" ")
    with pytest.raises(V.GateError, match="positive control"):
        V.phase("features", fx["man"], s)
