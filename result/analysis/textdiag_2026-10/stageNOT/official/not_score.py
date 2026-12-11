"""(2026-12-03, NOT official stage) Score the native rows with the terminal_compare scorer, UNCHANGED.

The 11-09 official rows (CURRENT text-ON / text-OFF, 9 baselines) were scored by stageT/terminal_compare.py `score(x, ref_ids, ref_lab,
get_base, map_at_r, gf)` with get_base / map_at_r = scripts/apply_bio_projection.py and gf = stageRA/slot_aware_projection.
gf_batch_project_to_valid (GF 15-nt projection of the RAW base codes, GC .40-.60, max run 3; mAP@R R = 5000, stable database-order ties,
CPU; db U/N and pair collision on the GF database codes; canonical id = basename; ids / labels checked against the reference, the same
set in another order re-ordered). This tool imports those files by path and calls those functions; it adds no metric code.
  Scorer identity gate (refuse, exit 3): file sha256 of terminal_compare.py / apply_bio_projection.py / slot_aware_projection.py = the
  pins below; the functions called are the ones defined in those files (code object filename) and their source hashes = the pins.
  Replay gate (refuse, exit 4): the stored reference code set of this dataset (manifest `references`) is scored first and must reproduce
  its stored record (mAP@R |diff| <= 1e-6, db U/N and pair collision |diff| <= 1e-9); its ids / labels are the reference population;
  its query / database N = the manifest's.
  Rows (exit 5 on any failure): every native endpoint of the dataset scored with status ok; cross-check that apply_gf.py's q_dna / g_dna
  (written from raw.npz) equal gf(raw) row by row and that pair_stats(g_dna) equals the scorer's database U/N and pair collision.
  not_score.py --manifest MAN.json --man-sha SHA --dataset DS --codes DIR --out OUT.json
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
TC_PATH = TD + "/stageT/terminal_compare.py"
ABP_PATH = "/home/yschoi/gdna_textdiag/scripts/apply_bio_projection.py"
SAP_PATH = TD + "/stageRA/slot_aware_projection.py"
FILE_PINS = {TC_PATH: "a628d127166e43650a9aa70a246517f814060ac43df63ffa77924d107505f93a",
             ABP_PATH: "fe03d2b39ce7bb7256e4cc9bd64eef4c1e4f7584282d20f685ccb27104b854aa",
             SAP_PATH: "a490b42fdae96bdc01636a17ed42927daf7578802fa52715a192a81d4b1e6e16"}
SRC_PINS = {"score": "46646df2dcce592c8924744c9b05f90aebe3d8d702abb7449e6190d7e3bd4aef",
            "pair_stats": "dabc4cf59826d9443b9a484d348744909174034f7b597d9030aa3accedd48ee3",
            "canon": "03ff5c7af64b806fcea176159bfd827dee5784a37dc77d6afee96af78ae6281c",
            "load": "6edb1a7f9d00a81f3ae8ca6af6069ea17266439497cdbd3292a6c9fd1ce6cf59",
            "get_base": "0a1cec060649fc8aef4e9eaabd73d78592460addc6121ee3a6fdf4e3d222de8e",
            "map_at_r": "6e85add6809055204126a614f0329df92b1cba3b897e2c8d9f7c8f6cdcfb3d0d",
            "gf_batch_project_to_valid": "a5d83e94a13b66b29aae246eee7c20dac707ff85c40b0744efd01587fc72a16f"}


class ScorerMismatch(Exception):
    pass


class ReplayMismatch(Exception):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_scorer(tc_path=TC_PATH, file_pins=None, src_pins=None):
    """terminal_compare.py loaded by path (its own sys.path inserts), then the identity gate. Returns (TC, get_base, map_at_r, gf)."""
    file_pins = FILE_PINS if file_pins is None else file_pins
    src_pins = SRC_PINS if src_pins is None else src_pins
    spec = importlib.util.spec_from_file_location("not_terminal_compare", tc_path)
    TC = importlib.util.module_from_spec(spec); spec.loader.exec_module(TC)
    import apply_bio_projection as ABP
    from slot_aware_projection import gf_batch_project_to_valid as gf
    fns = {"score": (TC.score, tc_path), "pair_stats": (TC.pair_stats, tc_path), "canon": (TC.canon, tc_path), "load": (TC.load, tc_path),
           "get_base": (ABP.get_base, ABP_PATH), "map_at_r": (ABP.map_at_r, ABP_PATH), "gf_batch_project_to_valid": (gf, SAP_PATH)}
    files = {os.path.realpath(tc_path): file_pins.get(TC_PATH), os.path.realpath(ABP.__file__): file_pins.get(ABP_PATH),
             os.path.realpath(gf.__code__.co_filename): file_pins.get(SAP_PATH)}
    bad = [p for p, want in files.items() if want is None or sha(p) != want]
    for name, (fn, path) in fns.items():
        if os.path.realpath(fn.__code__.co_filename) != os.path.realpath(path):
            bad.append(f"{name} defined in {fn.__code__.co_filename}, not {path}")
        elif hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() != src_pins.get(name):
            bad.append(f"{name} source differs from the pin")
    if bad:
        raise ScorerMismatch(f"scorer identity: {bad}")
    return TC, ABP.get_base, ABP.map_at_r, gf


def reference(TC, ref, get_base, map_at_r, gf):
    x = TC.load(ref["dir"])
    for n in ("extract_query.npz", "extract_db.npz"):
        if sha(os.path.join(ref["dir"], n)) != ref["files"][n]:
            raise ReplayMismatch(f"reference {n} bytes differ from the manifest")
    ids, lab = {}, {}
    for s in ("query", "db"):
        ids[s], rule = TC.canon(x[s]["image_paths"]); lab[s] = np.asarray(x[s]["multi_hot_labels"]).astype(np.int64)
        if ids[s] is None:
            raise ReplayMismatch(f"reference {s} ids not unique ({rule})")
    if (len(ids["query"]), len(ids["db"])) != (ref["n_query"], ref["n_db"]):
        raise ReplayMismatch(f"reference N {(len(ids['query']), len(ids['db']))} != {(ref['n_query'], ref['n_db'])}")
    o, st = TC.score(TC.load(ref["dir"]), ids, lab, get_base, map_at_r, gf)
    want = ref["record_values"]
    if o is None:
        raise ReplayMismatch(f"replay status {st}")
    diffs = {"mAP_at_R": abs(o["mAP_at_R"] - want["mAP_at_R"]), "db_U_over_N": abs(o["db_U_over_N"] - want["db_U_over_N"]),
             "db_pair_collision": abs(o["db_pair_collision"] - want["db_pair_collision"]), "db_N": int(o["db_N"] != want["db_N"])}
    ok = diffs["mAP_at_R"] <= 1e-6 and diffs["db_U_over_N"] <= 1e-9 and diffs["db_pair_collision"] <= 1e-9 and diffs["db_N"] == 0
    rep = {"reference": ref["dir"], "record": ref["record"], "stored": want, "replayed": o, "abs_diff": diffs, "ok": bool(ok)}
    if not ok:
        raise ReplayMismatch(json.dumps(rep, default=float))
    return ids, lab, rep


def score_row(TC, d, ids, lab, get_base, map_at_r, gf):
    x = TC.load(d)
    raw = {s: get_base(TC._Npz(x[s])) for s in ("query", "db")}
    o, st = TC.score(x, ids, lab, get_base, map_at_r, gf)
    g = np.load(os.path.join(d, "raw_gf.npz"))
    cc = {"q_dna_equals_gf_raw": bool(np.array_equal(g["q_dna"].astype(np.int64), gf(raw["query"], 0.40, 0.60, 3)["projected_codes"])),
          "g_dna_equals_gf_raw": bool(np.array_equal(g["g_dna"].astype(np.int64), gf(raw["db"], 0.40, 0.60, 3)["projected_codes"]))}
    if o is not None:
        ps = TC.pair_stats(g["g_dna"].astype(np.int64))
        cc["apply_gf_pair_stats_equal"] = bool(ps["N"] == o["db_N"] and ps["U_over_N"] == o["db_U_over_N"]
                                               and ps["pair_collision"] == o["db_pair_collision"])
    cc["ok"] = bool(o is not None and all(v for k, v in cc.items() if k != "ok"))
    return o, st, cc


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--manifest", "--man-sha", "--dataset", "--codes", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    if sha(a.manifest) != a.man_sha:
        raise SystemExit("manifest sha differs")
    man = json.load(open(a.manifest))
    try:
        TC, get_base, map_at_r, gf = load_scorer()
    except ScorerMismatch as e:
        print(f"[not-score] REFUSED: {e}", file=sys.stderr); return 3
    t0 = time.time()
    try:
        ids, lab, replay = reference(TC, man["references"][a.dataset], get_base, map_at_r, gf)
    except ReplayMismatch as e:
        print(f"[not-score] REFUSED replay: {e}", file=sys.stderr); return 4
    rows, ok = [], True
    for ep in man["endpoints"][a.dataset]:
        d = os.path.join(a.codes, ep["run_tag"])
        o, st, cc = score_row(TC, d, ids, lab, get_base, map_at_r, gf)
        rows.append({"run_tag": ep["run_tag"], "method": ep["method"], "label": ep["label"], "seed": ep["seed"], "epoch": ep["epoch"],
                     "checkpoint_sha256": ep["checkpoint_sha256"], "status": st, **(o or {}), "crosscheck": cc})
        ok &= st == "ok" and cc["ok"]
    rec = {"tool": os.path.abspath(__file__), "tool_sha256": sha(os.path.abspath(__file__)), "created": time.strftime("%F %T %Z"),
           "dataset": a.dataset, "scorer": {p: FILE_PINS[p] for p in FILE_PINS}, "scorer_function_source_sha256": SRC_PINS,
           "R": int(TC.R), "policy": "global_first (gf_batch_project_to_valid) of the RAW codes, as terminal_compare", "replay": replay,
           "rows": rows, "all_ok": bool(ok), "seconds": round(time.time() - t0, 1)}
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1, default=float)
    print(json.dumps({"dataset": a.dataset, "replay_ok": replay["ok"], "rows": [(r["run_tag"], r.get("mAP_at_R"), r["status"]) for r in rows],
                      "all_ok": ok}, default=float))
    return 0 if ok else 5


if __name__ == "__main__":
    sys.exit(main())
