"""TF own-axis pair recount (PREREGISTRATION_TF.md section 2.2). CPU, no model. Run INSIDE stageSR/v22_check/run_sandboxed.sh.
Contract SR v2.2: sr_contract_v22.apply() and sr_axes_v22.install() before any axis is built (Flickr v2.2 groups, train-only axis
builder, official-split readers trapped). For ONE dataset / endpoint / seed: the code files that ONE sr_score_v22.py run scored and that
run's output JSON. Per model and per own axis (contract v2.2 own slots; COCO O-p on slot 1 as report-only), exact own-slot pair counts
on the SR population (sr_score.check_internal rows, sr_axes.share_judged masks, sr_score.codon_id of the own slot):
  tp = same codon & share, sh = share, hj = same codon & judged, un = judged & no share, hu = same codon & judged & no share, j = judged
  E1 = tp / sh, U1 = hu / un, precision = tp / hj (None on a zero denominator); same definitions as stageT2C/t2c_score.stats_from and
  the 12-10 Q2 recount (u1_own).
Gates (all must hold, else exit 1, pass false and no pair block): contract state v2.2 with the train-only builder installed; the score
JSON's recorded inputs = the given code files (path and current sha256) and its population check passed; its sidecar
<score>.contract.json exists and names this score file's current bytes; for EVERY model and EVERY own axis the recount equals the score
JSON's stored pair block (recall_support = sh, precision_support = hj, base_support = j, recall = E1, precision = precision, exactly).
Usage: tf_pairs.py --dataset DS --score SCORE.json --codes NAME=PATH [--codes ...] --out OUT.json   (refuses an existing OUT)"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

SR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR"
sys.path.insert(0, SR)
import sr_contract_v22 as C  # noqa: E402
import sr_axes_v22 as AV     # noqa: E402
import sr_axes as AX         # noqa: E402
import sr_data as D          # noqa: E402
import sr_score as S         # noqa: E402

REPORT_ONLY = {"coco": {"O-p": 1}, "nus": {}, "flickr": {}}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def setup(ds):
    C.apply()
    AV.install()
    if C.state() != "v2.2" or AX.build_axes is not AV.build_axes_train_only:
        raise RuntimeError("SR contract v2.2 / train-only builder not in place")
    return AX.build_axes(ds)


def own_axes(ds):
    return {**{a: s for a, s in C.OWN_SLOT[ds].items()}, **REPORT_ONLY[ds]}


def counts(z, axes, ds, axis, slot):
    q, g = S.check_internal(z, axes["_paths"], D.DS_ROOT[ds])
    share, judged = AX.share_judged(axes[axis], q, g)
    qc, gc = S.codon_id(z["q_slot"])[:, slot], S.codon_id(z["g_slot"])[:, slot]
    eq = qc[:, None] == gc[None, :]
    ns = judged & ~share
    return {"tp": int((eq & share).sum()), "sh": int(share.sum()), "hj": int((eq & judged).sum()), "un": int(ns.sum()),
            "hu": int((eq & ns).sum()), "j": int(judged.sum())}


def stats(c):
    return {"E1": c["tp"] / c["sh"] if c["sh"] else None, "U1": c["hu"] / c["un"] if c["un"] else None,
            "precision": c["tp"] / c["hj"] if c["hj"] else None}


def recount(ds, codes, axes):
    out = {}
    for name, path in codes.items():
        z = dict(np.load(path))
        out[name] = {}
        for axis, slot in own_axes(ds).items():
            c = counts(z, axes, ds, axis, slot)
            out[name][axis] = {"own_slot": slot, "report_only": axis in REPORT_ONLY[ds], **stats(c), "counts": c}
    return out


def gate_vs_score(pairs, score_models):
    """{label: bool}: every recount equals the scorer's stored pair block of the same slot / axis."""
    g = {}
    for name, axd in pairs.items():
        for axis, r in axd.items():
            sp = ((score_models.get(name) or {}).get("pairs") or {}).get(f"slot{r['own_slot']}/{axis}")
            c = r["counts"]
            g[f"{name} {axis}"] = (sp is not None and sp.get("recall_support") == c["sh"] and sp.get("precision_support") == c["hj"]
                                   and sp.get("base_support") == c["j"] and sp.get("recall") == r["E1"] and sp.get("precision") == r["precision"])
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("coco", "nus", "flickr"))
    ap.add_argument("--score", required=True)
    ap.add_argument("--codes", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.lexists(a.out):
        print(f"[tf-pairs] {a.out} exists; refusing", file=sys.stderr)
        return 2
    codes = dict(x.split("=", 1) for x in a.codes)
    if len(codes) != len(a.codes):
        print("[tf-pairs] repeated code name", file=sys.stderr)
        return 2
    gates = {}
    res = json.load(open(a.score))
    side_p = a.score + ".contract.json"
    side = json.load(open(side_p)) if os.path.exists(side_p) else {}
    gates["sidecar names this score file"] = (side.get("contract_state") == "v2.2"
                                             and (side.get("output") or {}).get("sha256") == sha(a.score))
    want = {n: {"path": p, "sha256": sha(p)} for n, p in codes.items()}
    gates["score inputs = given codes"] = res.get("inputs") == want and res.get("dataset") == a.dataset
    gates["score population check"] = (res.get("population_check") or {}).get("same_rows_same_order") is True
    axes = setup(a.dataset)
    gates["contract v2.2 + train-only builder"] = C.state() == "v2.2" and AX.build_axes is AV.build_axes_train_only
    pairs = recount(a.dataset, codes, axes)
    gates.update({f"recount = scorer pair block: {k}": v for k, v in gate_vs_score(pairs, res.get("models") or {}).items()})
    ok = all(gates.values())
    rec = {"dataset": a.dataset, "score": {"path": os.path.abspath(a.score), "sha256": sha(a.score)},
           "sidecar": {"path": os.path.abspath(side_p), "sha256": sha(side_p) if side else None}, "inputs": want,
           "contract_state": C.state(), "own_axes": own_axes(a.dataset), "report_only": REPORT_ONLY[a.dataset],
           "train_admission": AV.LAST_ADMISSION.get(a.dataset), "gates": gates, "pass": ok,
           "this_sha256": sha(os.path.abspath(__file__))}
    if ok:
        rec["pairs"] = pairs
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1, allow_nan=False)
    print(json.dumps({"out": a.out, "pass": ok, "failed": [k for k, v in gates.items() if not v]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
