"""T2CT near-sharing add-on (PREREGISTRATION_T2CT §4: own-slot near = final BIOG own-slot 3-nt Hamming <= 1; §5 (나′)). CPU, no model.
For ONE dataset / endpoint / family / seed: reads the two SR code files the paired sr_score.py run scored (T2 arm and its base arm) and
that run's JSON; recomputes, per own axis, the exact (Hamming 0) and near (Hamming <= 1) per-query pair counts with the T2C scorer's
pair_counts (stageT2C/t2c_score.py, imported unchanged) on the SR population and masks (sr_axes.share_judged, sr_score.check_internal,
imported unchanged).
Gates (all must hold, else exit 1 with pass false and no metric block): the given code files = the sr_score JSON's recorded inputs
(path and sha) and its own population check passed; the two code files have the same population and order (sr_score.check_same_population); for BOTH
arms and EVERY own axis the recomputed EXACT counts equal the sr_score JSON's stored pair supports (recall_support = share, precision
support = hits, base_support = judged, TP = round(recall x recall_support)) -- the positive control that the near counts come from the
same rows, masks and codes as the scored exact ones.
Usage: t2_near.py --dataset DS --t2 NAME=CODES.npz --base NAME=CODES.npz --score SCORE.json --out OUT.json"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OWN = {"coco": {"O": 1, "O-p": 1, "A": 3, "L": 4}, "nus": {"object": 1, "scene": 4}, "flickr": {"object": 1, "scene": 4}}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _mods():
    for d in ("stageSR", "stageT2C"):
        sys.path.insert(0, os.path.join(TD, d))
    import sr_axes as AX
    import sr_data as D
    import sr_metrics as SM
    import sr_score as SS
    import t2c_score as TS
    return AX, D, SM, SS, TS


def exact_matches(c, sp):
    """recomputed exact counts c (sums) vs one stored sr_score pair block sp."""
    S, E, J = sp.get("recall_support"), sp.get("precision_support"), sp.get("base_support")
    tp = 0 if not S else int(round(sp["recall"] * S))
    return c["sh"] == S and c["tp"] + c["hu"] == E and c["j"] == J and c["tp"] == tp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=tuple(OWN))
    ap.add_argument("--t2", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[t2-near] {a.out} exists; refusing", file=sys.stderr)
        return 2
    AX, D, SM, SS, TS = _mods()
    arms = dict(x.split("=", 1) for x in (a.t2, a.base))
    (t2n, t2p), (bn, bp) = a.t2.split("=", 1), a.base.split("=", 1)
    score = json.load(open(a.score))
    gates, out = {}, {"dataset": a.dataset, "t2": t2n, "base": bn, "score": [os.path.abspath(a.score), sha(a.score)],
                      "inputs": {n: [os.path.abspath(p), sha(p)] for n, p in arms.items()}, "own_axes": OWN[a.dataset],
                      "near_rule": "final BIOG own-slot 3-nt Hamming <= 1", "pass": False}
    gates["both arms scored in the sr_score JSON"] = all(n in score.get("models", {}) for n in arms)
    rec = score.get("inputs") or {}
    gates["code files = the sr_score JSON's recorded inputs (path and sha)"] = all(
        isinstance(rec.get(n), dict) and os.path.abspath(rec[n].get("path", "")) == os.path.abspath(p) and rec[n].get("sha256") == sha(p)
        for n, p in arms.items())
    gates["sr_score population check passed"] = (score.get("population_check") or {}).get("same_rows_same_order") is True
    C = {n: dict(np.load(p, allow_pickle=False)) for n, p in arms.items()}
    axes = AX.build_axes(a.dataset)
    root = D.DS_ROOT[a.dataset]
    SS.check_same_population({n: {k: C[n][k] for k in SS.POP_KEYS} for n in arms}, axes["_paths"], root)   # raises on any difference
    gates["same population and order"] = True
    q, g = SS.check_internal(C[t2n], axes["_paths"], root)
    pairs = {}
    for ax, m in OWN[a.dataset].items():
        share, judged = AX.share_judged(axes[ax], q, g)
        k = f"slot{m}/{ax}"
        pairs[k] = {}
        for n in arms:
            qs, gs = C[n]["q_dna"].reshape(-1, 5, 3), C[n]["g_dna"].reshape(-1, 5, 3)
            hd = SM.hamming(qs[:, m, :], gs[:, m, :])
            ex, nr = TS.sums(TS.pair_counts(hd == 0, share, judged)), TS.sums(TS.pair_counts(hd <= 1, share, judged))
            sp = ((score.get("models") or {}).get(n) or {}).get("pairs", {}).get(k)
            gates[f"{n} {k} exact counts = sr_score stored supports"] = sp is not None and exact_matches(ex, sp)
            pairs[k][n] = {"exact": {**TS.stats_from(ex), "counts": {x: int(v) for x, v in ex.items()}},
                           "near": {**TS.stats_from(nr), "counts": {x: int(v) for x, v in nr.items()}}}
    out["n_query"], out["n_gallery"] = int(len(q)), int(len(g))
    out["gates"] = gates
    out["pass"] = bool(gates) and all(v is True for v in gates.values())
    if out["pass"]:
        out["pairs"] = pairs
    json.dump(out, open(a.out, "x"), indent=1, allow_nan=False)
    print(json.dumps({"pass": out["pass"], "failed": [k for k, v in gates.items() if v is not True]}))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
