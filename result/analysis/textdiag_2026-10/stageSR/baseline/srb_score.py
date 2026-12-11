"""SRB-s42 scorer: A layer only (whole-code semantic retrieval) for CURRENT s42 (final 15-nt DNA, nt Hamming) and binary
baselines (native 30-bit codes, bit Hamming), on the SAME validation queries / opt_train gallery, plus a paired query
bootstrap of Delta = CURRENT - baseline.

Reuses the pinned SR functions (sr_score.per_query_binary / summarise / check_same_population, sr_axes.share_judged /
coverage / graded_gain, sr_metrics) without modifying them. The A block computed here equals sr_score.score_model's "A"
block on a DNA input (tested). No B layer: baselines have no slots. BIO-projected baseline rows are refused.

Reading rules (fixed before any score; supervision 2026-11-25 22:1x):
  - title / status: srb_common.LABEL. Primary: per-axis AP@R (R 5000); secondary P@10, nDCG@100; every other contract
    metric, coverage and support are reported too. O-p is a sensitivity of O, not an independent axis.
  - Delta = CURRENT_s42 - baseline; paired query bootstrap 1000 x seed 0 over the common valid queries. These are per-row
    95 % intervals of a post-hoc comparison WITHOUT multiplicity correction: a positive interval may be reported as "this
    row's interval is above 0", never as a confirmatory win or an overall superiority. Direction counts are descriptive.
  - No non-inferiority pass/fail. The A layer compares whole-code semantic retrieval; it does not show slot-level
    interpretability.
Usage:
  srb_score.py --current CURRENT_s42=PATH.npz --baseline NAME=PATH.npz [--baseline ...] --out OUT.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srb_common as C  # noqa: E402
import sr_axes as AX  # noqa: E402
import sr_data as D  # noqa: E402
import sr_metrics as SM  # noqa: E402
import sr_score as SC  # noqa: E402

BOOT_KEYS = ("ap", "p10", "p100")          # per binary axis
GRADED_BOOT = tuple(f"ndcg{k}" for k in SC.NDCG_KS)
DIST_NAMES = {"dna": "final BIOG 15-nt DNA, nucleotide Hamming (0..15)", "bits": "native 30-bit code, bit Hamming (0..30)"}


def code_kind(z, name):
    """'dna' (q_dna/g_dna: [N, 15], every value in {0,1,2,3}) or 'bits' (q_bits/g_bits: [N, 30], every value in {0,1});
    N must equal the number of paths on that side. NaN, fractional values (e.g. 0.5), other widths or row counts are
    refused. A baseline carrying DNA (a BIO-projected row) is refused by the caller."""
    has_dna = "q_dna" in z and "g_dna" in z
    has_bits = "q_bits" in z and "g_bits" in z
    if has_dna == has_bits:
        raise C.SRBError(f"{name}: needs exactly one of (q_dna,g_dna) or (q_bits,g_bits)")
    kind, width, alphabet = ("dna", 15, (0, 1, 2, 3)) if has_dna else ("bits", C.N_BITS, (0, 1))
    pre = "dna" if has_dna else "bits"
    out = []
    for side in ("q", "g"):
        a = np.asarray(z[f"{side}_{pre}"])
        if a.ndim != 2 or a.shape[1] != width:
            raise C.SRBError(f"{name}: {side}_{pre} must be [N, {width}], got {a.shape}")
        if f"{side}_paths" not in z or a.shape[0] != len(z[f"{side}_paths"]):
            raise C.SRBError(f"{name}: {side}_{pre} rows {a.shape[0]} != {side}_paths count")
        if not np.isin(a, alphabet).all():           # NaN and fractional values are not members
            raise C.SRBError(f"{name}: {side}_{pre} has values outside {set(alphabet)} (or non-finite)")
        out.append(a.astype(np.int8))
    return kind, out[0], out[1]


def a_layer(ds, axes, q, g, dist):
    """The A block of sr_score.score_model for an arbitrary distance matrix (same helpers, same order)."""
    names = [n for n in axes if not n.startswith("_")]
    out = {"A": {}, "coverage": {}}
    perq = {}
    for n in names:
        out["coverage"][n] = AX.coverage(axes[n], q)
        share, judged = AX.share_judged(axes[n], q, g)
        out["coverage"][n]["judged_exclusion_rate_mean"] = float(1.0 - judged.mean())
        out["coverage"][n]["queries_without_judged_gallery"] = int((judged.sum(1) == 0).sum())
        pq = SC.per_query_binary(dist, share, judged)
        out["A"][n] = SC.summarise(pq)
        out["A"][n]["provisional"] = bool(axes[n].get("provisional", False))
        for k in BOOT_KEYS:
            perq[f"A/{n}/{k}"] = pq[k]
    gnames = AX.GRADED_AXES[ds]
    gain, gj, cnt = AX.graded_gain(axes, gnames, q, g)
    nd = {k: [] for k in SC.NDCG_KS}
    ndc = {k: [] for k in SC.NDCG_KS}
    for i in range(len(q)):
        for k in SC.NDCG_KS:
            nd[k].append(SM.tie_ndcg_at_k(dist[i], gain[i], gj[i], K=k)[0])
            ndc[k].append(SM.chance_ndcg_at_k(gain[i], gj[i], K=k)[0])
    out["A"]["graded"] = {**{f"ndcg{k}": SM.macro(nd[k])[0] for k in SC.NDCG_KS},
                          **{f"ndcg{k}_n": SM.macro(nd[k])[1] for k in SC.NDCG_KS},
                          **{f"ndcg{k}_chance": SM.macro(ndc[k])[0] for k in SC.NDCG_KS},
                          "axes": gnames, "name": "mean similarity of the observed axes",
                          "judged_exclusion_rate_mean": float(1.0 - gj.mean()),
                          "observed_axis_count_distribution": {int(c): int((cnt == c).sum()) for c in np.unique(cnt)}}
    for k in SC.NDCG_KS:
        perq[f"A/graded/ndcg{k}"] = nd[k]
    return out, perq


def score_inputs(ds, axes, loaded):
    """loaded: {name: npz-dict}. Same population (rows, paths, order) for every input; labels must match the axes."""
    SC.check_same_population(loaded, axes["_paths"], D.DS_ROOT[ds])
    res, perq = {}, {}
    for name, z in loaded.items():
        q, g = SC.check_internal(z, axes["_paths"], D.DS_ROOT[ds], name)
        if not np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), axes["_labels"][q]):
            raise C.SRBError(f"{name}: query labels misaligned")
        if not np.array_equal(np.asarray(z["g_labels"]).astype(np.int8), axes["_labels"][g]):
            raise C.SRBError(f"{name}: gallery labels misaligned")
        kind, qc, gc = code_kind(z, name)
        dist = SM.hamming(qc, gc)
        r, p = a_layer(ds, axes, q, g, dist)
        r.update({"n_query": int(len(q)), "n_gallery": int(len(g)), "code_kind": kind, "distance": DIST_NAMES[kind],
                  "nominal_budget_bits": 30})
        res[name], perq[name] = r, p
    return res, perq


def bootstrap_table(perq, current, baselines):
    """Delta = current - baseline per row and per-query key; descriptive direction counts (no multiplicity correction)."""
    rows = {}
    for b in baselines:
        rows[b] = {k: SM.paired_bootstrap(perq[current][k], perq[b][k], n_boot=1000, seed=0) for k in perq[current]}
    counts = {}
    for k in perq[current]:
        above = sum(1 for b in baselines if rows[b][k]["lo"] is not None and rows[b][k]["lo"] > 0)
        below = sum(1 for b in baselines if rows[b][k]["hi"] is not None and rows[b][k]["hi"] < 0)
        na = sum(1 for b in baselines if rows[b][k]["lo"] is None)
        counts[k] = {"interval_above_0": above, "interval_below_0": below, "interval_contains_0": len(baselines) - above - below - na,
                     "na": na, "note": "uncorrected descriptive count, not a confirmatory test"}
    return rows, counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True, help="NAME=PATH.npz (final DNA)")
    ap.add_argument("--baseline", action="append", required=True, help="NAME=PATH.npz (native bits; repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="coco", choices=("coco",))
    a = ap.parse_args(argv)
    t0 = time.time()
    if os.path.exists(a.out):
        raise C.SRBError(f"{a.out} exists; nothing is overwritten")
    cur_name, cur_path = a.current.split("=", 1)
    named = {cur_name: cur_path, **dict(b.split("=", 1) for b in a.baseline)}
    if len(named) != 1 + len(a.baseline):
        raise C.SRBError("duplicate input names")
    deps = C.production_modules()
    for n, p in named.items():
        C.guard_path(p, n)
    loaded = {n: dict(np.load(p)) for n, p in named.items()}
    if code_kind(loaded[cur_name], cur_name)[0] != "dna":
        raise C.SRBError("--current must be a final-DNA code file")
    for b in a.baseline:
        n = b.split("=", 1)[0]
        if code_kind(loaded[n], n)[0] != "bits":
            raise C.SRBError(f"--baseline {n} must be a native-bit code file (no BIO-projected rows)")
    axes = AX.build_axes(a.dataset)
    res, perq = score_inputs(a.dataset, axes, loaded)
    bnames = [b.split("=", 1)[0] for b in a.baseline]
    boot, counts = bootstrap_table(perq, cur_name, bnames)
    out = {"label": C.LABEL, "dataset": a.dataset, "delta": f"{cur_name} - baseline", "bootstrap": {"n_boot": 1000, "seed": 0},
           "primary": "A/<axis>/ap (AP@R, R 5000)", "secondary": ["A/<axis>/p10", "A/graded/ndcg100"],
           "sensitivity_axes": {"O-p": "sensitivity of O, not an independent axis",
                                "A1": ">=1-caption sensitivity of A", "L1": ">=1-caption sensitivity of L"},
           "non_inferiority": "not tested (no justified margin)",
           "scope": "A layer = whole-code semantic retrieval; not evidence of slot-level interpretability",
           "inputs": {n: {"path": p, "sha256": C.sha(p)} for n, p in named.items()},
           "tool_sha256": {"srb_score": C.sha(os.path.abspath(__file__)), "srb_common": C.sha(C.__file__),
                           "sr_score": C.sha(SC.__file__), "sr_metrics": C.sha(SM.__file__), "sr_axes": C.sha(AX.__file__)},
           "dependencies": deps, "models": res, "delta_bootstrap": boot, "direction_counts": counts, "seconds": round(time.time() - t0, 1)}
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    np.savez(os.path.splitext(tmp)[0] + "_perquery.npz",
             **{f"{m}::{k}": np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
                for m, d in perq.items() for k, v in d.items()})
    os.replace(os.path.splitext(tmp)[0] + "_perquery.npz", os.path.splitext(a.out)[0] + "_perquery.npz")
    os.replace(tmp, a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
