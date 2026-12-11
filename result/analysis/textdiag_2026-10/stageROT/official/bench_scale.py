"""(2026-12-03) Synthetic-scale timing / memory of rot_interp at the official sizes (no real data: random labels, element sets, codes,
caption vectors). A layer + graded: the first --q queries, extrapolated linearly to all queries; own-slot pairs and CS: full size.
Usage: bench_scale.py coco|nus OUT.json [--q 256]"""
import json, os, resource, sys, time
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rot_interp as RI  # noqa: E402

SIZES = {"coco": (5000, 107218), "nus": (2100, 193734)}


def sparse(rng, n, v, mean):
    M = rng.random((n, v)) < (mean / v)
    return M


def main():
    ds, out = sys.argv[1], sys.argv[2]; qn = int(sys.argv[sys.argv.index("--q") + 1]) if "--q" in sys.argv else 256
    nq, ng = SIZES[ds]; rng = np.random.default_rng(0); N = nq + ng; t = {}
    if ds == "coco":
        axes = {"O": {"M": sparse(rng, N, 80, 2.9)}, "A": {"M": sparse(rng, N, 90, 0.6)}, "L": {"M": sparse(rng, N, 68, 0.5)}}
        axes["O-p"] = {"M": axes["O"]["M"][:, 1:]}
    else:
        axes = {"object": {"M": sparse(rng, N, 8, 0.9)}, "scene": {"M": sparse(rng, N, 11, 1.6)}, "ambiguous": {"M": sparse(rng, N, 2, 0.3)}}
    axes["_paths"] = [str(i) for i in range(N)]
    pool = rng.integers(0, 4, (int(0.3 * ng), 15)).astype(np.int8)          # ~30 % distinct codes, heavy ties
    qd, gd = pool[rng.integers(0, len(pool), nq)], pool[rng.integers(0, len(pool), ng)]
    sub = np.r_[np.arange(qn), np.arange(nq, N)]                            # first qn queries + the whole gallery
    ax_sub = {k: ({"M": v["M"][sub]} if not k.startswith("_") else [v[i] for i in sub]) for k, v in axes.items()}
    t0 = time.time(); RI.a_layer(ds, ax_sub, qn, qd[:qn], gd, chunk=64); t["a_layer_s_for_q"] = time.time() - t0
    t["a_layer_s_extrapolated_all_q"] = t["a_layer_s_for_q"] * nq / qn
    t0 = time.time(); p = RI.own_slot_pairs(ds, axes, nq, qd, gd); t["pairs_s"] = time.time() - t0
    t["pairs_counts"] = {k: v["counts"] for k, v in p.items()}
    if ds == "coco":
        E = rng.normal(size=(N, 768)).astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
        M = E.astype(np.float64); keep_q, keep_g = np.ones(nq, bool), np.ones(ng, bool)
        t0 = time.time(); RI.cs_model((M[:nq], M[nq:]), keep_q, keep_g, qd, gd, chunk=256); t["cs_s_one_model"] = time.time() - t0
    t["peak_rss_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    t.update({"dataset": ds, "n_query": nq, "n_gallery": ng, "q_timed": qn, "threads": os.environ.get("OMP_NUM_THREADS")})
    with open(out, "x") as f:
        json.dump(t, f, indent=1)
    print(json.dumps(t)); return 0


if __name__ == "__main__":
    sys.exit(main())
